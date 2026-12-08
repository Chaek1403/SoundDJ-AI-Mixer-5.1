"""Real-time audio capture, AI inference, and PipeWire routing worker for Sound DJ."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import deque
import argparse
import atexit
from datetime import datetime
import json
from pathlib import Path
import queue
import select
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from ai_models import DeepFilterSeparator, SoundEventResult, YamnetClassifier
from pipewire_ctl import (
    VirtualSinkManager,
    check_ac3_plugin_available,
    find_physical_sink,
    get_default_sink,
    get_sink_channels,
    list_output_devices,
)
from spatial_router import CHANNELS_51, SpatialRouter, SpatialTelemetry


LOGS_DIR = Path(__file__).resolve().parent / "logs"
CHUNK_SAMPLES = SpatialRouter.CHUNK_SAMPLES  # 1920 samples = 40 ms @ 48 kHz
CHUNK_BYTES_2CH = CHUNK_SAMPLES * 2 * 4  # float32le 2ch


class SoundDJEngine:
    def __init__(self, ipc_mode: bool = True) -> None:
        self.ipc_mode = ipc_mode
        self.running = False
        self.sink_mgr = VirtualSinkManager()

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = LOGS_DIR / f"sound_dj_{ts}.log"
        self._log_file = self.log_path.open("a", encoding="utf-8")

        self._emit_log(f"Инициализация ONNX моделей (DeepFilterNet3_ll + YAMNet)...")
        self.dfnet = DeepFilterSeparator()
        self.yamnet = YamnetClassifier()
        self.router = SpatialRouter(self.dfnet)
        self._emit_log("Модели загружены. Готов к перехвату звука.")

        self._yamnet_history = deque(maxlen=25)
        self._yamnet_blocks = 0
        self._yamnet_pending = None
        self._yamnet_ready = threading.Event()
        self._yamnet_lock = threading.Lock()
        self._yamnet_stop = threading.Event()
        self._cmd_q: queue.Queue[Dict[str, Any]] = queue.Queue()

        self._cap_proc: Optional[subprocess.Popen] = None
        self._play_proc: Optional[subprocess.Popen] = None
        self._cap_buf = bytearray()
        self._active_mode = "stopped"
        self._target_sink = "auto"
        self._play_channels = 2
        self._last_log_ts = 0.0
        self._last_fx_logged = "idle"
        self._auto_switch = True

        atexit.register(self.cleanup)

    def _emit(self, payload: Dict[str, Any]) -> None:
        if self.ipc_mode:
            sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    def _emit_log(self, msg: str, level: str = "INFO") -> None:
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        line = f"[{stamp}] [{level}] {msg}"
        self._log_file.write(line + "\n")
        self._log_file.flush()
        if self.ipc_mode:
            self._emit({"type": "log", "line": line, "level": level})
        else:
            print(line, file=sys.stderr)

    def _yamnet_loop(self) -> None:
        while not self._yamnet_stop.is_set():
            if not self._yamnet_ready.wait(0.25):
                continue
            with self._yamnet_lock:
                job = self._yamnet_pending
                self._yamnet_pending = None
                self._yamnet_ready.clear()
            if job is None:
                continue
            router, blocks = job
            buf = np.concatenate(blocks)
            try:
                if float(np.mean(buf * buf)) < 1e-8:
                    router.latest_event = SoundEventResult([], 0, 0, 0, 0, 0, 0)
                else:
                    router.latest_event = self.yamnet.classify_48k_stereo(buf)
            except Exception as exc:
                self._emit_log(f"Ошибка YAMNet: {exc}", "WARN")

    def _stop_streams(self, restore_override: str = "") -> None:
        for proc in (self._cap_proc, self._play_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self._cap_proc = None
        self._play_proc = None
        self._cap_buf.clear()
        self.sink_mgr.destroy(restore_override=restore_override)

    def _start_streams(self, mode: str) -> None:
        self._stop_streams()
        preferred = get_default_sink() if self._target_sink in ("", "auto") else self._target_sink
        phys_sink = find_physical_sink(preferred)
        if not phys_sink:
            raise RuntimeError("Не найден физический аудиовыход PipeWire.")

        if mode == "stereo_monitor":
            cap_device = f"{phys_sink}.monitor"
            self._emit_log(f"Режим: Мониторинг стерео ({cap_device}) — без виртуального устройства.")
        elif mode == "stereo_active":
            vsink = self.sink_mgr.create(
                "SoundDJ_Stereo",
                "SoundDJ_AI_Stereo_Max",
                channels=2,
                channel_map="front-left,front-right",
                restore_sink=phys_sink,
            )
            cap_device = f"{vsink}.monitor"
            pacat_env = os.environ.copy()
            pacat_env["PULSE_PROP"] = "node.dont-reconnect=true"
            self._play_proc = subprocess.Popen(
                [
                    "pacat",
                    "--playback",
                    "--client-name=SoundDJ",
                    "--format=float32le",
                    "--rate=48000",
                    "--channels=2",
                    "--latency-msec=45",
                    "--process-time-msec=15",
                    f"--device={phys_sink}",
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=pacat_env,
            )
            self._emit_log(f"Режим: AI Stereo Max → виртуальный вход {vsink} → {phys_sink}")
        elif mode == "surround_51":
            vsink = self.sink_mgr.create(
                "SoundDJ_5_1",
                "SoundDJ_Home_Theater_5.1",
                channels=2,
                channel_map="front-left,front-right",
                restore_sink=phys_sink,
            )
            cap_device = f"{vsink}.monitor"
            ac3_ready = check_ac3_plugin_available()
            phys_ch = get_sink_channels(phys_sink)
            self._play_channels = 6 if phys_ch >= 6 else 2
            pacat_cmd = [
                "pacat",
                "--playback",
                "--client-name=SoundDJ",
                "--format=float32le",
                "--rate=48000",
                f"--channels={self._play_channels}",
                "--latency-msec=45",
                "--process-time-msec=15",
                f"--device={phys_sink}",
            ]
            if self._play_channels == 6:
                pacat_cmd.append("--channel-map=front-left,front-right,front-center,lfe,rear-left,rear-right")
            pacat_env = os.environ.copy()
            pacat_env["PULSE_PROP"] = "node.dont-reconnect=true"
            self._play_proc = subprocess.Popen(pacat_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=pacat_env)
            out_desc = "6-канальный PCM" if self._play_channels == 6 else "стереопревью, бас сведён в L/R"
            self._emit_log(
                f"Режим: Домашний кинотеатр 5.1 → {vsink} ({out_desc} в {phys_sink}, a52: {'плагин найден' if ac3_ready else 'плагин не найден'})"
            )
        else:
            return

        self._cap_proc = subprocess.Popen(
            [
                "parec",
                "--format=float32le",
                "--rate=48000",
                "--channels=2",
                "--latency-msec=20",
                "--process-time-msec=10",
                f"--device={cap_device}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if self._cap_proc.stdout is not None:
            os.set_blocking(self._cap_proc.stdout.fileno(), False)
        self._cap_buf.clear()
        self._yamnet_history.clear()
        self._yamnet_blocks = 0
        with self._yamnet_lock:
            self._yamnet_pending = None
        config = self.router.config
        self.router = SpatialRouter(self.dfnet)
        self.router.config = config
        self._active_mode = mode
        self.running = True

    def _read_realtime_chunk(self) -> Optional[bytes]:
        """Read one 40 ms PCM chunk and drop stale queued backlog if latency drifts."""
        if self._cap_proc is None or self._cap_proc.stdout is None:
            return None
        fd = self._cap_proc.stdout.fileno()

        # Drain all immediately available bytes first
        while True:
            ready, _, _ = select.select([fd], [], [], 0.0 if len(self._cap_buf) >= CHUNK_BYTES_2CH else 0.08)
            if not ready:
                break
            try:
                data = os.read(fd, 65536)
            except BlockingIOError:
                break
            if not data:
                return None
            self._cap_buf.extend(data)
            if len(self._cap_buf) >= CHUNK_BYTES_2CH * 4:
                # Prevent runaway memory/buffer growth if pipe already holds a lot
                excess = (len(self._cap_buf) - CHUNK_BYTES_2CH) // CHUNK_BYTES_2CH
                if excess > 0:
                    del self._cap_buf[: excess * CHUNK_BYTES_2CH]

        if len(self._cap_buf) < CHUNK_BYTES_2CH:
            return b""

        # If more than 2 chunks (>80 ms) accumulated, snap back to the freshest chunk
        if len(self._cap_buf) >= CHUNK_BYTES_2CH * 2:
            drop_chunks = (len(self._cap_buf) - CHUNK_BYTES_2CH) // CHUNK_BYTES_2CH
            del self._cap_buf[: drop_chunks * CHUNK_BYTES_2CH]

        out = bytes(self._cap_buf[:CHUNK_BYTES_2CH])
        del self._cap_buf[:CHUNK_BYTES_2CH]
        return out

    def apply_config(self, cfg: Dict[str, Any]) -> None:
        new_mode = cfg.get("mode", self._active_mode)
        new_target = cfg.get("target_sink", self._target_sink)
        target_changed = new_target != self._target_sink
        self._target_sink = new_target
        self.router.config.mode = new_mode
        self.router.config.stereo_show = cfg.get("stereo_show", self.router.config.stereo_show) is True
        self.router.config.stereo_original = cfg.get("stereo_original", self.router.config.stereo_original) is True
        self.router.config.explosion_mode = cfg.get("explosion_mode", self.router.config.explosion_mode)
        self.router.config.stereo_width = float(cfg.get("stereo_width", self.router.config.stereo_width))
        self.router.config.dialogue_clarity = float(cfg.get("dialogue_clarity", self.router.config.dialogue_clarity))
        self.router.config.bass_boost = float(cfg.get("bass_boost", self.router.config.bass_boost))

        if new_mode == self._active_mode and not target_changed:
            return

        if new_mode == "stopped":
            was_running = self.running or self._active_mode != "stopped"
            self.running = False
            self._active_mode = "stopped"
            override = "" if self._target_sink in ("", "auto") else self._target_sink
            self._stop_streams(restore_override=override if was_running else "")
            if was_running:
                restored = find_physical_sink(override or get_default_sink())
                self._emit_log(f"Обработка остановлена. Звук возвращён на: {restored}")
        elif new_mode != self._active_mode or target_changed:
            self._start_streams(new_mode)

        preferred = get_default_sink() if self._target_sink in ("", "auto") else self._target_sink
        self._emit({
            "type": "status",
            "mode": self._active_mode,
            "virtual_sink": self.sink_mgr.active_sink,
            "physical_sink": find_physical_sink(preferred),
            "devices": list_output_devices(),
            "ac3_ready": check_ac3_plugin_available(),
            "play_channels": self._play_channels,
            "log_path": str(self.log_path),
        })

    def _log_telemetry_events(self, t: SpatialTelemetry) -> None:
        now = t.timestamp
        if t.active_fx != "idle" and t.active_fx != self._last_fx_logged:
            tags = ", ".join(f"{n} ({int(p*100)}%)" for n, p in t.events[:2]) or "пик баса"
            self._emit_log(f"СОБЫТИЕ: {t.route_summary} | Триггер: {tags}", "FX")
        self._last_fx_logged = t.active_fx

        if now - self._last_log_ts >= 1.0:
            self._last_log_ts = now
            lvl = max(t.channel_db.values())
            if lvl > -58.0:
                bars = " ".join(f"{c}:{t.channel_db[c]:+.0f}dB" for c in CHANNELS_51)
                tags = ", ".join(f"{n}:{int(p*100)}%" for n, p in t.events[:2]) or "фон"
                self._emit_log(f"5.1 [{bars}] | AI: {tags} | {t.route_summary}")

    def run(self, initial_mode: str = "stopped") -> None:
        yam_thread = threading.Thread(target=self._yamnet_loop, daemon=True)
        yam_thread.start()

        if self.ipc_mode:
            def _stdin_reader() -> None:
                try:
                    for line in sys.stdin:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            self._cmd_q.put(json.loads(line))
                        except json.JSONDecodeError:
                            pass
                finally:
                    self._cmd_q.put({"cmd": "stop"})
            threading.Thread(target=_stdin_reader, daemon=True).start()
            self._emit({
                "type": "ready",
                "physical_sink": find_physical_sink(get_default_sink()),
                "devices": list_output_devices(),
                "ac3_ready": check_ac3_plugin_available(),
                "play_channels": self._play_channels,
                "log_path": str(self.log_path),
            })

        if initial_mode != "stopped":
            self.apply_config({"mode": initial_mode})

        last_telem_emit = 0.0
        try:
            while not self._yamnet_stop.is_set():
                while not self._cmd_q.empty():
                    cmd = self._cmd_q.get_nowait()
                    if cmd.get("cmd") == "stop":
                        self._yamnet_stop.set()
                        break
                    if cmd.get("cmd") == "configure":
                        self.apply_config(cmd)
                    elif cmd.get("cmd") == "refresh_devices":
                        preferred = get_default_sink() if self._target_sink in ("", "auto") else self._target_sink
                        self._emit({
                            "type": "status",
                            "mode": self._active_mode,
                            "virtual_sink": self.sink_mgr.active_sink,
                            "physical_sink": find_physical_sink(preferred),
                            "devices": list_output_devices(),
                            "ac3_ready": check_ac3_plugin_available(),
                            "play_channels": self._play_channels,
                            "log_path": str(self.log_path),
                        })

                if not self.running or self._cap_proc is None or self._cap_proc.stdout is None:
                    time.sleep(0.05)
                    continue

                raw = self._read_realtime_chunk()
                if raw is None:
                    time.sleep(0.01)
                    continue
                if len(raw) < CHUNK_BYTES_2CH:
                    continue

                stereo = np.frombuffer(raw, dtype=np.float32).reshape(CHUNK_SAMPLES, 2).copy()
                self._yamnet_history.append(stereo)
                self._yamnet_blocks += 1
                if self._yamnet_blocks == 4:
                    self._yamnet_blocks = 0
                    # One replaceable job, aligned to captured samples (160 ms).
                    with self._yamnet_lock:
                        self._yamnet_pending = (self.router, tuple(self._yamnet_history))
                        self._yamnet_ready.set()

                stereo_max, surround_51, telem = self.router.process_chunk(stereo)
                self._log_telemetry_events(telem)

                if self._play_proc is not None and self._play_proc.stdin is not None:
                    if self._active_mode == "stereo_active":
                        out_pcm = stereo_max
                    elif self._play_channels == 6:
                        out_pcm = surround_51
                    else:
                        out_pcm = self.router.stereo_preview(surround_51)
                    try:
                        self._play_proc.stdin.write(out_pcm.tobytes())
                        self._play_proc.stdin.flush()
                    except BrokenPipeError:
                        self._emit_log("Поток вывода прерван.", "WARN")
                        self.apply_config({"mode": "stopped"})

                now = time.monotonic()
                if self.ipc_mode and (now - last_telem_emit) >= 0.06:
                    last_telem_emit = now
                    self._emit({
                        "type": "telemetry",
                        "channel_db": telem.channel_db,
                        "events": telem.events,
                        "speech_conf": telem.speech_conf,
                        "pan_angle_deg": telem.pan_angle_deg,
                        "active_fx": telem.active_fx,
                        "fx_progress": telem.fx_progress,
                        "inference_ms": round(telem.inference_ms, 2),
                        "route_summary": telem.route_summary,
                    })
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        self._yamnet_stop.set()
        was_active = self.running or self._active_mode != "stopped"
        self.running = False
        self._active_mode = "stopped"
        override = "" if self._target_sink in ("", "auto") else self._target_sink
        self._stop_streams(restore_override=override if was_active else "")
        try:
            self._log_file.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Sound DJ AI Audio Engine")
    parser.add_argument("--ipc", action="store_true", help="Run in JSON IPC mode for GUI")
    parser.add_argument("--mode", default="stopped", choices=["stopped", "stereo_monitor", "stereo_active", "surround_51"])
    args = parser.parse_args()

    engine = SoundDJEngine(ipc_mode=args.ipc)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        engine.cleanup()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    engine.run(initial_mode=args.mode)


if __name__ == "__main__":
    main()
