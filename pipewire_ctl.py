"""PipeWire / PulseAudio sink and virtual-device lifecycle helpers for Sound DJ."""

from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Optional, Tuple


VIRTUAL_PREFIX = "SoundDJ_"


def _run(cmd: List[str]) -> Tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout.strip()


def get_default_sink() -> str:
    rc, out = _run(["pactl", "get-default-sink"])
    return out if rc == 0 else ""


def list_sinks() -> List[Dict[str, str]]:
    rc, out = _run(["pactl", "list", "short", "sinks"])
    if rc != 0:
        return []
    sinks = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            sinks.append({"id": parts[0], "name": parts[1], "spec": parts[3] if len(parts) > 3 else ""})
    return sinks


IGNORED_VIRTUAL_SINKS = ("easyeffects_sink",)


def list_output_devices() -> List[Dict[str, str]]:
    """List real audio output sinks with human-readable descriptions."""
    rc, out = _run(["pactl", "list", "sinks"])
    if rc != 0:
        return []
    devices: List[Dict[str, str]] = []
    cur_name = ""
    cur_desc = ""
    for raw in out.splitlines():
        line = raw.strip()
        if line.startswith("Sink #"):
            if cur_name and not cur_name.startswith(VIRTUAL_PREFIX) and cur_name not in IGNORED_VIRTUAL_SINKS:
                devices.append({"name": cur_name, "description": cur_desc or cur_name})
            cur_name, cur_desc = "", ""
        elif line.startswith("Name:"):
            cur_name = line.split(":", 1)[1].strip()
        elif line.startswith("Description:"):
            cur_desc = line.split(":", 1)[1].strip()
    if cur_name and not cur_name.startswith(VIRTUAL_PREFIX) and cur_name not in IGNORED_VIRTUAL_SINKS:
        devices.append({"name": cur_name, "description": cur_desc or cur_name})
    return devices


def find_physical_sink(preferred: str = "") -> str:
    """Return a real hardware sink name (skipping SoundDJ and EasyEffects virtual sinks)."""
    if preferred and not preferred.startswith(VIRTUAL_PREFIX) and preferred not in IGNORED_VIRTUAL_SINKS:
        return preferred
    for s in list_sinks():
        name = s["name"]
        if not name.startswith(VIRTUAL_PREFIX) and name not in IGNORED_VIRTUAL_SINKS:
            return name
    for s in list_sinks():
        if not s["name"].startswith(VIRTUAL_PREFIX):
            return s["name"]
    return ""


def get_sink_channels(sink_name: str) -> int:
    """Return channel count reported by PipeWire for a sink (defaults to 2)."""
    for s in list_sinks():
        if s["name"] == sink_name:
            for token in s.get("spec", "").split():
                if token.endswith("ch") and token[:-2].isdigit():
                    return int(token[:-2])
    return 2


def check_ac3_plugin_available() -> bool:
    """Check if ALSA a52 (Dolby Digital AC-3 live encoder) plugin exists."""
    candidates = [
        "/usr/lib/alsa-lib/libasound_module_pcm_a52.so",
        "/usr/lib64/alsa-lib/libasound_module_pcm_a52.so",
    ]
    return any(os.path.exists(p) for p in candidates)


class VirtualSinkManager:
    """Manages temporary SoundDJ virtual PipeWire sinks with guaranteed cleanup."""

    def __init__(self) -> None:
        self._module_id: Optional[str] = None
        self._sink_name: Optional[str] = None
        self._previous_sink: str = ""

    @property
    def active_sink(self) -> Optional[str]:
        return self._sink_name

    @property
    def target_physical_sink(self) -> str:
        return find_physical_sink(self._previous_sink)

    def create(
        self, sink_name: str, description: str, channels: int, channel_map: str, restore_sink: str = ""
    ) -> str:
        """Create a temporary null-sink, switch default output to it, and move browser streams."""
        self.destroy()
        cur = get_default_sink()
        self._previous_sink = find_physical_sink(restore_sink or cur)

        rc, mod_id = _run([
            "pactl",
            "load-module",
            "module-null-sink",
            f"sink_name={sink_name}",
            f"channels={channels}",
            f"channel_map={channel_map}",
            f"sink_properties=device.description={description}",
        ])
        if rc != 0 or not mod_id.isdigit():
            raise RuntimeError(f"Failed to create PipeWire virtual sink {sink_name}: {mod_id}")

        self._module_id = mod_id
        self._sink_name = sink_name
        _run(["pactl", "set-default-sink", sink_name])
        self._move_active_streams(sink_name, exclude_app="SoundDJ")
        return sink_name

    def _move_active_streams(self, target_sink: str, exclude_app: str = "SoundDJ") -> None:
        rc, out = _run(["pactl", "list", "short", "sink-inputs"])
        if rc != 0 or not out:
            return
        for line in out.splitlines():
            parts = line.split("\t")
            if parts and parts[0].isdigit():
                input_id = parts[0]
                # Inspect app name so we never reroute our own playback output in a loop
                _, detail = _run(["pactl", "list", "sink-inputs"])
                # Simple safe move: check block for input_id
                if not self._is_sound_dj_input(detail, input_id, exclude_app):
                    _run(["pactl", "move-sink-input", input_id, target_sink])

    @staticmethod
    def _is_sound_dj_input(full_detail: str, input_id: str, marker: str) -> bool:
        marker_hdr = f"Sink Input #{input_id}"
        idx = full_detail.find(marker_hdr)
        if idx == -1:
            return False
        nxt = full_detail.find("Sink Input #", idx + len(marker_hdr))
        block = full_detail[idx : nxt if nxt != -1 else len(full_detail)]
        return marker.lower() in block.lower()

    def destroy(self, restore_override: str = "") -> None:
        """Restore original or chosen physical sink and unload our virtual sink module."""
        if self._module_id is None and self._sink_name is None and not restore_override:
            return
        restore_sink = find_physical_sink(restore_override or self._previous_sink)
        if restore_sink:
            _run(["pactl", "set-default-sink", restore_sink])
            self._move_active_streams(restore_sink, exclude_app="SoundDJ")

        if self._module_id:
            _run(["pactl", "unload-module", self._module_id])
        self._module_id = None
        self._sink_name = None
