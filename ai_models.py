"""ONNX Runtime inference wrappers for Sound DJ (DeepFilterNet3_ll + YAMNet)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly


MODELS_DIR = Path(__file__).resolve().parent / "models"
YAMNET_PATH = MODELS_DIR / "yamnet.onnx"
YAMNET_CSV_PATH = MODELS_DIR / "yamnet_class_map.csv"
DFNET_DIR = MODELS_DIR / "tmp" / "export"


def _make_ort_session(path: Path, threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def _erb_fb(sr: int = 48000, n_fft: int = 960, nb_erb: int = 32, min_freqs: int = 2) -> np.ndarray:
    """Build ERB filterbank matrix of shape (n_freqs, nb_erb) matching DeepFilterNet."""
    n_freqs = n_fft // 2 + 1
    nyq_freq = sr / 2.0
    freq_width = sr / n_fft

    def freq2erb(f: float) -> float:
        return 9.265 * np.log(1.0 + f / (24.7 * 9.265))

    def erb2freq(e: float) -> float:
        return 24.7 * 9.265 * (np.exp(e / 9.265) - 1.0)

    erb_low = freq2erb(0.0)
    erb_high = freq2erb(nyq_freq)
    erb_points = np.linspace(erb_low, erb_high, nb_erb + 1)

    fb = np.zeros((n_freqs, nb_erb), dtype=np.float32)
    b_prev = 0
    for i in range(nb_erb):
        f_hi = erb2freq(erb_points[i + 1])
        b_hi = int(round(f_hi / freq_width))
        b_hi = max(b_hi, b_prev + min_freqs)
        b_hi = min(b_hi, n_freqs)
        if b_hi > b_prev:
            fb[b_prev:b_hi, i] = 1.0
        b_prev = b_hi
    if b_prev < n_freqs:
        fb[b_prev:n_freqs, -1] = 1.0

    # Normalize each ERB band for mean energy calculation
    col_sums = np.maximum(fb.sum(axis=0, keepdims=True), 1.0)
    return fb / col_sums


@dataclass
class SoundEventResult:
    top_events: List[Tuple[str, float]]
    speech_prob: float
    explosion_prob: float
    impact_prob: float
    ambience_prob: float
    flyby_prob: float
    music_prob: float
    wildlife_prob: float = 0.0
    motion_prob: float = 0.0
    vehicle_prob: float = 0.0


class YamnetClassifier:
    """16 kHz AudioSet 521-class event detector using yamnet.onnx."""

    # Exact indices verified from yamnet_class_map.csv
    SPEECH_IDS = [0, 1, 2, 3, 4, 5, 12, 65]
    EXPLOSION_IDS = [280, 281, 420, 424, 426, 427, 430, 460, 463]
    IMPACT_DOOR_IDS = [46, 48, 348, 349, 351, 353, 421, 434, 435, 437]
    AMBIENCE_IDS = [277, 278, 279, 282, 283, 284, 285, 286, 287, 288, 289, 293]
    WILDLIFE_IDS = [*range(106, 117), 121, 122, 123]
    MOTION_IDS = [452, 453, 466, 467]  # Arrow, whoosh, whip, flap
    FLYBY_IDS = [294, 295, 300, 302, 316, 317, 318, 319, 329, 330, 331, 333, 334, 337, 343, 390, 391]
    MUSIC_IDS = list(range(132, 277))

    def __init__(self, model_path: Path = YAMNET_PATH, csv_path: Path = YAMNET_CSV_PATH) -> None:
        self.session = _make_ort_session(model_path, threads=1)
        self.input_name = self.session.get_inputs()[0].name
        self.labels: List[str] = []
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.labels.append(row["display_name"])

    def classify_48k_stereo(self, stereo_48k: np.ndarray) -> SoundEventResult:
        """Classify ~0.975s of 48 kHz stereo audio by downsampling to 16 kHz mono."""
        mono = 0.5 * (stereo_48k[:, 0] + stereo_48k[:, 1])
        wav_16k = resample_poly(mono, up=1, down=3).astype(np.float32)
        # Ensure exact 15600 samples (~0.975s) for single YAMNet patch
        if len(wav_16k) < 15600:
            wav_16k = np.pad(wav_16k, (15600 - len(wav_16k), 0))
        else:
            wav_16k = wav_16k[-15600:]

        # Soft peak normalize only if very quiet? Keep raw waveform scale within [-1, 1]
        wav_16k = np.clip(wav_16k, -1.0, 1.0)
        scores = self.session.run([self.session.get_outputs()[0].name], {self.input_name: wav_16k})[0]
        probs = scores.mean(axis=0)

        top_idx = np.argsort(probs)[::-1][:4]
        top_events = [(self.labels[i], float(probs[i])) for i in top_idx if probs[i] > 0.05]

        return SoundEventResult(
            top_events=top_events,
            speech_prob=float(np.max(probs[self.SPEECH_IDS])),
            explosion_prob=float(np.max(probs[self.EXPLOSION_IDS])),
            impact_prob=float(np.max(probs[self.IMPACT_DOOR_IDS])),
            ambience_prob=float(np.max(probs[self.AMBIENCE_IDS])),
            flyby_prob=float(np.max(probs[self.FLYBY_IDS])),
            music_prob=float(np.max(probs[self.MUSIC_IDS])),
            wildlife_prob=float(np.max(probs[self.WILDLIFE_IDS])),
            motion_prob=float(np.max(probs[self.MOTION_IDS])),
            vehicle_prob=float(np.max(probs[self.FLYBY_IDS])),
        )


class DeepFilterSeparator:
    """48 kHz real-time speech mask estimator using DeepFilterNet3_ll ONNX.

    Runs on a rolling context window (default 80 ms = 8 frames of 10 ms)
    to extract an ERB speech mask [0..1] and local speech SNR without changing
    the 48 kHz audio fidelity.
    """

    SR = 48000
    N_FFT = 960
    HOP = 480
    NB_ERB = 32
    NB_DF = 96

    def __init__(self, dfnet_dir: Path = DFNET_DIR) -> None:
        self.enc = _make_ort_session(dfnet_dir / "enc.onnx", threads=1)
        self.erb_dec = _make_ort_session(dfnet_dir / "erb_dec.onnx", threads=1)

        # Vorbis analysis/synthesis window used by DeepFilterNet (sqrt-Hann equivalent)
        t = np.arange(self.N_FFT, dtype=np.float32) + 0.5
        self.window = np.sin(0.5 * np.pi * np.sin(np.pi * t / self.N_FFT) ** 2).astype(np.float32)

        self.erb_fb = _erb_fb(self.SR, self.N_FFT, self.NB_ERB, min_freqs=2)  # (481, 32)
        # Inverse expansion matrix (map 32 ERB bands back to 481 bins)
        self.erb_inv = (self.erb_fb > 0).astype(np.float32).T  # (32, 481)

        # Exponential smoothing state for running ERB/spec normalization
        self._erb_mean = np.full((self.NB_ERB,), -40.0, dtype=np.float32)
        self._spec_mag_mean = np.ones((self.NB_DF,), dtype=np.float32) * 1e-2

    def estimate_speech_masks(
        self, mono_context: np.ndarray, out_frames: int
    ) -> Tuple[np.ndarray, float]:
        """Compute per-frame 481-bin speech masks for the last `out_frames` frames.

        Args:
            mono_context: 1D float32 array at 48 kHz with length >= (out_frames + 4) * HOP + N_FFT.
            out_frames: Number of 10 ms hop frames to return at the tail.

        Returns:
            masks: shape (out_frames, 481) in [0, 1]
            speech_confidence: float in [0, 1] derived from local SNR (`lsnr`)
        """
        n_total_frames = (len(mono_context) - self.N_FFT) // self.HOP + 1
        if n_total_frames < out_frames:
            raise ValueError("Context buffer too short for requested frames")

        # Vectorized framing
        idx = np.arange(self.N_FFT)[None, :] + np.arange(n_total_frames)[:, None] * self.HOP
        frames = mono_context[idx] * self.window[None, :]
        spec = np.fft.rfft(frames, n=self.N_FFT, axis=-1)  # (S, 481)

        mag_sq = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        erb_energy = np.log10(np.maximum(mag_sq @ self.erb_fb, 1e-10)) * 10.0  # (S, 32)

        # Lightweight online normalization around running mean (tau ~ 1s)
        cur_mean = erb_energy.mean(axis=0)
        self._erb_mean = 0.92 * self._erb_mean + 0.08 * cur_mean
        feat_erb = np.clip((erb_energy - self._erb_mean[None, :]) / 40.0, -3.0, 3.0)
        feat_erb = feat_erb[None, None, :, :].astype(np.float32)  # (1, 1, S, 32)

        df_spec = spec[:, : self.NB_DF]
        df_mag = np.sqrt(df_spec.real ** 2 + df_spec.imag ** 2 + 1e-10)
        self._spec_mag_mean = 0.92 * self._spec_mag_mean + 0.08 * df_mag.mean(axis=0)
        norm_df = df_spec / np.maximum(self._spec_mag_mean[None, :], 1e-4)
        feat_spec = np.stack([norm_df.real, norm_df.imag], axis=0)[None, :, :, :].astype(np.float32)

        e0, e1, e2, e3, emb, _c0, lsnr = self.enc.run(
            None, {"feat_erb": feat_erb, "feat_spec": feat_spec}
        )
        m_erb = self.erb_dec.run(
            None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0}
        )[0]  # (1, 1, S, 32)

        tail_m = m_erb[0, 0, -out_frames:, :]  # (out_frames, 32)
        bin_masks = np.clip(tail_m @ self.erb_inv, 0.0, 1.0)  # (out_frames, 481)

        tail_lsnr = float(np.mean(lsnr[0, -out_frames:, 0]))
        # Map lsnr (-15..25 dB) to 0..1 speech confidence
        speech_conf = float(np.clip((tail_lsnr + 8.0) / 22.0, 0.0, 1.0))
        return bin_masks, speech_conf
