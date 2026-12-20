"""Real-time AI + DSP spatial router for 2.0 Stereo Max and 5.1 Surround."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfilt

from ai_models import DeepFilterSeparator, SoundEventResult


CHANNELS_51 = ("FL", "FR", "FC", "LFE", "SL", "SR")

# Speaker azimuths in degrees (0 = Front Center, + = Right, - = Left)
SPEAKER_ANGLES = {
    "FC": 0.0,
    "FL": -30.0,
    "FR": 30.0,
    "SL": -115.0,
    "SR": 115.0,
}


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return float(max(-72.0, 20.0 * np.log10(rms)))


def _vbap_weights(angle_deg: float) -> Dict[str, float]:
    """Smooth cosine-squared panning weights across 5 perimeter speakers."""
    a = ((angle_deg + 180.0) % 360.0) - 180.0
    weights: Dict[str, float] = {}
    total = 0.0
    for name, spk_deg in SPEAKER_ANGLES.items():
        diff = abs(((a - spk_deg + 180.0) % 360.0) - 180.0)
        w = max(0.0, math.cos(math.radians(min(diff, 90.0)))) ** 2
        weights[name] = w
        total += w * w
    norm = math.sqrt(max(total, 1e-6))
    return {k: v / norm for k, v in weights.items()}


class PeakLimiter:
    """Linked sample-peak limiter with 5 ms of lookahead at 48 kHz."""

    def __init__(self, channels: int) -> None:
        self.delay = np.zeros((240, channels), dtype=np.float32)
        self.reduction = 0.0

    def process(self, signal: np.ndarray) -> np.ndarray:
        n = len(signal)
        buffered = np.concatenate((self.delay, signal))
        self.delay = buffered[n:].copy()
        peaks = np.max(np.abs(buffered), axis=1)
        ahead = maximum_filter1d(peaks, 241, origin=-120, mode="nearest")[:n]
        needed = 1.0 - 0.95 / np.maximum(0.95, ahead)
        release = np.exp(-np.arange(1, n + 1) / (48000 * 0.12))
        envelope = np.maximum.accumulate(np.maximum(needed / release, self.reduction)) * release
        self.reduction = float(envelope[-1])
        return (buffered[:n] * (1.0 - envelope[:, None])).astype(np.float32)


@dataclass
class RouterConfig:
    mode: str = "stereo_monitor"  # stereo_monitor | stereo_active | surround_51
    explosion_mode: str = "cinema"
    stereo_width: float = 1.15
    dialogue_clarity: float = 1.0
    bass_boost: float = 1.05
    stereo_show: bool = False
    stereo_original: bool = False


@dataclass
class SpatialTelemetry:
    timestamp: float
    channel_db: Dict[str, float]
    events: List[Tuple[str, float]]
    speech_conf: float
    pan_angle_deg: float
    active_fx: str
    fx_progress: float
    inference_ms: float
    route_summary: str


class SpatialRouter:
    """Processes 48 kHz stereo chunks of 1920 samples (40 ms) into 5.1 & Stereo Max."""

    SR = 48000
    HOP = 480
    N_FFT = 960
    CHUNK_FRAMES = 4
    CHUNK_SAMPLES = HOP * CHUNK_FRAMES  # 1920 samples = 40 ms
    CONTEXT_FRAMES = 8  # 80 ms rolling context for DFNet3_ll

    def __init__(self, dfnet: Optional[DeepFilterSeparator] = None) -> None:
        self.dfnet = dfnet
        self.config = RouterConfig()
        self._mask_pool = ThreadPoolExecutor(max_workers=1)
        self._mask_job = None
        self._last_mask = np.zeros((self.CHUNK_FRAMES, self.N_FFT // 2 + 1), dtype=np.float32)
        self._mask_conf = 0.0
        self._mask_age = 0

        # Rolling mono & stereo buffers for overlap-add STFT
        ctx_len = (self.CONTEXT_FRAMES - 1) * self.HOP + self.N_FFT
        self._mono_ctx = np.zeros(ctx_len, dtype=np.float32)
        # Speech guide, center, diffuse L/R, and effect candidates L/R.
        self._ola = np.zeros((10, self.N_FFT), dtype=np.float32)
        self._tail = np.zeros((self.HOP, 2), dtype=np.float32)
        self._spectral_stats = np.zeros((3, self.N_FFT // 2 + 1), dtype=np.float32)
        self._center_mask = np.zeros(self.N_FFT // 2 + 1, dtype=np.float32)
        self._rear_mask = self._center_mask.copy()
        self._speech_mask = self._center_mask.copy()
        t = np.arange(self.N_FFT, dtype=np.float32) + 0.5
        self._win = np.sin(0.5 * np.pi * np.sin(np.pi * t / self.N_FFT) ** 2)
        frequencies = np.fft.rfftfreq(self.N_FFT, 1 / self.SR)
        self._rear_band = np.clip((frequencies - 150) / 250, 0, 1)
        self._wildlife_band = np.clip((frequencies - 1250) / 1100, 0, 1) * np.clip((11000 - frequencies) / 4500, 0, 1)
        self._voice_prior = np.clip((4500 - frequencies) / 3000, 0.15, 1.0)
        self._motion_band = np.clip((frequencies - 380) / 850, 0, 1)
        self._effect_mask = self._center_mask.copy()
        self._scene_pan = 0.0
        self._scene_pan_baseline = 0.0
        self._scene_had_signal = False
        self._scene_last_seen_t = -10.0
        self._scene_confidence = 0.0
        self._scene_vec_x = 0.0
        self._scene_vec_y = -1.0
        self._scene_gains = np.zeros(6)
        self._track_active = False
        self._track_spectrum = np.zeros_like(self._effect_mask)
        self._track_band = np.zeros_like(self._effect_mask)
        self._track_match = 0.0
        self._audio_time = 0.0
        self._impact_peak = 0.0
        self._impact_shape = np.zeros(12)
        self._impact_window = np.hanning(self.CHUNK_SAMPLES)

        self._sos_bass = butter(2, 120, fs=self.SR, output="sos")
        self._bass_zi = np.zeros((1, 2, 2))
        self._common_bass_zi = np.zeros((1, 2))
        self._sos_side = butter(2, 160, btype="highpass", fs=self.SR, output="sos")
        self._side_zi = np.zeros((1, 2))
        self._stereo_limiter = PeakLimiter(2)
        self._surround_limiter = PeakLimiter(6)
        self._preview_limiter = PeakLimiter(2)
        self._wet = 1.0
        self._ab_gain = 1.0
        self._powers = np.zeros(2)
        self._stereo_coefficients = np.zeros(3)
        # K-weighting at 48 kHz, used for relative A/B level matching.
        self._k_weight = np.array([
            [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
            [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
        ])
        self._k_zi = np.zeros((2, 2, 4))

        # Latest YAMNet result updated asynchronously by worker
        self.latest_event = SoundEventResult([], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        # Dynamic FX state (shockwave or circular sweep)
        self._fx_type: str = "idle"
        self._fx_t0: float = 0.0
        self._fx_gains = np.zeros(6)
        self._ambient_gain = 0.55
        self._bed_zi = np.zeros((1, 2, 2))
        self._bed_delay = np.zeros((864, 2))
        self._bed_gain = 0.0
        self._last_fx_trigger = -1.0
        self._bass_env: float = 0.01

    def finish_inference(self) -> None:
        # A new router reuses this model's running normalization statistics.
        self._mask_pool.shutdown(wait=True, cancel_futures=True)

    def _analyse(self, stereo: np.ndarray, event: SoundEventResult, show: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
        incoming = np.concatenate((self._tail, stereo))
        self._tail = incoming[-self.HOP:].copy()
        mono = stereo.mean(axis=1)
        self._mono_ctx = np.concatenate((self._mono_ctx[self.CHUNK_SAMPLES:], mono))
        start = time.perf_counter()
        if self.dfnet is None:
            masks, confidence = self._last_mask, 0.0
        elif self.config.mode == "surround_51":
            self._mask_age += 1
            if self._mask_job is None:
                self._mask_job = self._mask_pool.submit(
                    self.dfnet.estimate_speech_masks, self._mono_ctx, self.CHUNK_FRAMES)
                self._mask_age = 0
            try:
                # Bound the audio thread's wait. Never queue another inference
                # behind a slow job, and discard a result older than one block.
                result = self._mask_job.result(timeout=0.010 if self._mask_age == 0 else 0)
                if self._mask_age <= 1:
                    self._last_mask, self._mask_conf = result
                self._mask_job = None
            except TimeoutError:
                self._mask_conf *= 0.8
            masks, confidence = self._last_mask, self._mask_conf
            if self._mask_age > 1:
                masks = np.zeros_like(masks)
        else:
            masks, confidence = self.dfnet.estimate_speech_masks(self._mono_ctx, self.CHUNK_FRAMES)
        inference_ms = (time.perf_counter() - start) * 1000
        output = np.empty((10, self.CHUNK_SAMPLES), dtype=np.float32)
        wildlife = float(np.clip((event.wildlife_prob - 0.10) / 0.32, 0, 1)) if show else 0.0
        motion_cue = max(event.motion_prob, 0.65 * event.vehicle_prob)
        motion = float(np.clip((motion_cue - 0.27) / 0.45, 0, 1)) if show else 0.0
        voice = float(np.clip(event.speech_prob, 0, 1))
        unlabelled = 0.34 * (1 - max(voice, event.music_prob)) if show else 0.0
        scene_band = np.maximum(wildlife * self._wildlife_band, max(motion, unlabelled) * self._motion_band)
        room_for_effects = 1 - 0.35 * event.music_prob
        labelled = max(event.wildlife_prob, event.motion_prob) > 0.20 or motion > 0.0
        wave = self.config.mode == "surround_51" and self.config.explosion_mode == "shockwave"
        # Only relax suppression for recognised non-vocal sounds in Wave.
        focus = max(wildlife, motion) * np.clip(1 - 2 * max(voice, event.music_prob), 0, 1) if wave else 0.0
        measured = np.zeros_like(self._track_spectrum)
        for frame in range(self.CHUNK_FRAMES):
            n = frame * self.HOP
            left, right = np.fft.rfft(incoming[n:n + self.N_FFT].T * self._win)
            mid = 0.5 * (left + right)
            pl, pr = np.abs(left) ** 2, np.abs(right) ** 2
            # Preserve isolated sources even when another frequency is playing
            # on the opposite side. Ease into spatial processing as the quiet
            # side rises from ~-24 dB to ~-12 dB relative to the loud side.
            ratio = np.sqrt(np.minimum(pl, pr) / np.maximum(np.maximum(pl, pr), 1e-15))
            share = np.clip((ratio - 0.063) / (0.25 - 0.063), 0, 1)
            share *= share * (3 - 2 * share)
            cross = left * right.conj()
            self._spectral_stats *= 0.8
            self._spectral_stats += 0.2 * np.stack((pl, pr, cross.real))
            avg_l, avg_r, avg_cross = self._spectral_stats
            correlation = np.clip(avg_cross / (np.sqrt(avg_l * avg_r) + 1e-8), -1, 1)
            balance = 2 * np.sqrt(pl * pr) / (pl + pr + 1e-8)
            in_phase = np.clip(cross.real / (np.sqrt(pl * pr) + 1e-8), 0, 1)
            center = balance**3 * in_phase * np.clip((correlation - 0.35) / 0.65, 0, 1)
            speech = center * masks[frame] * confidence
            diffuse = balance**2 * (1 - np.abs(correlation)) * self._rear_band
            self._center_mask += 0.25 * (center - self._center_mask)
            self._speech_mask += 0.20 * (speech - self._speech_mask)
            self._rear_mask += 0.18 * (diffuse - self._rear_mask)
            # Class labels give a prior, not a separated sound. Suppress bins
            # associated with voice and favour audible peaks in the chosen band.
            voice_mask = center * np.clip(masks[frame] * (0.55 + 0.45 * confidence) + 0.8 * voice * self._voice_prior, 0, 1)
            power = pl + pr
            prominence = power / (power + (0.40 * np.mean(power) + 1e-8))
            residual = (1 - voice_mask) ** 2 * room_for_effects
            # Follow spectral shape independently of the level of the tail.
            # Neighbouring bins tolerate a small pitch change between frames.
            magnitude = np.sqrt(power) * self._motion_band * residual
            profile = maximum_filter1d(magnitude, 9)
            measured += profile
            band = scene_band
            matched = False
            if self._track_active and show:
                similarity = np.dot(profile, self._track_spectrum) / (np.linalg.norm(profile) + 1e-8)
                matched = similarity > 0.62
                if matched:
                    band = np.maximum(scene_band, self._track_band)
            effect = band * prominence * residual
            self._effect_mask += 0.25 * (effect - self._effect_mask)
            # Instantaneous balance also prevents a hard-panned onset leaking after a scene cut.
            # Use one stereo-linked mask so speech keeps its interchannel level
            # and phase. Render the residual and dialogue on the same STFT grid.
            dialogue_mask = np.clip(masks[frame] * (0.55 + 0.45 * confidence), 0, 1)
            remaining = 1.0 - dialogue_mask
            object_mask = remaining * self._effect_mask
            if focus > 0:
                # A centred chirp can score highly on the speech mask too.
                # Use only the labelled band, never broadband makeup gain.
                cue_band = np.maximum(wildlife * self._wildlife_band, motion * self._motion_band)
                object_mask = np.maximum(object_mask, focus * cue_band * prominence)
            center_part = mid * (0.55 * remaining * self._center_mask * balance * share
                                 + dialogue_mask * center)
            stems = np.stack((
                mid * self._speech_mask * balance,
                mid * remaining * self._center_mask * balance,
                left * remaining * self._rear_mask * balance,
                right * remaining * self._rear_mask * balance,
                left * object_mask,
                right * object_mask,
                mid * remaining,
                0.5 * (left - right),
                mid * dialogue_mask * center,
                center_part * object_mask,
            ))
            stems[:4] *= share
            stems[6:8] *= share
            # Keep isolated fronts intact unless the classifier supports an object.
            if not (labelled or matched):
                stems[4:6] *= share
            self._ola += np.fft.irfft(stems, n=self.N_FFT) * self._win
            output[:, n:n + self.HOP] = self._ola[:, :self.HOP]
            self._ola[:, :self.HOP] = self._ola[:, self.HOP:]
            self._ola[:, self.HOP:] = 0
        norm = np.linalg.norm(measured)
        profile = measured / max(float(norm), 1e-8)
        self._track_match = float(np.dot(profile, self._track_spectrum))
        if not self._track_active or self._track_match < 0.62:
            self._track_spectrum = profile
            self._track_band = scene_band.copy()
        else:
            self._track_spectrum += 0.18 * (profile - self._track_spectrum)
            self._track_spectrum /= max(float(np.linalg.norm(self._track_spectrum)), 1e-8)
        return incoming[:self.CHUNK_SAMPLES], output, confidence, inference_ms

    def _stereo(self, dry: np.ndarray, speech: np.ndarray, bass: np.ndarray, side: np.ndarray) -> np.ndarray:
        wide, self._side_zi = sosfilt(self._sos_side, side, zi=self._side_zi)
        mid = dry.mean(axis=1)
        mid_energy, side_energy = np.mean(mid**2), np.mean(side**2)
        safe_width = min(1.0, float(mid_energy / (0.55 * side_energy + 1e-9)))
        event = self.latest_event
        show = float(self.config.stereo_show)
        speech_gain = self.config.dialogue_clarity - 1 + show * 0.22 * event.speech_prob
        width_gain = (self.config.stereo_width - 1 + show * (0.10 + 0.15 * event.ambience_prob)) * safe_width
        bass_gain = self.config.bass_boost - 1 + show * 0.16 * max(event.explosion_prob, event.impact_prob)
        target = np.array([speech_gain, width_gain, bass_gain])
        ramp = np.linspace(self._stereo_coefficients, target, len(dry) + 1)[1:]
        self._stereo_coefficients = target
        wet = dry + (speech * ramp[:, 0])[:, None] + (wide * ramp[:, 1])[:, None] * [1, -1] + bass * ramp[:, 2:3]

        weighted, self._k_zi = sosfilt(self._k_weight, np.column_stack((dry, wet)), axis=0, zi=self._k_zi)
        dry_power, wet_power = np.mean(weighted**2, axis=0).reshape(2, 2).sum(axis=1)
        if dry_power > 1e-6 and wet_power > 1e-6:
            self._powers = 0.96 * self._powers + 0.04 * np.array([dry_power, wet_power])
        old_gain = self._ab_gain
        if np.all(self._powers > 0):
            gain = float(np.clip(np.sqrt(self._powers[0] / self._powers[1]), 0.71, 1.41))
            self._ab_gain += 0.08 * (gain - self._ab_gain)
        wet *= np.linspace(old_gain, self._ab_gain, len(dry) + 1)[1:, None]
        blend = 0.0 if self.config.stereo_original else 1.0
        fade = np.linspace(self._wet, blend, len(dry) + 1)[1:, None]
        self._wet = blend
        return self._stereo_limiter.process(dry + fade * (wet - dry))

    def _place_scene(
        self, channels: np.ndarray, dry: np.ndarray, left: np.ndarray, right: np.ndarray,
        event: SoundEventResult, enabled: bool, object_center: np.ndarray,
    ) -> float | None:
        """Move a limited share of the effect candidate through the surrounds with target memory."""
        dest = np.zeros(6)
        energy_left, energy_right = float(np.mean(left**2)), float(np.mean(right**2))
        effect_energy = energy_left + energy_right
        dry_energy = float(np.mean(np.sum(dry**2, axis=1))) + 1e-9
        share = effect_energy / dry_energy
        distinct_cue = max(event.wildlife_prob, event.motion_prob) > 0.20
        tracked = self._track_active and self._track_match >= 0.56
        min_share = 0.0008 if distinct_cue or tracked else 0.004
        candidate = enabled and share > min_share and effect_energy > 1e-9

        now = self._audio_time
        recently_seen = (now - self._scene_last_seen_t) <= 1.4

        raw_balance = (energy_right - energy_left) / (effect_energy + 1e-9) if candidate else self._scene_pan
        if candidate and not self._scene_had_signal and not recently_seen:
            # Fresh scene after >1.4 s silence: initialize from current direction
            self._scene_pan = self._scene_pan_baseline = raw_balance
        self._scene_had_signal = candidate

        if candidate:
            # Weight update by signal strength so quiet pauses between chirps don't pull the target
            sig_weight = min(1.0, share / (4 * min_share))
            step = 0.28 * sig_weight * (raw_balance - self._scene_pan)
            max_step = 0.20
            if step > max_step:
                step = max_step
            elif step < -max_step:
                step = -max_step
            self._scene_pan += step

        turning = abs(self._scene_pan - self._scene_pan_baseline)
        self._scene_pan_baseline += 0.028 * (self._scene_pan - self._scene_pan_baseline)

        vehicle_moving = event.vehicle_prob > 0.45 and turning > 0.085
        unlabelled_moving = turning > 0.16 and max(event.speech_prob, event.music_prob) < 0.30
        if self.config.explosion_mode == "cinema":
            strong_cue = candidate and distinct_cue and (self._track_active or abs(raw_balance) > 0.22)
        else:
            strong_cue = candidate and (distinct_cue or vehicle_moving or unlabelled_moving)

        if strong_cue:
            self._scene_last_seen_t = now

        # Hangover memory: keep tracking through short pauses (e.g. between bird chirps)
        hangover_alive = (
            enabled
            and self._track_active
            and (now - self._scene_last_seen_t) <= 0.75
            and event.speech_prob < 0.80
            and event.music_prob < 0.85
        )
        continuing = (
            self._track_active and self._track_match >= 0.56
            and effect_energy > 1e-9 and share > 0.0008
            and event.speech_prob < 0.75 and event.music_prob < 0.80
        )
        active = strong_cue or (enabled and (continuing or hangover_alive))

        target_conf = 1.0 if (strong_cue or (enabled and continuing)) else (0.55 if hangover_alive else 0.0)
        conf_rate = 0.35 if target_conf >= self._scene_confidence else 0.12
        self._scene_confidence += conf_rate * (target_conf - self._scene_confidence)

        fresh_track = active and not self._track_active and not recently_seen
        self._track_active = active

        wave = self.config.mode == "surround_51" and self.config.explosion_mode == "shockwave"
        if active:
            side = float(np.clip(self._scene_pan, -1, 1))
            mix = min(0.66, 0.38 + 0.45 * math.sqrt(max(share, 0.002))) * max(0.35, self._scene_confidence)
            dest[0:2] = -0.40 * mix
            correlation = float(np.mean(left * right)) / (math.sqrt(energy_left * energy_right) + 1e-9)
            dest[2] = -0.40 * mix * max(0.0, correlation)
            if wave:
                # Subtract the selected component from its actual front buses.
                # A centred object is split across L/R and C before this stage.
                amount = 0.88 * self._scene_confidence
                dest[0:2] = -amount
                dest[2] = -math.sqrt(2) * amount
                mix = 1.18 * self._scene_confidence
                side = math.tanh(1.65 * side) / math.tanh(1.65)
            dest[4] = mix * math.sqrt((1 - side) / 2)
            dest[5] = mix * math.sqrt((1 + side) / 2)

        gains = np.linspace(self._scene_gains, dest, len(dry) + 1)[1:]
        self._scene_gains = dest
        if wave:
            left_front, right_front = left - object_center, right - object_center
            center_front = object_center
        else:
            left_front, right_front = left, right
            center_front = 0.5 * (left + right)
        channels[:, 0] += gains[:, 0] * left_front
        channels[:, 1] += gains[:, 1] * right_front
        channels[:, 2] += gains[:, 2] * center_front
        rear_left = gains[:, 4] * (0.68 * left + 0.32 * right)
        rear_right = gains[:, 5] * (0.68 * right + 0.32 * left)
        channels[:, 4] += rear_left
        channels[:, 5] += rear_right

        powers = np.array([np.mean(rear_left**2), np.mean(rear_right**2)])
        if not active:
            return None

        # Use smoothed target pan when pauses momentarily drop rear power so angle stays locked on target
        if max(powers) > 10**(-72 / 10):
            rendered_side = (powers[1] - powers[0]) / (powers.sum() + 1e-12)
        else:
            rendered_side = float(np.clip(self._scene_pan, -1.0, 1.0))
        raw_angle = math.copysign(180.0 - 65.0 * abs(rendered_side), rendered_side)

        # Smooth 2D unit vector so crossing +-180 deg behind the listener never jumps
        rad = math.radians(raw_angle)
        tx, ty = math.sin(rad), math.cos(rad)
        if fresh_track:
            self._scene_vec_x, self._scene_vec_y = tx, ty
        else:
            self._scene_vec_x += 0.22 * (tx - self._scene_vec_x)
            self._scene_vec_y += 0.22 * (ty - self._scene_vec_y)
        norm = math.hypot(self._scene_vec_x, self._scene_vec_y)
        if norm > 1e-6:
            self._scene_vec_x /= norm
            self._scene_vec_y /= norm
        return math.degrees(math.atan2(self._scene_vec_x, self._scene_vec_y))

    def _wave_bed(self, dry, event):
        # Stereo differences survive even when both sides have similar energy.
        # Duck common content for dialogue. Keep low bass out of the surrounds.
        filtered, self._bed_zi = sosfilt(self._sos_side, dry, axis=0, zi=self._bed_zi)
        mid = 0.5 * (filtered[:, 0] + filtered[:, 1])
        side = 0.5 * (filtered[:, 0] - filtered[:, 1])
        speech = min(1.0, 2.5 * event.speech_prob)
        target = (0.64 - 0.22 * event.music_prob) * (1 - speech)
        target *= 1 - 0.75 * self._scene_confidence
        gain = self._bed_gain + (0.85 if target < self._bed_gain else 0.38) * (target - self._bed_gain)
        common = mid * np.linspace(self._bed_gain, gain, len(mid) + 1)[1:]
        self._bed_gain = gain
        width = 0.90 - 0.55 * self._scene_confidence
        bed = np.column_stack((common + width * side, common - width * side))
        # 13 and 18 ms, continuous across 40 ms blocks.
        buf = np.concatenate((self._bed_delay, bed))
        self._bed_delay = buf[-864:].copy()
        return np.column_stack((buf[240:240+len(dry), 0], buf[:len(dry), 1]))

    def stereo_preview(self, surround: np.ndarray) -> np.ndarray:
        fl, fr, fc, lfe, sl, sr = surround.T
        # Fold the sub feed back into stereo: the fronts gave up this bass.
        return self._preview_limiter.process(
            np.column_stack((fl + lfe + 0.707 * (fc + sl), fr + lfe + 0.707 * (fc + sr)))
        )

    def process_chunk(self, stereo_48k: np.ndarray) -> Tuple[np.ndarray, np.ndarray, SpatialTelemetry]:
        """Process a 40 ms stereo block, returning stereo, 5.1, and meter data."""
        now = time.monotonic()
        self._audio_time += len(stereo_48k) / self.SR
        event = self.latest_event
        show = self.config.explosion_mode
        show_enabled = show in ("shockwave", "circular")
        # Natural cinema follows a recognised source when the stereo image
        # supplies a direction. Bass sweeps remain specific to show presets.
        cinema = show == "cinema" and self.config.mode == "surround_51"
        distinct_cue = max(event.wildlife_prob, event.motion_prob) > 0.20
        natural_scene = cinema and (distinct_cue or self._track_active)
        dry, stems, speech_conf, inf_ms = self._analyse(stereo_48k, event, show_enabled or natural_scene)
        speech, center, ambient_l, ambient_r, effect_l, effect_r, common_mid, shared_side, dialogue_center, object_center = stems
        stereo_max = dry
        if self.config.mode != "surround_51":
            bass, self._bass_zi = sosfilt(self._sos_bass, dry, axis=0, zi=self._bass_zi)
            stereo_max = self._stereo(dry, speech, bass, shared_side)
        low, self._common_bass_zi = sosfilt(self._sos_bass, common_mid, zi=self._common_bass_zi)
        level = float(np.sqrt(np.mean(low**2)))
        spike = level > max(0.025, self._bass_env * 1.65)
        strong_onset = level > max(0.095, self._bass_env * 3.0)
        self._bass_env += 0.06 * (level - self._bass_env)
        if self._fx_type not in ("idle", show):
            self._fx_type = "idle"
        if not show_enabled:
            self._fx_type = "idle"
        elif self._fx_type == "idle" and self._audio_time - self._last_fx_trigger > 0.9:
            cue = max(event.explosion_prob, 0.45 * event.impact_prob)
            # Catch the leading edge even before the asynchronous classifier updates.
            full_level = float(np.sqrt(np.mean(dry**2)))
            competing_cue = max(event.music_prob, event.speech_prob, event.wildlife_prob, event.motion_prob)
            bass_only_hit = strong_onset and level > 0.55 * full_level and competing_cue < 0.30
            if (spike and cue > 0.10) or bass_only_hit:
                self._fx_type = show
                self._fx_t0 = self._last_fx_trigger = self._audio_time
                self._impact_peak = level

        # Relocate, rather than duplicate, center information and ambient energy.
        extracted = 0.55 * center + dialogue_center
        # Send some common low-frequency energy to the sub and take that
        # same contribution out of the fronts. Side bass stays in place.
        lfe = 0.45 * low
        fl = dry[:, 0] - lfe - extracted - 0.25 * ambient_l
        fr = dry[:, 1] - lfe - extracted - 0.25 * ambient_r
        fc = math.sqrt(2) * extracted
        target_ambience = 0.55
        if show_enabled:
            target_ambience += 0.20 + 0.32 * event.ambience_prob
        next_gain = self._ambient_gain + 0.18 * (target_ambience - self._ambient_gain)
        surround_gain = np.linspace(self._ambient_gain, next_gain, len(dry) + 1)[1:]
        self._ambient_gain = next_gain
        sl = surround_gain * ambient_l
        sr = surround_gain * ambient_r
        route_note = "Общий звук → центр · Пространство → тылы"
        pan_deg = 0.0
        fx_prog = 0.0
        destination = np.zeros(6)
        source = common_mid
        if self._fx_type != "idle":
            duration = 0.64 if self._fx_type == "shockwave" else 0.92
            age = self._audio_time - self._fx_t0
            shape = np.abs(np.fft.rfft(low * self._impact_window)[:12])
            shape /= max(np.linalg.norm(shape), 1e-8)
            bass_match = float(shape @ self._impact_shape)
            if age < 0.12 or bass_match > 0.75:
                self._impact_shape = shape
            fx_prog = min(1.0, (age + 0.02) / duration)
            self._impact_peak = max(self._impact_peak, level)
            # The sweep finishes at its destination. The live low-frequency
            # signal determines its tail; there is no delayed audio replay.
            strength = min(1.0, (age + 0.02) / 0.10)
            if age >= duration or (age > 0.12 and (level < max(0.0005, 0.012 * self._impact_peak)
                               or bass_match < 0.48
                               or max(event.speech_prob, event.music_prob) > 0.78)):
                strength = 0.0
            tail_mix = min(1.0, age / duration)
            source = (1 - tail_mix) * source + tail_mix * low
            if self._fx_type == "shockwave":
                front = 0.22 * strength * (1 - fx_prog)
                rear = 0.68 * strength * fx_prog if self.config.mode == "surround_51" else 0.32 * strength * fx_prog
                destination[:] = (front, front, 0, 0.21 * strength, rear, rear)
                route_note = "Шоу · Ударная волна"
                pan_deg = 150 * fx_prog
            else:
                pan_deg = -115 + fx_prog * 230
                weights = _vbap_weights(pan_deg)
                destination[:] = tuple(
                    0.2 * strength if ch == "LFE" else 0.34 * strength * weights[ch] for ch in CHANNELS_51
                )
                route_note = "Шоу · Круговой пролёт"
            if strength == 0.0:
                self._fx_type = "idle"

        fx_gains = np.linspace(self._fx_gains, destination, len(dry) + 1)[1:]
        self._fx_gains = destination
        effects = fx_gains * source[:, None]
        effects[:, 3] = fx_gains[:, 3] * low
        channels = np.column_stack((fl, fr, fc, lfe, sl, sr)) + effects
        # A clear nature/motion cue can coexist with a bass hit that is
        # already running. Weaker guesses still wait for that effect to end.
        allow_scene = natural_scene or (show_enabled and (self._fx_type == "idle" or distinct_cue or self._track_active))
        scene_angle = self._place_scene(
            channels, dry, effect_l, effect_r, event, allow_scene, object_center,
        )
        active_fx = self._fx_type
        if scene_angle is not None:
            pan_deg = scene_angle
            active_fx = "scene"
            nature = event.wildlife_prob > max(0.20, event.motion_prob, 0.65 * event.vehicle_prob)
            preset = "Кино" if cinema else "Шоу"
            cue_name = "Природа" if nature else "Движение"
            route_note = f"{preset} · {cue_name} в тылах"
        if show == "shockwave" and self.config.mode == "surround_51":
            channels[:, 4:6] += self._wave_bed(dry, event)
            # Wave rear trims before the linked peak limiter.
            channels[:, 4] *= 2.25
            channels[:, 5] *= 3.0
        else:
            self._bed_delay.fill(0)
            self._bed_zi.fill(0)
            self._bed_gain = 0.0
        surround_51 = self._surround_limiter.process(channels)

        ch_db = {name: _rms_db(surround_51[:, idx]) for idx, name in enumerate(CHANNELS_51)}
        telem = SpatialTelemetry(
            timestamp=now,
            channel_db=ch_db,
            events=event.top_events,
            speech_conf=speech_conf,
            pan_angle_deg=pan_deg,
            active_fx=active_fx,
            fx_progress=fx_prog,
            inference_ms=inf_ms,
            route_summary=route_note,
        )
        return stereo_max, surround_51, telem
