<p align="center"><img src="assets/banner.png" alt="SoundDJ — AI Audio Mixer 5.1" width="100%"></p>

<div align="center">

# SoundDJ — AI Audio Mixer 5.1

**Real-time AI + DSP spatializer for Linux (PipeWire) that turns any stereo audio (2.0) into natural 5.1 surround sound for home theaters and enhanced stereo for two-speaker setups.**

[![License: MIT](https://img.shields.io/badge/License-MIT-bd94c2.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20PipeWire-475569.svg)]()
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)]()
[![ONNX Runtime](https://img.shields.io/badge/AI-ONNX%20Runtime-005CED.svg)]()

**English** | [Русский](README.ru.md)

</div>

---

Instead of naive matrix channel duplication (`L+R` / `L-R`), **SoundDJ** analyzes incoming 48 kHz audio frame-by-frame (40 ms chunks) using **two neural networks** plus **phase-coherence spectral DSP** to separate dialogue, ambience, sub-bass, and moving spatial objects — complete with a live 360° room radar.

---

## Demo

> Placeholder demo capture: [`assets/demo.mp4`](assets/demo.mp4) (ready to be replaced with a final edited showcase video).

<video src="assets/demo.mp4" controls width="100%"></video>

---

## How It Works

```mermaid
flowchart LR
    A["Browser / Player (2.0)"] --> B["PipeWire Virtual Sink (SoundDJ_5_1 / SoundDJ_Stereo)"]
    B --> C["parec (48 kHz f32le)"]
    C --> D["Overlap-Add STFT (960 FFT / 480 hop)"]
    D --> E["DeepFilterNet3_ll (ONNX)<br/>speech mask + local SNR"]
    D --> F["YAMNet (ONNX, 521 classes)<br/>speech / music / wildlife / explosions / motion"]
    E & F --> G["SpatialRouter<br/>phase coherence + 120 Hz LFE + VBAP 5.1 + target memory"]
    G --> H["PeakLimiter (5 ms lookahead)"]
    H --> I["pacat → 5.1 HDMI / S/PDIF or 2.0 Speakers"]
```

1. **Neural Speech Isolation (`DeepFilterNet3_ll`, ONNX):**
   - Computes per-frame ERB speech masks and local `lsnr` on a rolling 48 kHz context.
   - Keeps dialogue anchored cleanly in the **center channel (`FC`)** without leaking voices into the rear surrounds.
2. **Audio Event Classification (`YAMNet`, 521 AudioSet classes, ONNX):**
   - Asynchronously detects speech, music, nature/wildlife, vehicles/flybys, impacts, and explosions.
   - Dynamically adapts surround routing and LFE behavior based on what is actually happening in the scene.
3. **Spectral Decomposition & Phase Coherence (`SpatialRouter`):**
   - Uses STFT overlap-add (`N_FFT = 960`, `HOP = 480`, 48 kHz) to separate correlated center energy from diffuse ambient tails.
   - Applies a 120 Hz Butterworth `LFE` crossover, VBAP 5.1 panning, and **target-tracking memory (hangover + 2D vector smoothing)** so intermittent sounds (birds, footsteps, passing vehicles) glide smoothly across the room instead of jumping.
4. **Clipping Protection (`PeakLimiter`):**
   - Multi-channel linked 5 ms lookahead limiter on the final output.

---

## Modes

### 🔊 Home Theater · 5.1 (`SoundDJ_5_1`)
Creates a virtual PipeWire sink, captures active playback streams, and decomposes stereo into **6 channels (`FL, FR, FC, LFE, SL, SR`)** (automatically downmixing to a stereo preview when played on 2.0 speakers):
- **Cinema · Natural** — dialogue stays anchored to the screen (`FC`), rears carry ambience and localized effects.
- **Show · Shockwave** — impact/explosion transients trigger a front-to-rear wave sweep.
- **Show · Circular** — continuous 360° VBAP spatial sweeps around the listener.

### 🎧 Stereo for Two Speakers (`SoundDJ_Stereo`)
- **Enhanced Stereo** — real-time stage width, dialogue clarity, and bass depth sliders with `K-weighted` loudness-matched A/B output + optional **AI Show** enhancement.
- **5.1 Monitor & Logs** — passive analysis on the radar without altering your output audio.
- **A/B · Original** — instant loudness-matched bypass comparison.

### 📡 Live 5.1 Radar & Telemetry
The **Radar & Logs** tab visualizes per-speaker output levels (dB), real-time target azimuth with a fading motion trail, detected `YAMNet` tags, and live routing logs.

---

## Tested Hardware & Environment

Developed and tested on:
- **OS:** Arch Linux (PipeWire 1.6.12 + `pipewire-pulse` + WirePlumber)
- **Hardware:** Intel Core i3-1215U, 7.5 GiB RAM
- **Home Theater Chain:** Laptop → HDMI Audio Extractor → TV / 5.1 Receiver (Optical S/PDIF / 6-ch PCM / AC-3).

> **Note for Optical S/PDIF (TOSLINK) receivers:** Optical S/PDIF cannot carry uncompressed 5.1 LPCM — only 2.0 PCM or compressed **Dolby Digital (AC-3) / DTS 5.1**. For 6-channel output over optical, configure an ALSA `a52` encoder (`alsa-plugins` + `~/.asoundrc`). Native 5.1 HDMI and 2.0 stereo speakers work out of the box.

---

## 🚀 Installation & Quick Start

### System Dependencies (Arch Linux)
```bash
sudo pacman -S python python-pyqt6 pipewire pipewire-pulse pulseaudio-utils
```
*(The `pulseaudio-utils` / `libpulse` package provides `pactl`, `parec`, and `pacat` on top of `pipewire-pulse`.)*

### Setup & Launch
The PyQt6 GUI runs under system `python3`, while the ONNX AI worker (`engine_worker.py`) runs inside `.venv`:

```bash
git clone https://github.com/Chaek1403/SoundDJ-AI-Mixer-5.1.git
cd SoundDJ-AI-Mixer-5.1

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

./launch.sh
```

---

## 🛠️ Roadmap

- [ ] **Native PipeWire client** (C++ / Rust via `libpipewire` / `pipewire-rs`) to replace `parec`/`pacat` pipes and minimize latency down to a single quantum.
- [ ] **Binaural HRTF Headphone Mode** for accurate virtual 5.1 surround perception over standard stereo headphones / AUX.
- [ ] **One-click AC-3 (`a52`) setup helper** for Optical S/PDIF home theater receivers.
- [ ] **One-command installer / AUR package** (`sounddj-git`).

---

## Repository Structure

```text
├── app.py              # PyQt6 GUI + 5.1 radar & live telemetry
├── engine_worker.py    # PipeWire capture/playback (parec/pacat) + IPC worker
├── ai_models.py        # ONNX Runtime wrappers (DeepFilterNet3_ll + YAMNet)
├── spatial_router.py   # STFT decomposition, LFE, VBAP 5.1, target memory, PeakLimiter
├── pipewire_ctl.py     # Virtual PipeWire sink & stream routing manager
├── launch.sh           # App launcher
├── SoundDJ.desktop     # Desktop entry
├── requirements.txt    # Python dependencies for .venv
├── models/             # Pre-packaged ONNX models (DeepFilterNet3_ll + YAMNet)
└── assets/             # Demo video and banner slot (banner.png)
```

---

## License

[MIT](LICENSE)

---

## What's New in v2.0

- **Native 5.1 Auto-Passthrough:** The virtual `SoundDJ_5_1` sink now captures 6 channels (`FL, FR, FC, LFE, RL, RR`). A background `pactl subscribe` watcher tracks multichannel streams off the real-time audio thread and automatically bypasses AI processing for native 5.1 sources (with a 2.5 s hold across brief front-only gaps).
- **Improved 5.1 Separation & Dialogue Clarity:** Speech and object masks are now separated on the same STFT grid, preserving voice phase and interchannel balance while isolating labeled `wildlife` / `motion` cues more cleanly.
- **Shockwave Mode & Boosted Rear Channels:** Added a continuous rear ambience bed (13 / 18 ms delays, ducked under dialogue), subtracted tracked objects directly from their active front buses (`L/R/C`), and increased rear speaker volume (`SL/SR`) so surround effects come through much more clearly.
- **PipeWire Routing & Stability Fixes:** Separated the 6-channel `pacat` client (`SoundDJ 5.1`) with explicit unity volume (`65536`) to isolate WirePlumber per-channel levels from stereo playback, and ensured `AC3_5_1_Optical.monitor` stays attached to `parec`.
- **Performance & UI:** Disabled unused stereo-max processing when running in `surround_51`, pinned BLAS/OpenMP threads to `1` in `launch.sh`, and updated the app title/desktop entry to **Sound DJ v2**.
