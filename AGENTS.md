# Sound DJ — Architecture & Handoff Guide for AI Agents

## 1. Goal & Target Hardware Context
**Sound DJ** is a real-time AI + DSP audio spatializer for **Arch Linux (PipeWire + Hyprland/Wayland)**.
It turns arbitrary 2.0 browser audio (YouTube, web players) into:
1. **2.0 AI Stereo Max** (for large stereo speakers) — isolates speech clarity, widens non-speech SFX/music field, tightens sub-bass, or runs in passive monitor-only mode to preview 5.1 routing logs without modifying output.
2. **Virtual 5.1 Home Theater (`SoundDJ_5_1`)** — creates a temporary PipeWire null-sink, reroutes active playback streams into it, decomposes stereo into 6 channels (`FL, FR, FC, LFE, SL, SR`) using neural speech separation + sound event detection, and cleanly destroys the virtual sink and restores the original physical sink when disabled or closed.

### Target Physical Chain (TV + DVD Home Theater)
- **Laptop:** Intel Core i3-1215U (8 threads, 7.5 GiB RAM), Arch Linux, PipeWire 1.6.12 (`PulseAudio` compat).
- **TV:** Samsung `UE40EH5007K` (2012, non-Smart, downmixes HDMI audio to 2.0 on optical out).
- **Bridge:** External **HDMI Audio Extractor** between Laptop → TV & DVD (6 speakers via Optical S/PDIF / TOSLINK).
- **CRITICAL HARDWARE CONSTRAINT:** Optical S/PDIF cannot carry uncompressed 5.1 LPCM — only 2.0 PCM or **compressed Dolby Digital (AC-3) / DTS 5.1**. When the HDMI extractor is connected, the Linux host must encode 5.1 PCM to AC-3 in real time (e.g., via ALSA `a52` plugin from `alsa-plugins` + `~/.asoundrc` or `pw-ac3-live`) so the physical HDMI sink exposes `6ch` (`AC3`).

---

## 2. Project Layout (`~/sound_dj`)
- `app.py` — **PyQt6 GUI** (runs under system `/usr/bin/python3`, which has `PyQt6` preinstalled). Two-tab UI:
  - *Управление* (Control toggles for Stereo vs Home Theater 5.1, submodes, sliders, explosion presets).
  - *Радар и Логи* (`SpatialRadarWidget` custom `QPainter` 5.1 room radar + 6-channel dB bars + AI event tags + live logs).
- `engine_worker.py` — **Real-time audio & AI worker** (runs inside `.venv/bin/python` Python 3.12 with `onnxruntime`, `numpy`, `scipy`, `rich`). Communicates with `app.py` via JSON-lines over stdin/stdout (`--ipc`).
- `ai_models.py` — ONNX inference wrappers:
  - `DeepFilterSeparator` (`models/tmp/export/{enc,erb_dec,df_dec}.onnx`, `DeepFilterNet3_ll`): 48 kHz native STFT (`n_fft=960`, `hop=480`, `nb_erb=32`, `df_lookahead=0`). Separates speech mask `m` and local SNR (`lsnr`) per 10 ms frame (~6 ms inference for 40 ms chunk).
  - `YamnetClassifier` (`models/yamnet.onnx` + `models/yamnet_class_map.csv`): 16 kHz AudioSet 521-class detector (~4.3 ms inference on 0.975 s rolling window, running asynchronously every 250 ms).
- `spatial_router.py` — Overlap-add 48 kHz separation (`speech` vs `sfx_L/sfx_R`), 120 Hz Butterworth `LFE` crossover, 12 ms rear surround delay, VBAP panning, and explosion FX engine (`shockwave` Front→Rear, `circular` `SL→FL→FC→FR→SR` sweep, `cinema`).
- `pipewire_ctl.py` — `pactl` wrapper managing `SoundDJ_*` virtual sinks, moving sink-inputs (excluding `client-name=SoundDJ` to avoid feedback loops), detecting sink channel counts (`get_sink_channels`), and verifying ALSA `a52` plugin presence.
- `launch.sh` / `SoundDJ.desktop` — Double-click launcher.
- `logs/` — Timestamped runtime logs (`sound_dj_*.log`).

---

## 3. Verified Model Tensor Contracts
1. `models/yamnet.onnx`
   - Input: `waveform` (`1D float32`, 16 kHz, 15600 samples)
   - Outputs: `output_0` (`[N, 521]` scores), `output_1` (`[N, 1024]` embeddings), `output_2` (`[N, 64]` log-mel)
2. `models/tmp/export/enc.onnx` (DeepFilterNet3_ll)
   - Inputs: `feat_erb` `[1, 1, S, 32]`, `feat_spec` `[1, 2, S, 96]`
   - Outputs: `e0, e1, e2, e3, emb, c0, lsnr` (`[1, S, 1]`)
3. `models/tmp/export/erb_dec.onnx`
   - Inputs: `emb, e3, e2, e1, e0` → Output: `m` `[1, 1, S, 32]`

---

## 4. Recommended Roadmap for Next Agent (Polishing to Perfection)
1. **Use `df_dec.onnx` complex deep filtering** in `ai_models.py` (currently `enc.onnx` + `erb_dec.onnx` ERB mask + phase coherence gating are used for low CPU; adding `df_dec.onnx` `df_order=5` taps on bins `0..95` will sharpen speech extraction in dense action scenes).
2. **True PipeWire Native C/Rust or `sounddevice`/PyAudio/pw-cat Low-Jitter Pipeline:** Replace `parec`/`pacat` subprocess pipes with direct `libpipewire` / `sounddevice` (PortAudio-JACK/PipeWire) callbacks if buffer underruns or latency drift occur over multi-hour movie playback.
3. **AC-3 Live Setup Helper:** Add an interactive setup button in `app.py` / `pipewire_ctl.py` to generate `~/.asoundrc` `pcm.a52` (once `alsa-plugins` / `ffmpeg` a52 is configured) so the HDMI Extractor immediately receives Dolby Digital 5.1 over S/PDIF.
4. **Stereo 5.1 Binaural HRTF Preview:** Replace the simple 2ch downmix preview in `engine_worker.py` (`surround_51` mode on 2ch speakers) with SOFA/Kemar HRTF convolution so the user can accurately audition virtual rear/center channels on headphones/stereo speakers.
5. **Custom Fine-tuned Classifier:** If higher precision is needed for specific cinematic cues (explosions vs thunder vs gunshots), extract YAMNet `output_1` (1024-d embeddings) and train a lightweight MLP/linear head on **FSD50K** / **ESC-50** rather than retraining from raw audio.
