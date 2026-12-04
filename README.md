<p align="center">
  <img src="assets/logo.png" alt="Infinite Audio Labs Logo" width="180" />
</p>

<h1 align="center">Infinite Audio Labs</h1>

<p align="center">
  <strong>Studio-Grade Browser DSP Audio Engine &mdash; Speed, Pitch, Beat/Vocal Matrix, Velvet Sub-Bass, Spatial Reverb &amp; Mastering</strong>
  <br />
  <sub>Engineered &amp; Owned by <strong>Narwal Software Solutions</strong> (<strong>Narwal Industries</strong>)</sub>
  <br /><br />
  <a href="https://narwalindustries.github.io/Infinite-Audio-Labs/" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Live%20Preview-Open%20Infinite%20Audio%20Labs-2563EB?style=for-the-badge" alt="Live Preview - Infinite Audio Labs" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AudioWorklet-6--Stage%20DSP-2563EB?style=flat-square" alt="6-Stage AudioWorklet DSP" />
  <img src="https://img.shields.io/badge/Processing-100%25%20Client--Side-0F172A?style=flat-square" alt="100% Client-Side" />
  <img src="https://img.shields.io/badge/Export-16--bit%20TPDF%20WAV-2563EB?style=flat-square" alt="16-bit TPDF WAV Export" />
  <img src="https://img.shields.io/badge/License-Free%20Use%20%7C%20No%20Redistribution-64748B?style=flat-square" alt="Proprietary Free-Use License" />
</p>

---

## Overview

**Infinite Audio Labs** is a client-side, studio-grade audio processing workstation by **Narwal Software Solutions**. Built with zero external frameworks or server uploads, it runs custom pure-JavaScript DSP engines inside real-time `AudioWorklet` processors combined with native Web Audio API parallel filtering and compression, sharing the exact same DSP architecture for latency-aligned offline **Studio WAV** mastering.

Every audio decode, spectral transform, sub-harmonic synthesis, adaptive filter stage, and WAV render executes locally inside the user's browser memory.

---

## Key Features

- **6-Stage Real-Time AudioWorklet + Neural Stem Pipeline**: Upload-time background **UVR MDX-Net** ONNX vocal separation (`WebGPU` with automatic `WASM` fallback and browser Cache API/IndexedDB model caching) paired with sample-locked `AudioWorklet` DSP and native Web Audio parallel filtering for glitch-free playback and click-free parameter automation (`0.03 s` `setTargetAtTime` smoothing).
- **Studio-Grade Neural Beat & Vocal Separation**: Uses `UVR-MDX-NET-Voc_FT.onnx` (with `Kim_Vocal_2.onnx` backup) at `44.1 kHz` (`n_fft = 7680`, `hop = 1024`, `dim_f = 3072`, `dim_t = 256`, `50%` Hann OLA) and derives the instrumental stem via phase-aligned residual subtraction (`Beat = Original - Vocal`), guaranteeing a lossless null test at `100% / 100%` and sample-locked mixing inside `PhaseLockedStretchCore` (`0%` mute to `200%` / `+6 dB`).
- **Upgraded Velvet Sub-Bass Enhancement System**: Parallel sub-bass processing featuring cascaded `95 Hz` LPFs, `AudioWorklet`-based `45–90 Hz` fundamental frequency tracking with clean `25–45 Hz` sine sub-octave synthesis, dynamic punch compression, `260 Hz` main-path mud clearing, `24 Hz` subsonic protection, preserved LR4 `112 Hz` airy transient bloom, and optional Fletcher-Munson **Auto-Loudness Compensation**.
- **Calibrated 3-Band High-Frequency Smoothness**: Post-reverb, stereo-linked RMS dynamic de-harshing across presence (`3.4 kHz`), sibilance (`6.8 kHz`), and brittle air (`10.5 kHz` high-shelf) with dual relative-and-absolute detection and reverb-aware thresholds that tame harsh highs and bright reverb tails without dulling warm mixes.
- **True-Peak Master Output Protection**: Dual-stage mastering ceiling combining a `20:1` native peak compressor (`-1.5 dB` threshold) with a `5 ms` sliding-window `4x` inter-sample true-peak lookahead brickwall limiter and `0.95` final output gain.
- **64-Bar High-DPI Spectrum Visualizer & Interactive Waveform**: Multi-layered liquid spectrum analyzer on `devicePixelRatio`-scaled HTML5 Canvas, full-track scrubbable waveform preview, hover timecode, `L`/`R` peak meter (`dBFS`), and combined Gain Reduction (`GR`) meter.
- **Sample-Aligned Studio WAV Export**: Offline chunked rendering using the identical 6-stage DSP chain with automatic latency compensation, `4.0 s` reverb tail capture when active, and **16-bit Stereo PCM** encoding with **TPDF dithering**.
- **100% Private Local Processing**: Supports `MP3`, `WAV`, `FLAC`, `M4A`, `OGG`, `AAC`, and `WEBM` directly from disk with zero cloud uploads.

---

## DSP Signal Chain Architecture

Audio flows through six sequential stages (`Float32` internal precision) during both live playback and offline WAV export:

| Stage | Module / Nodes | Architecture & Specifications |
| :--- | :--- | :--- |
| **01** | **Neural Stem Worker** (`STEM_WORKER_SRC`) | Background Web Worker running `onnxruntime-web` (`WebGPU` + `WASM` fallback) with `UVR-MDX-NET-Voc_FT.onnx` (`compensate = 1.021`, `Kim_Vocal_2.onnx` backup), `44.1 kHz` windowed-sinc resampling, `7680`-pt mixed-radix STFT/iSTFT (`50%` OLA), local Cache API/IndexedDB persistence, and lossless residual `Beat = Original - Vocal`. |
| **02** | `PhaseLockedStretchCore` | Sample-locked dual-stem mixer (`Beat` & `Vocal` `0%`–`200%` with `30 ms` per-sample gain ramping, `0%` mute, `100%` unity, `200%` `+6 dB`) feeding Laroche-Dolson Identity Phase-Locked STFT (`2048`-pt FFT, `8x` Hann overlap, `Hs = 256`). Independent **Speed** (`0.50x`–`2.00x`) and **Pitch** (`±12.0 st`). |
| **03** | **Velvet Sub-Bass Parallel Bus** (`AiryBassAddonCore` + `VelvetSubSynthCore` + Native Web Audio) | **Main Path**: `24 Hz` HPF (`Q = 0.707`) &rarr; `260 Hz` mud-cut peaking EQ (`Q = 1.4`, scaled `0` to `-2.5 dB`) &rarr; preserved `LR4 112 Hz` airy transient bloom (`AiryBassAddonCore`) &rarr; `6 ms` `DelayNode` phase alignment.<br>**Sub Path**: Dual cascaded `95 Hz` LPFs (`Q = 0.707` each) &rarr; `VelvetSubSynthCore` (`45–90 Hz` median-stabilized zero-crossing tracker generating a pure `25–45 Hz` sine sub-octave blended `-12 dB` to `-6 dB`) &rarr; native `DynamicsCompressorNode` (`-24 dB`, `12 dB` knee, `4:1`, `15 ms` attack, `80 ms` release) &rarr; parallel sum. |
| **04** | `Dattorro3DLoFiCore` | Built-in 3D Spatial + Lo-Fi Dattorro figure-8 stereo tank reverb with `26 ms` pre-delay, `175 Hz` HPF, warm damping, and `0%`–`100%` wet/dry mix. |
| **05** | `HighFreqSmoothnessCore` | Post-reverb stereo-linked RMS sidechain detectors (`1 kHz` midband reference vs. `3.4 kHz` presence, `6.8 kHz` sibilance, `9.5 kHz+` air HPF) driving calibrated dynamic peaking cuts (`3.4 kHz`, `6.8 kHz`) and adaptive `10.5 kHz` air shelf with dual relative+absolute gating and reverb-aware thresholds. |
| **06** | **Master Output Protection** (`DynamicsCompressorNode` + `LookaheadLimiterCore`) | Track Volume (`0%`–`150%`) &rarr; native `DynamicsCompressorNode` (`-1.5 dB`, `0 dB` knee, `20:1`, `1 ms` attack, `50 ms` release) &rarr; `5 ms` O(1) monotonic-deque lookahead limiter with `4x` Catmull-Rom inter-sample true-peak detection (`0.985` ceiling) &rarr; final `GainNode` (`0.95`, keeping true peaks at or below `-0.45 dBFS`). |

---

## Technical Deep Dive & Engineering Notes

### High-Frequency Smoothness (Calibrated 3-Band De-Harshing)
- Unlike static low-pass filters that dull well-balanced mixes, `HighFreqSmoothnessCore` uses stereo-linked RMS detectors comparing presence (`3.4 kHz`), sibilance (`6.8 kHz`), and air (`9.5 kHz+`) against both a `1 kHz` midband reference (calibrated to realistic `-3.5 dB/oct` spectral tilt) and an absolute harshness floor.
- Dynamic filters rest at exact `0 dB` (unity, no phase shift) at `0%` or on warm material, and smoothly attenuate excessive harshness (`2.5–3 ms` attack, `55–70 ms` release, up to `-6.5 dB` presence, `-8.5 dB` sibilance, `-4.5 dB` air shelf) with reverb-aware sensitivity after `Dattorro3DLoFiCore`.

### Neural Stem Separation, Caching & Latency
- **First-Time Model Download & Local Persistence**: On first track upload, the Web Worker downloads `UVR-MDX-NET-Voc_FT.onnx` (`~64 MB`, CORS-enabled) and caches it in the browser's Cache API (with IndexedDB fallback) so future sessions load the neural engine locally with zero re-download.
- **Immediate Playback & Lossless Null Parity**: Tracks become playable immediately after decoding while neural separation runs in the background Web Worker. Once separated, `PhaseLockedStretchCore` smoothly crossfades into dual-stem mode (`Beat = Original - Vocal`), guaranteeing sample-locked speed/pitch sync and exact reconstruction at `100% / 100%`.
- **Pipeline Latency**: Eliminating the prior real-time `1024`-sample STFT masking stage removes `21.3 ms` of monitoring latency; only the parallel bass alignment delay (`6 ms`) and true-peak lookahead limiter (`5 ms`) remain (`~11 ms` total algorithmic latency), and offline **Studio WAV** export compensates for limiter lookahead so exports are sample-aligned.
- **Offline / Fallback Behavior**: If the network is offline without a cached model or WebGPU/WASM fails, the app displays a toast notification and keeps playback, speed/pitch, Velvet bass, reverb, HF smoothness, and WAV export fully functional. Under restricted `file://` contexts without `AudioWorklet`, the compatibility Web Audio graph supports dual-stem playback when stems are available.

### Parallel Velvet Sub-Bass & Auto-Loudness Compensation
- **Phase-Coherent Summing**: Because browser `DynamicsCompressorNode` implementations apply a standard `6 ms` internal lookahead delay, the parallel Main Path includes a `6 ms` `DelayNode` so the summed `45–95 Hz` fundamentals align cleanly without comb-filtering or cancellation.
- **Stable Sub-Octave Tracking**: `VelvetSubSynthCore` isolates `45–90 Hz` fundamentals, applies a 3-point median filter across fractional positive zero-crossing periods, and gates synthesis by both amplitude (`> -44 dBFS`) and period stability to prevent octave jumping or sub-rumble on silent passages.
- **Auto-Loudness Compensation**: Inspired by Fletcher-Munson equal-loudness contours, enabling **Auto-Loudness** adds up to `+28%` equivalent sub-bass richness at quieter Track Volume settings (`< 100%`) and gently tapers boost by up to `24%` when driving Track Volume above `100%`.
- **Smooth API**: Programmatic control is exposed via `window.InfiniteAudioLabs.setBassBoost(amount)` (`0`–`100`), applying `AudioParam.setTargetAtTime()` with a `0.03 s` time constant across all bass parameters.

---

## Available User Controls

| Control | Range / Options | Description |
| :--- | :--- | :--- |
| **Speed** | `0.50x`–`2.00x` (`0.80x`, `1x`, `1.20x` pills) | Phase-locked tempo scaling without chipmunk artifacts |
| **Reverb** | `0%`–`100%` | 3D Dattorro spatial tank wet/dry mix and tail warmth |
| **Pitch** | Toggle `ON/OFF`, `-12.0` to `+12.0 st` (`0.5 st` steps) | Independent semitone transposition with formant preservation |
| **Bass Boost** | `0%`–`100%` + **Auto-Loudness** toggle | Parallel Velvet Sub-Bass, `25–45 Hz` sub-octave synth, `260 Hz` mud cut & Fletcher-Munson loudness scaling |
| **Beat Intensity** | `0%`–`200%` (default `100%`) | Sample-locked instrumental residual stem level (`0%` mute, `100%` unity, `200%` `+6 dB`) |
| **Vocal Intensity** | `0%`–`200%` (default `100%`) | Sample-locked UVR MDX-Net AI vocal stem level (`0%` mute, `100%` unity, `200%` `+6 dB`) |
| **High-Frequency Smoothness** | `0%`–`100%` | Calibrated 3-band dynamic de-harshing (`3.4 kHz` presence, `6.8 kHz` sibilance & `10.5 kHz` air shelf) |
| **Track Volume** | `0%`–`150%` | Master output drive into the `20:1` compressor and true-peak lookahead limiter |

*Tip: Click any scale tick label beneath a slider to snap directly to that value, or double-click any slider to reset it to default.*

---

## Project Structure

```text
Infinite Audio Labs/
├── index.html        # Studio interface, controls, 6-stage signal chain docs & footer
├── styles.css        # Light Slate/Cobalt studio theme, optical graticule & responsive layout
├── script.js         # Pure-JS DSP cores, AudioWorklet processors, parallel Web Audio graph, visualizers & WAV exporter
├── assets/
│   └── logo.png      # Official 1024x1024 HD Infinite Audio Labs logo
├── LICENSE           # Proprietary Free-Use, Non-Commercial & Anti-Rebranding License
└── README.md         # Documentation, DSP specifications, terms & conditions, and license