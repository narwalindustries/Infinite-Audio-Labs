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
  <img src="https://img.shields.io/badge/Export-24%2F16--bit%20WAV%20%7C%20320k%20MP3%20%7C%20LUFS-2563EB?style=flat-square" alt="Pro Mastering Export" />
  <img src="https://img.shields.io/badge/License-Free%20Use%20%7C%20No%20Redistribution-64748B?style=flat-square" alt="Proprietary Free-Use License" />
</p>

---

## Overview

**Infinite Audio Labs** is a client-side, studio-grade audio processing workstation by **Narwal Software Solutions**. Built with zero external frameworks or server uploads, it runs custom pure-JavaScript DSP engines inside real-time `AudioWorklet` processors combined with native Web Audio API parallel filtering and compression, sharing the exact same DSP architecture for latency-aligned offline **Studio WAV** mastering.

Every audio decode, spectral transform, sub-harmonic synthesis, adaptive filter stage, and WAV render executes locally inside the user's browser memory.

---

## Key Features

- **6-Stage Real-Time AudioWorklet + Neural Stem Pipeline**: Upload-time background **UVR MDX-Net** ONNX vocal separation (`WebGPU` with NHWC layout and automatic multi/single-thread `WASM` fallback, cached in Browser Storage) paired with zero-allocation `AudioWorklet` DSP cores and `0.03 s` click-free parameter automation.
- **Stage 0 Input Conditioning & Cubic Hermite De-Clipper**: Internal `-6.02 dBFS` headroom gain staging (restored cleanly before mastering), DC/subsonic guard, upload-time clip scanner (`Clipping Detected`), and real-time `48`-sample lookahead clamped Cubic Hermite peak reconstruction (`De-Clip` toggle).
- **One-Click Studio Presets & Loudness-Matched A/B Compare**: Includes 7 tuned presets (`Default`, `Midnight Slowed + Reverb`, `Crystal Vocal Boost`, `Velvet Car Sub`, `Fix Harsh / Distorted`, `Pure Acapella`, `Pure Instrumental`), plus instant `15 ms` click-free loudness-matched **A/B Compare** (`B` key) tracked via ITU-R BS.1770-4 K-weighting.
- **Flagship Hybrid Spatial Reverb (`Combined` & `Split Vocal/Beat`)**: 4 tuned studio space profiles (`Studio Plate`, `Concert Hall`, `Tight Room`, `Warm Lo-Fi`), controllable `0–80 ms` pre-delay, `300 Hz` (`-3.0 dB`) wet-only mud cut, `< 200 Hz` mono wet stereo spread, and `5 ms / 160 ms` sidechain ducking (`-6.5 dB`) keyed from dry vocals or mid-band vocal focus.
- **Upgraded Velvet Sub-Bass + `< 110 Hz` Sub-Mono Maker**: Parallel cascaded `95 Hz` LPFs, `45–90 Hz` fundamental frequency tracker with `25–45 Hz` sine sub-octave synthesis, `-24 dB` punch compression, `260 Hz` mud cut, LR4 `112 Hz` airy transient bloom, **Auto-Loudness**, and Brainworx-style **Side-Only `24 dB/oct` LR4 `< 110 Hz` Sub-Mono Maker**.
- **2x Oversampled True-Peak Mastering & BS.1770-4 LUFS Metering**: Soft bus saturation guard, `20:1` compressor (`-1.5 dB`), `5 ms` lookahead brickwall limiter with `2x` Lagrange half-band interpolation + anti-aliasing decimator (`<= -0.45 dBTP`), and live Short-Term LUFS readout.
- **Pro Mastering Export Suite**: Choose **24-bit TPDF WAV**, **16-bit TPDF WAV**, or lazy-loaded **320 kbps MP3**, bounce **Full Master**, **Vocals Only**, **Beat Only**, or **All Stems**, and apply 2-pass **ITU-R BS.1770-4 Integrated LUFS normalization** (`-14 LUFS @ -1.0 dBTP` or `-9 LUFS @ -0.5 dBTP`).
- **100% Private Local Processing**: Supports `MP3`, `WAV`, `FLAC`, `M4A`, `OGG`, `AAC`, and `WEBM` directly from disk with zero cloud uploads.

---

## DSP Signal Chain Architecture

Audio flows through six sequential stages (`Float32` internal precision) during both live playback and offline WAV export:

| Stage | Module / Nodes | Architecture & Specifications |
| :--- | :--- | :--- |
| **00** | `InputConditionerCore` | `48`-sample lookahead Cubic Hermite peak De-Clipper, `12 Hz` DC guard & internal `-6.02 dBFS` headroom gain staging. |
| **01** | **Neural Stem Worker** (`STEM_WORKER_SRC`) | Background Web Worker running `onnxruntime-web` (`WebGPU` NHWC + `WASM` fallback) with `UVR-MDX-NET-Voc_FT.onnx`, `44.1 kHz` resampling, `7680`-pt STFT (`10%` OLA, playhead-first streaming), and lossless residual `Beat = Original - Vocal`. |
| **02** | `PhaseLockedStretchCore` | Sample-locked 3-bus phase-locked engine outputting Main/Beat, Split Vocal, and speed/pitch-matched Dry Reference via `2048`-pt Laroche-Dolson STFT (`8x` Hann overlap). Independent **Speed** (`0.50x`–`2.00x`) and **Pitch** (`±12.0 st`). |
| **03** | **Velvet Sub-Bass + `SubMonoMakerCore`** | Cascaded `95 Hz` LPFs, `45–90 Hz` -> `25–45 Hz` sub-octave synth, `260 Hz` mud cut, `LR4 112 Hz` airy bloom & Side-only `24 dB/oct` LR4 `< 110 Hz` Mono Maker (Beat-isolated in Split mode). |
| **04** | `Dattorro3DLoFiCore` | Hybrid Combined or Split Beat/Vocal Dattorro spatial tank: 4 space profiles (`Studio Plate`, `Concert Hall`, `Tight Room`, `Warm Lo-Fi`), `0–80 ms` pre-delay, `300 Hz` wet mud cut, `< 200 Hz` mono wet spread & `5 ms / 160 ms` sidechain ducking. |
| **05** | `HighFreqSmoothnessCore` | Post-reverb stereo-linked RMS sidechain detectors (`1 kHz` ref vs. `3.4 kHz`, `6.8 kHz`, `10.5 kHz` air shelf) with reverb-aware gating. |
| **06** | **Master Output & `BS1770LoudnessCore`** | Headroom restore + soft protective bus guard &rarr; `20:1` compressor (`-1.5 dB`) &rarr; `5 ms` **2x Oversampled** Lagrange half-band lookahead true-peak limiter (`<= -0.45 dBTP`) &rarr; BS.1770-4 LUFS metering & matched A/B Compare. |

---

## Technical Deep Dive & Engineering Notes

### High-Frequency Smoothness (Calibrated 3-Band De-Harshing)
- Unlike static low-pass filters that dull well-balanced mixes, `HighFreqSmoothnessCore` uses stereo-linked RMS detectors comparing presence (`3.4 kHz`), sibilance (`6.8 kHz`), and air (`9.5 kHz+`) against both a `1 kHz` midband reference (calibrated to realistic `-3.5 dB/oct` spectral tilt) and an absolute harshness floor.
- Dynamic filters rest at exact `0 dB` (unity, no phase shift) at `0%` or on warm material, and smoothly attenuate excessive harshness (`2.5–3 ms` attack, `55–70 ms` release, up to `-6.5 dB` presence, `-8.5 dB` sibilance, `-4.5 dB` air shelf) with reverb-aware sensitivity after `Dattorro3DLoFiCore`.

### Neural Stem Separation: 100% Client-Side Cross-Platform Engine (GitHub Pages Ready)
**Infinite Audio Labs** runs **100% automatically inside the user's browser** in pure JavaScript (zero backend, zero installs) across **Windows, macOS, Linux, Android, and iOS**:

| Priority | Execution Path | Platforms & Hardware | Notes |
| :--- | :--- | :--- | :--- |
| **1** | **WebGPU Playhead-First + Pre-Warmed Engine** | Desktop & mobile browsers with `navigator.gpu` | Idle background pre-warming compiles WebGPU WGSL shaders when the model is cached, starts at the current playhead (`batch = 1` on integrated GPUs & mobile for zero shape-recompile stalls; `batch = 2`/`4` auto-benchmarked on discrete GPUs), overlaps CPU STFT with GPU inference, and streams `~10%` Hann OLA chunks (`patchStems` with `~10 ms` fades) into live playback immediately (`Live Ready`). |
| **2** | **Multi-Threaded WASM SIMD** | Browsers without WebGPU where `crossOriginIsolated === true` | Uses `coi-serviceworker.js` (`credentialless` COEP) to unlock `SharedArrayBuffer` multi-threaded WASM SIMD (`2–4` threads on mobile, `<= 6` on desktop leaving cores free for UI & AudioWorklets), `batch = 1`, immediate `.dispose()` per tensor, and zero-phase `OfflineAudioContext` / windowed-sinc resampling. |
| **3** | **Single-Threaded WASM SIMD Safe Fallback** | Restricted WebViews / iOS Safari without COI | Safe universal fallback when Cross-Origin Isolation is unavailable, with playhead-first streaming and memory-bounded chunk scratch buffers. |

- **Zero-Install Caching, Save State & Lossless Null Parity**: Weights (`UVR-MDX-NET-Voc_FT.onnx`, `~64 MB`) stay inside browser storage (Cache API / IndexedDB). Active track, sliders, playhead, and stems persist across screen lock / tab reload via tab-scoped `sessionStorage` + IndexedDB and clear cleanly when the tab/site is closed. `Beat = Original - Vocal` preserves `100% / 100%` null parity, and **Studio WAV** export waits cleanly for full-track completion.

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
├── index.html              # Studio interface, COI registration, 6-stage signal chain docs & footer
├── styles.css              # Light Slate/Cobalt studio theme, optical graticule & responsive layout
├── script.js               # Pure-JS DSP cores, SeparationEngine, Web Worker, AudioWorklets, Save State & WAV exporter
├── coi-serviceworker.js    # Credentialless COEP/COOP service worker enabling multi-threaded WASM SIMD
├── assets/
│   └── logo.png            # Official 1024x1024 HD Infinite Audio Labs logo
├── LICENSE                 # Proprietary Free-Use, Non-Commercial & Anti-Rebranding License
└── README.md               # Documentation, DSP specifications, terms & conditions, and license
```