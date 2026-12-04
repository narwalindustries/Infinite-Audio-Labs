<p align="center">
  <img src="assets/logo.png" alt="Infinite Audio Labs Logo" width="180" />
</p>

<h1 align="center">Infinite Audio Labs</h1>

<p align="center">
  <strong>Studio-Grade Browser DSP Audio Engine &mdash; Speed, Pitch, Spatial Reverb &amp; Mastering</strong>
  <br />
  <sub>Engineered &amp; Owned by <strong>Narwal Software Solutions</strong> (<strong>Narwal Industries</strong>)</sub>
  <br /><br />
  <a href="https://narwalindustries.github.io/Infinite-Audio-Labs/" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Live%20Preview-Open%20Infinite%20Audio%20Labs-2563EB?style=for-the-badge" alt="Live Preview - Infinite Audio Labs" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AudioWorklet-4--Stage%20DSP-2563EB?style=flat-square" alt="4-Stage AudioWorklet DSP" />
  <img src="https://img.shields.io/badge/Processing-100%25%20Client--Side-0F172A?style=flat-square" alt="100% Client-Side" />
  <img src="https://img.shields.io/badge/Export-16--bit%20TPDF%20WAV-2563EB?style=flat-square" alt="16-bit TPDF WAV Export" />
  <img src="https://img.shields.io/badge/License-Free%20Use%20%7C%20No%20Redistribution-64748B?style=flat-square" alt="Proprietary Free-Use License" />
</p>

---

## Overview

**Infinite Audio Labs** is a client-side, studio-grade audio processing workstation by **Narwal Software Solutions**. Built with zero external frameworks or server uploads, it runs four custom pure-JavaScript DSP engines inside real-time `AudioWorklet` processors and shares the exact same DSP cores for sample-accurate offline **Studio WAV** mastering.

Every audio decode, spectral transform, filter stage, and WAV render executes locally inside the user's browser memory.

---

## Key Features

- **Real-Time AudioWorklet DSP Pipeline**: Four modular processors loaded via inline `Blob` URLs for glitch-free playback and live parameter automation.
- **64-Bar High-DPI Spectrum Visualizer**: Multi-layered liquid spectrum analyzer rendered on `devicePixelRatio`-scaled HTML5 Canvas.
- **Interactive Waveform Timeline**: Full-track stereo waveform preview with click/drag scrubbing and hover timecode readout.
- **Precision Transport & Metering**: Play/Pause (`Space`), `-5s` / `+5s` cue jumps, Loop mode, real-time `L`/`R` output peak meter (`dBFS`), and Limiter Gain Reduction (`GR`) meter.
- **Sample-Accurate Studio WAV Export**: Offline rendering using the identical DSP cores, automatic `4.0 s` reverb tail capture when reverb is active, and **16-bit Stereo PCM** encoding with **TPDF dithering**.
- **100% Private Local Processing**: Supports `MP3`, `WAV`, `FLAC`, `M4A`, `OGG`, `AAC`, and `WEBM` directly from disk with zero cloud uploads.

---

## DSP Signal Chain Architecture

Audio flows through four sequential pure-JS DSP stages (`Float32` internal precision) both during live playback and offline export:

| Stage | Module | Architecture & Specifications |
| :--- | :--- | :--- |
| **01** | `PhaseLockedStretchCore` | Laroche-Dolson Identity Phase-Locked STFT (`2048`-pt FFT, `8x` Hann overlap, `Hs = 256`). Independent **Speed** (`0.50x`–`2.00x`, default `1.20x`) and toggleable **Pitch** (`-12.0 st` to `+12.0 st` in `0.5 st` steps). |
| **02** | `AiryBassAddonCore` | Parallel Linkwitz-Riley 4th-order (`LR4`, `24 dB/oct`) crossover at `112 Hz`, `26 Hz` sub-cleaner HPF, `48 Hz` & `78 Hz` shaping bells, transient bloom detector, harmonic warmth, and peak guard (`0%`–`100%`). |
| **03** | `Dattorro3DLoFiCore` | Built-in 3D Spatial + Lo-Fi Dattorro figure-8 stereo tank reverb with `26 ms` pre-delay, `175 Hz` HPF, warm damping, and `0%`–`100%` wet/dry mix. |
| **04** | `LookaheadLimiterCore` | Track Volume (`0%`–`150%`) feeding a `5 ms` lookahead mastering limiter with a `-0.3 dBFS` ceiling, `85 ms` smooth release, and soft-ceiling guard. |

---

## Project Structure

```text
Infinite Audio Labs/
├── index.html        # Studio interface, controls, signal chain docs & footer
├── styles.css        # Light Slate/Cobalt studio theme, 3D isometric pattern & responsive layout
├── script.js         # Pure-JS DSP cores, AudioWorklet processors, visualizers & WAV exporter
├── assets/
│   └── logo.png      # Official 1024x1024 HD Infinite Audio Labs logo
├── LICENSE           # Proprietary Free-Use, Non-Commercial & Anti-Rebranding License
└── README.md         # Documentation, branding, terms & conditions, and license
```

---

## Usage

**Live Website:** [https://narwalindustries.github.io/Infinite-Audio-Labs/](https://narwalindustries.github.io/Infinite-Audio-Labs/)

1. Launch the live studio at **[narwalindustries.github.io/Infinite-Audio-Labs](https://narwalindustries.github.io/Infinite-Audio-Labs/)**, or open `index.html` locally over a web server (recommended for `AudioWorklet` support, e.g., VS Code Live Server or `npx serve .`).
2. Drop or upload any supported audio track (`MP3`, `WAV`, `FLAC`, `M4A`, `OGG`, `AAC`, `WEBM`).
3. Dial in **Speed**, **Reverb**, **Pitch**, **Bass Boost**, and **Track Volume**—or click any slider scale tick to snap directly to that value.
4. Use `Space` to toggle Play/Pause, drag on the waveform to scrub, and monitor **Output** (`dBFS`) and **GR** (`dB`).
5. Click **Export Studio WAV** to render and download the mastered `16-bit` stereo `.wav` file.

---

## Terms and Conditions

By accessing, downloading, cloning, viewing, or using **Infinite Audio Labs** (including its source files, DSP algorithms, visual design, and brand assets), you agree to the following Terms and Conditions set forth by **Narwal Software Solutions** / **Narwal Industries**:

1. **Ownership & Intellectual Property**  
   Infinite Audio Labs, its source code (`index.html`, `styles.css`, `script.js`), DSP implementations, UI/UX design, documentation, and the Infinite Audio Labs logo (`assets/logo.png`) are the exclusive intellectual property of **Narwal Software Solutions** (**Narwal Industries**). All rights, title, and interest not expressly granted below remain strictly reserved.

2. **Permitted Free Use**  
   You are granted a limited, non-exclusive, non-transferable, revocable permission to **use the Infinite Audio Labs tool for free** for personal, educational, and audio-processing purposes (such as listening to, editing, and exporting your own audio tracks).

3. **Prohibited Actions (No Right to Make It Your Own Product)**  
   You are strictly **prohibited** from:
   - Claiming ownership, authorship, or originality over Infinite Audio Labs or any portion of its codebase or design.
   - Rebranding, white-labeling, removing or altering the **Narwal Software Solutions** / **Narwal Industries** / **Infinite Audio Labs** branding, logos, copyright notices, or footer attribution.
   - Repackaging, redistributing, selling, licensing, sublicensing, or publishing this software (in whole or in part, modified or unmodified) as your own product, commercial software, SaaS, mobile/desktop app, template, or competing service.
   - Incorporating the proprietary DSP modules or UI codebase into another distributed or commercial product without prior written authorization from **Narwal Software Solutions**.

4. **User Audio & Content Responsibility**  
   All audio processing takes place locally in your browser. You are solely responsible for ensuring that you hold the necessary rights and permissions for any audio files you load, modify, or export using this tool, as well as maintaining safe playback listening volumes.

5. **Disclaimer of Warranties**  
   This software is provided **"AS IS"**, without warranty of any kind, express or implied, including but not limited to merchantability, fitness for a particular purpose, or non-infringement.

6. **Limitation of Liability**  
   In no event shall **Narwal Software Solutions**, **Narwal Industries**, or its authors be liable for any direct, indirect, incidental, special, consequential, or exemplary damages (including loss of data, hearing/equipment damage from excessive volume, or business interruption) arising from the use or inability to use this software.

---

## License

Copyright &copy; 2026 **Narwal Software Solutions** (**Narwal Industries**). All Rights Reserved.

This project is licensed under a **Proprietary Free-Use / No-Redistribution License** (see [`LICENSE`](LICENSE)):

- **Free to Use**: Anyone may run and use the application free of charge to process and export audio.
- **No Commercialization or Productization**: You may **not** sell, redistribute, mirror as a competing product, white-label, or turn this codebase or its assets into your own product.
- **No Removal of Attribution**: All copyright headers, brand marks, and footer credits belonging to **Narwal Software Solutions** and **Infinite Audio Labs** must remain intact.

For commercial licensing, partnerships, or enterprise inquiries, contact: **narwalindustries@gmail.com**.

---

<p align="center">
  Built with precision by <strong>Narwal Software Solutions</strong> &middot; <strong>Narwal Industries</strong>
</p>
