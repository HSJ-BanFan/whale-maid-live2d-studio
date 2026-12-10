<div align="center">

<p>
  <strong>English</strong> ·
  <a href="./README.zh-CN.md">简体中文</a>
</p>

# Whale Maid Live2D Studio

**43-Part Custom WebGL2 Live2D Rig · Zero-SDK · Local ARKit 52 Face Tracking**

<p>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/Code-AGPL--3.0-10b981?style=for-the-badge" alt="AGPL-3.0 License" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio"><img src="https://img.shields.io/badge/Upstream-langcore--live2d--studio-2557D6?style=for-the-badge&logo=github&logoColor=white" alt="Upstream" /></a>
</p>

<p>
  <img src="./docs/hero-banner.jpg" alt="Whale Maid Live2D Studio" width="100%" />
</p>

</div>

A browser-native **WebGL2** Live2D Studio featuring a **Whale Maid (鲸耳女仆)** character decomposed into **43 pixel-aligned RGBA layers**, with coupled pendulum physics, custom 4×4 Cubic Bézier FFD, Hardware Stencil eye/neck masking, a toggleable side-floating whale plushie, and local MediaPipe ARKit 52 face tracking.

- **Built with**: [Antigravity (`agy`)](https://antigravity.google) + **Gemini 4 Hydrogen**
- **Upstream Reference**: Derived from [`Misakago/langcore-live2d-studio`](https://github.com/Misakago/langcore-live2d-studio) (licensed under **AGPL-3.0**)

---

## Preview

<p align="center">
  <img src="./docs/demo-preview.gif" alt="Whale Maid Live2D Studio idle and head tracking preview" width="420" />
</p>

<table>
  <tr>
    <td width="72%" align="center">
      <img src="./docs/studio-desktop.png" alt="Desktop Studio" width="100%" /><br/>
      <sub><strong>Desktop Studio</strong> — 43-part inspector, physics, expressions, and toggleable whale plushie</sub>
    </td>
    <td width="28%" align="center">
      <img src="./docs/studio-mobile.png" alt="Mobile Studio" width="100%" /><br/>
      <sub><strong>Mobile Studio</strong> — Multi-touch gestures &amp; responsive bottom sheets</sub>
    </td>
  </tr>
</table>

---

## Highlights

- **43-Part Character Rig (`public/model/`)**: 7-layer stencil-clipped eyes (sclera, iris, highlights, starry overlay, upper/lower lashes, crease, closed lid), 6-layer AIUEO + VBridger mouth, independent `maid_headdress`, `whale_ear_L` / `whale_ear_R`, bouncy `ahoge`, layered hair, bodice, skirt, and toggleable companion `whale_plushie`.
- **Zero-SDK WebGL2 Engine (`src/engine/`)**: 4×4 Cubic Bézier surface FFD, unified `Body → Neck → Head` forward kinematics, dynamic cheek blush shader, and multi-pendulum spring physics.
- **100% Local Face Tracking**: Bundled MediaPipe Face Landmarker (`public/mediapipe/`) + One-Euro adaptive filtering + optional iPhone VTS UDP bridge (`scripts/vtsIphoneBridgePlugin.mjs`).

---

## Quick Start

```bash
npm install
npm run dev
```

Production build:

```bash
npm run build
```

---

## License & Attribution

- Source code is licensed under **AGPL-3.0** (see [`./LICENSE`](./LICENSE)), derived from [`Misakago/langcore-live2d-studio`](https://github.com/Misakago/langcore-live2d-studio).
- See [`./ASSETS_LICENSE.md`](./ASSETS_LICENSE.md) for asset and third-party notices (MediaPipe WASM & models under Apache-2.0).
