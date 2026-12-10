<div align="center">

<p>
  <a href="./README.md">English</a> ·
  <strong>简体中文</strong>
</p>

# 鲸耳女仆 Live2D Studio（Whale Maid Live2D Studio）

**43 层自研 WebGL2 可动角色工作台 · 零官方 SDK · 本地 ARKit 52 面捕**

<p>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/Code-AGPL--3.0-10b981?style=for-the-badge" alt="AGPL-3.0 License" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio"><img src="https://img.shields.io/badge/参考开源-langcore--live2d--studio-2557D6?style=for-the-badge&logo=github&logoColor=white" alt="Upstream" /></a>
</p>

<p>
  <img src="./docs/hero-banner.jpg" alt="鲸耳女仆 Live2D Studio" width="100%" />
</p>

</div>

基于 **Antigravity（`agy`）** 与 **Gemini 4 Hydrogen** 模型、参考开源项目 [`Misakago/langcore-live2d-studio`](https://github.com/Misakago/langcore-live2d-studio) 制作与优化的纯浏览器端 **WebGL2** Live2D 角色工作台：

- **43 个独立 RGBA 图层**（`public/model/parts/`）：7 层眼部（眼白、虹膜、高光、星芒、上下睫毛、闭合眼皮）、6 层口型（闭嘴/微笑/O 型/A-I-U-E-O 音素）、独立发箍、左右鲸鱼垂耳、完整呆毛、三段摆锤头发、女仆裙摆以及头侧右上方漂浮的**可开关小鲸鱼玩偶**。
- **零 SDK 自研 WebGL2 引擎**（`src/engine/`）：4×4 三次 Bézier 自由变形、Hardware Stencil 遮罩、`Body → Neck → Head` 联动防断层、耦合弹簧物理与脸颊红晕 Shader。
- **纯本地面捕与多端适配**：内置 MediaPipe ARKit 52 本地面部追踪与 One-Euro 滤波，支持桌面端与移动端手势交互。

---

## 实机预览

<p align="center">
  <img src="./docs/demo-preview.gif" alt="转头与待机动态效果" width="420" />
</p>

<table>
  <tr>
    <td width="72%" align="center">
      <img src="./docs/studio-desktop.png" alt="桌面端工作台" width="100%" /><br/>
      <sub><strong>桌面端工作台</strong> — 43 部件检视、物理调参、表情口型与小鲸鱼玩偶开关</sub>
    </td>
    <td width="28%" align="center">
      <img src="./docs/studio-mobile.png" alt="移动端工作台" width="100%" /><br/>
      <sub><strong>移动端</strong> — 触控跟随与自适应底栏</sub>
    </td>
  </tr>
</table>

---

## 本地运行

```bash
npm install
npm run dev
```

生产构建：

```bash
npm run build
```

---

## 开源协议与致谢

- 源码遵循 **AGPL-3.0** 协议（见 [`./LICENSE`](./LICENSE)），衍生自 [`Misakago/langcore-live2d-studio`](https://github.com/Misakago/langcore-live2d-studio)。
- 第三方组件与资产说明见 [`./ASSETS_LICENSE.md`](./ASSETS_LICENSE.md)。
