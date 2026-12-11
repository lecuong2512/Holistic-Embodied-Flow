# Holistic-Embodied-Flow (`HEF`)

**Coupled 55-Bone Body–Face Rectified Flow Matching & Multi-Scale Embodied Director Distillation for Real-Time 3D Companions**

<p align="center">
  <a href="https://huggingface.co/collections/lecuong25/hef-embodied-director-llms-55-bone-and-52-facs-6b1c335bda41196c792cb5a5"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Collection%201-7%20Embodied%20Director%20LLMs-FFD21E?style=for-the-badge" alt="HF Collection 1: 7 Embodied Director LLMs"></a>
  <a href="https://huggingface.co/lecuong25"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Model%20Suite%202-FlowDiT%208L%20%26%204L%20ONNX-3B82F6?style=for-the-badge" alt="HF Suite 2: FlowDiT ONNX"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-10B981?style=for-the-badge" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/VRM%20Kinematics-55%2F55%20Bones%20%2B%2052%20FACS-6366F1?style=for-the-badge" alt="55/55 VRM Bones + 52 FACS">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-30%20Hz%20%7C%204%2C707%20FPS%20CPU-0EA5E9?style=for-the-badge" alt="4707 FPS CPU">
  <img src="https://img.shields.io/badge/Pytest-17%2F17%20Passing-22C55E?style=for-the-badge" alt="17/17 Passing">
</p>

---

## Abstract

Real-time 3D interactive companions traditionally decouple dialogue language models from motion synthesis via fragile prompt engineering and preset facial animations, resulting in static pose-holding, uncanny half-closed smiling eyelids, cross-turn gesture leakage, and severe hand/garment self-intersections. **Holistic-Embodied-Flow (`HEF`)** introduces an end-to-end coupled multimodal framework that co-trains **multi-scale & cross-family Embodied Director LLMs (`0.8B` $\rightarrow$ `122B` MoE)** directly alongside a **2-Step Consistency Rectified Flow Diffusion Transformer (`OmniHolisticFlowDiT`, `144D` $\rightarrow$ `381D @ 30 Hz`)** governing all **`55 / 55` VRM humanoid bones**, **`30` individual finger joints (`MCP/PIP/DIP` + splay + thumb opposition)**, **`52` asymmetric ARKit/FACS micro-meshes**, and **direct ocular/eyelid/pupil bone dynamics**.

Evaluated strictly with deterministic safety scaffolding disabled (**`RAW LLM 100%`, Grounder OFF**) across `96` live rollouts spanning `12` unseen physical and bilingual (`VI + EN`) stress scenarios (`F8–F12`, `S1–S7`):
- **`OmniHolisticFlowDiT-8L` (`86.1 MB` ONNX)** achieves **`0.80 cm` MPJPE** across all 55 bones (`4.2×` lower error than pre-Full55 and `16.2×` lower than `EMAGE`), **`0.0050` 52-FACS MAE**, **`0.05°` ocular MAE**, **`0.00%` uncanny half-closed smile eyelids**, and **`0.00%` self-penetration**; **`OmniHolisticFlowDiT-4L-WebLite` (`20.7 MB` ONNX)** reaches **`1.01 cm` MPJPE** at **`4,707 FPS` on CPU (`0.212 ms/frame`)**.
- **`Qwen3.5-27B` (`NF4+BF16` Workstation LoRA)** sets our all-time record on `Unseen_OOD_Hard` (**`RAW_E2E = 0.9656`**, **`MPJPE = 1.03 cm`**, **`0.00%` collision**, **`Finger30 MAE = 1.349°`**, **`F10 Jerk = 1,740.3`**), while consumer-edge **`Qwen3.5-4B` (`2.04 GiB` Slim)**, **`Google Gemma-4-E2B` (`2.57 GiB`, `63.4 tok/s`)**, **`Qwen3.5-2B` (`1.23 GiB`, `86.4 tok/s`)**, and **`Qwen3.5-0.8B` (`0.55 GiB`, `133.8 tok/s`)** run natively in real time on a single **`RTX 3050 4GB`** GPU with **`100%` strict `[listen]` jaw-lock (`0.000`)**, **`0.00°` planted-foot hip rotation**, and **`100%` `[PREV_TURN]` cross-turn pose release**.

---

## Key Scientific & Systems Contributions

1. **Unified `144D -> 381D @ 30 Hz` Full 55-Bone Micro-Anatomical Control Bus (`src/hef/omni/omni_schema.py`):**
   - Controls all **`55 / 55` VRM humanoid bones** (`52` canonical body/30-finger `SO(3)` 6D joints including `upperChest`, bilateral clavicles `sh:`, 3-DOF wrists `wr:`, planted-foot pelvis yaw `pv:`, 3-DOF lower-body `hip_swing`/`knee_bend`/`foot_lift`, plus `3` direct facial bones `Jaw`, `LeftEye`, `RightEye`) coupled with `52D` asymmetric FACS micro-meshes, pupil dilation, independent sole/asymmetric eyelids, and per-organ differential velocity multipliers `@spd(...)`.
2. **Bimodal Eyelid Aperture Barrier ($\mathcal{L}_{\text{lid}}$) & 4-Layer Bilateral Anti-Self-Collision SDF (`src/hef/models/fk_and_losses.py`, `src/hef/retarget/`):**
   - Separates Duchenne cheek squint from eyelid closure, reducing uncanny half-closed smile eyes from `100.0%` (`MIRAI-Base`) and `37.5%` (`EMAGE`) to **`0.00%`** while eliminating `0.00%` sclera bleed and `0.00%` garment/hand self-penetration across unseen body proportions (`1.42 m`–`1.68 m`).
3. **400K Bilingual Subtext + 55-Bone Continual Co-Training (`Packed-SFT` $\rightarrow$ `Differentiable Joint-3D` $\rightarrow$ `5-Mode Kinematic RPO-DPO`):**
   - Eliminates cross-turn pose carry-over via explicit `[PREV_TURN]` state conditioning (`3.37×` lower transition jerk on `F10`), enforces `0.000` silent mouth closure via `[listen]` (`100%` pass across `96/96` live rollouts), and validates monotonic scaling across both `Qwen3.5` (`0.8B` $\rightarrow$ `27B`) and cross-family `Google Gemma-4-E2B` (preserving all `70` `256-dim` PLE gates in `F16`).
4. **Zero-Leakage Clip-Locked Benchmark (`manifests/split_manifest.json`, `seed=2026`) & SHA-256 Acceptance Manifest (`manifests/stage1_acceptance_manifest.json`):**
   - Strictly deduplicates and partitions motion clips by `source_clip_id` and `SHA-256` before windowing (`0%` frame overlap), and seals all `18` Stage 1 checkpoints (`9.684 GB`) with cryptographic `SHA-256` hashes.
5. **Memory-Bound MoE Training on `40 GB` HBM2e (`Shared Pinned CPU Staging DMA`):**
   - Pre-allocated pinned host staging (`torch.index_select(..., out=pinned) -> non_blocking DMA`) reduces `Qwen3.5-122B-A10B` decode PCIe traffic by **`9.7×`** (`40.7 -> 4.2 GiB/tok`, cutting eval from `132 -> 20.6 min` with `0` allocator retries), and zero-FUSE NVMe status routing lifts `Packed-SFT` throughput **`5.0×`** (`23 -> 116 tok/s`, `94–100%` GPU util).

---

## System Architecture

```mermaid
flowchart LR
    U["Bilingual Dialogue (VI + EN) + Persona + [PREV_TURN] + [listen]"] --> DIR["EmbodiedDirector LLM (0.8B / 2B / Gemma-4-E2B / 4B / 9B / 27B / 122B)"]
    DIR --> DSL["144D Full55-v3 Micro-Organ DSL (pv/sh/wr/leg, 30 Fingers, Gaze/Pupil/Lid, @spd)"]
    DIR --> BR["LatentOmniBridge (32D Continuous Motion Prior)"]
    AUD["30 Hz Causal Audio Prosody + Strict [listen] Jaw-Lock Gate"] --> FLOW["OmniHolisticFlowDiT (2-Step Consistency Rectified Flow: 8L 0.80cm / 4L 1.01cm)"]
    DSL --> FLOW
    BR --> FLOW
    FLOW --> STATE["381D Coupled State @ 30 Hz (52 Body/Finger SO(3) + Root/Contact + 52 FACS + 9D Jaw/Eyes)"]
    STATE --> PHYS["55-Bone Differentiable FK + 4-Layer Bilateral SDF Clearance + C2 Biomechanical Filter"]
    PHYS --> VRM["Real-Time 3D VRM Companion (MIRAI.vrm / Mornye.vrm / Open-VRM 4-View Studio)"]
```

---

## 4-View 3D VRM Live Visual Showcase (`RAW LLM 100%`, Grounder OFF)

All demonstrations below were captured directly from our 4-camera WebGL VRM studio (View 1: Full-Body `0°` · View 2: Ocular/Pupil & 52-FACS Close-Up · View 3: 30-Joint Finger Auto-Track · View 4: `+90°` Side Trajectory) with deterministic post-grounding **completely disabled (`Grounder = OFF`)**. Click any video link below each animation for the full-resolution 1080p MP4 with synchronized audio and HUD telemetry hosted on Hugging Face.

| **`Qwen3.5-27B` Workstation (`Full55-v3`) — All-Time Record (`1.03 cm`)** | **`Qwen3.5-4B Slim` (`2.04 GiB`, `40 tok/s`) — Flagship `RTX 3050 4GB`** |
| :---: | :---: |
| ![Qwen3.5-27B 4-View Demo](results/qa_video/showcase_27b_workstation_4view.gif) | ![Qwen3.5-4B RTX 3050 4-View Demo](results/qa_video/showcase_4b_rtx3050_4view.gif) |
| `OOD_Hard E2E = 0.9656 · MPJPE = 1.03 cm · F10 Jerk = 1,740`<br>[▶ Full 1080p MP4 (`demo_4view.mp4`)](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA/resolve/main/demo_4view.mp4) · [🤗 HF Repo](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA) | `2.04 GiB VRAM · 40 tok/s · Shrug +22° · 12/12 RawStrict & JawLock`<br>[▶ Full 1080p MP4 (`demo_4view.mp4`)](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_4view.mp4) · [🤗 HF Repo](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF) |
| **`Qwen3.5-2B` (`1.23 GiB`, `86.4 tok/s`) — Smoothest 3-Beat Chain (`2.85×`)** | **`OmniHolisticFlowDiT-8L` (`0.80 cm`) on `Mornye.vrm` — 55/55 Bones** |
| ![Qwen3.5-2B Full55 4-View Demo](results/qa_video/showcase_2b_full55_4view.gif) | ![OmniHolisticFlowDiT-8L Mornye 4-View Demo](results/qa_video/showcase_flowdit_8l_mornye_4view.gif) |
| `F8 Foot Drift 0.00° · F9 Jerk 5,264 · F10 0% Arm Leak (3.37×)`<br>[▶ Full 1080p MP4 (`Full55`)](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF/resolve/main/demo_4view.mp4) · [▶ Before (`400K`)](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF/resolve/main/ablation_before_full55_4view.mp4) | `86.09 MB ONNX · 0.80 cm MPJPE · F11 Clavicle +22° & F12 High-Knee 34°/62°`<br>[▶ 8L Desktop MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX/resolve/main/demo_4view.mp4) · [▶ 4L WebLite MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX/resolve/main/demo_4view.mp4) |

<details>
<summary><b>📸 Inspect Live Browser-Verified 4-View Studio HUD (<code>27B NF4+BF16</code> on <code>F8_vi_planted_hip_torso_left</code>, 0 console/network errors)</b></summary>

![Live 4-View Studio HUD — Qwen3.5-27B on F8](results/qa_video/studio_4view_live_hud_27b.png)

*Live capture from `studio/server.py`: feet locked at `0.00°/0.00°`, pelvis `+26°` / torso `+28°`, head counter-yaw `-53°` facing viewer, independent gaze `-7.4°/-7.4°` with `0%` sclera bleed, `0.400` pupil dilation, and `78.85 cm` bilateral hand clearance.*

</details>

---

## Open-Weight Model Zoo (Public on Hugging Face `lecuong25`)

All `18` Stage 1 checkpoints (`9.684 GB`) are cryptographically sealed in [`manifests/stage1_acceptance_manifest.json`](manifests/stage1_acceptance_manifest.json) and published publicly under **Apache-2.0** in two thematic suites on Hugging Face:

### 1. Hugging Face Collection 1 — Embodied Director LLMs (`7` Public Repositories)
> **Browse Collection 1:** [🤗 `HEF Embodied Director LLMs (55-Bone & 52-FACS)`](https://huggingface.co/collections/lecuong25/hef-embodied-director-llms-55-bone-and-52-facs-6b1c335bda41196c792cb5a5)

| Model Repository | Format & Quantization | VRAM | Speed (`tok/s`) | `RawStrict` / `JawLock` | `InDom` / `OOD_Hard` MPJPE | 4-View Video |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| [`HEF-EmbodiedDirector-Qwen3.5-27B-LoRA`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA) | `NF4+BF16` LoRA (`400L`, `311 MB`) | `17.3 GiB` | `3.9*` | **`100% / 100%`** | **`1.07 / 1.03 cm`** *(Record)* | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-9B-LoRA`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-9B-LoRA) | `Pure BF16` LoRA (`200L`, `153 MB`) | `17.2 GiB` | `10.0*` | **`100% / 100%`** | `2.60 / 4.25 cm` *(1-ep)* | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-9B-LoRA/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-4B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF) | `Slim Q3_K_M` + `MaxPrec Q4_K_M` + LoRA | `2.04 / 2.62 GiB` | `40.0–40.4` | **`100% / 100%`** | **`1.02 / 2.93 cm`** | [▶ Slim](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_4view.mp4) · [▶ Max](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_maxprec_q4km_4view.mp4) |
| [`HEF-EmbodiedDirector-Gemma4-E2B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF) | `Q4_K_M + F16-PLE` (`2.63 GB`) + LoRA | `2.57 GiB` | **`63.4`** | `91.7%` / **`100%`** | `1.17 / 2.99 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-2B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF) | `Q4_K_M` (`1.26 GB`) + LoRA | `1.23 GiB` | **`86.4`** | **`100% / 100%`** | `1.23 / 3.62 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF) | `Q5_K_M` (`568 MB`) + LoRA | **`0.55 GiB`** | **`133.8`** | **`100% / 100%`** | `1.20 / 3.63 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-122B-A10B-Teacher-LoRA`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-122B-A10B-Teacher-LoRA) | `AWQ-4bit` LoRA (`110 MB`) + Gold Distill Bank | `A100 40/80G` | `284.0` *(400K)* | **`100% / 100%`** | `3.13 / 6.74 cm` *(400K)* | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-122B-A10B-Teacher-LoRA/resolve/main/demo_4view.mp4) |

*\*HF eager PyTorch on NVIDIA A100-40GB; all GGUF models measured live on local `RTX 3050 4GB` with `llama.cpp -ngl 99`.*

### 2. Motion & Facial Expression Suite — `OmniHolisticFlowDiT` (`2` Public Repositories)
> **Browse All Models on Hugging Face:** [🤗 `https://huggingface.co/lecuong25`](https://huggingface.co/lecuong25)

| Model Repository | Architecture & Weights | Size | 2-Step `MPJPE` (55 Bones) | `52-FACS MAE` | `Ocular MAE` | CPU Throughput | 4-View Video |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`HEF-OmniHolisticFlowDiT-8L-ONNX`](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX) | 8-Layer Coupled FlowDiT (`.onnx` + `.pt`) | `86.09 MB` | **`0.80 cm`** | **`0.0050`** | **`0.05°`** | `~275 ms / chunk` | [▶ MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX/resolve/main/demo_4view.mp4) |
| [`HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX`](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX) | 4-Layer WebLite FlowDiT (`.onnx` + `.pt`) | **`20.73 MB`** | **`1.01 cm`** | **`0.0060`** | **`0.05°`** | **`4,707 FPS` (`0.212 ms/f`)** | [▶ MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX/resolve/main/demo_4view.mp4) |

---

## Quantitative Experimental Results & Publication Figures

### 1. Multi-Scale & Cross-Family `EmbodiedDirector` Scaling Law (`0.8B -> 27B`)

![Fig 4: Multi-Tier Pareto Frontier & Monotonic Scaling Law](results/figures/fig4_omni_7tier_pareto_scaling.png)

- **Strict Monotonic Scaling:** On the local `RTX 3050 4GB` ladder, `Joint-3D Flow381D Loss` decreases monotonically with capacity (`0.8B: 0.8181 -> Gemma-4-E2B: 0.7828 -> 2B: 0.6651 -> 4B: 0.6068 -> 27B: 0.4820`) while `Unseen_OOD_Hard MPJPE` drops from `3.63 cm` (`0.8B`) $\rightarrow$ `2.99 cm` (`Gemma-4-E2B`) $\rightarrow$ `2.93 cm` (`4B`) $\rightarrow$ **`1.03 cm` (`27B`)**.
- **Fine-Grained Micro-DOF Emergence:** Simultaneous multi-organ micro-articulation (`F11`) emerges cleanly at `4B` (`+22.0°` left clavicle shrug) and cross-family `Gemma-4-E2B` (`-25.0°` 3-DOF wrist flexion, `F12 RMS Jerk = 2,063.0`), peaking on `27B` (`PalmNormal_Cos = 0.9900`, `Finger30 MAE = 1.349°`, `Face52 MAE = 0.0035`, `OrganSpeed_r = 0.5789`).
- Full LaTeX paper table: [`results/tables/table_omni_7tier_full55.tex`](results/tables/table_omni_7tier_full55.tex) · CSV: [`results/tables/omni_7tier_full55_results.csv`](results/tables/omni_7tier_full55_results.csv).

---

### 2. Controlled Ablation: Pre-Full55 (`400K`) vs. `Full55-v3` on Identical `Qwen3.5-2B Q4_K_M` (`1.23 GiB`, `86.4 tok/s`)

![Fig 5: Controlled Before vs After Full55-v3 Ablation on Qwen3.5-2B](results/figures/fig5_full55_before_after_ablation.png)

| Physical Evaluation Scenario (`Grounder = OFF`) | `Qwen3.5-2B Q4_K_M` (`400K` Pre-Full55) | `Qwen3.5-2B Q4_K_M` (**`Full55-v3` Ours**) | Improvement |
| :--- | :---: | :---: | :---: |
| **`F8` Planted-Foot Pelvis & Torso Twist (`L / R Foot Drift`)** | `2.54° / 1.90°` *(no `pv:` lock)* | **`0.00° / 0.00°`** *(strict ground lock)* | **100% drift eliminated** |
| **`F9` 3-Beat Sequential Chain (`Head L -> R -> V-Sign`)** | `15,031.7 deg/s³` *(spurious arm swing)* | **`5,264.1 deg/s³`** *(30-joint V-sign)* | **`2.85×` smoother** |
| **`F10` Cross-Turn `[PREV_TURN]` Pose Isolation** | ❌ Stuck `RA = side_t_pose` (`6,245.8`) | ✅ **`100%` released `relaxed_side` (`1,855.2`)** | **`3.37×` smoother, `0%` leak** |
| **`F12` 3-DOF Lower-Body High-Knee Lift** | ❌ `0.0° / 0.0° / 0.0 cm` (`11,624.3`) | ✅ **`34.0° hip / 62.0° knee / 18.0 cm` (`2,558.4`)** | **`4.54×` smoother, full 3-DOF** |

---

### 3. Coupled Holistic Motion & Anatomical Face Benchmark vs. SOTA Baselines

![Fig 6: OmniHolisticFlowDiT vs SOTA Baselines & Defect Elimination](results/figures/fig6_flowdit_55bone_sota_benchmark.png)

| Method | InDomain `AUROC` $\uparrow$ | OOD `AUROC` $\uparrow$ | `MPJPE` (cm) $\downarrow$ | `Jerk` ($\text{m/s}^3$) $\downarrow$ | `HalfLid` (%) $\downarrow$ | LayeredSkirt `Pen` (%) $\downarrow$ | Latency (ms/frame) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OmniFlow-8L Full55-v3` (Ours, `86.1 MB` ONNX)** | **0.9594** | **0.9656** | **`0.80`** *(55-bone)* | **1.11** | **`0.00%`** | **`0.00%`** | `0.240 (GPU)` |
| **`OmniFlow-4L WebLite` (Ours, `20.7 MB` ONNX)** | 0.9534 | 0.9396 | **`1.01`** *(55-bone)* | 22.4 | **`0.00%`** | **`0.00%`** | **`0.212 (CPU, 4,707 FPS)`** |
| `A0_HEF_Full` (Pre-Full55 52-Bone) | 0.9420 | 0.9343 | 2.76 | 21.6 | 0.00% | 0.00% | 0.240 (GPU) |
| `A1` w/o Body–Face Coupling | 0.9434 | 0.9267 | 3.13 | 23.7 | 0.00% | 0.00% | 0.310 |
| `A2` w/o Geom / Palm / Eyelid Loss | 0.7536 | 0.7293 | 6.09 | 2,867.7 | 0.05% | 0.01% | 0.240 |
| `A3` Discrete RVQ + MLP | 0.8453 | 0.8009 | 5.71 | 5.8 | 0.00% | 0.00% | 0.120 |
| `A4` Raw (w/o $C^2$ & w/o Runtime SDF) | 0.9341 | 0.9259 | 2.74 | 107.9 | 0.00% | 0.00% | 0.240 |
| `MIRAI-Base` (Step-Hold + Preset Face) | 0.7565 | 0.7839 | 3.42 | 8.8 | 100.00% | 0.00% | 0.058 |
| `NVIDIA MotionBricks SOMA` | 0.6055 | 0.6370 | 7.21 | 6,233.6 | 0.00% | 1.76% | 0.575 |
| `EMAGE` (CVPR 2024) | 0.6147 | 0.5932 | 12.99 | 11,589.6 | 37.52% | 5.41% | 1.331 |

<details>
<summary><b>📊 Additional Ablation & Pareto Figures (<code>fig1</code>, <code>fig2</code>, <code>fig3</code> from Clip-Locked Suite)</b></summary>

| Pareto AUROC vs. Latency (`fig1`) | Student OOD Scaling (`fig2`) | Garment SDF & Bimodal Eyelid Ablation (`fig3`) |
| :---: | :---: | :---: |
| ![Fig 1](results/figures/fig1_pareto_auroc_vs_latency.png) | ![Fig 2](results/figures/fig2_student_scaling_law_ood.png) | ![Fig 3](results/figures/fig3_garment_sdf_and_eyelid_ablation.png) |

</details>

---

### 4. `96 / 96` Raw-LLM Physical Gate Matrix & `122B` MoE `40 GB` Systems Speedups

![Fig 7: 96/96 Raw-LLM Physical Gate Matrix & 122B MoE Shared Pinned DMA Speedups](results/figures/fig7_12scenario_organ_verification_matrix.png)

- **Zero Uncanny / Silent Leaks:** Every deployed `Full55-v3` tier (`0.8B -> 27B`) achieves **`100.0%` `[listen]` JawLock (`0.000`)**, **`0.00°` planted-foot yaw drift**, **`0.0%` sclera bleed**, and **`0.00%` self-collision**.
- **`122B-A10B` MoE Engineering on `A100 40GB`:** Implementing pre-allocated `Shared Pinned CPU Staging` (`_SHARED_PIN`, threshold `>=140` tokens) cuts per-token PCIe DMA traffic **`9.7×`** (`40.7 -> 4.2 GiB/tok`) and eliminates all `861` `CUDACachingAllocator` retries (`-> 0`), while zero-FUSE NVMe status routing lifts `Packed-SFT` speed **`5.0×`** (`23 -> 116 tok/s`, `94–100%` GPU utilization).

---

## Reproducible Quickstart

### 1. Run Any Local `RTX 3050 4GB` Embodied Director (`llama.cpp`)
```bash
# Flagship 4B Slim Q3_K_M (2.04 GiB VRAM, 40 tok/s — leaves room for 3D WebGL VRM)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF:qwen35_4b_omni_v2_q3_k_m.gguf -ngl 99 --port 8080

# Sweet-Spot 2B Q4_K_M (1.23 GiB VRAM, 86.4 tok/s, smoothest 3-beat chain)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF:qwen35_2b_omni_v2_q4_k_m.gguf -ngl 99 --port 8080

# Cross-Family Google Gemma-4-E2B (2.57 GiB VRAM, 63.4 tok/s, F16-PLE)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF:gemma4_e2b_omni_v2_q3_k_s.gguf -ngl 99 --port 8080
```

### 2. Run Coupled 55-Bone `OmniHolisticFlowDiT` (`onnxruntime`)
```python
from huggingface_hub import hf_hub_download
import onnxruntime as ort

onnx_path = hf_hub_download("lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX", "omni_holistic_flow_8l.onnx")
sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("Inputs:", [(i.name, i.shape) for i in sess.get_inputs()])
```

### 3. Launch Standalone 4-View WebGL VRM QA Studio & Reproduce All Figures / Tests
```bash
# Run full unit test suite (17/17 tests covering 55-bone schema, FK, SDF, zero-leakage splits & jaw-lock)
pytest tests -v

# Regenerate 300-DPI academic figures (fig4..fig7)
python scripts/generate_omni_figures_and_gifs.py

# Launch local 4-view VRM Studio (see studio/README.md to supply any open-license .vrm avatar)
cd studio && python server.py
```

---

## Repository Layout

```text
Holistic-Embodied-Flow/
├── src/hef/
│   ├── schema.py                      # Canonical 381D state space & SO(3) 6D kinematics
│   ├── models/                        # HolisticFlowDiT, RVQ baseline, FK & bimodal eyelid loss
│   ├── retarget/                      # Per-avatar Surface SDF clearance & C2 biomechanical filter
│   ├── director_slm/                  # Compact HEF-DSL grammar, multi-teacher SFT + RPO-DPO
│   ├── eval/                          # 16 metrics & clip-locked [0..1] AUROC benchmark suite
│   └── omni/                          # Full55-v3 55-bone schema, 400K bilingual corpus & co-trainers
│       ├── omni_schema.py             # 144D -> 381D compiler (pv/sh/wr/leg, 30 fingers, 52 FACS)
│       ├── omni_corpus_400k_bilingual.py
│       ├── omni_corpus_full55_v3.py
│       ├── omni_flow_and_cotrainer.py # FlowDiT + LatentOmniBridge + Shared Pinned DMA
│       ├── train_teacher_distill_400k.py
│       ├── train_edge_students_full55.py
│       └── train_workstation_tiers_full55.py
├── studio/                            # Standalone 4-View WebGL VRM Studio & 12-scenario QA runners
├── scripts/                           # Reproducible 300-DPI figure & 4-view GIF generator
├── manifests/
│   ├── split_manifest.json            # Zero-leakage clip-locked split manifest (seed=2026)
│   └── stage1_acceptance_manifest.json# SHA-256 acceptance seal for all 18 Stage 1 checkpoints
├── results/
│   ├── figures/                       # 300-DPI publication figures (fig1..fig7)
│   ├── qa_video/                      # Inline 4-view animated GIFs, keyframes & live Studio HUD
│   ├── tables/                        # Benchmark CSV & publication booktabs LaTeX (.tex) tables
│   └── omni_full55_benchmarks/        # Raw 7-tier & 12-scenario JSON evaluation artifacts
├── docs/                              # Architecture specs & frozen Stage 2 video closed-loop plan
└── tests/                             # 17/17 passing pytest unit & invariant verification suite
```

---

## Citation

If you use **Holistic-Embodied-Flow (`HEF`)**, our `OmniHolisticFlowDiT` ONNX weights, or the 7-tier `EmbodiedDirector` checkpoints in your research, please cite:

```bibtex
@misc{le2026hef,
  title        = {Holistic-Embodied-Flow (HEF): Coupled 55-Bone Body-Face Rectified Flow Matching and Multi-Scale Embodied Director Distillation for Real-Time 3D Companions},
  author       = {Le Cuong},
  year         = {2026},
  howpublished = {\url{https://github.com/lecuong2512/Holistic-Embodied-Flow}},
  note         = {Open-weight models and benchmarks available at \url{https://huggingface.co/lecuong25}}
}
```
