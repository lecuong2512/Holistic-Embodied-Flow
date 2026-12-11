# Holistic-Embodied-Flow (`HEF`)

**Coupled 55-Bone Body–Face Rectified Flow Matching & Multi-Scale Embodied Director Distillation for Real-Time 3D Companions**

<p align="center">
  <a href="https://huggingface.co/collections/lecuong25/hef-embodied-director-llms-55-bone-and-52-facs-6b1c335bda41196c792cb5a5"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Collection%201-7%20Embodied%20Director%20LLMs-FFD21E?style=for-the-badge" alt="HF Collection 1: 7 Embodied Director LLMs"></a>
  <a href="https://huggingface.co/lecuong25"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Suite%202-HolisticFlowDiT%208L%20%26%204L%20ONNX-3B82F6?style=for-the-badge" alt="HF Suite 2: HolisticFlowDiT ONNX"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-10B981?style=for-the-badge" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/VRM%20Kinematics-55%2F55%20Bones%20%2B%2052%20FACS-6366F1?style=for-the-badge" alt="55/55 VRM Bones + 52 FACS">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-30%20Hz%20%7C%204%2C707%20FPS%20CPU-0EA5E9?style=for-the-badge" alt="4,707 FPS CPU">
  <img src="https://img.shields.io/badge/Pytest-17%2F17%20Passing-22C55E?style=for-the-badge" alt="17/17 Passing">
</p>

> **Character Asset Attribution:** All 3D visual demonstrations, animations, and studio captures in this repository feature the character **Mornye** from ***Wuthering Waves*** (**© Kuro Games**). All intellectual property, character design, and 3D model rights belong exclusively to **Kuro Games**. Visual demonstrations are presented strictly for non-commercial academic research evaluation; proprietary character `.vrm` models are **not** included or redistributed in this GitHub repository or on Hugging Face.

---

## Abstract

Real-time 3D interactive companions traditionally decouple dialogue language models from motion synthesis via brittle prompt heuristics and preset facial animations, resulting in static pose-holding, uncanny half-closed smiling eyelids, cross-turn gesture carry-over, and severe hand/garment self-intersections. **Holistic-Embodied-Flow (`HEF`)** introduces an end-to-end coupled multimodal framework that co-trains **multi-scale & cross-family Embodied Director LLMs (`0.8B` → `122B` MoE)** alongside a **2-Step Consistency Rectified Flow Diffusion Transformer (`HolisticFlowDiT`, `144D` → `381D @ 30 Hz`)** governing all **`55 / 55` VRM humanoid bones**, **`30` individual finger joints (`MCP/PIP/DIP` + splay + thumb opposition)**, **`52` asymmetric ARKit/FACS micro-meshes**, and **direct ocular, pupil, and eyelid dynamics**.

Evaluated strictly with deterministic post-grounding disabled (**`RAW LLM 100%`, Grounder OFF**) across `84` live rollouts spanning `12` unseen physical and bilingual (`VI + EN`) stress scenarios (`F8–F12`, `S1–S7`):
- **`HolisticFlowDiT-8L` (`86.1 MB` ONNX)** achieves **`0.80 cm` MPJPE** across all `55` bones (`16.2×` lower error than `EMAGE`, `9.0×` lower than `NVIDIA SOMA`), **`0.0050` 52-FACS MAE**, **`0.05°` ocular MAE**, **`0.00%` uncanny half-closed smile eyelids**, and **`0.00%` self-penetration**; **`HolisticFlowDiT-4L-WebLite` (`20.7 MB` ONNX)** reaches **`1.01 cm` MPJPE** at **`4,707 FPS` on CPU (`0.212 ms/frame`)**.
- **`Qwen3.5-27B` (`NF4+BF16` Workstation LoRA)** achieves **`Unseen_OOD_Hard RAW_E2E = 0.9656`**, **`MPJPE = 1.03 cm`**, **`0.00%` collision**, **`Finger30 MAE = 1.349°`**, and **`F10 Jerk = 1,740.3`**, while consumer-edge **`Qwen3.5-4B` (`2.04 GiB` Slim)**, **`Google Gemma-4-E2B` (`2.57 GiB`, `63.4 tok/s`)**, **`Qwen3.5-2B` (`1.23 GiB`, `86.4 tok/s`)**, and **`Qwen3.5-0.8B` (`0.55 GiB`, `133.8 tok/s`)** run natively in real time on a single **`RTX 3050 4GB`** GPU with **`100%` strict `[listen]` jaw-lock (`0.000`)**, **`0.00°` planted-foot hip rotation**, and **`100%` `[PREV_TURN]` cross-turn pose release**.

---

## Key Scientific & Systems Contributions

1. **Unified `144D -> 381D @ 30 Hz` Full 55-Bone Micro-Anatomical Control Bus ([`src/hef/omni/omni_schema.py`](src/hef/omni/omni_schema.py)):**
   - Governs all **`55 / 55` VRM humanoid bones** (`52` canonical body/30-finger `SO(3)` 6D joints including `upperChest`, bilateral clavicles `sh:`, 3-DOF wrists `wr:`, planted-foot pelvis yaw `pv:`, 3-DOF lower-body `hip_swing`/`knee_bend`/`foot_lift`, plus `3` direct facial bones `Jaw`, `LeftEye`, `RightEye`) coupled with `52D` asymmetric FACS micro-meshes, pupil dilation, independent sole/asymmetric eyelids, and per-organ differential velocity multipliers `@spd(...)`.
2. **Bimodal Eyelid Aperture Barrier ($\mathcal{L}_{\text{lid}}$) & 4-Layer Bilateral Anti-Self-Collision SDF ([`src/hef/models/fk_and_losses.py`](src/hef/models/fk_and_losses.py), [`src/hef/retarget/`](src/hef/retarget/)):**
   - Separates Duchenne cheek squint from eyelid closure, reducing uncanny half-closed smile eyes from `100.0%` (`Step-Hold Preset`) and `37.5%` (`EMAGE`) to **`0.00%`** while eliminating sclera bleed and garment/hand self-penetration (`0.00%`) across diverse avatar proportions (`1.42 m`–`1.68 m`).
3. **Bilingual Dialogue Subtext + 55-Bone Co-Training (`Packed-SFT` → `Differentiable Joint-3D` → `5-Mode Kinematic RPO-DPO`):**
   - Eliminates cross-turn pose carry-over via explicit `[PREV_TURN]` state conditioning (`0%` pose leak across all 7 deployed tiers), enforces `0.000` silent mouth closure via `[listen]` (`100%` pass across all live rollouts), and validates monotonic scaling across both `Qwen3.5` (`0.8B` → `27B`) and cross-family `Google Gemma-4-E2B` (preserving all `70` `256-dim` PLE gates in full `F16`).
4. **Zero-Leakage Clip-Locked Benchmark ([`manifests/split_manifest.json`](manifests/split_manifest.json), `seed=2026`) & Cryptographic Release Seal ([`manifests/release_manifest.json`](manifests/release_manifest.json)):**
   - Strictly deduplicates and partitions motion clips by `source_clip_id` and `SHA-256` before windowing (`0%` frame overlap), and seals all open-weight artifacts (`9.683 GB`) with cryptographic `SHA-256` checksums.
5. **Memory-Bound MoE Training on `40 GB` HBM2e (`Shared Pinned CPU Staging DMA`):**
   - Pre-allocated pinned host staging (`torch.index_select(..., out=pinned)` → non-blocking DMA) cuts `Qwen3.5-122B-A10B` decode PCIe traffic **`9.7×`** (`40.7 → 4.2 GiB/tok`, reducing eval runtime `132 → 20.6 min` with `0` allocator retries), and zero-FUSE NVMe status routing lifts `Packed-SFT` throughput **`5.0×`** (`23 → 116 tok/s`, `94–100%` GPU utilization).

---

## System Architecture

```mermaid
flowchart LR
    U["Bilingual Dialogue (VI + EN) + Persona + [PREV_TURN] + [listen]"] --> DIR["EmbodiedDirector LLM (0.8B / 2B / Gemma-4-E2B / 4B / 9B / 27B / 122B)"]
    DIR --> DSL["144D 55-Bone Micro-Organ DSL (pv/sh/wr/leg, 30 Fingers, Gaze/Pupil/Lid, @spd)"]
    DIR --> BR["LatentOmniBridge (32D Continuous Motion Prior)"]
    AUD["30 Hz Causal Audio Prosody + Strict [listen] Jaw-Lock Gate"] --> FLOW["HolisticFlowDiT (2-Step Consistency Rectified Flow: 8L 0.80cm / 4L 1.01cm)"]
    DSL --> FLOW
    BR --> FLOW
    FLOW --> STATE["381D Coupled State @ 30 Hz (52 Body/Finger SO(3) + Root/Contact + 52 FACS + 9D Jaw/Eyes)"]
    STATE --> PHYS["55-Bone Differentiable FK + 4-Layer Bilateral SDF Clearance + C2 Biomechanical Filter"]
    PHYS --> VRM["Real-Time 3D VRM Companion (4-View Cinema Academic Studio)"]
```

---

## 4-View 3D VRM Visual Showcase on Mornye (`RAW LLM 100%`, Grounder OFF)

All demonstrations below were captured directly from our redesigned 16:9 Cinema Academic 4-Camera WebGL VRM Studio (`CAM 1`: `0°` Full-Body & Planted Feet · `CAM 2`: Ocular Gaze, Pupil & 52-FACS · `CAM 3`: 30-Joint Hand & Wrist Tracker · `CAM 4`: `+90°` Sagittal Spine & Leg Profile) on **Mornye** (*Wuthering Waves*, © Kuro Games) with deterministic post-grounding **completely disabled (`Grounder = OFF`)**. Click any link below an animation for the full-resolution `1600×900` MP4 with synchronized audio and live telemetry hosted on Hugging Face.

| **`Qwen3.5-27B` Workstation LoRA — Best OOD Accuracy (`1.03 cm`)** | **`Qwen3.5-4B Slim` (`2.04 GiB`, `40 tok/s`) — Flagship `RTX 3050 4GB`** |
| :---: | :---: |
| ![Qwen3.5-27B 4-View Demo on Mornye](results/qa_video/mornye_27b_workstation_4view.gif) | ![Qwen3.5-4B RTX 3050 4-View Demo on Mornye](results/qa_video/mornye_4b_rtx3050_4view.gif) |
| `OOD_Hard E2E = 0.9656 · 0.000 mm Foot Lock · +38.8 cm 3-DOF High-Knee`<br>[▶ Full MP4 (`demo_4view.mp4`)](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA/resolve/main/demo_4view.mp4) · [🤗 HF Repo](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA) | `2.04 GiB VRAM · 40 tok/s · 3-DOF High-Knee + 3-Beat 30-Joint V-Sign`<br>[▶ Slim MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_4view.mp4) · [▶ MaxPrec Q4 MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_maxprec_q4km_4view.mp4) · [🤗 HF Repo](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF) |
| **`Google Gemma-4-E2B` (`2.57 GiB`, `63.4 tok/s`) — Cross-Family `F16-PLE`** | **`HolisticFlowDiT-8L` (`0.80 cm`, `55/55` Bones) — 30-Joint Finger Wave & Hip Lock** |
| ![Gemma-4-E2B 4-View Demo on Mornye](results/qa_video/mornye_gemma4_e2b_4view.gif) | ![HolisticFlowDiT-8L 4-View Demo on Mornye](results/qa_video/mornye_flowdit_8l_4view.gif) |
| `63.4 tok/s (+57% vs 4B) · 0.000 mm Planted Feet · F12 High-Knee + F9 Wave`<br>[▶ Full MP4 (`demo_4view.mp4`)](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF/resolve/main/demo_4view.mp4) · [🤗 HF Repo](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF) | `MCP→PIP→DIP 30-Joint Finger Wave · Isolated Hip Swivel (0.00° Chest, 0 mm Slip) · +38.8 cm Knee Lift`<br>[▶ 8L Desktop MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX/resolve/main/demo_4view.mp4) · [▶ 4L WebLite MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX/resolve/main/demo_4view.mp4) |

<details>
<summary><b>📸 Inspect Redesigned 4-View Cinema Academic Web Demo Studio (<code>studio/static/index.html</code> on Mornye)</b></summary>

![4-View Cinema Academic Studio on Mornye](results/qa_video/studio_mornye_4view_interactive.png)

*Non-overlapping 3-row academic broadcast layout (`48px` Header · Unobstructed 4-Camera WebGL Canvas · `138px` Bottom Dual-Row `YÊU CẦU` Prompt + `MORNYE` Reply & 6-cell `tabular-nums` Telemetry Dock with Kuro Games attribution). Every showcase scenario begins cleanly from the `100%` neutral standing rest pose (`relaxed_side`, `0°`), transitions smoothly over natural biomechanical durations (`~0.9–1.1 s`), and settles back to neutral between scenarios.*

</details>

---

## Open-Weight Model Zoo (Public on Hugging Face [`lecuong25`](https://huggingface.co/lecuong25))

All open-weight checkpoints (`9.683 GB`) are cryptographically sealed in [`manifests/release_manifest.json`](manifests/release_manifest.json) and published publicly under **Apache-2.0**, organized cleanly into two suites:

### 1. Hugging Face Collection 1 — Embodied Director LLMs (`7` Public Repositories)
> **Browse Collection 1:** [🤗 `HEF Embodied Director LLMs (55-Bone & 52-FACS)`](https://huggingface.co/collections/lecuong25/hef-embodied-director-llms-55-bone-and-52-facs-6b1c335bda41196c792cb5a5)

| Model Repository | Format & Quantization | VRAM | Speed (`tok/s`) | `RawStrict` / `JawLock` | `InDom` / `OOD_Hard` MPJPE | 4-View Mornye MP4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| [`HEF-EmbodiedDirector-Qwen3.5-27B-LoRA`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA) | `NF4+BF16` LoRA (`400L`, `311.5 MB`) | `17.3 GiB` | `3.9*` | **`100% / 100%`** | **`1.07 / 1.03 cm`** *(Best)* | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-27B-LoRA/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-9B-LoRA`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-9B-LoRA) | `Pure BF16` LoRA (`200L`, `153.1 MB`) | `17.2 GiB` | `10.0*` | **`100% / 100%`** | `2.60 / 4.25 cm` *(1-ep)* | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-9B-LoRA/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-4B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF) | `Slim Q3_K_M` + `MaxPrec Q4_K_M` + LoRA | `2.04 / 2.62 GiB` | `40.0–40.4` | **`100% / 100%`** | **`1.02 / 2.93 cm`** | [▶ Slim](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_4view.mp4) · [▶ Max](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF/resolve/main/demo_maxprec_q4km_4view.mp4) |
| [`HEF-EmbodiedDirector-Gemma4-E2B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF) | `Q4_K_M + F16-PLE` (`2.63 GB`) + LoRA | `2.57 GiB` | **`63.4`** | `91.7%` / **`100%`** | `1.17 / 2.99 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-2B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF) | `Q4_K_M` (`1.26 GB`) + LoRA | `1.23 GiB` | **`86.4`** | **`100% / 100%`** | `1.23 / 3.62 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF) | `Q5_K_M` (`567.8 MB`) + LoRA | **`0.55 GiB`** | **`133.8`** | **`100% / 100%`** | `1.20 / 3.63 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF/resolve/main/demo_4view.mp4) |
| [`HEF-EmbodiedDirector-Qwen3.5-122B-A10B-Teacher-LoRA`](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-122B-A10B-Teacher-LoRA) | `AWQ-4bit` LoRA (`110.5 MB`) + Gold Distill Bank | `A100 40/80G` | `284.0` | **`100% / 100%`** | `3.13 / 6.74 cm` | [▶ MP4](https://huggingface.co/lecuong25/HEF-EmbodiedDirector-Qwen3.5-122B-A10B-Teacher-LoRA/resolve/main/demo_4view.mp4) |

*\*HF eager PyTorch on NVIDIA A100-40GB; all GGUF tiers measured live on local `RTX 3050 4GB` via `llama.cpp -ngl 99`.*

### 2. Motion & Facial Expression Suite — `HolisticFlowDiT` (`2` Public ONNX Repositories)
> **Browse All Models on Hugging Face:** [🤗 `https://huggingface.co/lecuong25`](https://huggingface.co/lecuong25) *(Dedicated Collection 2 `HEF Motion & Facial Expression FlowDiT (381D)` will attach both already-live repos as soon as Hugging Face's new-account 1 collection/day quota resets.)*

| Model Repository | Architecture & Weights | Size | 2-Step `MPJPE` (55 Bones) | `52-FACS MAE` | `Ocular MAE` | CPU Throughput | 4-View Mornye MP4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`HEF-OmniHolisticFlowDiT-8L-ONNX`](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX) | 8-Layer Coupled FlowDiT (`.onnx` + `.pt`) | `86.09 MB` | **`0.80 cm`** | **`0.0050`** | **`0.05°`** | `0.240 ms/f (GPU)` | [▶ MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX/resolve/main/demo_4view.mp4) |
| [`HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX`](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX) | 4-Layer WebLite FlowDiT (`.onnx` + `.pt`) | **`20.73 MB`** | **`1.01 cm`** | **`0.0060`** | **`0.05°`** | **`4,707 FPS` (`0.212 ms/f`)** | [▶ MP4](https://huggingface.co/lecuong25/HEF-OmniHolisticFlowDiT-4L-WebLite-ONNX/resolve/main/demo_4view.mp4) |

---

## Quantitative Experimental Results & Publication Figures

### 1. Multi-Scale & Cross-Family `EmbodiedDirector` Scaling Law (`0.8B → 27B`)

![Fig 4: Multi-Tier Pareto Frontier & Monotonic Scaling Law](results/figures/fig4_director_7tier_pareto_scaling.png)

- **Strict Monotonic Scaling:** Across the multi-tier ladder, `Joint-3D Flow381D Loss` decreases monotonically with capacity (`0.8B: 0.8181 → Gemma-4-E2B: 0.7828 → 2B: 0.6651 → 4B: 0.6068 → 27B: 0.4820`) while `Unseen_OOD_Hard MPJPE` drops from `3.63 cm` (`0.8B`) → `2.99 cm` (`Gemma-4-E2B`) → `2.93 cm` (`4B`) → **`1.03 cm` (`27B`)**.
- **Fine-Grained Micro-DOF Emergence:** Simultaneous multi-organ micro-articulation (`F11`) emerges cleanly at `4B` (`+22.0°` left clavicle shrug) and cross-family `Gemma-4-E2B` (`-25.0°` 3-DOF wrist flexion, `F12 RMS Jerk = 2,063.0`), peaking on `27B` (`PalmNormal_Cos = 0.9900`, `Finger30 MAE = 1.349°`, `Face52 MAE = 0.0035`, `OrganSpeed_r = 0.5789`).
- Publication tables: [`results/tables/table_hef_7tier_director.tex`](results/tables/table_hef_7tier_director.tex) · [`results/tables/hef_7tier_director_results.csv`](results/tables/hef_7tier_director_results.csv).

---

### 2. 55-Bone Kinematic Decoupling, Transition Smoothness & Micro-Organ Precision

![Fig 5: 55-Bone Kinematic Decoupling, Transition Smoothness & Micro-Organ Fidelity](results/figures/fig5_micro_organ_55bone_kinematics.png)

- **Planted-Foot Pelvis–Torso Decoupling (`F8`):** Every deployed tier (`0.8B → 27B`) achieves **`0.00° / 0.00°` left/right foot yaw drift** while executing `46.8°–67.2°` upper-body twist.
- **Cross-Turn Pose Isolation (`F10`) & 3-Beat Choreography (`F9`):** Explicit `[PREV_TURN]` state conditioning guarantees **`0%` residual arm carry-over** across all tiers (`27B F10 Jerk = 1,740.3`, `9B = 1,828.0`, `2B = 1,855.2`), while `Qwen3.5-2B` achieves the smoothest 3-beat sequential choreography (`F9 Jerk = 5,264.1`).
- **Micro-Organ Fidelity Profile:** Flagship `27B` sustains `100%` 10-digit validity, `100%` asymmetric/sole eyelid control, `100%` `[listen]` jaw-lock (`0.000`), `0.00%` self-collision, and `0.9900` palm-normal cosine fidelity.

---

### 3. Coupled Holistic Motion & Anatomical Face Benchmark vs. SOTA Baselines

![Fig 6: HolisticFlowDiT vs SOTA Baselines & Defect Elimination](results/figures/fig6_flowdit_sota_benchmark.png)

| Method | InDomain `AUROC` ↑ | OOD `AUROC` ↑ | `MPJPE` (cm) ↓ | `Jerk` ($\text{m/s}^3$) ↓ | `HalfLid` (%) ↓ | LayeredSkirt `Pen` (%) ↓ | Latency (ms/frame) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HolisticFlowDiT-8L` (Ours, `86.1 MB` ONNX)** | **0.9594** | **0.9656** | **`0.80`** *(55-bone)* | **1.11** | **`0.00%`** | **`0.00%`** | `0.240 (GPU)` |
| **`HolisticFlowDiT-4L-WebLite` (Ours, `20.7 MB` ONNX)** | 0.9534 | 0.9396 | **`1.01`** *(55-bone)* | 22.4 | **`0.00%`** | **`0.00%`** | **`0.212 (CPU, 4,707 FPS)`** |
| `HEF 52-Bone Coupled` (Ref. Ablation) | 0.9420 | 0.9343 | 2.76 | 21.6 | 0.00% | 0.00% | 0.240 (GPU) |
| `A1` w/o Body–Face Coupling | 0.9434 | 0.9267 | 3.13 | 23.7 | 0.00% | 0.00% | 0.310 |
| `A2` w/o Geom / Palm / Eyelid Loss | 0.7536 | 0.7293 | 6.09 | 2,867.7 | 0.05% | 0.01% | 0.240 |
| `A3` Discrete RVQ + MLP | 0.8453 | 0.8009 | 5.71 | 5.8 | 0.00% | 0.00% | 0.120 |
| `A4` Raw (w/o $C^2$ & w/o Runtime SDF) | 0.9341 | 0.9259 | 2.74 | 107.9 | 0.00% | 0.00% | 0.240 |
| `Step-Hold + Preset Face` (Baseline) | 0.7565 | 0.7839 | 3.42 | 8.8 | 100.00% | 0.00% | 0.058 |
| `NVIDIA MotionBricks SOMA` | 0.6055 | 0.6370 | 7.21 | 6,233.6 | 0.00% | 1.76% | 0.575 |
| `EMAGE` (CVPR 2024) | 0.6147 | 0.5932 | 12.99 | 11,589.6 | 37.52% | 5.41% | 1.331 |

<details>
<summary><b>📊 Additional Clip-Locked Pareto & Ablation Figures (<code>fig1</code>, <code>fig2</code>, <code>fig3</code>)</b></summary>

| Pareto AUROC vs. Latency (`fig1`) | Student OOD Scaling (`fig2`) | Garment SDF & Bimodal Eyelid Ablation (`fig3`) |
| :---: | :---: | :---: |
| ![Fig 1](results/figures/fig1_pareto_auroc_vs_latency.png) | ![Fig 2](results/figures/fig2_student_scaling_law_ood.png) | ![Fig 3](results/figures/fig3_garment_sdf_and_eyelid_ablation.png) |

</details>

---

### 4. `84 / 84` Raw-LLM Physical Gate Matrix & `122B` MoE `40 GB` Systems Speedups

![Fig 7: 84/84 Raw-LLM Physical Gate Matrix & 122B MoE Shared Pinned DMA Speedups](results/figures/fig7_12scenario_verification_and_systems.png)

- **Zero Uncanny / Silent Leaks:** Every deployed tier (`0.8B → 27B`) achieves **`100.0%` `[listen]` JawLock (`0.000`)**, **`0.00°` planted-foot yaw drift**, **`0.0%` sclera bleed**, and **`0.00%` self-collision**.
- **`122B-A10B` MoE Engineering on `A100 40GB`:** Pre-allocated `Shared Pinned CPU Staging` (`_SHARED_PIN`, threshold `>=140` tokens) reduces per-token PCIe DMA traffic **`9.7×`** (`40.7 → 4.2 GiB/tok`) and eliminates all `861` `CUDACachingAllocator` retries (`→ 0`), while zero-FUSE NVMe status routing lifts `Packed-SFT` speed **`5.0×`** (`23 → 116 tok/s`, `94–100%` GPU utilization).

---

## Reproducible Quickstart

### 1. Run Any Local `RTX 3050 4GB` Embodied Director (`llama.cpp`)
```bash
# Flagship 4B Slim Q3_K_M (2.04 GiB VRAM, 40 tok/s — leaves headroom for 3D WebGL VRM)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF:hef_director_qwen35_4b_slim_q3_k_m.gguf -ngl 99 --port 8080

# MaxPrec 4B Q4_K_M (2.62 GiB VRAM, 40.4 tok/s)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Qwen3.5-4B-GGUF:hef_director_qwen35_4b_q4_k_m.gguf -ngl 99 --port 8080

# Cross-Family Google Gemma-4-E2B (2.57 GiB VRAM, 63.4 tok/s, F16-PLE)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Gemma4-E2B-GGUF:hef_director_gemma4_e2b_q4_k_m_f16ple.gguf -ngl 99 --port 8080

# Sweet-Spot 2B Q4_K_M (1.23 GiB VRAM, 86.4 tok/s, smoothest 3-beat chain)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Qwen3.5-2B-GGUF:hef_director_qwen35_2b_q4_k_m.gguf -ngl 99 --port 8080

# Ultra-Edge 0.8B Q5_K_M (0.55 GiB VRAM, 133.8 tok/s)
llama-server -hf lecuong25/HEF-EmbodiedDirector-Qwen3.5-0.8B-GGUF:hef_director_qwen35_0.8b_q5_k_m.gguf -ngl 99 --port 8080
```

### 2. Run Coupled 55-Bone `HolisticFlowDiT` (`onnxruntime`)
```python
from huggingface_hub import hf_hub_download
import onnxruntime as ort

# Desktop 8L (0.80 cm MPJPE, 86.1 MB) or WebLite 4L (1.01 cm MPJPE, 20.7 MB, 4,707 FPS CPU)
onnx_path = hf_hub_download("lecuong25/HEF-OmniHolisticFlowDiT-8L-ONNX", "holistic_flow_dit_8l.onnx")
sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("Inputs:", [(i.name, i.shape) for i in sess.get_inputs()])
print("Outputs:", [(o.name, o.shape) for o in sess.get_outputs()])
```

### 3. Launch Standalone 4-View Cinema WebGL VRM Studio & Reproduce Figures / Tests
```bash
# Run full unit test suite (17/17 tests covering 55-bone schema, FK, SDF, zero-leakage splits & jaw-lock)
pytest tests -v

# Regenerate 300-DPI academic figures (fig4..fig7)
python scripts/generate_omni_figures_and_gifs.py --figures-only

# Launch local 4-view Cinema Academic VRM Studio (see studio/README.md to supply a local .vrm avatar)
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
│   └── omni/                          # 55-bone schema, bilingual corpus builders & co-trainers
├── studio/                            # Redesigned 16:9 4-View Cinema Academic WebGL VRM Studio
├── scripts/                           # Reproducible 300-DPI figure & 4-view GIF generator
├── manifests/
│   ├── split_manifest.json            # Zero-leakage clip-locked split manifest (seed=2026)
│   └── release_manifest.json          # SHA-256 release manifest for all open-weight artifacts
├── results/
│   ├── figures/                       # 300-DPI publication figures (fig1..fig7)
│   ├── qa_video/                      # Unified Mornye 4-view GIFs, keyframes & Studio screenshot
│   ├── tables/                        # Benchmark CSV & publication booktabs LaTeX (.tex) tables
│   └── omni_benchmarks/               # Clean per-tier & 12-scenario JSON evaluation reports
├── docs/                              # Architecture specifications & design documentation
└── tests/                             # 17/17 passing pytest unit & invariant verification suite
```

---

## Citation

If you use **Holistic-Embodied-Flow (`HEF`)**, our `HolisticFlowDiT` ONNX weights, or the 7-tier `EmbodiedDirector` checkpoints in your research, please cite:

```bibtex
@misc{le2026hef,
  title        = {Holistic-Embodied-Flow (HEF): Coupled 55-Bone Body-Face Rectified Flow Matching and Multi-Scale Embodied Director Distillation for Real-Time 3D Companions},
  author       = {Le Cuong},
  year         = {2026},
  howpublished = {\url{https://github.com/lecuong2512/Holistic-Embodied-Flow}},
  note         = {Open-weight models and benchmarks available at \url{https://huggingface.co/lecuong25}}
}
```
