# Holistic Embodied Flow (`HEF`) — Architectural & Experimental Specification

## 1. Problem Formulation & Scope Separation

`Holistic Embodied Flow (HEF)` is an independent research framework targeting Q1/Q2 computer graphics and embodied AI venues (*Engineering Applications of Artificial Intelligence*, *Computers & Graphics*, *The Visual Computer*). All modules, checkpoints, and naming use `HEF` / `HolisticFlowDiT` / `EmbodiedDirectorSLM` with **zero legacy version-number suffixes**.

**Boundary with Main Companion Application (`MIRAI`):**
- **Research Repository (`Holistic-Embodied-Flow`):** Houses the full reproducible training pipeline, clip-locked `Train/Val/Test/OOD` splits, 6-variant ablation suite, baseline evaluators (`MIRAI-Base`, `EMAGE`, `NVIDIA SOMA`), open-license VRM User Study renderer, **and** the multi-teacher distilled **Embodied Director LLM/SLM ladder (`Qwen4-35B-A3B` + `Gemma-4-31B-it` Teachers $\rightarrow$ `Qwen3.5-9B / 4B / 2B / 0.8B` & `Gemma-4-E4B-it` Students)** replacing prompt engineering.
- **Main Application (`MIRAI`):** Does **not** load the local Director SLM (preserving strict local VRAM budget alongside STT/TTS/Vision); it consumes only the exported lightweight `.onnx` `HolisticFlowDiT` weights + direct `61D` facial bone/mesh driver + fluid $C^2$/SDF retargeting runtime.

---

## 2. Coupled Multimodal Architecture (`381D` State Space at `30 Hz`)

For each causal streaming window of $W = 32$ future frames ($1.067\text{ s}$, stride $S = 16$ frames) given $P = 16$ past frames:

- **Inputs:**
  1. Past holistic state $\mathbf{X}_{\text{past}} \in \mathbb{R}^{B \times 16 \times 381}$
  2. Causal audio prosody & formant features $\mathbf{C}_{\text{aud}} \in \mathbb{R}^{B \times 32 \times 32}$ (Log-Mel, RMS energy, onset derivative, $F_0$, 5-vowel posterior, `is_listening` mask)
  3. Semantic-spatial conditioning $\mathbf{C}_{\text{sem}} \in \mathbb{R}^{B \times 32 \times 32}$ emitted either by **Embodied Director SLM** (promptless) or **Structured LLM Plan** (intent ID, body-normalized left/right wrist & elbow zones, palm-normal targets, continuous valence, arousal, gaze target)
- **Outputs ($\hat{\mathbf{X}} = [\hat{\mathbf{Y}}_{\text{body}}, \hat{\mathbf{Y}}_{\text{face}}] \in \mathbb{R}^{B \times 32 \times 381}$):**
  1. **Canonical Base Skeleton + 30 Fingers ($\hat{\mathbf{Y}}_{\text{body}} \in \mathbb{R}^{B \times 32 \times 320}$):** `52` canonical bones $\times 6\text{D}$ continuous $\mathrm{SO}(3)$ (`312D`) + planar root velocity $(\Delta x, \Delta y, \Delta z, \Delta \psi)$ (`4D`) + bilateral heel/toe contact logits (`4D`).
  2. **Direct Facial Micro-Meshes + Facial Bones ($\hat{\mathbf{Y}}_{\text{face}} \in \mathbb{R}^{B \times 32 \times 61}$):** `52D` anatomical ARKit/FACS muscle blendshapes + `9D` direct Euler/axis-angle rotations $(\text{rad})$ for `Jaw (3D)`, `LeftEye (3D)`, and `RightEye (3D)` bones.

---

## 3. Loss Functions Addressing Stiffness & Half-Closed Eyelid Artifacts

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RF}} + \lambda_{\text{FK}}\mathcal{L}_{\text{FK}} + \lambda_{\text{dyn}}\mathcal{L}_{\text{vel+acc}} + \lambda_{\text{palm}}\mathcal{L}_{\text{palm}} + \lambda_{\text{foot}}\mathcal{L}_{\text{foot}} + \lambda_{\text{face}}\mathcal{L}_{\text{face}} + \lambda_{\text{lid}}\mathcal{L}_{\text{lid}}$$

1. **Rectified Flow Velocity Matching ($\mathcal{L}_{\text{RF}}$) + 2-Step Consistency Distillation:** Eliminates static keyframe pose-holding by integrating continuous velocity trajectories with proximal-to-distal joint phase lag.
2. **Differentiable 52-Bone FK + Velocity/Acceleration Matching ($\mathcal{L}_{\text{FK}} + \mathcal{L}_{\text{vel+acc}}$):** Supervises 3D joint positions, smooth tangential velocities, and second-order accelerations across spine, shoulders, elbows, wrists, and 30 finger joints.
3. **Anatomical Inward Palm-Normal Loss ($\mathcal{L}_{\text{palm}}$):** Supervises world-space palm normals on self-contact gestures (hair-tuck, cheek touch, chest clasp, akimbo) to prevent outward wrist flips.
4. **Bimodal Eyelid Aperture Barrier ($\mathcal{L}_{\text{lid}}$):** Separates open-eye Duchenne cheek lift (`cheekSquintL/R`) from full-closure eyelid arches (`eyeHappyArchL/R`, `eyeBlinkL/R`):
   $$\mathcal{L}_{\text{lid}} = \frac{1}{BT}\sum_{b,t}\sum_{s\in\{L,R\}} \hat{a}_{\text{close},s}^{(b,t)}\bigl(1 - \hat{a}_{\text{close},s}^{(b,t)}\bigr)\cdot \mathbb{I}\!\left(|\dot{\hat{a}}_{\text{close},s}^{(b,t)}| < \tau_{\text{blink}}\right)$$
   preventing eyelids from lingering in the `[0.10, 0.88]` half-closed uncanny valley during smiles while preserving crisp `< 90 ms` natural blinks and intentional full closed-eye laugh bursts.

---

## 4. Multi-Teacher Distilled Embodied Director LLM/SLM (`EmbodiedDirector`)

- **Frontier Open-Weight Teacher Ensemble (Colab High-VRAM GPU, Apache 2.0 Un-Gated):**
  - **`Qwen/Qwen4-35B-A3B`** (hybrid Gated-DeltaNet + Sparse-Attention MoE, `35B` total / `3.8B` active) and **`google/gemma-4-31B-it`** (or **`Qwen/Qwen3.8-27B`**) perform deep pragmatic & affective subtext reasoning (irony, bashfulness, turn-taking cadence, asymmetric gesture phrasing) before emitting candidate `HEF-DSL` trajectories.
  - **Kinematic & Eyelid Rejection Sampling:** Candidate plans are audited deterministically (enforcing inward palm normals on self-contact, open-eye sparkle vs. full closed-eye laugh bifurcation, left/right arm phase asymmetry, and silent lips while listening) to construct gold SFT targets and hard-negative DPO pairs.
- **Modern Cross-Family Student Scaling Ladder:**
  - **Primary High-Nuance Students:** **`Qwen/Qwen3.5-9B`**, **`Qwen/Qwen3.5-4B`**, and **`google/gemma-4-E4B-it`** (cross-family architectural validation).
  - **Edge Scaling Baselines:** **`Qwen/Qwen3.5-2B`** and **`Qwen/Qwen3.5-0.8B`** (quantifying sub-billion vs. mid-scale Pareto trade-offs on multi-turn subtext & OOD styles).
- **Training Stages:**
  1. **Stage 1 (Reasoning-Stripped Distillation SFT):** Distills Teacher reasoning outcomes directly into zero-prompt `[USER] <utterance> [SPEAKER] <reply> [DUR] <sec> -> HEF-DSL` without runtime `<think>` token latency.
  2. **Stage 2 (Kinematic-Preference DPO):** Aligns Students on `(chosen, rejected)` pairs to eliminate static pose holds, outward wrist flips, and uncanny half-closed eyes.
- **Evaluation:** Benchmarked against Zero-Shot Prompted Frontier LLMs (`1,400+` prompt tokens) and undistilled SFT across Schema Validity (%), Subtext-Gesture F1, Diversity, Token Cost, and Latency (`ms/turn`).

---

## 5. Clip-Locked Dataset Split & 6-Variant Ablation Protocol

- **Clip-Level `split_manifest.json` (`seed = 2026`):**
  - Partitioned strictly by `source_clip_id` **prior** to temporal windowing (`0%` frame overlap across splits, verified by SHA-256 clip hashes):
    - `OOD_Test`: Held-out unseen speaker(s) + unseen expressive styles + unseen open-license VRM avatars (`OpenVRM-Petite`, `MIRAI.vrm`, `OpenVRM-LayeredCoat`).
    - Remaining clips stratified by source & intent into **`80% Train` / `10% Val` / `10% InDomain_Test`**.
- **6 Flag-Controlled Ablations (`--ablation`):**
  - `A0 (HEF-Full)`: Coupled Body–Face 2-Step FlowDiT + $\mathcal{L}_{\text{FK+Palm+Lid}}$ + Per-Avatar Runtime SDF + $C^2$ Biomechanical/Muscle Filter + Director SLM.
  - `A1 (w/o Body–Face Coupling)`: Separate Body FlowDiT (`320D`) and Face FlowDiT (`61D`) trained independently.
  - `A2 (w/o Geometric & Eyelid Losses)`: Remove $\mathcal{L}_{\text{FK}}$, $\mathcal{L}_{\text{palm}}$, and $\mathcal{L}_{\text{lid}}$.
  - `A3 (RVQ/MLP-PPO Baseline)`: Discrete RVQ / 156-DoF MLP-PPO architecture from Paper 1 trained on the identical `split_manifest.json`.
  - `A4 (Raw Network Output)`: Disable $C^2$ Hermite/muscle filter and per-avatar runtime SDF clearance.
  - `A5 (Prompted LLM vs. Fine-Tuned Director SLM)`: Compare prompted LLM conditioning vs. promptless `EmbodiedDirectorSLM` conditioning driving identical `A0` `HolisticFlowDiT`.
