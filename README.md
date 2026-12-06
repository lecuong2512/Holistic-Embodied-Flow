# Holistic Embodied Flow (`HEF`)

**Coupled Full-Body, Dexterous 30-Finger Hand, and Anatomical Facial Bone–Mesh Rectified Flow Generation with Fine-Tuned Embodied Director SLM & Per-Avatar Runtime SDF Retargeting.**

> Standalone research repository prepared for reproducible Q1/Q2 international journal evaluation (strict clip-locked `Train / Val / Test / OOD` protocol, multi-configuration ablations, SOTA baseline harness, and open-license VRM cross-morphology benchmarks).

---

## Core Research Pillars

1. **Unified `381D` Holistic Representation (`30 Hz` Causal Streaming):**
   - **Body & 30-Finger Canonical Skeleton (`320D`):** `52` canonical joints in continuous orthonormal $\mathrm{SO}(3)$ 6D (`312D`) + planar root velocity & yaw rate (`4D`) + 4-point heel/toe foot contact probabilities (`4D`).
   - **Direct Anatomical Facial Micro-Mesh & Facial Bone Space (`61D`):** `52` FACS/ARKit muscle blendshapes (independent inner/outer brows, open-eye Duchenne cheek lift `cheekSquint`, bimodal eyelid closure, asymmetric lip corners, co-articulated visemes) + `9D` direct 3D rotations of **Jaw (`3D`)**, **LeftEye (`3D`)**, and **RightEye (`3D`)** facial bones — zero reliance on static expression presets.
2. **2-Step Consistency-Distilled Rectified Flow Transformer (`HolisticFlowDiT`):**
   - Generates coupled body, hand, finger, facial mesh, and facial bone velocity fields jointly in `2` ODE steps (`< 4 ms/frame` on CPU/WASM/4GB GPU), trained with differentiable 52-bone Forward Kinematics ($\mathcal{L}_{\text{FK}}$), proximal-to-distal phase-lag continuity, inward palm-normal alignment ($\mathcal{L}_{\text{palm}}$), and a **Bimodal Eyelid Aperture Barrier ($\mathcal{L}_{\text{lid}}$)** that eliminates uncanny half-closed eyelids during smiles.
3. **Multi-Teacher Distilled Embodied Director LLM/SLM (`EmbodiedDirector` — Research Track):**
   - Replaces verbose `~1,400`-token system prompts by distilling frontier open-weight Teachers (**`Qwen/Qwen4-35B-A3B`** MoE & **`google/gemma-4-31B-it`** / **`Qwen/Qwen3.8-27B`** with deep subtext reasoning + physics rejection sampling on high-VRAM Colab GPUs) into modern 2026 cross-family Students (**`Qwen/Qwen3.5-9B`**, **`Qwen/Qwen3.5-4B`**, **`google/gemma-4-E4B-it`**, and edge scaling baselines **`Qwen/Qwen3.5-2B` / `0.8B`**) via QLoRA SFT + Kinematic-Preference DPO.
4. **Universal Per-Avatar Runtime Mesh/Capsule SDF Retargeting:**
   - Decouples base-skeleton neural generation from character-specific garment geometry, resolving arm-to-skirt/coat/head clearance and inward palm contact in closed form across heterogeneous open-license VRM avatars.

---

## Repository Layout

```text
Holistic-Embodied-Flow/
├── configs/                  # Experiment, ablation (A0..A5), and SLM LoRA configs
├── manifests/                # Locked clip-level split_manifest.json (80/10/10 + OOD) & SHA-256 hashes
├── src/hef/
│   ├── data/                 # Multi-corpus canonical 381D unifier & zero-leakage clip splitter
│   ├── models/               # HolisticFlowDiT, 2-step consistency distillation, geometric & eyelid losses
│   ├── director_slm/         # Promptless LoRA SFT + DPO Embodied Director SLM & GBNF parser
│   ├── retarget/             # Per-avatar mesh SDF, 2-bone analytical arm/palm IK & C2 muscle filter
│   └── eval/                 # International metric suite (MPJPE, Jerk, Penetration, LVD, Half-Lid, RTF)
├── notebooks/                # End-to-end reproducible Colab GPU training & ablation notebooks
├── tests/                    # Deterministic unit & zero-leakage verification tests (pytest)
└── docs/
    ├── specs/                # Mathematical & architectural specification
    └── plans/                # Step-by-step TDD implementation & experiment plan
```
