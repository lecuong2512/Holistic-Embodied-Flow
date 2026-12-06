# Holistic Embodied Flow & Embodied Director SLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, reproducible Q1/Q2 research repository (`Holistic-Embodied-Flow`) that jointly generates fluid 30Hz full-body + 30-finger motion (`320D`) and direct anatomical facial micro-mesh + eye/jaw bone kinematics (`61D`) via a 2-Step Rectified Flow Transformer (`HolisticFlowDiT`) paired with a promptless fine-tuned `EmbodiedDirectorSLM`, evaluated on a zero-leakage clip-locked `Train/Val/Test/OOD` split across 6 ablations and 3 SOTA baselines on open-license VRM avatars, with a lightweight ONNX-only runtime handoff back to the main `MIRAI` companion app.

**Architecture:** Multimodal causal conditioning (`16` past holistic frames + `32` audio prosody/formant frames + `32` semantic-spatial intent frames emitted either by the fine-tuned `EmbodiedDirectorSLM` in the research repo or structured Cloud LLM output in the main `MIRAI` app) drives a shared AdaLN-Zero + RoPE `HolisticFlowDiT` backbone distilled to `2` ODE steps. Geometric Forward Kinematics ($\mathcal{L}_{\text{FK}}$), inward palm-normal supervision ($\mathcal{L}_{\text{palm}}$), and a Bimodal Eyelid Aperture Barrier ($\mathcal{L}_{\text{lid}}$) eliminate static pose stiffness, wrist flips, and uncanny half-closed smile eyes at the source, followed by toggleable per-avatar runtime mesh/capsule SDF clearance and $C^2$ muscle/biomechanical filtering.

**Tech Stack:** Python 3.11, PyTorch 2.x (AMP bf16/fp16), HuggingFace Transformers + SafeTensors (Frontier Open-Weight Teachers: `Qwen/Qwen4-35B-A3B` & `google/gemma-4-31B-it` / `Qwen/Qwen3.8-27B`; Distilled Cross-Family Students: `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`, and scaling baselines `Qwen/Qwen3.5-2B` / `0.8B` via QLoRA SFT + Kinematic DPO), ONNX / ONNX Runtime (CPU, CUDA, WebAssembly SIMD), NumPy/SciPy, Trimesh (VRM mesh SDF & penetration audit), Pytest, TypeScript / Three.js / `@pixiv/three-vrm` (lightweight web runtime handoff).

**Spec:** `docs/specs/holistic-embodied-flow-spec.md`

## Global Constraints

- **Naming Rule:** Strictly zero legacy version-number suffixes in repository name (`Holistic-Embodied-Flow`), package name (`hef`), model names (`HolisticFlowDiT`, `EmbodiedDirectorSLM`), or exported ONNX files (`holistic_embodied_flow.onnx`).
- **Zero Data Leakage Rule:** `Train (80%) / Val (10%) / InDomain_Test (10%)` + `OOD_Test (Unseen Speaker & Unseen Style)` MUST be partitioned at the `source_clip_id` level (`seed = 2026`, `manifests/split_manifest.json`) **before** any sliding-window extraction. `Train ∩ Val = Train ∩ Test = Train ∩ OOD = ∅` is enforced by automated unit tests.
- **SLM/LLM Director Isolation Rule:** The distilled `EmbodiedDirector` models (`Qwen4-35B-A3B` / `Gemma-4-31B-it` Teachers and `Qwen3.5-9B / 4B / 2B / 0.8B` + `Gemma-4-E4B-it` Students) live and run **exclusively** inside `Holistic-Embodied-Flow` for research experiments and Q1/Q2 benchmarking; they MUST NOT be bundled or loaded into the main `MIRAI` application (`Ai_Aigent_3D_2`).
- **Direct Facial Bone & Mesh Rule:** Zero lookup into static emotion preset tables (`CALIBRATED_UE_EXPR_OVERRIDES` / monolithic `Fcl_ALL_Joy`). The `61D` face head directly controls `52` anatomical FACS/ARKit micro-mesh channels + `9D` `Jaw/LeftEye/RightEye` bone rotations with strict separation of open-eye Duchenne cheek lift (`cheekSquint`) vs. closed-eye lid arch (`eyeHappyArch`).
- **Open-License Avatar Rule:** All paper benchmark tables, penetration metrics, rendered comparison grids, and blind A/B User Study videos in `Holistic-Embodied-Flow` MUST use open-license / self-owned VRM avatars (`MIRAI.vrm` + CC0 open VRoid avatars) with zero commercial game assets.

---

## File Structure Map

### A. Standalone Research Repository (`D:\Projects\DATN\Holistic-Embodied-Flow`)
- `configs/hef_base.yaml` — Master hyperparameters for `381D` state space, `HolisticFlowDiT`, loss weights ($\lambda_{\text{FK}}, \lambda_{\text{palm}}, \lambda_{\text{lid}}$), and `seed: 2026`.
- `configs/ablations.yaml` — Exact CLI flag definitions for `A0 (HEF-Full)`, `A1 (w/o Coupling)`, `A2 (w/o Geom+Lid Loss)`, `A3 (RVQ/MLP Baseline)`, `A4 (Raw w/o C2+SDF)`, `A5 (Prompted LLM vs Director SLM)`.
- `src/hef/schema.py` — Canonical `52`-bone definition, `52` FACS/ARKit micro-mesh channels, `9D` facial bone channels (`Jaw`, `LeftEye`, `RightEye`), `SO(3)` 6D conversions, and `HEFPlan` dataclasses.
- `src/hef/data/clip_splitter.py` — Deterministic clip-level stratified splitter (`80/10/10 + OOD_Test`), SHA-256 manifest writer (`manifests/split_manifest.json`), and zero-leakage auditor.
- `src/hef/data/corpus_builder.py` — Multi-source adapter (`BEAT2/EMAGE`, `NVIDIA SOMA`, `ZeroEGGS/100STYLE`, `VMD/Conversational`) normalizing clips into `30 Hz` `381D` `.npz` shards strictly per split.
- `src/hef/models/fk_and_losses.py` — Differentiable batched 52-bone Forward Kinematics, velocity/acceleration/jerk loss, inward palm-normal loss, foot-skate loss, and Bimodal Eyelid Aperture Barrier loss ($\mathcal{L}_{\text{lid}}$).
- `src/hef/models/holistic_flow_dit.py` — Coupled & Decoupled (`A1`) AdaLN-Zero + RoPE `HolisticFlowDiT` + 2-Step Rectified Flow Consistency Distillation + ONNX exporter.
- `src/hef/models/rvq_mlp_baseline.py` — Paper 1 discrete RVQ / 156-DoF MLP-PPO baseline (`A3`) adapted to train/evaluate on the identical `split_manifest.json`.
- `src/hef/director_slm/dsl_grammar.py` — Compact promptless `HEF-DSL` serializer, parser, GBNF grammar, and physical constraint validator.
- `src/hef/director_slm/teacher_distill.py` — Runs `Qwen/Qwen4-35B-A3B` & `google/gemma-4-31B-it` (or `Qwen/Qwen3.8-27B`) on Colab high-VRAM GPU with subtext `<think>` reasoning + physics/eyelid rejection sampling to synthesize gold `Train` distillation targets (strictly on `Train` split only — zero `Val/Test/OOD` contamination!).
- `src/hef/director_slm/sft_dpo_dataset.py` — Builds split-aligned reasoning-stripped SFT & Kinematic-Preference DPO pairs (`chosen` vs `rejected` static-hold / flipped-wrist / half-lid plans).
- `src/hef/director_slm/train_director_lora.py` — Self-contained `PeftCompatibleLoRALinear` QLoRA SFT + DPO trainer supporting cross-family 2026 Students (`Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B`) with VRAM/latency Pareto profiler.
- `src/hef/retarget/avatar_sdf_and_ik.py` — Open-VRM surface envelope scanner, closed-form 2-bone analytical Arm/Inward-Palm IK, $C^2$ 5-tier biomechanical spring-cascade, and direct `52-mesh + 9-bone` VRM driver (`--post raw | c2_sdf`).
- `src/hef/eval/metrics_suite.py` — Unified international metrics (`MPJPE`, `Joint MAE`, `Jerk`, `Foot Skate`, `Mesh Penetration % & mm`, `FGD`, `BC`, `Diversity`, `Face 3D MAE`, `LVD`, `AV-Sync`, `Uncanny Half-Lid %`, `Expression Jitter`, `RTF/Latency`).
- `src/hef/eval/run_benchmarks.py` — Runs `HEF (A0..A5)`, `MIRAI-Base`, `EMAGE`, and `NVIDIA SOMA` across `InDomain_Test` & `OOD_Test` and exports CSV/JSON/LaTeX tables.
- `src/hef/eval/render_open_vrm_study.py` — Renders 7-view QA & blind A/B User Study `.mp4` videos on 3 open-license VRM avatars (`MIRAI.vrm`, `OpenVRM-Petite`, `OpenVRM-LayeredOutfit`).
- `notebooks/hef_colab_train_and_ablate.ipynb` — End-to-end Colab GPU runner with real-time VRAM/RAM & validation telemetry reporting.
- `tests/test_schema_and_losses.py`, `tests/test_zero_leakage_split.py`, `tests/test_holistic_flow_dit.py`, `tests/test_director_slm.py`, `tests/test_metrics_and_sdf.py` — Automated pytest suite.

### B. Lightweight Handoff Files in Main `MIRAI` Project (`D:\Projects\DATN\Ai_Aigent_3D_2` — Task 8 Only, NO SLM!)
- `apps/web/public/motor/holistic_embodied_flow.onnx` & `holistic_embodied_flow_manifest.json`
- `apps/web/src/motor/mornye156dof/miraiFlowWorker.ts` & `miraiFlowOnnxRuntime.ts` — Consumes `381D` (`320D` body + `61D` anatomical face mesh/bones).
- `apps/web/src/motor/mornye156dof/facialPolicyRuntime.ts` & `apps/web/src/motor/universalRig/facialMapper.ts` — Direct `52-mesh + 9-bone` application + Bimodal Eyelid Guard (fixes half-closed eyes on both `Mornye` and `MIRAI.vrm`).
- `apps/web/src/components/VRMViewer.tsx` — Couples live `HolisticFlowDiT` stream with 2-Bone Arm/Palm IK + Outfit SDF (fixes body stiffness while keeping Cloud LLM JSON input).

---

### Task 1: Canonical `381D` Holistic Schema, Differentiable 52-Bone FK & Bimodal Eyelid Barrier Loss

**Files:**
- Create: `src/hef/__init__.py`
- Create: `src/hef/schema.py`
- Create: `src/hef/models/__init__.py`
- Create: `src/hef/models/fk_and_losses.py`
- Test: `tests/test_schema_and_losses.py`

**Interfaces:**
- Consumes: Raw PyTorch tensors `state_381d: torch.Tensor` of shape `[B, T, 381]`.
- Produces:
  - `BODY_DIM = 320`, `FACE_MESH_DIM = 52`, `FACE_BONE_DIM = 9`, `HOLISTIC_DIM = 381`
  - `CANONICAL_52_BONES: tuple[str, ...]`, `ARKIT_52_CHANNELS: tuple[str, ...]`, `FACIAL_9D_BONE_CHANNELS: tuple[str, ...]`
  - `rot6d_to_matrix(r6d: torch.Tensor) -> torch.Tensor` (`[..., 6] -> [..., 3, 3]`)
  - `BatchedCanonicalFK52.forward(rot6d_52: torch.Tensor, root_pos: torch.Tensor) -> dict[str, torch.Tensor]` (`positions: [B, T, 52, 3]`, `left_palm_normal: [B, T, 3]`, `right_palm_normal: [B, T, 3]`)
  - `compute_holistic_geometric_losses(pred: torch.Tensor, target: torch.Tensor, contact_mask: torch.Tensor, fk: BatchedCanonicalFK52, enable_geom: bool = True) -> dict[str, torch.Tensor]`

- [ ] **Step 1: Write the failing unit tests for `381D` schema, FK palm normals, and Bimodal Eyelid Barrier loss**

```python
# tests/test_schema_and_losses.py
import torch
from hef.schema import (
    HOLISTIC_DIM,
    BODY_DIM,
    FACE_MESH_DIM,
    FACE_BONE_DIM,
    CANONICAL_52_BONES,
    ARKIT_52_CHANNELS,
    FACIAL_9D_BONE_CHANNELS,
    EYE_CLOSURE_INDICES,
)
from hef.models.fk_and_losses import (
    BatchedCanonicalFK52,
    bimodal_eyelid_barrier_loss,
    compute_holistic_geometric_losses,
)


def test_holistic_381d_dimensions_and_channel_disjointness():
    assert BODY_DIM == 320
    assert FACE_MESH_DIM == 52
    assert FACE_BONE_DIM == 9
    assert HOLISTIC_DIM == 381
    assert len(CANONICAL_52_BONES) == 52
    assert len(ARKIT_52_CHANNELS) == 52
    assert len(FACIAL_9D_BONE_CHANNELS) == 9


def test_bimodal_eyelid_loss_penalizes_static_half_closed_eyes_not_fast_blinks():
    # Static half-closed eye (0.55 across all 16 frames -> uncanny "mắt nhắm hở"!)
    static_half = torch.full((2, 16, 52), 0.0)
    for idx in EYE_CLOSURE_INDICES:
        static_half[:, :, idx] = 0.55

    # Clean open eye (0.02) and clean full closed-eye laugh arch (0.98)
    clean_open = torch.full((2, 16, 52), 0.02)
    clean_closed = torch.zeros((2, 16, 52))
    for idx in EYE_CLOSURE_INDICES:
        clean_closed[:, :, idx] = 0.98

    # Fast natural blink (0 -> 0.5 -> 1.0 -> 0.5 -> 0 at high velocity |da/dt| >= 0.35/frame)
    fast_blink = torch.zeros((2, 16, 52))
    blink_curve = torch.tensor([0.0, 0.0, 0.48, 0.98, 0.48, 0.0] + [0.0] * 10)
    for idx in EYE_CLOSURE_INDICES:
        fast_blink[:, :, idx] = blink_curve

    loss_half = bimodal_eyelid_barrier_loss(static_half, fps=30.0)
    loss_open = bimodal_eyelid_barrier_loss(clean_open, fps=30.0)
    loss_closed = bimodal_eyelid_barrier_loss(clean_closed, fps=30.0)
    loss_blink = bimodal_eyelid_barrier_loss(fast_blink, fps=30.0)

    assert loss_half.item() > 0.15
    assert loss_open.item() < 0.025
    assert loss_closed.item() < 0.025
    assert loss_blink.item() < loss_half.item() * 0.2


def test_fk52_and_holistic_losses_differentiable():
    fk = BatchedCanonicalFK52()
    pred = torch.randn(2, 12, HOLISTIC_DIM, requires_grad=True)
    targ = torch.randn(2, 12, HOLISTIC_DIM)
    mask = torch.ones(2, 12, 2)
    losses = compute_holistic_geometric_losses(pred, targ, mask, fk, enable_geom=True)
    losses["total_geom"].backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `pytest tests/test_schema_and_losses.py -v`
Expected: `ModuleNotFoundError: No module named 'hef'`

- [ ] **Step 3: Implement `src/hef/schema.py` and `src/hef/models/fk_and_losses.py`**

Implement exact `52` canonical bones, `52` FACS/ARKit micro-meshes (explicitly separating `cheekSquintLeft/Right` open-eye Duchenne lift from `eyeBlinkLeft/Right` & `eyeHappyArchLeft/Right` full lid closure), `9D` `Jaw/LeftEye/RightEye` bone channels, Gram-Schmidt `rot6d_to_matrix`, `BatchedCanonicalFK52` with analytical palm normals, and `bimodal_eyelid_barrier_loss` + `compute_holistic_geometric_losses`.

- [ ] **Step 4: Run pytest to verify all Task 1 tests pass**

Run: `PYTHONPATH=src pytest tests/test_schema_and_losses.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit Task 1**

```bash
git add src/hef tests/test_schema_and_losses.py
git commit -m "feat(schema): add 381D holistic body-face schema, 52-bone FK, and bimodal eyelid barrier loss"
```

---

### Task 2: Clip-Locked `Train / Val / InDomain_Test / OOD_Test` Splitter (`split_manifest.json`) & `381D` Multi-Corpus Unifier

**Files:**
- Create: `src/hef/data/__init__.py`
- Create: `src/hef/data/clip_splitter.py`
- Create: `src/hef/data/corpus_builder.py`
- Create: `configs/hef_base.yaml`
- Test: `tests/test_zero_leakage_split.py`

**Interfaces:**
- Consumes: List of `ClipRecord(clip_id: str, source: str, speaker_id: str, style_tag: str, intent_tag: str, num_frames: int, sha256: str, raw_path: str)`.
- Produces:
  - `build_locked_split_manifest(records: list[ClipRecord], seed: int = 2026, ood_speakers: set[str], ood_styles: set[str]) -> dict`
  - `verify_zero_clip_and_frame_leakage(manifest: dict, windows_by_split: dict[str, list[tuple[str, int, int]]]) -> None` (raises `AssertionError` on any clip or frame overlap!)
  - `manifests/split_manifest.json`

- [ ] **Step 1: Write failing zero-leakage tests (`tests/test_zero_leakage_split.py`)**

```python
# tests/test_zero_leakage_split.py
import pytest
from hef.data.clip_splitter import (
    ClipRecord,
    build_locked_split_manifest,
    slice_windows_strictly_within_splits,
    verify_zero_clip_and_frame_leakage,
)


def test_clip_locked_80_10_10_and_ood_split_has_zero_leakage():
    clips = []
    for i in range(60):
        spk = "spk_ood" if i < 4 else f"spk_{i % 5}"
        sty = "style_ood_tease" if 4 <= i < 8 else f"style_{i % 3}"
        clips.append(
            ClipRecord(
                clip_id=f"clip_{i:03d}",
                source="beat2" if i % 2 == 0 else "zeroeggs",
                speaker_id=spk,
                style_tag=sty,
                intent_tag=f"intent_{i % 4}",
                num_frames=180,
                sha256=f"hash_{i:03d}",
                raw_path=f"dummy/{i:03d}.npz",
            )
        )
    manifest = build_locked_split_manifest(
        clips,
        seed=2026,
        ood_speakers={"spk_ood"},
        ood_styles={"style_ood_tease"},
    )
    assert len(manifest["splits"]["OOD_Test"]) == 8
    in_dom_total = (
        len(manifest["splits"]["Train"])
        + len(manifest["splits"]["Val"])
        + len(manifest["splits"]["InDomain_Test"])
    )
    assert in_dom_total == 52

    windows = slice_windows_strictly_within_splits(manifest, window_len=48, stride=16)
    verify_zero_clip_and_frame_leakage(manifest, windows)

    # Inject deliberate frame leak -> verifier MUST catch and raise ValueError!
    leaked_clip = manifest["splits"]["Train"][0]["clip_id"]
    windows["Val"].append((leaked_clip, 0, 48))
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_zero_clip_and_frame_leakage(manifest, windows)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `PYTHONPATH=src pytest tests/test_zero_leakage_split.py -v`
Expected: `ModuleNotFoundError: No module named 'hef.data.clip_splitter'`

- [ ] **Step 3: Implement `clip_splitter.py`, `corpus_builder.py`, and `configs/hef_base.yaml`**

Implement deterministic stratified clip splitting (`80% Train / 10% Val / 10% InDomain_Test` + `OOD_Test` held out first), SHA-256 clip verification, post-split window slicing (`[16 past + 32 future = 48 frames]`), and `corpus_builder.py` normalizing `BEAT2/EMAGE`, `SOMA`, `ZeroEGGS/100STYLE`, and conversational clips into `381D` `.npz` split archives.

- [ ] **Step 4: Run pytest to verify zero-leakage tests pass**

Run: `PYTHONPATH=src pytest tests/test_zero_leakage_split.py -v`
Expected: `1 passed`

- [ ] **Step 5: Commit Task 2**

```bash
git add configs/hef_base.yaml src/hef/data tests/test_zero_leakage_split.py
git commit -m "feat(data): add clip-locked 80/10/10 + OOD splitter and zero-leakage verifier"
```

---

### Task 3: Coupled `HolisticFlowDiT` (`381D`), 2-Step Rectified Flow Distillation & Ablations `A0..A3`

**Files:**
- Create: `src/hef/models/holistic_flow_dit.py`
- Create: `src/hef/models/rvq_mlp_baseline.py`
- Create: `src/hef/train_flow.py`
- Create: `configs/ablations.yaml`
- Test: `tests/test_holistic_flow_dit.py`

**Interfaces:**
- Consumes:
  - `x_noisy: [B, 32, 381]`, `tau: [B]`, `x_past: [B, 16, 381]`, `audio_cond: [B, 32, 32]`, `sem_cond: [B, 32, 32]`, `intent_id: [B]`
  - CLI flags `--ablation A0|A1|A2|A3`, `--coupled 1|0`, `--geom_loss 1|0`, `--steps 2`
- Produces:
  - `HolisticFlowDiT` (`coupled=True` shared cross-modal attention for `A0/A2/A4`; `coupled=False` twin disjoint towers `BodyFlowDiT(320D) + FaceFlowDiT(61D)` for `A1`!)
  - `distill_two_step_consistency(teacher, student, loader)`
  - `export_holistic_flow_onnx(model, out_path="exports/holistic_embodied_flow.onnx")`

- [ ] **Step 1: Write failing tests for coupled vs. decoupled (`A1`) forward pass, 2-step ODE integration, and ONNX parity (`tests/test_holistic_flow_dit.py`)**

```python
# tests/test_holistic_flow_dit.py
import torch
from hef.models.holistic_flow_dit import HolisticFlowDiT, sample_rectified_flow_ode


def test_coupled_vs_decoupled_ablation_modes_and_2step_sampling():
    B = 2
    x_past = torch.randn(B, 16, 381)
    aud = torch.randn(B, 32, 32)
    sem = torch.randn(B, 32, 32)
    intent = torch.tensor([5, 11], dtype=torch.long)

    m_coupled = HolisticFlowDiT(d_model=256, depth=4, n_heads=4, coupled=True)
    m_disjoint = HolisticFlowDiT(d_model=256, depth=4, n_heads=4, coupled=False)

    out_c = sample_rectified_flow_ode(m_coupled, x_past, aud, sem, intent, steps=2)
    out_d = sample_rectified_flow_ode(m_disjoint, x_past, aud, sem, intent, steps=2)

    assert out_c.shape == (B, 32, 381)
    assert out_d.shape == (B, 32, 381)
    assert torch.isfinite(out_c).all() and torch.isfinite(out_d).all()
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `PYTHONPATH=src pytest tests/test_holistic_flow_dit.py -v`
Expected: `ModuleNotFoundError: No module named 'hef.models.holistic_flow_dit'`

- [ ] **Step 3: Implement `holistic_flow_dit.py`, `rvq_mlp_baseline.py`, `train_flow.py`, and `configs/ablations.yaml`**

Implement RoPE + AdaLN-Zero causal DiT with explicit `coupled: bool` switch (`A0` vs `A1`), geometric/eyelid loss switch (`A2`), `RVQMlpBaseline` (`A3` matching Paper 1's architecture on the `381D` split), 2-step consistency distillation, continuous VRAM/RAM telemetry logger, and clean opset-17 ONNX export.

- [ ] **Step 4: Run pytest to verify Task 3 tests pass**

Run: `PYTHONPATH=src pytest tests/test_holistic_flow_dit.py -v`
Expected: `1 passed`

- [ ] **Step 5: Commit Task 3**

```bash
git add configs/ablations.yaml src/hef/models/holistic_flow_dit.py src/hef/models/rvq_mlp_baseline.py src/hef/train_flow.py tests/test_holistic_flow_dit.py
git commit -m "feat(models): add coupled/decoupled HolisticFlowDiT, 2-step distillation, and RVQ/MLP baseline"
```

---

### Task 4: Multi-Teacher Knowledge Distillation (`Qwen4-35B-A3B` / `Gemma-4-31B-it`) -> Cross-Family `EmbodiedDirector` (`Qwen3.5-9B / 4B / 2B / 0.8B` & `Gemma-4-E4B-it` QLoRA SFT + DPO — Research Repo Only)

**Files:**
- Create: `src/hef/director_slm/__init__.py`
- Create: `src/hef/director_slm/dsl_grammar.py`
- Create: `src/hef/director_slm/teacher_distill.py`
- Create: `src/hef/director_slm/sft_dpo_dataset.py`
- Create: `src/hef/director_slm/train_director_lora.py`
- Test: `tests/test_director_slm.py`

**Interfaces:**
- Consumes:
  - High-capacity Teacher models on Colab GPU: `Qwen/Qwen4-35B-A3B` (or `Qwen/Qwen4-35B-A3B-FP8`) and `google/gemma-4-31B-it` / `Qwen/Qwen3.8-27B` generating subtext-aware trajectories on `Train` split clips only.
  - Turn dialogue context `(user_text: str, speaker_text: str, duration_sec: float)` with **zero** verbose system prompt (`<= 20` control prefix tokens) at Student inference time.
- Produces:
  - Compact `HEF-DSL` output serialized/parsed losslessly into `sem_cond: np.ndarray [T, 32]` + `intent_ids: np.ndarray [T]`
  - `PeftCompatibleLoRALinear` QLoRA SFT + Kinematic-DPO trainer across the 2026 Student scaling ladder: `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-2B`, and `Qwen/Qwen3.5-0.8B`
  - Scaling & Distillation Pareto Benchmark (`Ablation A5`): **Prompted Frontier LLM (`~1,420` prompt tokens)** vs. **Undistilled SFT** vs. **Teacher-Distilled + Kinematic-DPO Students (`0.8B` -> `2B` -> `4B` -> `9B` & `Gemma-4-E4B`)**.

- [ ] **Step 1: Write failing tests for `HEF-DSL` roundtrip compilation, physical inward-palm enforcement, and DPO preference margin (`tests/test_director_slm.py`)**

```python
# tests/test_director_slm.py
import numpy as np
from hef.director_slm.dsl_grammar import (
    HefBeatDirective,
    HefTurnPlan,
    serialize_hef_dsl,
    parse_hef_dsl,
    compile_hef_plan_to_sem_cond_30hz,
)
from hef.director_slm.sft_dpo_dataset import build_kinematic_dpo_pair


def test_hef_dsl_roundtrip_and_30hz_sem_conditioning():
    plan = HefTurnPlan(
        mood="shy_affectionate",
        energy=0.74,
        beats=[
            HefBeatDirective(
                speaker="ai",
                dur_sec=2.2,
                l_zone="temple_hair_tuck",
                l_palm="inward_body",
                r_zone="hip_akimbo",
                r_palm="inward_body",
                valence=0.62,
                arousal=0.58,
                lid_mode="open_sparkle",
                gaze_yaw_deg=-4.0,
                gaze_pitch_deg=2.0,
            )
        ],
    )
    dsl = serialize_hef_dsl(plan)
    parsed = parse_hef_dsl(dsl)
    assert parsed.beats[0].l_palm == "inward_body"
    assert parsed.beats[0].lid_mode == "open_sparkle"

    sem_30hz = compile_hef_plan_to_sem_cond_30hz(parsed, fps=30)
    assert sem_30hz.shape == (66, 32)
    assert np.isfinite(sem_30hz).all()


def test_kinematic_dpo_pair_penalizes_flipped_palm_and_half_lid():
    chosen, rejected = build_kinematic_dpo_pair(
        user_text="Hôm nay trông cậu dễ thương lắm!",
        reply_text="Ơ kìa, cậu khen bất ngờ làm tớ ngại quá đi!",
    )
    p_chosen = parse_hef_dsl(chosen)
    p_rej = parse_hef_dsl(rejected)
    assert p_chosen.beats[0].l_palm == "inward_body"
    assert p_chosen.beats[0].lid_mode != "uncanny_half"
    assert p_rej.beats[0].l_palm == "outward_flipped" or p_rej.beats[0].lid_mode == "uncanny_half"
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `PYTHONPATH=src pytest tests/test_director_slm.py -v`
Expected: `ModuleNotFoundError: No module named 'hef.director_slm.dsl_grammar'`

- [ ] **Step 3: Implement `dsl_grammar.py`, `teacher_distill.py`, `sft_dpo_dataset.py`, and `train_director_lora.py`**

Implement lossless `HEF-DSL` grammar, continuous `compile_hef_plan_to_sem_cond_30hz`, `teacher_distill.py` (`Qwen4-35B-A3B` / `Gemma-4-31B-it` CoT subtext analysis + kinematic/eyelid rejection sampling strictly on `Train` split), reasoning-stripped SFT + Kinematic-Preference DPO dataset builder, and multi-scale QLoRA SFT + DPO trainer (`Qwen3.5-9B / 4B / 2B / 0.8B` & `Gemma-4-E4B-it`).

- [ ] **Step 4: Run pytest to verify Task 4 tests pass**

Run: `PYTHONPATH=src pytest tests/test_director_slm.py -v`
Expected: `2 passed`

- [ ] **Step 5: Commit Task 4**

```bash
git add src/hef/director_slm tests/test_director_slm.py
git commit -m "feat(director): add Qwen4/Gemma4 teacher distillation and Qwen3.5/Gemma4 student SFT+DPO trainer"
```

---

### Task 5: Per-Avatar Runtime Mesh SDF Retargeter, $C^2$ Biomechanical Cascade & International Evaluation Suite (`A0..A5` + Baselines)

**Files:**
- Create: `src/hef/retarget/__init__.py`
- Create: `src/hef/retarget/avatar_sdf_and_ik.py`
- Create: `src/hef/eval/__init__.py`
- Create: `src/hef/eval/metrics_suite.py`
- Create: `src/hef/eval/run_benchmarks.py`
- Test: `tests/test_metrics_and_sdf.py`

**Interfaces:**
- Consumes: Raw or post-processed `[T, 381]` holistic predictions, ground-truth `[T, 381]` test sequences, and open-VRM avatar mesh envelopes.
- Produces:
  - `apply_avatar_sdf_and_c2_filter(seq_381d: np.ndarray, avatar_env: AvatarSurfaceEnvelope, mode: Literal["raw", "c2_sdf"]) -> np.ndarray` (`Ablation A4` vs `A0`)
  - `evaluate_prediction_batch(...) -> BenchmarkMetricsReport` computing all 15 international metrics (`MPJPE_cm`, `JointMAE_deg`, `Jerk_ms3`, `FootSkate_cms`, `PenetrationRate_pct`, `PenetrationDepth_mm`, `FGD`, `BeatAlign_BC`, `Diversity`, `Face3DMAE_mm`, `LVD`, `AVSync_corr`, `UncannyHalfLid_pct`, `ExprJitter`, `Latency_ms`, `RTF`).

- [ ] **Step 1: Write failing tests for SDF penetration elimination, $C^2$ jerk reduction, and `UncannyHalfLid_pct` metric (`tests/test_metrics_and_sdf.py`)**

```python
# tests/test_metrics_and_sdf.py
import numpy as np
from hef.retarget.avatar_sdf_and_ik import (
    AvatarSurfaceEnvelope,
    apply_avatar_sdf_and_c2_filter,
)
from hef.eval.metrics_suite import evaluate_sequence_metrics


def test_c2_sdf_filter_reduces_jerk_penetration_and_half_lid_rate():
    rng = np.random.default_rng(2026)
    raw = rng.normal(0.0, 0.12, size=(90, 381)).astype(np.float32)
    # Inject uncanny half-closed lid (0.55) into raw output
    raw[:, 320 + 14] = 0.55
    raw[:, 320 + 15] = 0.55
    gt = np.zeros((90, 381), dtype=np.float32)

    env = AvatarSurfaceEnvelope.default_open_vrm_layered()
    filtered = apply_avatar_sdf_and_c2_filter(raw, env, mode="c2_sdf")

    m_raw = evaluate_sequence_metrics(raw, gt, env, fps=30.0)
    m_flt = evaluate_sequence_metrics(filtered, gt, env, fps=30.0)

    assert m_flt["Jerk_ms3"] < m_raw["Jerk_ms3"] * 0.55
    assert m_flt["PenetrationRate_pct"] <= m_raw["PenetrationRate_pct"]
    assert m_flt["UncannyHalfLid_pct"] < 2.0
    assert m_raw["UncannyHalfLid_pct"] > 80.0
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `PYTHONPATH=src pytest tests/test_metrics_and_sdf.py -v`
Expected: `ModuleNotFoundError: No module named 'hef.retarget.avatar_sdf_and_ik'`

- [ ] **Step 3: Implement `avatar_sdf_and_ik.py`, `metrics_suite.py`, and `run_benchmarks.py`**

Implement closed-form ellipsoid/capsule-mesh SDF wrist & fingertip clearance, 2-bone analytical inward-palm IK, 5-tier critically-damped $C^2$ cascade, bimodal eyelid muscle filter, and complete unified evaluator for `HEF (A0..A5)`, `MIRAI-Base`, `EMAGE`, and `NVIDIA SOMA` exporting Markdown, CSV, JSON, and booktabs LaTeX tables.

- [ ] **Step 4: Run pytest to verify Task 5 tests pass**

Run: `PYTHONPATH=src pytest tests/test_metrics_and_sdf.py -v`
Expected: `1 passed`

- [ ] **Step 5: Commit Task 5**

```bash
git add src/hef/retarget src/hef/eval tests/test_metrics_and_sdf.py
git commit -m "feat(eval): add per-avatar SDF+C2 filter and Q1/Q2 international benchmark suite"
```

---

### Task 6: Reproducible Colab GPU Training, 6-Ablation Execution & Live VRAM/RAM Telemetry

**Files:**
- Create: `notebooks/hef_colab_train_and_ablate.ipynb`
- Create: `src/hef/eval/render_open_vrm_study.py`

**Interfaces:**
- Consumes: `manifests/split_manifest.json`, `configs/hef_base.yaml`, `configs/ablations.yaml`.
- Produces:
  - Trained checkpoints + exported `.onnx` models for `A0 (HEF-Full)`, `A1..A4`, and LoRA adapters for `EmbodiedDirectorSLM-0.6B` & `1.7B` (`A5`)
  - Complete `InDomain_Test` & `OOD_Test` benchmark tables (`exports/benchmark_indomain.csv`, `exports/benchmark_ood.csv`, `exports/ablation_table.tex`)
  - 7-View Open-VRM (`MIRAI.vrm` + Open CC0 VRoid Avatars) QA videos & blind A/B User Study video pairs.

- [ ] **Step 1: Author self-contained Colab GPU orchestration notebook (`notebooks/hef_colab_train_and_ablate.ipynb`) & Open-VRM multi-angle renderer (`render_open_vrm_study.py`)**
- [ ] **Step 2: Execute full training & 6-ablation matrix on Colab GPU while reporting epoch loss, validation metrics, GPU VRAM (MB), and System RAM (GB)**
- [ ] **Step 3: Verify `verify_zero_clip_and_frame_leakage` passes on the full compiled Colab corpus and audit all generated metric tables & 7-view Open-VRM videos**
- [ ] **Step 4: Commit manifests, exported configs, benchmark tables, and ONNX metadata to `Holistic-Embodied-Flow`**

---

### Task 7: Lightweight ONNX & Direct Facial Bone/Mesh Handoff to Main `MIRAI` App (Zero Local SLM!)

**Files (in `D:\Projects\DATN\Ai_Aigent_3D_2`):**
- Modify: `apps/web/src/motor/mornye156dof/facialPolicyRuntime.ts`
- Modify: `apps/web/src/motor/universalRig/facialMapper.ts`
- Modify: `apps/web/src/motor/mornye156dof/miraiFlowWorker.ts`
- Modify: `apps/web/src/motor/mornye156dof/miraiFlowOnnxRuntime.ts`
- Modify: `apps/web/src/motor/mornye156dof/unifiedGlbPhysicsSolver.ts`
- Modify: `apps/web/src/components/VRMViewer.tsx`
- Test: `apps/web/src/__tests__/miraiFlowOnnxRuntime.test.ts`

**Interfaces:**
- Consumes: Exported lightweight `holistic_embodied_flow.onnx` (`381D`: `320D` Body+30F + `61D` Direct Facial Mesh & Eye/Jaw Bones) + Cloud LLM `MiraiLlmEmbodiedControlPlan` (**NO local SLM loaded in `MIRAI`!**).
- Produces:
  - Direct `52-mesh + 9-bone` facial articulation on `Mornye` (`Step Forward`, `Plush Dream`) and `MIRAI.vrm` (`Fcl_BRW_*`, `Fcl_EYE_Fun`, `Fcl_MTH_*`, `J_Adj_L/R_FaceEye`) with **0% uncanny half-closed eyes** (`E_Smile_L/R = 0` on open smiles; crisp natural `E_Close` blinking unlocked!).
  - Coupled live `HolisticFlowDiT` trajectory + 5-tier biomechanical spring-cascade + swan-neck wrist follow-through (`0.85` wrist swing authority), eliminating static pose-hold stiffness across multi-minute conversations.

- [ ] **Step 1: Add unit test asserting open-eye smile keeps `E_Smile_L == 0 && E_Smile_R == 0` while driving `C_Up_Face`, `M_Smile_L/R`, `B_Happy`, and `LeftEye/RightEye` bones**
- [ ] **Step 2: Wire `holistic_embodied_flow.onnx` (`381D`), direct facial bone/mesh driver, and coupled Flow + IK trajectory into `Ai_Aigent_3D_2/apps/web`**
- [ ] **Step 3: Run `npx vitest run` and `npm run build` (`0` errors) and record multi-view close-up + 6-direction QA video confirming fluid motion and bright, glitch-free smiling eyes**
