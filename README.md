# Holistic-Embodied-Flow (HEF)

**Morphology-Agnostic Coupled Body–Face Rectified Flow Matching & Multi-Teacher Embodied Director Distillation for Real-Time 3D Companions**

---

## Key Scientific Contributions

1. **Zero-Leakage Clip-Locked Benchmark (`manifests/split_manifest.json`, `seed=2026`):**
   - Strictly partitions `118` real 52-bone `30 Hz` mocap clips (`7,421` windows of `[16 past + 32 future]` frames) by `source_clip_id` and `SHA-256` **before** temporal slicing (`Train: 88`, `Val: 12`, `InDomain_Test: 12`, `OOD_Test: 6` unseen speaker/styles — `0%` frame overlap).
2. **Coupled `381D` `HolisticFlowDiT` with 2-Step Consistency Distillation:**
   - Unifies `320D` canonical 52-bone + 30-finger `SO(3)` 6D kinematics with `61D` direct anatomical facial control (`52D` FACS/ARKit micro-meshes + `9D` `Jaw / LeftEye / RightEye` bone rotations) — **eliminating static emotion presets**.
   - Introduces **Bimodal Eyelid Aperture Barrier Loss ($\mathcal{L}_{\text{lid}}$)** separating Duchenne cheek squint (`cheekSquint`, `lowerLidCurve`) from binary eyelid closure (`eyeBlink`, `eyeHappyArch`), reducing uncanny half-closed smile eyes from `100.0%` (`MIRAI-Base`) and `37.5%` (`EMAGE`) down to **`0.00%`**.
3. **Morphology-Agnostic Surface SDF Clearance & Zero-Lag 5-Tier $C^2$ Cascade:**
   - Decouples canonical skeleton generation from per-avatar garment/skirt/hair volume (`MIRAI_OpenVRM_Base 1.58m`, `OpenVRM_Petite_142 1.42m`, `OpenVRM_LayeredSkirt_168 1.68m`), achieving **`0.00%` skirt penetration** and reducing motion jerk **`5x–12x`** vs. raw neural output.
4. **2026 Frontier Multi-Teacher Distilled `EmbodiedDirector` Scaling Law (`Ablation A5` & Closed-Loop 4-Beat Distillation):**
   - Distills gravity-grounded 4-beat human-restraint choreography from co-trained **`Qwen/Qwen3.8-27B`** (`500/500` `100.0%` kinematically valid 4-beat trajectories) into **`Qwen/Qwen3.5-{0.8B, 2B, 4B}`** and cross-family **`google/gemma-4-E2B-it`** via QLoRA SFT + 5-Mode Kinematic RPO-DPO.
   - Enforces a **4-Layer Bilateral Hand & Forearm Non-Penetration Architecture** (DSL centerline collision guard + differentiable 8x8 arm/finger collision loss + runtime Surface/Capsule SDF clearance), verified end-to-end across `2,829` rendered 3D skeleton frames on 3 distinct rigs (`0.00%` hand collision, `0.00%` listening begging pose, `100.0%` gravity side-hang).

---

## Quantitative Highlights (NVIDIA A100-SXM4-40GB)

### 1. Holistic Motion & Anatomical Face Benchmark (`InDomain_Test` / `OOD_Test`)

| Method | InDomain `HEF-AUROC` $\uparrow$ | OOD `HEF-AUROC` $\uparrow$ | InDomain `MPJPE` (cm) $\downarrow$ | OOD `MPJPE` (cm) $\downarrow$ | `Jerk` ($\text{m/s}^3$) $\downarrow$ | `HalfLid` (%) $\downarrow$ | LayeredSkirt `Pen` (%) $\downarrow$ | Latency (ms/frame) $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_HEF_Full` (Ours, 8L)** | **0.9420** | **0.9343** | 3.77 | **2.76** | 21.6 | **0.00%** | **0.00%** | 0.240 (GPU) / 0.533 (CPU) |
| **`HEF_WebLite_4L` (Ours, 20.7 MB ONNX)** | 0.9402 | 0.9212 | 4.00 | 3.15 | 22.4 | **0.00%** | **0.00%** | **0.212 (CPU, 4,707 FPS)** |
| `A1` w/o Body–Face Coupling | 0.9434 | 0.9267 | 3.74 | 3.13 | 23.7 | 0.00% | 0.00% | 0.310 |
| `A2` w/o Geom / Palm / Eyelid Loss | 0.7536 | 0.7293 | 5.47 | 6.09 | 2867.7 | 0.05% | 0.01% | 0.240 |
| `A3` Discrete RVQ + MLP (Paper 1) | 0.8453 | 0.8009 | 6.68 | 5.71 | 5.8 | 0.00% | 0.00% | 0.120 |
| `A4` Raw (w/o $C^2$ & w/o Runtime SDF) | 0.9341 | 0.9259 | 3.61 | 2.74 | 107.9 | 0.00% | 0.00% | 0.240 |
| `MIRAI-Base` (Step-Hold + Preset Face) | 0.7565 | 0.7839 | 4.54 | 3.42 | 8.8 | 100.00% | 0.00% | 0.058 |
| `EMAGE` (CVPR 2024) | 0.6147 | 0.5932 | 12.17 | 12.99 | 11589.6 | 37.52% | 5.41% | 1.331 |
| `NVIDIA MotionBricks SOMA` | 0.6055 | 0.6370 | 6.76 | 7.21 | 6233.6 | 0.00% | 1.76% | 0.575 |

### 2. Multi-Teacher `EmbodiedDirector` Student Scaling Law (`Ablation A5`)

| Model | Paradigm | InDomain `Director-AUROC` $\uparrow$ | OOD `Director-AUROC` $\uparrow$ | OOD `SubtextTrap` (%) $\uparrow$ | `KinematicPass` (%) $\uparrow$ | Latency (ms/turn) $\downarrow$ |
|---|---|---:|---:|---:|---:|---:|
| `google/gemma-4-31B-it` | Zero-Shot Prompted | 0.3500 | 0.3500 | 0.0% | 100.0% | 3,706.0 |
| `Qwen/Qwen3.8-27B` | Zero-Shot Prompted | 0.5583 | 0.7766 | 96.7% | 93.3% | 2,770.4 |
| `Qwen/Qwen3.5-0.8B` | Distilled + Kinematic-DPO | 0.5512 | 0.3500 | 0.0% | 83.3% | **260.4** |
| `Qwen/Qwen3.5-2B` | Distilled + Kinematic-DPO | **1.0000** | 0.5490 | 36.7% | **100.0%** | 273.2 |
| `google/gemma-4-E4B-it` | Distilled + Kinematic-DPO | 0.7480 | 0.2217 | 0.0% | 83.3% | 575.4 |
| `Qwen/Qwen3.5-4B` | Distilled + Kinematic-DPO | 0.7361 | 0.7333 | **100.0%** | **100.0%** | 390.4 |
| **`Qwen/Qwen3.5-9B`** | **Distilled + Kinematic-DPO** | **0.8667** | **1.0000** | **100.0%** | **100.0%** | 500.3 |

### 3. Closed-Loop 4-Beat Co-Trained Teacher (`Qwen/Qwen3.8-27B`) $\rightarrow$ Multi-Scale & Cross-Family Student Distillation (`results/director_slm_distillation_benchmark.json`)

| Model | Role / Regime | Zero-Shot `Val_PPL` $\downarrow$ | Distilled `InDomain_PPL` $\downarrow$ | Distilled `OOD_PPL` $\downarrow$ | `Director-AUROC` $\uparrow$ | `Schema / Anatomy` (%) $\uparrow$ | `Subtext MacroF1` $\uparrow$ | `DPO_PrefAcc` (%) $\uparrow$ | `NaturalRestraint` (%) | `HandColl` (%) $\downarrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3.8-27B`** | **Co-Trained 4-Beat Teacher** | 2.1140 | **1.2488** | 1.3345 | **1.0000** | **100.0 / 100.0** | **1.0000** | **100.0%** | 72.84% | **0.0%** |
| `Qwen/Qwen3.5-0.8B` | Sub-1B Edge Student (`r=24`) | 2.6798 | 1.3589 | 1.5055 | 0.8500 | **100.0 / 100.0** | 0.6250 | **100.0%** | 73.40% | **0.0%** |
| `Qwen/Qwen3.5-2B` | Real-Time 2B Student (`r=24`) | 2.4992 | 1.3543 | 1.4320 | 0.9232 | **100.0 / 100.0** | 0.8081 | **100.0%** | 75.83% | **0.0%** |
| `google/gemma-4-E2B-it` | Cross-Family Gemma-4 (`r=24`) | 4.3771 | 1.3360 | 1.4111 | **0.9400** | **100.0 / 100.0** | **0.8500** | **100.0%** | 74.56% | **0.0%** |
| **`Qwen/Qwen3.5-4B`** | **Flagship 4B Student (`r=32`)** | 2.2741 | **1.2797** | **1.3240** | **0.9400** | **100.0 / 100.0** | **0.8500** | **100.0%** | **75.09%** | **0.0%** |

- **Anti-Self-Collision Coupled Flow (`artifacts/holistic_embodied_flow.onnx`, `12.034 MB`):** `HolisticFlowDiT 8L` reaches `Composite_HEF_AUROC = 0.9066`, `MPJPE = 3.560 cm`, `FGD = 0.0848`, `PenetrationRate = 0.0%`; distilled 2-Step `WebLite 4L ONNX` reaches **`Composite_HEF_AUROC = 0.9228`**, **`MPJPE = 3.613 cm`**, `FGD = 0.0898`, `BeatAlign_BC = 0.6885`, `AVSync_r = 0.9618`, `BlinkRate = 13.76/min`, `UncannyHalfLid = 0.0%`, `BilateralHandCollision = 0.0%`.
- **End-to-End 3D Real-Skeleton Stress-Test (`artifacts/gate3_student_hard_stress_audit.json`, `2,829` rendered frames / `117.88s` across `Step Forward`, `Plush Dream`, and `MIRAI.vrm` driven 100% zero-shot by Distilled `Qwen/Qwen3.5-4B`):** `AVSync_r = 0.9597`, `Speaking_MouthOpen p50/p90 = 0.348 / 0.500`, `SilentMouthLeak = 0.0`, `BeggingListening = 0.0%`, `Listening_GravitySide = 100.0%`, `PostSpeech4s_GravitySide = 100.0%`, `BlinkRate = 15.27/min`, `MinNonClaspArmClearance = 9.31 cm`, `MinBilateralClaspGap = 2.94 cm`, `FootSkate = 0.405 cm/s` (`20/20` physical gates passed).

---

## Repository Layout

- `src/hef/schema.py` — Canonical `381D` Body+Face state & `SO(3)` 6D kinematics
- `src/hef/data/` — Clip-locked SHA-256 deduplicated splitter & `381D` corpus builder
- `src/hef/models/` — `HolisticFlowDiT`, `RVQMlpBaseline`, differentiable 52-bone FK & bimodal eyelid loss, ONNX exporter
- `src/hef/director_slm/` — Compact `HEF-DSL` grammar, Multi-Teacher distiller, QLoRA SFT + RPO-Kinematic-DPO trainer
- `src/hef/retarget/` — Per-Avatar Surface SDF clearance & zero-lag 5-tier $C^2$ muscle/servo filter
- `src/hef/eval/` — 16 international metrics + standardized `[0..1]` AUROC diagnostic suite
- `manifests/split_manifest.json` — Locked clip-level split manifest
- `results/` — Benchmark CSV/JSON/LaTeX tables, 300-DPI figures, and 7-View Open-VRM QA video
- `checkpoints/holistic_embodied_flow_weblite.onnx` — Deployed `20.68 MB` 2-Step ONNX runtime artifact
