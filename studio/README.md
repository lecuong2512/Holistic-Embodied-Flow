# HEF Standalone 4-View WebGL VRM Evaluation Studio

Interactive 4-camera Three.js + `@pixiv/three-vrm` evaluation studio for inspecting real-time `HEF-Omni-Full55-v3` (`144D -> 381D @ 30 Hz`, `55/55` VRM bones) choreography driven by local `llama.cpp` GGUF Embodied Directors (`0.8B -> 4B`) or pre-recorded A100 rollouts (`9B / 27B / 122B`).

## Quickstart

1. **Download Model Weights from Hugging Face (`lecuong25`):**
   - Download any GGUF model (recommended for 4 GB VRAM: `qwen35_4b_omni_v2_q3_k_m.gguf` or `qwen35_2b_omni_v2_q4_k_m.gguf`) and FlowDiT ONNX (`omni_holistic_flow_8l.onnx` / `omni_holistic_flow_4l.onnx`) into `checkpoints/`.
2. **Provide an Open-License `.vrm` Avatar:**
   - Place any VRM 0.x/1.0 avatar file (e.g., `AvatarSample_A.vrm` or your own `.vrm`) into `studio/static/models/`. (Copyrighted `.vrm` binaries are intentionally excluded from Git.)
3. **Launch the Studio (`http://127.0.0.1:7865/`):**
   ```bash
   cd studio
   python server.py
   ```
   Open `http://127.0.0.1:7865/` and switch to **4-View QA Mode** (Full-Body `0°`, Close-Up Ocular & 52-FACS Mouth, 30-Joint Finger Auto-Track, and `+90°` Side Trajectory).

## Included Scripts
- `server.py` — FastAPI backend serving the 4-view VRM studio, local `llama-server` bridge, and 12-scenario multi-tier comparison API.
- `omni_vrm_engine.py` — Real-time `OmniHolisticFlowDiT` ONNX inference + 55-bone Swing-Twist / 30-finger IK + 4-layer Surface SDF & $C^2$ kinematic solver.
- `director_loader.py` — Local `llama.cpp` GGUF lifecycle & promptless `HEF-Omni-Full55-v3` token streaming engine.
- `local_action_grounder.py` — Optional deterministic safety/anatomy grounder (can be toggled OFF in UI via `Raw LLM 100%` for strict zero-scaffolding benchmarking).
- `build_gguf.py` — Pure BF16 $\rightarrow$ direct 1-step `Q3_K_M` / `Q4_K_M` / `Q5_K_M` / `Q4_K_M+F16-PLE` GGUF export script.
- `evaluate_live_12scenarios.py` & `audit_3d_rollouts.py` — Automated 12-scenario (`F8..F12 + S1..S7`) live RTX 3050 & A100 3D kinematic/FK52/JawLock audit runners.
