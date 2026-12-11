# HEF Standalone 4-View WebGL VRM Research Studio

Interactive 4-camera Three.js + `@pixiv/three-vrm` research studio featuring a 3-row non-overlapping Cinema `16:9` layout for inspecting coupled `144D -> 381D @ 30 Hz` (`55/55` VRM bones & `52` asymmetric FACS) motion synthesis driven by local `llama.cpp` GGUF Embodied Directors (`0.8B -> 4B`) or A100 rollouts (`9B / 27B / 122B`).

> **Character Asset Attribution:** Visual demonstrations recorded with this studio feature the character **Mornye** from ***Wuthering Waves*** (**&copy; Kuro Games**), used strictly for non-commercial academic research evaluation. Proprietary character `.vrm` models are **not** included or redistributed in this repository; users should supply their own open-license `.vrm` avatar in `studio/static/models/`.

## Quickstart

1. **Download Model Weights from Hugging Face (`lecuong25`):**
   - Embodied Director GGUF (recommended for 4 GB VRAM: `hef_director_qwen35_4b_slim_q3_k_m.gguf` or `hef_director_qwen35_2b_q4_k_m.gguf`) and Motion & Expression FlowDiT ONNX (`holistic_flow_dit_8l.onnx` / `holistic_flow_dit_4l_weblite.onnx`).
2. **Supply an Open-License `.vrm` Avatar:**
   - Place any VRM 0.x/1.0 avatar file into `studio/static/models/` or upload directly via the **Upload .VRM** button in the top bar.
3. **Launch the Studio (`http://127.0.0.1:7865/`):**
   ```bash
   cd studio
   python server.py
   ```
   - Append `?cinema=1` (or click **`Cinema 16:9`**) for unobstructed widescreen 4-camera publication recording.
