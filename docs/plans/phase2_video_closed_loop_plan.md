# Đề Án Kỹ Thuật Giai Đoạn 2: Huấn Luyện Khép Kín Từ Video Thực Tế & Nội Suy Ngược Vi Cơ Quan
**(`Closed-Loop Video-Grounded Micro-Organ Control & Inverse Kinematic/Visual Fine-Tuning`)**

> [!IMPORTANT]
> - **✅ Điều kiện tiên quyết ĐÃ ĐẠT (`2026-12-11`):** **Giai đoạn 1 (`HEF-Omni-Full55-v3`)** — gồm tập huấn luyện `400K` song ngữ (`VI + EN`) kết hợp nâng cấp `Full55-v3` đủ **`55/55` khớp VRM**, **`6 / 6` phân khúc triển khai** (`Qwen3.5-0.8B`, `Qwen3.5-2B`, `Google Gemma-4-E2B`, `Qwen3.5-4B Slim/MaxPrec`, `Qwen3.5-9B Pure BF16`, `Qwen3.5-27B NF4+BF16`), **`2 / 2` nhân `OmniHolisticFlowDiT` `8L / 4L` ONNX** (`MPJPE = 0.80 / 1.01 cm`) và bản nền `122B 400K` + ngân hàng chưng cất — **ĐÃ CHÍNH THỨC CHỐT NGHIỆM THU (`ACCEPTED_AND_LOCKED`)** với `18 / 18` tài sản khóa băm `SHA-256` (`9.684 GB`) tại [stage1_full55_v3_acceptance_manifest.json](file:///D:/Projects/DATN/HEF_Standalone_QA/checkpoints/stage1_full55_v3_acceptance_manifest.json).
> - **⏸️ TRẠNG THÁI GIAI ĐOẠN 2: TẠM ĐÓNG BĂNG (`FROZEN — 2026-12-11 23:40 +07:00`) do hết Colab Compute Units (`0 CU`):** Không chạy bất kỳ phiên huấn luyện hay tiến trình nền nào. Toàn bộ `18 / 18` checkpoint khởi tạo của Giai đoạn 1 (`HEF-Omni-Full55-v3`, `9.684 GB`) cùng thiết kế Giai đoạn 2 được bảo lưu nguyên trạng trên ổ `D:\Projects\DATN\HEF_Standalone_QA\checkpoints\`, sẵn sàng rã đông ngay khi có lại GPU (nạp/làm mới CU Colab hoặc GPU cloud khác) sau khi chốt 4 lựa chọn ở Mục 6.

---

## 1. Bối cảnh & Điểm mù mà Giai đoạn 2 giải quyết triệt để

### 1.1. Giai đoạn 1 (`HEF-Omni-Full55-v3` — Đã chốt nghiệm thu) đã giải quyết được gì?
- Mở khóa toàn diện **không gian điều khiển `144D -> 381D @ 30Hz`** trên đủ **`55 / 55` xương chuẩn VRM**:
  - **Cột sống, vai đòn & cổ tay đa trục:** `upperChest`, `leftShoulder`/`rightShoulder` (`sh:` nhún xương đòn), `leftWrist`/`rightWrist` 3 bậc tự do (`wr:` xoay/bẻ cổ tay).
  - **Thân dưới & khóa chân trụ:** Xoay hông độc lập chân trụ bám sàn `0.00°` (`pv:` planted-foot pelvis yaw) cùng 3 bậc tự do chân (`hip_swing`, `knee_bend`, `foot_lift`).
  - **30 khớp đốt ngón tay & 52 kênh FACS/Ocular:** Đủ `MCP/PIP/DIP` + độ xòe + đối ngón cái (`MIRAI.vrm` 57 morphs, `Mornye.vrm` 116 morphs), góc quay độc lập 2 nhãn cầu (0% lộ lòng trắng), độ giãn đồng tử, chớp mắt sole / mắt nhắm mắt mở, và tốc độ vi phân `@spd(...)` riêng cho từng nhóm cơ quan.
- **Kỷ luật ngữ cảnh & tương tác đa lượt (`400K` song ngữ `VI + EN` + `Full55-v3`):**
  - Hiểu ngữ cảnh, tính cách, tâm trạng và hàm ý hội thoại song ngữ (`VI + EN`).
  - Triệt tiêu `100%` lỗi dính tư thế giữa các lượt nhờ thẻ trạng thái `[PREV_TURN]` (`F10` xả sạch hai tay về `relaxed_side`, kỷ lục `27B Jerk = 1,740.3`).
  - Khóa kín miệng tuyệt đối `0.000` khi lắng nghe `[listen]` (`100% JawLock` trên cả `6 / 6` phân khúc triển khai) và biên đạo chuỗi đa nhịp liên tiếp (`F9` 3 nhịp mượt mà).
- **Nền tảng kiểm chứng trực quan & đối chứng đa phân khúc:** `6 / 6` phân khúc (`0.8B -> 27B`, kỷ lục `27B Unseen_OOD_Hard RAW_E2E = 0.9656`, `MPJPE = 1.03 cm`, `0.00%` tự va chạm) cùng `OmniFlow-8L` (`0.80 cm`) và `OmniFlow-4L` (`1.01 cm`) đã khóa sổ và kiểm chứng sống trên sân khấu 4 góc `http://127.0.0.1:7865/`.

### 1.2. Ba "điểm mù" còn lại nếu chỉ dừng ở Giai đoạn 1
1. **Điểm mù Động học Tự nhiên (`Micro-Timing & Physics Nuance`):** Dữ liệu tham số tổng hợp ở Giai đoạn 1 chuẩn về mặt hình học giải phẫu `55/55` xương nhưng chưa có độ "thở" tự nhiên của chuyển động thật ngoài đời (nhịp lấy đà *anticipation*, quán tính giảm tốc *follow-through*, độ trễ tự nhiên *eye-head-hand lead-lag*: mắt liếc tới đích trước 120–180 ms rồi đầu và tay mới xoay theo).
2. **Điểm mù Thị giác Render (`Blindness to Final Mesh Appearance`):** Ở Giai đoạn 1, mô hình tối ưu sai số góc khớp và trọng số blendshape, chưa trực tiếp "nhìn" kết quả sau khi dựng lên lưới 3D Anime VRM (nơi cùng một giá trị `0.65` trên hai nhân vật có tỉ lệ mắt/môi khác nhau có thể tạo cảm nhận thị giác khác nhau).
3. **Điểm mù Thước đo Thực chứng (`Real-World Video Ground-Truth Val`):** Chưa có tập `Val / Test` trích xuất trực tiếp từ video diễn xuất thật thông qua pipeline bắt mẫu để đối chứng khách quan khả năng tái tạo chuyển động đời thực.

---

## 2. Kiến trúc Tổng thể Vòng lặp Khép kín Giai đoạn 2 (Trên nền `Full55-v3`)

```mermaid
flowchart TD
    V["Video Thực Tế / Clip Mẫu (Toàn thân + Cận Mặt/Mắt + Cận 2 Bàn Tay)"] --> E1["Tổ Hợp Bắt Mẫu 4 Chuyên Gia (toyxyz_RGBMocap: GEM-X/ExMR/GVHMR + WiLoR 30-Finger + SMIRK Face + Iris Gaze)"]
    E1 --> QA["Cổng Lọc 7-Gate Video QA & Trọng Số Tin Cậy w_organ(t)"]
    QA --> GT["Khung Mẫu Chuẩn Video Full55 Y_video(t) (T x 381D, 55/55 Xương VRM)"]

    V --> VLM["Tháp Thị Giác + Ngôn Ngữ Full55-v3 (Qwen3.5-27B / 9B / 4B / 2B / 0.8B & Gemma-4-E2B)"]
    TXT["Ngữ Cảnh Song Ngữ VI/EN + PREV_TURN + Lệnh Điều Khiển"] --> VLM
    GT -. "Nội suy ngược nhịp & vận tốc (Oracle Inverse Full55-v3 DSL Seeding)" .-> VLM

    VLM --> DSL["Lệnh Điều Khiển Chuẩn HEF-Omni-Full55-v3 (55 xương: pv/sh/wr/leg + 30 ngón + 52 FACS) + LatentOmniBridge (32D)"]
    DSL --> FLOW["OmniHolisticFlowDiT Full55-v3 (8L: 0.80cm / 4L: 1.01cm) + VRM Swing-Twist & Finger IK (Khả vi)"]
    FLOW --> PRED["Chuyển Động 3D Tái Tạo Y_hat(t) (T x 381D)"]
    PRED --> REN["Headless 4-Camera VRM Renderer (Toàn thân · Ngang 90° · Cận Mặt/Mắt · Cận Tay)"]

    GT <-->|"So khớp Nội suy ngược: 55-Bone FK + 30 Ngón + Ánh mắt/Mí sole + Vận tốc @spd"| LOSS["Hàm Mục Tiêu Khép Kín & Val Evaluator (Differentiable Flow Grad + GRPO/RPO Token Update)"]
    PRED <--> LOSS
    REN <-->|"Đối chứng Thị giác Đa góc"| LOSS
    LOSS ==>|"Cập nhật ngược trọng số (kèm 30% Replay Full55-v3)"| VLM
    LOSS ==>|"Tinh chỉnh vi động học trên nền FlowDiT Full55-v3"| FLOW
```

---

## 3. Nâng cấp Pipeline Bắt Mẫu Video làm "Khung Mẫu Chuẩn" (`4-Expert Composite Mocap -> 55/55 VRM Bones`)

Thay vì phụ thuộc đơn lẻ vào một model đa dụng dễ làm mờ các vi cơ quan, Giai đoạn 2 nâng cấp trực tiếp trên nền **`toyxyz/toyxyz_RGBMocap` (nhánh `main` mới nhất)** và pipeline tham chiếu [colab_gemx_somax_video_mocap.py](file:///D:/Projects/DATN/Ai_Aigent_3D/scripts/animation/colab_gemx_somax_video_mocap.py) *(chỉ đọc tham khảo, không sửa mã MIRAI)* thành **Tổ hợp 4 Chuyên gia ghép khung (`Composite Pseudo-GT`)** ánh xạ trực tiếp vào chuẩn **`Full55-v3` (`55` xương / `381D`)**:

| Tầng cơ thể (`Full55-v3`) | Nguồn hiện tại | Điểm mù cần bù | Tổ hợp Chuyên gia Giai đoạn 2 | Đầu ra chuẩn hóa vào `381D` (`55/55` xương) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Toàn thân 25 khớp (`upperChest`, vai đòn `sh:`, cổ tay `wr:`, chân trụ `pv:` & 3 trục chân)** | `toyxyz_RGBMocap` (`.BVH`), `NVlabs GEM-X + SOMA-X`, `FlowHMR` | Lún gối, mất nhún xương đòn, trôi góc bàn chân khi xoay hông | **`GEM-X + SOMA-X`** (hoặc **`ExMR / GVHMR`** trên bản mới của `toyxyz_RGBMocap`) + khóa **`Hysteresis FootContact v3 & Knee-Pin`** | Đủ **25 khớp thân + vai đòn + cổ tay 3-DOF + chân 3-DOF** + quỹ đạo gốc `root (x, y, z, yaw)` + nhãn chân trụ `pv:` |
| **2. 30 Khớp Đốt Ngón Tay (`L/R Hands`)** | MediaPipe Hands nén thành **5 số `curl 0..1`** (hoặc MANO thô) | Mất độ xòe chữ V (`splay`), mất gập tách biệt `MCP` vs `PIP/DIP` (móc vuốt), mất đối ngón cái | Cắt vùng `ROI` 2 bàn tay độ phân giải cao → chạy **`WiLoR`** (`MANO 3D Hand Mesh Recovery`) | Đủ **30 khớp ngón tay `6D SO(3)`** (`MCP`, `PIP`, `DIP`, độ xòe ngang, đối ngón cái, biên độ sóng ngón) |
| **3. Lưới Cơ Mặt & Vi Biểu Cảm Lệch Bên** | `MediaPipe FaceLandmarker` (`0.10.17` → `52 ARKit`) | Hay làm phẳng các biểu cảm bất đối xứng gắt (nhếch nửa mép, nhướng 1 mày, phồng 1 má) | Cắt vùng `ROI` mặt → chạy **`SMIRK`** (Neural asymmetric FLAME) kết hợp **`MediaPipe Face v1.3.0`** (cho môi/viseme & khóa im lặng `[listen]`) | **52 kênh FACS bất đối xứng chuẩn** ánh xạ 1-1 sang 57 morph `MIRAI` & 116 morph `左/右` `Mornye` |
| **4. Con Ngươi, Nhãn Cầu L/R & Mí Mắt Sole** | Góc liếc trung bình 2 mắt, thiếu độ nở đồng tử | Chưa tách liếc độc lập từng nhãn cầu, độ giãn đồng tử, nháy mắt sole lệch pha | Cắt vùng `ROI` đôi mắt → chạy **`MediaPipe Iris v1.3.0` + `L2CS-Net`** + đo khẩu độ mí trên/dưới trái-phải theo pixel | `gaze_L (yaw, pitch)`, `gaze_R (yaw, pitch)` (kẹp vùng an toàn 0% lòng trắng), `pupil_dilation`, `lid_open_L`, `lid_open_R`, `squint_L/R` |

### Cơ chế Trọng số Tin cậy Chống học nhiễu (`Per-Organ Confidence Masking`)
Video thực tế luôn có lúc tay đưa ra sau lưng hoặc tóc che một bên mắt. Mỗi frame $t$ và mỗi nhóm cơ quan $k \in \{\text{body, hand\_L, hand\_R, face, eye\_L, eye\_R}\}$ được gán trọng số tin cậy $w_{t,k} \in [0, 1]$ (từ độ tin cậy detector + kiểm tra vận tốc góc cực đại $\omega_{\max}$).
- Khi tính hàm phạt nội suy ngược và khi chấm `Val`: **chỉ chấm trên vùng $w_{t,k} \ge 0.75$**, tuyệt đối không ép model học theo các frame bị che khuất hay giật khung xương của bộ mocap!

---

## 4. Ba Pha Huấn luyện Khép kín ("Nhìn Video → Sinh Lệnh `Full55-v3` → Nội Suy Ngược")

### Pha 2A: Phân đoạn Nhịp Động học & Nội suy Ngược Lệnh Chuẩn (`Kinematic Beat Segmentation & Inverse Full55-v3 DSL Seeding`)
Một video 5–15 giây ở 30 FPS là chuỗi liên tục, trong khi LLM điều khiển theo chuỗi nhịp phân cấp (`Beat B1..Bn` kèm tốc độ `@spd` và thẻ vi khớp `pv:/sh:/wr:/leg`). Trước tiên ta dựng bộ **Nội suy Ngược Chuẩn (`Inverse Control Solver`)** trên nền **`OmniHolisticFlowDiT Full55-v3` (`0.80 cm`) đã khóa sổ**:
1. **Tự động tách nhịp đa tốc độ (`Multi-Organ Change-Point Detection`):** Phân tích đạo hàm vận tốc góc $\lVert \dot{\theta}_k(t) \rVert$ của 6 nhóm cơ quan trên $Y_{\text{video}}(t)$ để tự tìm điểm bắt đầu/kết thúc từng nhịp và trích xuất **vector tốc độ thực tế** `@spd(eye, face, finger, arm, torso, leg)` (ví dụ phát hiện chính xác trong video mẫu: mắt đảo ở tốc độ `2.6x` trong khi cánh tay nâng lên ở `0.35x`).
2. **Tối ưu hóa ngược qua `OmniHolisticFlowDiT Full55-v3` (`Gradient-Based Latent & DSL Inversion`):** Cố định tạm thời Flow `8L`, dùng `AdamW` tối ưu ngược trên không gian điều khiển $(c_{\text{144D}}, z_{\text{32D}})$ sao cho chuỗi $\hat{Y}(t) = \text{Flow}(c, z)$ khớp với $Y_{\text{video}}(t)$ đạt sai số khớp $< 0.8\text{ cm}$ và sai số mắt $< 0.3^\circ$. Kết quả thu được là bộ **"Lệnh điều khiển Vàng (`Oracle Full55-v3 Control Commands`)"** cho mọi video thực tế.

### Pha 2B: Đồng Huấn luyện Thị giác – Ngôn ngữ – Động học (`Multimodal Video + Text Co-Training`)
Khởi tạo trực tiếp từ các trọng số **`HEF-Omni-Full55-v3` đã khóa sổ** trong [stage1_full55_v3_acceptance_manifest.json](file:///D:/Projects/DATN/HEF_Standalone_QA/checkpoints/stage1_full55_v3_acceptance_manifest.json) (tận dụng họ **`Qwen3.5`** từ `0.8B -> 27B` và **`Gemma-4-E2B`** đều hỗ trợ tháp thị giác đa phương thức nguyên bản):
- Mỗi lượt huấn luyện dạy đồng thời **2 chế độ trong cùng một mô hình**:
  1. **Chế độ Học/Bắt mẫu Trực tiếp từ Video (`Video-Conditioned Control`):** Đầu vào là lưới khung hình đa tiêu cự (*Toàn thân + Crop cận Mắt/Miệng + Crop cận 2 Bàn tay*) + ngữ cảnh song ngữ `VI / EN` → Model sinh ra đúng chuỗi `HEF-Omni-Full55-v3` + `LatentOmniBridge` tái tạo lại toàn bộ vi chuyển động trong video.
  2. **Chế độ Điều khiển Thuần Văn bản Mang Động học Đời thực (`Video-Distilled Text-to-Control`):** Ẩn video đi, chỉ đưa mô tả ngữ cảnh/tính cách/lời thoại → Ép LLM tự sinh ra chuỗi nhịp `Beat B1..Bn`, độ trễ `eye-lead`, và dải tốc độ `@spd` sống động y hệt video người thật (nhờ vậy khi chạy Local `RTX 3050` chỉ cần chat chữ/giọng nói, nhân vật vẫn diễn mượt như mocap thật!).
- **Chống quên tuyệt đối Giai đoạn 1 (`30% Stage-1 Full55-v3 + 400K Replay Mix`):** Trộn cứng **30% mẫu 7-Gate QA của tập `Full55-v3` + `400K`** trong mỗi batch huấn luyện nhằm bảo toàn **0% hồi quy** trên các chuẩn mực đã nghiệm thu:
  - Khóa kín miệng `[listen] = 0.000` (`100% JawLock`).
  - Xả sạch tư thế liên lượt `[PREV_TURN]` (`0%` dính tay sang lượt sau).
  - Xoay hông chân trụ bám sàn `0.00°` (`pv:`), nhún vai `sh:`, cổ tay `wr:`, co gối 3 trục (`F11/F12`) và 30 khớp ngón tay (`F9/S3`).

### Pha 2C: Tinh chỉnh Khép kín Nội suy Ngược bằng `Differentiable 55-Bone FK + Multi-View GRPO`
Đây là bước khép kín toàn bộ vòng lặp để xóa sạch khoảng cách giữa "lệnh chữ" và "hình ảnh 3D thực tế":
1. Với mỗi mẫu, LLM sinh $G = 6$ ứng viên lệnh điều khiển $\{\tau_1, \dots, \tau_6\}$.
2. Cả 6 ứng viên được giải mã qua `OmniHolisticFlowDiT Full55-v3` → `BatchedOmniFK55` → bộ giải `VRM Swing-Twist & 30-Finger IK` để ra chuỗi tư thế 3D $\hat{Y}_g(t)$.
3. **Hàm thưởng / Hàm phạt Nội suy Ngược 7 Thành phần đối chiếu trực tiếp với Khung Mẫu Video $Y_{\text{video}}(t)$:**

$$\mathcal{L}_{\text{closed-loop}} = \lambda_{\text{body}} \mathcal{L}_{\text{DTW-MPJPE55}} + \lambda_{\text{hand}} \mathcal{L}_{\text{Finger30-SO3}} + \lambda_{\text{eye}} \mathcal{L}_{\text{Gaze+Pupil+SoleLid}} + \lambda_{\text{face}} \mathcal{L}_{\text{AsymFACS52+JawLock}} + \lambda_{\text{spd}} \mathcal{L}_{\text{VelAccProfile}} + \lambda_{\text{phys}} \mathcal{L}_{\text{ZeroCollide+FootLock}} + \lambda_{\text{vis}} \mathcal{L}_{\text{4CamRender}}$$

   - Trong đó $\mathcal{L}_{\text{DTW-MPJPE55}}$ dùng **Soft-DTW (Dynamic Time Warping khả vi)** với cửa sổ co giãn nhỏ ($\pm 120\text{ ms}$) để phạt đúng sai lệch tốc độ `@spd` trên đủ 55 khớp mà không bị nhiễu bởi lệch pha vài mili-giây; $\mathcal{L}_{\text{4CamRender}}$ đối chiếu silhouette & landmark 2D chiếu ngược từ 4 góc camera VRM (`0°`, `90°`, `Cận Mặt/Mắt`, `Cận 2 Bàn Tay`) với video gốc.
4. Dòng gradient đi theo 2 đường song song:
   - **Đường khả vi liên tục:** Truyền thẳng đạo hàm $\nabla \mathcal{L}_{\text{closed-loop}}$ xuyên qua `BatchedOmniFK55` → `OmniHolisticFlowDiT` → `LatentOmniBridge` → `LLM Hidden States`.
   - **Đường rời rạc trên Token DSL (`GRPO`):** Xếp hạng 6 ứng viên theo điểm khớp video thực tế để cập nhật trực tiếp xác suất sinh từ vựng lệnh, góc khớp và con số `@spd` của LLM!

---

## 5. Thiết kế Khung Kiểm chứng `Val / Test` Bằng Chính Pipeline Bắt Mẫu Video

Đúng theo định hướng của bạn: **dùng chính chức năng đẩy video lên bắt mẫu làm thước đo chuẩn (`Ground-Truth Reference`) để chấm `Val` sau mỗi epoch và kích hoạt `Early Stopping`**:

### 5.1. Quy tắc chia tập Video Chống Rò rỉ Tuyệt đối (`Subject & Clip Disjoint`)
| Tập dữ liệu | Tỉ lệ / Quy mô đề xuất | Quy tắc cô lập chống học vẹt |
| :--- | :--- | :--- |
| **`Train_Video`** | ~80% (ví dụ 4.000 – 10.000 clip phân cảnh, 3–12s/clip) | Các diễn viên / nguồn video chỉ xuất hiện trong tập Train |
| **`Val_Video` (Chấm sau mỗi Epoch + Early Stopping)** | ~10% (500 – 1.000 clip chuẩn, đủ 5 nhóm vi cơ quan) | **Người diễn khác hoàn toàn tập Train**; đã qua kiểm duyệt `Confidence >= 0.90` |
| **`Test_Video_Real & OOD`** | ~10% (500 – 1.000 clip khó: chuyển tốc đột ngột, biểu cảm lệch pha, tay phức tạp) | Video quay mới hoàn toàn đẩy qua pipeline bắt mẫu để nghiệm thu cuối |

### 5.2. Năm nhóm Video bắt buộc có mặt trong tập `Val_Video`
1. **Nhóm V1 – `Cận Mắt & Vi Biểu Cảm Mặt`:** Liếc mắt trái/phải/trên/dưới theo vật thể, hội tụ con ngươi nhìn gần, giãn đồng tử, chớp mắt nhanh/chậm, nháy 1 mắt / chớp mắt sole, cười nửa miệng, nhướng 1 mày, và đoạn im lặng lắng nghe (`JawLock = 0.000`).
2. **Nhóm V2 – `Cận 30 Khớp Ngón Tay & Cổ Tay 3-DOF`:** Tạo chữ V chuẩn, ngoắc tay móc vuốt, đếm từng ngón 1→5, lượn sóng ngón tay, xoay/gập cổ tay `wr:`, chắp tay/đan tay gần nhau `0%` xuyên lưới.
3. **Nhóm V3 – `Tương Phản Tốc Độ Đa Cơ Quan (@spd)`:** Mắt liếc nhanh + tay di chuyển cực chậm, hoặc tay vẫy nhanh theo nhịp nhạc trong khi thân trên giữ tĩnh.
4. **Nhóm V4 – `Toàn Thân 55 Khớp & Chân Trụ Bám Sàn`:** Xoay hông chân trụ `0.00°`, nhún xương đòn `sh:`, nhón gót (`tiptoe`), co gối 3 trục, ngồi xổm (`squat`), nghiêng lườn không trượt bàn chân.
5. **Nhóm V5 – `Thần Thái Anime / VRM Reference`:** Các clip `.BVH` / `.VMD` chuẩn Anime chất lượng cao để đảm bảo nhân vật VRM (`MIRAI` / `Mornye`) giữ được nét biểu cảm đặc trưng, không bị khô cứng.

### 5.3. Bộ 8 Chỉ số `Video-Val` quyết định `Early Stopping`
Sau mỗi epoch của Giai đoạn 2, chỉ lưu checkpoint mới nếu điểm tổng hợp **`Video-E2E-Score`** trên `Val_Video` tăng thêm tối thiểu `min_delta = 0.002` (`patience = 2..3`) và **0% hồi quy** trên bộ 12 kịch bản khóa sổ của Giai đoạn 1 (`F8..F12 + S1..S7`):
1. `Body_MPJPE55_cm` (Sai số vị trí toàn bộ 25 khớp thân/vai/cổ tay/chân 3D so với khung mẫu video).
2. `Finger30_Geodesic_deg` (Sai số góc quay 3D trên toàn bộ 30 khớp đốt ngón tay từ `WiLoR`).
3. `Independent_Gaze_deg & Pupil_MAE` (Sai số hướng nhìn riêng mắt trái/phải, 0% lộ lòng trắng và độ nở con ngươi).
4. `Asym_Eyelid & FACS52_Corr` (Độ khớp mí mắt bất đối xứng/sole, tương quan 52 cơ mặt từ `SMIRK` & khóa miệng `[listen] = 0.000`).
5. `Velocity_Profile_r (@spd)` (Hệ số tương quan Pearson của đường cong vận tốc tức thời từng bộ phận so với video gốc).
6. `Foot_Skate_mm_s` (Độ trượt bàn chân trên mặt sàn khi có nhãn tiếp đất).
7. `Self_Penetration_pct` (Tỉ lệ xuyên thấu tay-thân / hai bàn tay / váy áo trên lưới VRM — mục tiêu `0.0%`).
8. `MultiCam_Reproj_IoU` (Độ khớp hình chiếu 2D trên 4 góc camera VRM so với khung mẫu).

---

## 6. Bốn Điểm Cần Bạn Nhận Xét & Chốt Trước Khi Khởi Chạy Giai Đoạn 2

> [!NOTE]
> Giai đoạn 1 (`HEF-Omni-Full55-v3`) đã chính thức khóa sổ an toàn trên `D:\`. Trước khi tôi viết mã và chạy Giai đoạn 2, bạn cho tôi biết quyết định của bạn cho **4 lựa chọn thiết kế & hạ tầng** sau:

1. **Nguồn dữ liệu Video đầu vào cho Giai đoạn 2:**
   - *Phương án A (Khuyên dùng):* Kết hợp **kho clip thực tế tuyển chọn** (chạy batch qua tổ hợp `GEM-X / ExMR + WiLoR + SMIRK + Iris`) **cùng các video/file `.BVH` bạn trực tiếp chọn hoặc xuất từ `toyxyz_RGBMocap`** làm tập `Gold Val` ưu tiên cao nhất.
   - *Phương án B:* Chỉ dùng hoàn toàn các video và `.BVH` do bạn tự tuyển chọn đưa vào.
2. **Tỉ lệ cân bằng giữa "Động học Người thật" và "Thần thái Anime VRM":**
   - Người thật quay video có chuyển động ngón tay và nhịp vật lý rất thật, nhưng biểu cảm mặt đôi khi nhỏ hơn biên độ cường điệu của nhân vật Anime (`MIRAI` / `Mornye`). Bạn muốn giữ tỉ lệ khoảng **75% Video người thật (có hệ số khuếch đại biểu cảm sang chuẩn VRM) + 25% Motion chuẩn Anime (`.BVH`/`.VMD`)**, hay muốn bám **100% biên độ người thật**?
3. **Chế độ sử dụng lúc chạy thực tế (`Runtime Inference`) sau Giai đoạn 2:**
   - Bạn muốn model sau Giai đoạn 2 chỉ cần **nhận tin nhắn/giọng nói (`Text/Voice-only`)** mà vẫn tự diễn mượt như video (gọn nhẹ nhất cho `RTX 3050 4GB` local), hay muốn mở thêm cả chế độ **"đính kèm 1 đoạn video ngắn vào khung chat để `Qwen3.5-4B-Vision` nhìn video đó và bắt chước/biến tấu động tác ngay tại chỗ"**?
4. **Chiến lược hạ tầng & tiết kiệm Compute Units (`Local trước — Colab sau`):**
   - *Đề xuất tối ưu (rút kinh nghiệm từ mốc `0 CU` & Drive `15 GB` đầy ở Giai đoạn 1):* **Dựng và kiểm chứng hoàn chỉnh bộ trích xuất `4-Expert RGBMocap` + `Inverse Control Solver (Pha 2A)` + khung chấm `Video-Val` ngay dưới Local `D:\` / `RTX 3050` (tốn `0 CU`)** trên một vài video mẫu thực tế trước; sau khi kiểm tra chất lượng khung mẫu 3D trên sân khấu Studio `7865` đạt chuẩn mới bật Colab GPU (khi bạn nạp CU) để chạy batch đồng huấn luyện `Pha 2B–2C` và **đồng bộ trực tiếp NVMe về ổ `D:\` (bỏ qua Google Drive `15 GB` đã đầy)**. Bạn đồng ý đi theo lộ trình 2 nhịp này chứ?
