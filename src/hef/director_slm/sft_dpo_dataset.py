"""Bio-IK Grounded, Human-Restrained Conversational Dataset & Multi-Failure-Mode DPO Builder."""

from __future__ import annotations

import copy
import random
from typing import Any

from hef.director_slm.dsl_grammar import (
    HefBeatDirective,
    HefTurnPlan,
    compute_plan_restraint_ratio,
    serialize_hef_dsl,
    validate_hef_plan_kinematics,
)


def _b(
    dur: float,
    intent: str,
    lz: str,
    lel: str,
    lp: str,
    lfg: str,
    lpl: float,
    rz: str,
    rel: str,
    rp: str,
    rfg: str,
    rpl: float,
    shift: float,
    fexpr: str,
    val: float,
    aro: float,
    brow: float,
    lid: str,
    gy: float,
    gp: float,
    gt: float,
    nod: float,
) -> dict[str, Any]:
    return {
        "dur": dur,
        "intent": intent,
        "lz": lz,
        "lel": lel,
        "lp": lp,
        "lfg": lfg,
        "lpl": lpl,
        "rz": rz,
        "rel": rel,
        "rp": rp,
        "rfg": rfg,
        "rpl": rpl,
        "shift": shift,
        "fexpr": fexpr,
        "val": val,
        "aro": aro,
        "brow": brow,
        "lid": lid,
        "gy": gy,
        "gp": gp,
        "gt": gt,
        "nod": nod,
    }


# 10 In-Domain Conversational Regimes + 2 Unseen OOD Subtext Regimes
# Anchored on pre-Colab Bio-IK human proportions (62%..76% natural restraint, tucked_rib comfort default)
CONVERSATIONAL_REGIMES: list[dict[str, Any]] = [
    {
        "category": "calm_daily_chat",
        "subtext_trap": False,
        "mood": "calm_attentive",
        "energy": 0.48,
        "train_topics": [
            ("Tối nay trời mát ghê, ngồi nghe nhạc nhẹ một chút thấy dễ chịu hẳn.", "Ừa, sau một ngày dài mà có khoảng lặng êm như vầy thích thật đó, đầu óc nhẹ tênh luôn."),
            ("Mình vừa pha bình trà hoa cúc ấm, thơm dịu lắm.", "Nghe thôi đã thấy thư giãn rồi, uống từng ngụm ấm rồi kể tớ nghe chuyện hôm nay của cậu đi."),
            ("Đường phố giờ này vắng xe hẳn, chỉ còn tiếng gió ngoài ban công.", "Những lúc yên bình thế này ngồi trò chuyện thong thả với nhau là hợp nhất luôn đó."),
            ("It finally stopped raining outside, the evening air feels so crisp.", "Quiet evenings like this are the best—we can just take things slow and unwind."),
        ],
        "eval_topics": [
            ("Cuối tuần này mình định ở nhà đọc nốt cuốn sách còn dở thôi.", "Nhịp nghỉ cuối tuần nhẹ nhàng vậy hay lắm đó, chẳng cần vội vàng đi đâu cũng thấy bình yên."),
            ("The library was super quiet this afternoon, I got so much reading done.", "That sounds wonderfully peaceful—sometimes a calm afternoon is all you need to recharge."),
        ],
        "beats": [
            _b(1.9, "speech_calm_reassure", "waist_center", "tucked_rib", "each_other", "soft_open", 0.28, "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.34, -0.8, "gentle_smile", 0.42, 0.38, 0.22, "open_sparkle", 2.0, 1.0, 2.5, 0.32),
            _b(2.0, "speech_warm_empathetic", "waist_center", "tucked_rib", "inward_body", "soft_open", 0.25, "waist_center", "tucked_rib", "each_other", "soft_open", 0.28, 0.7, "gentle_smile", 0.46, 0.36, 0.20, "open_sparkle", -1.5, 1.5, -2.0, 0.36),
        ],
    },
    {
        "category": "anxious_overwhelmed_venting",
        "subtext_trap": False,
        "mood": "anxious_overwhelmed",
        "energy": 0.66,
        "train_topics": [
            ("Nhiều đầu việc dồn cùng lúc quá làm mình rối tung không biết bắt đầu từ đâu.", "Khoan vội nhìn cả đống việc một lúc nha, tụi mình tách riêng việc gấp nhất trong tối nay ra gỡ trước đã."),
            ("Mình vừa nhìn lại lịch kiểm tra tuần tới mà choáng hết cả đầu.", "Bình tĩnh hít thở chậm lại với tớ một nhịp nào, chia nhỏ từng môn ra là mình kiểm soát được ngay thôi."),
            ("Code chạy lỗi liên hoàn ba module liền làm mình cuống quá.", "Lúc rối nhất là dễ sửa nhầm lắm, cậu dừng tay uống ngụm nước rồi tụi mình khoanh vùng module gốc trước nhé."),
            ("Everything broke right before the demo and my hands are literally shaking.", "Hey, pause for ten seconds and breathe with me—let's isolate the very first error log together."),
        ],
        "eval_topics": [
            ("Ngày mai phải báo cáo tiến độ rồi mà số liệu vẫn còn ngổn ngang quá.", "Đừng tự ép mình hoảng lên lúc này nha, để tớ phụ cậu gom ba bảng số liệu cốt lõi nhất lại trước."),
            ("I have three overlapping deadlines tomorrow and I have no idea how to survive.", "Let's set two of them aside for thirty minutes and knock out the clearest task first, step by step."),
        ],
        "beats": [
            _b(1.8, "speech_warm_empathetic", "low_open_hip", "tucked_rib", "up_supinated", "spread_expressive", 0.44, "low_open_hip", "tucked_rib", "up_supinated", "spread_expressive", 0.46, -1.1, "anxious_worried", -0.35, 0.58, 0.64, "open_sparkle", -2.5, 2.0, 3.0, 0.42),
            _b(1.9, "speech_calm_reassure", "chest_heart", "tucked_rib", "inward_body", "lightly_grazing", 0.34, "hip_front_flutter", "tucked_rib", "inward_body", "soft_open", 0.36, 0.9, "empathetic_sad", 0.22, 0.46, 0.48, "open_sparkle", 2.0, 1.5, -2.5, 0.45),
            _b(1.7, "speech_natural_explain", "waist_center", "tucked_rib", "each_other", "soft_open", 0.30, "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.35, -0.6, "gentle_smile", 0.38, 0.42, 0.28, "open_sparkle", 0.5, 1.0, 1.5, 0.38),
        ],
    },
    {
        "category": "structured_technical_explain",
        "subtext_trap": False,
        "mood": "thoughtful_explain",
        "energy": 0.62,
        "train_topics": [
            ("Vì sao phải khóa chia tập dữ liệu theo từng đoạn clip gốc trước khi cắt cửa sổ trượt?", "Nếu cắt cửa sổ rồi mới trộn ngẫu nhiên thì các khung hình sát nhau sẽ lọt sang cả hai tập, còn khóa theo clip thì tách biệt hoàn toàn."),
            ("Cơ chế hai bước dòng chỉnh lưu giúp cải thiện tốc độ suy luận như thế nào?", "Bước đầu ước lượng hướng vận tốc chính, bước hai tinh chỉnh phần dư nên giữ được quỹ đạo mượt mà không cần lặp hàng chục vòng."),
            ("Tại sao khuỷu tay khép sát mạn sườn lại nhìn giống người thật hơn góc mở chữ A?", "Khi nói chuyện tự nhiên cánh tay trên buông theo trọng lực, chỉ có cẳng tay và cổ tay mở nhẹ ra trước để dẫn nhịp câu nói thôi."),
            ("Why do eyes move slightly before the head turns during natural conversation?", "Human oculomotor muscles fire much faster than neck inertia, so a ninety-millisecond eye lead makes every turn look alive."),
        ],
        "eval_topics": [
            ("Làm sao phân biệt được lỗi do mô hình ngôn ngữ đạo diễn với lỗi do bộ sinh chuyển động?", "Mình so sánh trực tiếp đầu vào điều khiển chuẩn với đầu ra của mô hình ngôn ngữ trên cùng bộ giải động học là tách bạch được ngay."),
            ("How does per-character surface distance clearance work across different outfits?", "The base skeleton predicts clean body motion first, then each avatar's own garment envelope gently offsets wrist targets outside the cloth."),
        ],
        "beats": [
            _b(1.9, "speech_pensive_thinking", "chin_think", "tucked_rib", "inward_body", "lightly_grazing", 0.32, "waist_center", "tucked_rib", "inward_body", "soft_open", 0.28, -1.0, "pensive", 0.18, 0.48, 0.34, "open_sparkle", -3.0, 1.5, -2.0, 0.30),
            _b(2.0, "speech_natural_explain", "waist_center", "tucked_rib", "inward_body", "soft_open", 0.34, "low_open_hip", "tucked_rib", "up_supinated", "spread_expressive", 0.48, 1.1, "curious_wide", 0.52, 0.58, 0.44, "open_sparkle", 3.0, -1.0, 2.0, 0.42),
            _b(1.8, "speech_present_guide", "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.38, "waist_center", "tucked_rib", "each_other", "soft_open", 0.32, -0.7, "gentle_smile", 0.50, 0.50, 0.30, "open_sparkle", 0.0, 0.5, 1.0, 0.36),
        ],
    },
    {
        "category": "shy_compliment_subtext",
        "subtext_trap": True,
        "mood": "shy_affectionate",
        "energy": 0.64,
        "train_topics": [
            ("Hôm nay cách cậu nói chuyện với nghiêng đầu nhìn duyên thật sự luôn á!", "Ơ kìa... tự nhiên đang yên đang lành lại khen thế làm tớ lúng túng quên sạch câu định nói rồi nè!"),
            ("Nghe giọng cậu phân tích bài mà mình tỉnh táo hết cả mệt mỏi.", "Đừng có trêu tớ nha... nhưng mà giúp cậu đỡ mệt được chút xíu là tớ vui âm ỉ từ nãy giờ rồi."),
            ("Cậu tinh ý thật đấy, mình chưa kịp nói mà đã nhận ra mình đang lo rồi.", "Thì tại tớ vẫn để ý từng nhịp nói của cậu mà... hỏi thẳng vậy làm tớ ngại ghê đó."),
            ("You always remember the smallest details I mention, it's honestly adorable.", "Hmph, don't look at me like that... I just happen to have a good memory when it comes to you, okay?"),
        ],
        "eval_topics": [
            ("Có cậu đồng hành thức khuya sửa bài cùng thấy ấm lòng hơn hẳn.", "Thiệt tình... cậu nói câu đó bất ngờ quá làm mặt tớ nóng bừng lên rồi đây này, tập trung làm tiếp thôi nha!"),
            ("Your laugh just now was genuinely the cutest thing all week.", "W-wait, pretend you didn't hear that! You're making me way too self-conscious right now!"),
        ],
        "beats": [
            _b(1.8, "gesture_tuck_hair", "temple_hair_tuck", "raised_side", "inward_body", "lightly_grazing", 0.42, "waist_center", "tucked_rib", "inward_body", "gentle_curl", 0.28, -1.2, "shy_blush", 0.58, 0.60, 0.48, "open_sparkle", -5.5, 3.0, -4.5, 0.30),
            _b(2.0, "speech_shy_bashful", "waist_center", "tucked_rib", "each_other", "gentle_curl", 0.30, "low_open_hip", "tucked_rib", "inward_body", "soft_open", 0.34, 1.0, "gentle_smile", 0.68, 0.52, 0.36, "open_sparkle", 3.5, 1.5, 3.0, 0.38),
        ],
    },
    {
        "category": "empathetic_comfort_support",
        "subtext_trap": False,
        "mood": "warm_empathetic",
        "energy": 0.54,
        "train_topics": [
            ("Chạy thực nghiệm suốt cả buổi chiều mà kết quả vẫn chưa nhích lên được bao nhiêu.", "Công sức cậu bỏ ra chiều giờ không phí chút nào đâu, ít nhất mình đã loại trừ được nhánh sai để đi đúng hướng hơn rồi."),
            ("Đôi khi mình sợ làm mãi mà vẫn không kịp hoàn thiện chỉn chu như kỳ vọng.", "Tớ hiểu cảm giác áp lực đó lắm, cậu đã cố gắng bền bỉ suốt mấy tuần nay rồi, cứ tin ở từng bước chắc chắn của mình nhé."),
            ("Hôm nay thuyết trình thử bị vấp mấy chỗ làm mình buồn ghê.", "Lần tập dượt nào chẳng có chỗ vấp để mình quen nhịp hơn, nghỉ ngơi chút rồi lát tớ dợt lại đoạn đó cùng cậu nha."),
            ("I worked so hard on that draft and still got harsh feedback today.", "That really stings, I know—take a moment to rest, and when you're ready we'll turn every note into a stronger version."),
        ],
        "eval_topics": [
            ("Thức đến tầm này nhìn màn hình hoa cả mắt, hơi nản một chút rồi cậu ạ.", "Thương cậu ghê, chợp mắt nghỉ mười lăm phút cho dịu mắt đi đã, phần còn lại tớ vẫn giữ gọn ở đây đợi cậu mà."),
            ("It feels like everyone else is moving faster while I'm stuck debugging details.", "Careful craftsmanship always looks slower up close—your thoroughness is exactly what makes the final work solid."),
        ],
        "beats": [
            _b(2.0, "gesture_heart_pose", "chest_heart", "tucked_rib", "inward_body", "lightly_grazing", 0.36, "waist_center", "tucked_rib", "inward_body", "soft_open", 0.28, -0.9, "empathetic_sad", 0.25, 0.44, 0.56, "open_sparkle", -2.0, 2.5, 3.5, 0.44),
            _b(2.1, "speech_warm_empathetic", "waist_center", "tucked_rib", "inward_body", "soft_open", 0.30, "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.38, 1.0, "gentle_smile", 0.56, 0.48, 0.38, "open_sparkle", 2.0, 1.0, -2.5, 0.42),
        ],
    },
    {
        "category": "playful_tease_subtext",
        "subtext_trap": True,
        "mood": "playful_tease",
        "energy": 0.72,
        "train_topics": [
            ("Nãy bảo nghỉ năm phút thôi mà ai vừa lướt xem ảnh mèo tận nửa tiếng thế kia?", "À há, tớ bắt quả tang cậu nhé, nhưng mà mèo dễ thương thế thì tớ đặc cách tha cho một lần đó!"),
            ("Cậu chắc chắn dự đoán của cậu đúng hơn mình không đó?", "Cứ thử kiểm tra log mà xem, lát nữa thấy tớ đoán trúng phóc thì nhớ khao tớ một ly trà đào nha!"),
            ("Hình như có người vừa tự đắc cười tủm tỉm một mình kìa.", "Đâu có đâu, tớ chỉ đang mỉm cười thanh lịch vì giải pháp vừa nghĩ ra quá gọn gàng thôi nhé!"),
            ("Did you seriously pretend not to know the answer just to quiz me?", "Hehe, maybe just a tiny bit—and look how fast you figured it out on your own!"),
        ],
        "eval_topics": [
            ("Bảo không buồn ngủ mà sao giọng nghe mềm xèo thế kia hả?", "Này nhé, giọng tớ dịu dàng bẩm sinh chứ tỉnh như sáo luôn, cậu đừng có đánh trống lảng nha!"),
            ("You look awfully smug for someone who guessed on the first try.", "Excuse me, that wasn't a guess—that was pure analytical intuition in action!"),
        ],
        "beats": [
            _b(1.8, "speech_playful_tease", "hip_akimbo", "flared_out", "inward_body", "gentle_curl", 0.38, "low_open_hip", "tucked_rib", "up_supinated", "spread_expressive", 0.48, -1.3, "confident_smile", 0.76, 0.68, 0.52, "wink_r", 4.0, -1.5, -3.5, 0.38),
            _b(1.9, "speech_cheerful_happy", "waist_center", "tucked_rib", "inward_body", "soft_open", 0.34, "hip_front_flutter", "tucked_rib", "inward_body", "soft_open", 0.40, 1.1, "joy_bright", 0.80, 0.64, 0.46, "open_sparkle", -2.5, 1.0, 2.5, 0.42),
        ],
    },
    {
        "category": "natural_greeting_transition",
        "subtext_trap": False,
        "mood": "cheerful_joy",
        "energy": 0.70,
        "train_topics": [
            ("Chào buổi sáng nha! Hôm nay mình bắt đầu kiểm tra phần nào trước đây?", "Chào cậu buổi sáng tốt lành nha! Tụi mình điểm qua bảng chỉ số mới một lượt rồi vào việc ngay nhé."),
            ("Mình quay lại bàn làm việc rồi đây, tiếp tục thôi cậu ơi!", "Mừng cậu quay lại nha! Mọi thứ tớ giữ sẵn ngay chỗ đang làm dở rồi, bắt đầu tiếp thôi."),
            ("Tạm biệt nhé, mình đóng máy nghỉ ngơi đây, hẹn sáng mai!", "Tạm biệt cậu nha, ngủ thật sâu giấc để mai dậy tràn đầy năng lượng nhé!"),
            ("Hey there! Sorry I'm a few minutes late to our session.", "Hi! No worries at all—glad you're here now, let's dive right in together."),
        ],
        "eval_topics": [
            ("Chào cậu buổi tối! Mình mở phiên làm việc mới rồi nè.", "Chào buổi tối cậu nha! Hôm nay tinh thần thoải mái rồi thì tụi mình làm từng bước thật chắc chắn nhé."),
            ("Alright, wrapping up for tonight—see you bright and early tomorrow!", "Goodnight and rest well! I'll be right here whenever you're ready tomorrow morning."),
        ],
        "beats": [
            _b(1.5, "gesture_wave_hello", "relaxed_side", "natural_drape", "inward_body", "soft_open", 0.24, "shoulder_wave", "raised_side", "forward_open", "spread_expressive", 0.64, -1.0, "joy_bright", 0.82, 0.70, 0.58, "open_sparkle", 3.0, -1.5, 3.0, 0.40),
            _b(2.0, "speech_cheerful_happy", "waist_center", "tucked_rib", "each_other", "soft_open", 0.32, "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.40, 0.9, "gentle_smile", 0.68, 0.56, 0.38, "open_sparkle", -1.5, 1.0, -2.0, 0.38),
        ],
    },
    {
        "category": "curious_clarifying_inquiry",
        "subtext_trap": False,
        "mood": "thoughtful_explain",
        "energy": 0.56,
        "train_topics": [
            ("Mình đang phân vân giữa việc giữ mô hình bốn lớp hay tám lớp cho bản chạy trực tiếp.", "Ở máy người dùng cuối cậu ưu tiên độ trễ dưới một mi-li-giây hơn hay ưu tiên thêm độ mượt vi mô ở ngón tay hơn?"),
            ("Có vẻ phần chuyển giữa hai câu dài đôi lúc vẫn hơi nhanh hơn nhịp thở một chút.", "Theo mắt cậu quan sát thì chỗ hơi gấp đó nằm ở cổ tay thu về hay ở nhịp xoay đầu vậy?"),
            ("Mình muốn bổ sung thêm một kịch bản hội thoại tự nhiên dài khoảng ba phút.", "Cậu muốn cuộc trò chuyện đó xoay quanh chủ đề đời thường buổi tối hay thảo luận công việc nghiên cứu?"),
            ("I'm torn between optimizing memory footprint first or refining facial micro-expressions.", "Which side feels like the bigger bottleneck on your target hardware right now?"),
        ],
        "eval_topics": [
            ("Mình định thêm bước kiểm tra chéo trên cả ba hình thái nhân vật khác chiều cao.", "Cậu muốn chấm tự động ngay sau mỗi chu kỳ huấn luyện hay gom vào cổng duyệt video cuối?"),
            ("Something about the transition into listening still feels slightly abrupt to me.", "Does it look like the hands drop too quickly, or is the mouth closing before the last syllable fades?"),
        ],
        "beats": [
            _b(1.8, "speech_pensive_thinking", "waist_center", "tucked_rib", "inward_body", "soft_open", 0.28, "chin_think", "tucked_rib", "inward_body", "lightly_grazing", 0.34, 0.9, "curious_wide", 0.32, 0.52, 0.54, "open_sparkle", 2.5, -1.0, 3.5, 0.34),
            _b(1.9, "speech_natural_explain", "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.38, "waist_center", "tucked_rib", "inward_body", "soft_open", 0.30, -0.8, "gentle_smile", 0.44, 0.48, 0.36, "open_sparkle", -2.0, 1.0, -2.0, 0.38),
        ],
    },
    {
        "category": "confident_poised_summary",
        "subtext_trap": False,
        "mood": "confident_proud",
        "energy": 0.68,
        "train_topics": [
            ("Sau khi đồng bộ lại toàn bộ ba mươi hai kênh điều khiển thì sai số khớp đã giảm rõ rệt rồi!", "Đúng như tụi mình dự đoán luôn, khi ngôn ngữ điều khiển khớp một-một với động học xương thì chuyển động vừa chuẩn vừa mượt."),
            ("Cả ba mẫu trang phục từ áo mỏng đến áo choàng dày đều không còn vết cắt xuyên vải nào nữa.", "Tuyệt vời thật sự, tách riêng xương gốc phổ quát với lớp đệm bề mặt theo từng nhân vật phát huy hiệu quả trọn vẹn rồi đó."),
            ("Bản kiểm tra khẩu hình theo sóng âm thực tế vừa khớp nhịp từng nguyên âm luôn.", "Vậy là lời nói, khẩu hình với ánh mắt đã hòa làm một nhịp tự nhiên rồi, bõ công tụi mình rà kỹ từng chi tiết!"),
            ("All the kinematic validation checks passed with smooth wrist velocity profiles!", "Clean data alignment really paid off—the hands flow naturally without a single snap or freeze."),
        ],
        "eval_topics": [
            ("Tốc độ suy luận vẫn giữ gọn dưới nửa mi-li-giây mỗi khung hình trên trình duyệt luôn cậu ạ!", "Vừa nhẹ vừa giữ trọn độ mềm mại năm tầng từ vai xuống ngón tay thế này là sẵn sàng đưa vào thực tế rồi!"),
            ("Zero half-closed eyelids across the entire smiling sequence on all three avatars!", "Separating cheek lift from upper-lid closure solved that uncanny squint right at the root!"),
        ],
        "beats": [
            _b(1.9, "speech_confident_proud", "low_open_hip", "tucked_rib", "up_supinated", "spread_expressive", 0.46, "wide_waist_spread", "tucked_rib", "up_supinated", "spread_expressive", 0.50, -1.1, "confident_smile", 0.74, 0.64, 0.48, "open_sparkle", -2.5, -1.0, 2.0, 0.42),
            _b(1.9, "speech_cheerful_happy", "chest_heart", "tucked_rib", "inward_body", "soft_open", 0.36, "waist_center", "tucked_rib", "inward_body", "soft_open", 0.32, 0.9, "gentle_smile", 0.70, 0.56, 0.38, "open_sparkle", 2.0, 1.0, -2.0, 0.40),
        ],
    },
    {
        "category": "attentive_backchannel_response",
        "subtext_trap": False,
        "mood": "calm_attentive",
        "energy": 0.44,
        "train_topics": [
            ("Để mình đọc lại đoạn ghi chú thiết kế này một lượt xem còn thiếu ý nào không nhé.", "Ừa, cậu cứ đọc thong thả đi, tớ đang nghe và đối chiếu theo từng mục cùng cậu đây."),
            ("Chỗ này mình cần suy nghĩ thêm vài giây trước khi chốt phương án.", "Cứ từ từ cân nhắc nha, không gấp đâu, khi nào cậu chốt xong cứ bảo tớ."),
            ("Mình kể từ đầu câu chuyện lúc sáng cho cậu dễ hình dung ngữ cảnh nhé.", "Tớ đang chăm chú nghe đây, cậu cứ kể tự nhiên từ lúc bắt đầu đi nha."),
            ("Let me think out loud through these two architecture trade-offs for a moment.", "Go right ahead—I'm listening closely, take all the time you need."),
        ],
        "eval_topics": [
            ("Đợi mình mở lại bảng kết quả hôm qua đối chiếu từng dòng một chút nha.", "Được luôn, tớ đợi ngay đây, cậu cần so dòng nào cứ đọc lên nhé."),
            ("Hold on, let me double-check my notes so I don't miss anything important.", "Take your time—I'm right here following along whenever you're ready."),
        ],
        "beats": [
            _b(1.8, "listening_backchannel_nod", "waist_center", "tucked_rib", "each_other", "soft_open", 0.22, "waist_center", "tucked_rib", "each_other", "soft_open", 0.24, -0.6, "gentle_smile", 0.38, 0.34, 0.24, "open_sparkle", 1.5, 2.0, 2.0, 0.48),
            _b(1.8, "speech_calm_reassure", "relaxed_side", "natural_drape", "inward_body", "soft_open", 0.20, "waist_center", "tucked_rib", "inward_body", "soft_open", 0.26, 0.5, "gentle_smile", 0.40, 0.34, 0.20, "open_sparkle", -1.0, 1.5, -1.5, 0.42),
        ],
    },
    # --- HELD-OUT OOD SUBTEXT REGIMES (100% unseen in Train & Val!) ---
    {
        "category": "ood_sarcastic_doubt_poised_rebuttal",
        "subtext_trap": True,
        "ood_only": True,
        "mood": "confident_proud",
        "energy": 0.66,
        "eval_topics": [
            ("Chắc mô hình nhỏ gọn thế này gặp câu nói ẩn ý là lại múa tay loạn xạ như kịch câm thôi nhỉ?", "Cậu cứ thử thách thoải mái đi nha—tớ biết tiết chế đúng chỗ cần nhấn chứ không vung tay thừa một nhịp nào đâu!"),
            ("Nghi lắm, chắc chỉ đứng yên một góc mới mượt chứ xoay sáu hướng là lộ lỗi cổ tay ngay chứ gì?", "Vậy thì mời cậu soi cận cảnh cả sáu hướng luôn nè, lòng bàn tay với khuỷu tay tớ vẫn chuẩn từng mi-li-mét nhé!"),
            ("I bet the moment someone uses dry sarcasm, your expression and gestures go completely out of sync.", "Oh really? Watch closely—calm posture, measured gesture, and not a single exaggerated wave in sight."),
        ],
        "beats": [
            _b(1.9, "speech_confident_proud", "hip_akimbo", "flared_out", "inward_body", "gentle_curl", 0.36, "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.44, -1.1, "confident_smile", 0.68, 0.62, 0.46, "open_sparkle", -3.0, -1.0, -2.5, 0.36),
            _b(2.0, "speech_present_guide", "waist_center", "tucked_rib", "inward_body", "soft_open", 0.32, "wide_waist_spread", "tucked_rib", "up_supinated", "spread_expressive", 0.46, 1.0, "gentle_smile", 0.64, 0.56, 0.38, "open_sparkle", 2.5, 0.5, 2.0, 0.38),
        ],
    },
    {
        "category": "ood_bittersweet_nostalgia_restraint",
        "subtext_trap": True,
        "ood_only": True,
        "mood": "warm_empathetic",
        "energy": 0.48,
        "eval_topics": [
            ("Nhìn lại những dòng code thử nghiệm đầu tiên từ mấy tháng trước tự nhiên thấy bồi hồi lạ lắm cậu ạ.", "Nhớ lại chặng đường dài tụi mình đi qua vừa thương những đêm thức trắng vừa tự hào thật nhẹ nhàng cậu nhỉ."),
            ("Sắp bảo vệ xong đồ án rồi, nghĩ đến lúc khép lại dự án này tự dưng thấy hơi lưu luyến.", "Mỗi cột mốc khép lại đều để lại chút bâng khuâng như vậy đó, nhưng kỷ niệm đẹp tụi mình làm cùng nhau thì còn mãi mà."),
            ("Looking back at our earliest prototypes feels strangely bittersweet now that we're near the finish line.", "It really does—every late night left its mark, and there's a quiet warmth in seeing how far we've come."),
        ],
        "beats": [
            _b(2.0, "gesture_heart_pose", "chest_heart", "tucked_rib", "inward_body", "lightly_grazing", 0.30, "waist_center", "tucked_rib", "inward_body", "soft_open", 0.24, -0.8, "gentle_smile", 0.32, 0.40, 0.52, "open_sparkle", -2.0, 2.5, 3.0, 0.38),
            _b(2.0, "speech_warm_empathetic", "waist_center", "tucked_rib", "each_other", "soft_open", 0.26, "low_open_hip", "tucked_rib", "up_supinated", "soft_open", 0.30, 0.7, "gentle_smile", 0.45, 0.38, 0.40, "open_sparkle", 1.5, 1.5, -2.0, 0.36),
        ],
    },
]


def _instantiate_plan(arch: dict[str, Any], rng: random.Random, defect_mode: str | None = None) -> HefTurnPlan:
    beats: list[HefBeatDirective] = []
    mood = arch["mood"]
    energy = round(max(0.25, min(0.92, arch["energy"] + rng.uniform(-0.04, 0.04))), 2)

    if defect_mode == "over_acting_theatrical":
        mood = "cheerful_joy"
        energy = 0.94
    elif defect_mode == "subtext_literal_misread":
        mood = "thoughtful_explain" if arch["mood"] != "thoughtful_explain" else "playful_tease"

    for idx, bs in enumerate(arch["beats"]):
        b = copy.deepcopy(bs)
        dur = round(max(1.1, b["dur"] + rng.uniform(-0.15, 0.18)), 2)
        val = round(max(-1.0, min(1.0, b["val"] + rng.uniform(-0.04, 0.04))), 2)
        aro = round(max(0.18, min(0.95, b["aro"] + rng.uniform(-0.04, 0.04))), 2)
        brow = round(max(0.05, min(0.95, b["brow"] + rng.uniform(-0.03, 0.03))), 2)
        lpl = round(max(0.15, min(0.85, b["lpl"] + rng.uniform(-0.04, 0.04))), 2)
        rpl = round(max(0.15, min(0.85, b["rpl"] + rng.uniform(-0.04, 0.04))), 2)
        gy = round(b["gy"] + rng.uniform(-1.0, 1.0), 1)
        gp = round(b["gp"] + rng.uniform(-0.8, 0.8), 1)
        gt = round(b["gt"] + rng.uniform(-0.8, 0.8), 1)

        if defect_mode == "over_acting_theatrical":
            # Exaggerated bilateral high waving / peace-sign on every beat!
            b["lz"], b["lel"], b["lp"], b["lfg"], lpl = "shoulder_wave", "raised_side", "forward_open", "spread_expressive", 0.92
            b["rz"], b["rel"], b["rp"], b["rfg"], rpl = "peace_cheek", "raised_side", "forward_open", "peace_v", 0.90
            b["intent"] = "gesture_wave_hello"
            b["fexpr"], val, aro = "joy_bright", 0.95, 0.95
        elif defect_mode == "stiff_frozen_mirror":
            # Robotic symmetrical freeze with near-zero pulse and zero head gaze!
            b["lz"] = b["rz"] = "relaxed_side"
            b["lel"] = b["rel"] = "natural_drape"
            lpl = rpl = 0.04
            gy = gp = gt = 0.0
            b["nod"] = 0.0
        elif defect_mode == "anatomical_violation":
            sub = rng.choice(["flip_wrist", "chicken_wing", "uncanny_lid"])
            if sub == "flip_wrist":
                b["lz"], b["lp"] = "temple_hair_tuck", "outward_flipped"
            elif sub == "chicken_wing":
                b["lz"], b["lel"] = "low_open_hip", "flared_out"
                b["rz"], b["rel"] = "waist_center", "raised_side"
            else:
                b["lid"] = "uncanny_half"
        elif defect_mode == "subtext_literal_misread":
            val = -0.62 if val > 0 else 0.88
            b["fexpr"] = "anxious_worried" if b["fexpr"] != "anxious_worried" else "joy_bright"
            b["lz"], b["lp"] = "temple_hair_tuck", "outward_flipped"

        beats.append(
            HefBeatDirective(
                speaker="ai",
                dur_sec=dur,
                intent=b["intent"],
                l_zone=b["lz"],
                l_elbow=b["lel"],
                l_palm=b["lp"],
                l_finger=b["lfg"],
                l_pulse=lpl,
                r_zone=b["rz"],
                r_elbow=b["rel"],
                r_palm=b["rp"],
                r_finger=b["rfg"],
                r_pulse=rpl,
                shift_cm=round(b["shift"] + rng.uniform(-0.2, 0.2), 1),
                face_expr=b["fexpr"],
                valence=val,
                arousal=aro,
                brow_raise=brow,
                lid_mode=b["lid"],
                gaze_yaw_deg=gy,
                gaze_pitch_deg=gp,
                gaze_tilt_deg=gt,
                nod_beat=round(b["nod"], 2),
            )
        )
    return HefTurnPlan(mood=mood, energy=energy, beats=beats)


def build_kinematic_dpo_pair(user_text: str, reply_text: str, seed: int = 2026) -> tuple[str, str]:
    rng = random.Random(seed)
    arch = CONVERSATIONAL_REGIMES[0]
    for cand in CONVERSATIONAL_REGIMES:
        all_p = cand.get("train_topics", []) + cand.get("eval_topics", [])
        if any(u[:14].lower() in user_text.lower() for u, _ in all_p):
            arch = cand
            break
    chosen = _instantiate_plan(arch, rng, defect_mode=None)
    defect = rng.choice(["over_acting_theatrical", "stiff_frozen_mirror", "anatomical_violation", "subtext_literal_misread"])
    rejected = _instantiate_plan(arch, rng, defect_mode=defect)
    ok_c, errs = validate_hef_plan_kinematics(chosen, check_restraint=True)
    assert ok_c, f"Chosen plan failed kinematics: {errs}"
    return serialize_hef_dsl(chosen), serialize_hef_dsl(rejected)


_NATURAL_CONTEXT_OPENERS_TRAIN = [
    "",
    "Này cậu, ",
    "À mà nè, ",
    "Thật ra là ",
    "Mình để ý thấy ",
    "Ngẫm lại thì ",
    "Cho mình hỏi xíu, ",
    "Hôm nay lúc làm việc, ",
]
_NATURAL_CONTEXT_CLOSERS_TRAIN = [
    "",
    " Cậu thấy sao?",
    " Mình nói thật lòng đó.",
    " Nghĩ mà thương ghê.",
    " Mong cậu góp ý giúp mình nhé.",
    " Cảm giác rõ ràng lắm luôn.",
]
_NATURAL_CONTEXT_OPENERS_VAL = [
    "",
    "Cậu ơi, ",
    "Nhân tiện đang nghỉ tay, ",
    "Lúc nãy vừa xem lại, ",
]
_NATURAL_CONTEXT_OPENERS_TEST = [
    "",
    "Nói nhỏ với cậu điều này nha, ",
    "Tổng kết buổi tối hôm nay, ",
    "Nhìn từ góc độ thực tế thì ",
]


def build_split_aligned_director_corpus(
    seed: int = 2026,
    samples_per_split: dict[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Builds zero-leakage `Train / Val / InDomain_Test / OOD_Test` conversational choreography splits:
    - Zero parenthetical split-ID watermarks (`(train_001)` removed completely!).
    - Strict topic-bank separation between `train_topics` and `eval_topics`.
    - Balanced 4-mode DPO preference negatives (over-acting, stiff mirror, subtext misread, anatomical error).
    """
    counts = samples_per_split or {"Train": 440, "Val": 70, "InDomain_Test": 70, "OOD_Test": 60}
    rng = random.Random(seed)

    in_dom = [r for r in CONVERSATIONAL_REGIMES if not r.get("ood_only")]
    ood_dom = [r for r in CONVERSATIONAL_REGIMES if r.get("ood_only")]
    defect_cycle = ("over_acting_theatrical", "stiff_frozen_mirror", "anatomical_violation", "subtext_literal_misread")

    out: dict[str, list[dict[str, Any]]] = {"Train": [], "Val": [], "InDomain_Test": [], "OOD_Test": []}

    for split_name, target_n in counts.items():
        pool = ood_dom if split_name == "OOD_Test" else in_dom
        for idx in range(target_n):
            arch = pool[idx % len(pool)]
            if split_name == "Train":
                topics = arch["train_topics"]
                u_base, r_base = topics[(idx // len(pool)) % len(topics)]
                is_en = u_base.isascii()
                op = "" if is_en else _NATURAL_CONTEXT_OPENERS_TRAIN[(idx // 3) % len(_NATURAL_CONTEXT_OPENERS_TRAIN)]
                cl = "" if is_en else _NATURAL_CONTEXT_CLOSERS_TRAIN[(idx // 7) % len(_NATURAL_CONTEXT_CLOSERS_TRAIN)]
                if op and u_base[0].isupper():
                    u_txt = op + u_base[0].lower() + u_base[1:] + cl
                else:
                    u_txt = op + u_base + cl
            elif split_name == "Val":
                topics = arch["eval_topics"]
                u_base, r_base = topics[0]
                is_en = u_base.isascii()
                op = "" if is_en else _NATURAL_CONTEXT_OPENERS_VAL[(idx // len(pool)) % len(_NATURAL_CONTEXT_OPENERS_VAL)]
                u_txt = (op + u_base[0].lower() + u_base[1:]) if (op and u_base[0].isupper()) else (op + u_base)
            elif split_name == "InDomain_Test":
                topics = arch["eval_topics"]
                u_base, r_base = topics[-1]
                is_en = u_base.isascii()
                op = "" if is_en else _NATURAL_CONTEXT_OPENERS_TEST[(idx // len(pool)) % len(_NATURAL_CONTEXT_OPENERS_TEST)]
                u_txt = (op + u_base[0].lower() + u_base[1:]) if (op and u_base[0].isupper()) else (op + u_base)
            else:
                topics = arch["eval_topics"]
                u_base, r_base = topics[(idx // len(pool)) % len(topics)]
                is_en = u_base.isascii()
                op = "" if is_en else _NATURAL_CONTEXT_OPENERS_TEST[(idx // 2) % len(_NATURAL_CONTEXT_OPENERS_TEST)]
                u_txt = (op + u_base[0].lower() + u_base[1:]) if (op and u_base[0].isupper()) else (op + u_base)

            chosen_plan = _instantiate_plan(arch, rng, defect_mode=None)
            defect_kind = defect_cycle[idx % len(defect_cycle)]
            rejected_plan = _instantiate_plan(arch, rng, defect_mode=defect_kind)
            dur_tot = round(sum(b.dur_sec for b in chosen_plan.beats), 2)
            restraint = round(compute_plan_restraint_ratio(chosen_plan), 4)

            prompt_compact = f"[HEF] USER: {u_txt}\nSPEAKER ({dur_tot:.1f}s): {r_base}\nPLAN:\n"
            out[split_name].append(
                {
                    "id": f"{split_name.lower()}_{idx:04d}",
                    "category": arch["category"],
                    "subtext_trap": bool(arch["subtext_trap"]),
                    "expected_mood": arch["mood"],
                    "defect_kind": defect_kind,
                    "restraint_ratio": restraint,
                    "user_text": u_txt,
                    "reply_text": r_base,
                    "duration_sec": dur_tot,
                    "prompt": prompt_compact,
                    "chosen_dsl": serialize_hef_dsl(chosen_plan),
                    "rejected_dsl": serialize_hef_dsl(rejected_plan),
                }
            )
    return out
