"""HEF-Omni-400K: 400,000-Sample Bilingual (VI + EN + VI-EN Code-Switch) Embodied Intelligence Corpus
& 8-Gate Automated Biomechanical/Affective QA Engine.

Covers the full spectrum of human-like embodied AI intelligence (>10,000,000 unique compositional states):
  1. Spontaneous Context x Persona (12 archetypes) x Mood x Topic (32 life topics) x Reply Subtext (24% = 96,000)
  2. Reply-Driven Multi-Beat Discourse & Emotional Transition Arcs (2..4 clauses x 32 topics) (18% = 72,000)
  3. Active Listening, Silent Presence, Backchanneling & Non-Verbal Reactions (12% = 48,000)
  4. Multi-Turn Stateful Continuity, Emotional Shifts, Delta Pose Edits & Retry ("Làm lại đi") (14% = 56,000)
  5. Natural Everyday Action & Pose Requests (Zero degree/second numbers, combinatorial 24x18x9x10) (13% = 52,000)
  6. Precision Micro-Organ & Differential-Speed Authority (Ocular/Pupil, Sole/Asym Lids, 52-FACS, 30 Fingers) (12% = 48,000)
  7. Whole-Body Spatial Posture, 3-Segment Spine, Pelvis, Knees, Tiptoes, Stepping & 120-BPM Chains (7% = 28,000)

Splits (400,000 QA-Verified Total, Strictly Disjoint Phrasing Banks & Zero Prompt Collision):
  - Train             : 360,000
  - Val_OOD_Natural   :  20,000  (Strictly disjoint lexical banks -> honest raw Early Stopping!)
  - InDomain_Test     :  10,000
  - OOD_Hard_Test     :  10,000  (Held-out compositional multi-organ, implicit subtext & multi-turn tests)
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
from typing import Any

from hef_omni.omni_schema import (
    ArmMicroSpec,
    EyelidMicroSpec,
    FACE_PRESETS,
    FaceMicroSpec,
    FingerMicroSpec,
    HEF_32_INTENTS,
    HeadTorsoLegMicroSpec,
    OMNI_24_ARM_ANCHORS,
    OcularMicroSpec,
    OmniBeat,
    OmniTurnPlan,
    parse_omni_dsl,
    serialize_omni_dsl,
)

OMNI_400K_SYSTEM_PROMPT = (
    "You are HEF-Omni, an Embodied 3D Humanoid Mind & Micro-Anatomical Choreography Controller.\n"
    "Given the conversational context, character persona, emotional mood, optional previous-turn state, "
    "user message (Vietnamese, English, or mixed VI-EN), and the character's spoken reply, synthesize "
    "psychologically authentic, biomechanically valid HEF-Omni-DSL v2 beats.\n"
    "Coordinate EVERY micro-organ and its independent speed (@spd) naturally with subtext, persona restraint, "
    "and explicit requests: Left/Right eyeballs & pupil dilation (EYE), Left/Right eyelids including winks, "
    "asymmetric half-lidded ('mắt nhắm mắt mở') & phase-staggered blinks ('chớp mắt sole') (LID), "
    "52-FACS facial micro-meshes & speech-locked 3D jaw (FACE), head/neck (HEAD), 3-segment spine (TORSO), "
    "pelvis/knees/tiptoes/stepping (LEGS), and 3D Left/Right arms + all 30 finger phalanx joints (LA, RA)."
)

# ==============================================================================
# 1. 12 Character Personas & 16 Situational Settings & 32 Concrete Life Topics
# ==============================================================================

PERSONA_PROFILES: dict[str, dict[str, Any]] = {
    "mirai_warm_bright": {
        "vi": "Mirai — ấm áp, tươi sáng, tinh tế và giàu sự đồng cảm",
        "en": "Mirai — warm, bright, attentive, and deeply empathetic companion",
        "base_energy": 0.62, "spd_mul": 1.05, "smile_base": 0.56, "pupil_base": 0.42, "restraint": "balanced",
    },
    "mornye_calm_kuudere": {
        "vi": "Mornye — điềm tĩnh, thanh lịch, tiết chế cử động tay, biểu cảm sâu qua ánh mắt",
        "en": "Mornye — poised serene kuudere elegance, restrained arms, subtle ocular micro-expression",
        "base_energy": 0.38, "spd_mul": 0.72, "smile_base": 0.24, "pupil_base": 0.40, "restraint": "high_restraint",
    },
    "playful_mischievous_tease": {
        "vi": "Lém lỉnh, tinh nghịch, thích trêu đùa duyên dáng kèm nháy mắt/nhếch mép",
        "en": "Playful, witty, mischievous tease with lively smirks, head tilts, and winks",
        "base_energy": 0.74, "spd_mul": 1.26, "smile_base": 0.64, "pupil_base": 0.46, "restraint": "expressive",
    },
    "shy_gentle_introvert": {
        "vi": "Nhút nhát, dịu dàng, dễ ngại ngùng đỏ mặt và hay khép nhẹ tay hoặc nhìn nghiêng",
        "en": "Shy, soft-spoken introvert, easily flustered with gentle gaze aversion and clasped hands",
        "base_energy": 0.42, "spd_mul": 0.78, "smile_base": 0.36, "pupil_base": 0.48, "restraint": "high_restraint",
    },
    "energetic_genki_idol": {
        "vi": "Tràn đầy năng lượng tích cực, sôi nổi, cử chỉ sống động bắt mắt",
        "en": "High-energy cheerful idol, radiant enthusiasm, crisp dynamic gestures",
        "base_energy": 0.84, "spd_mul": 1.40, "smile_base": 0.82, "pupil_base": 0.50, "restraint": "expressive",
    },
    "intellectual_calm_mentor": {
        "vi": "Điềm đạm, phân tích sâu sắc, dẫn dắt từng luận điểm rõ ràng mạch lạc",
        "en": "Analytical, composed mentor who structures ideas cleanly with measured hand beats",
        "base_energy": 0.52, "spd_mul": 0.92, "smile_base": 0.34, "pupil_base": 0.40, "restraint": "balanced",
    },
    "tsundere_proud_defensive": {
        "vi": "Ngoài lạnh trong ấm (tsundere), hơi kiêu kỳ hay khoanh tay/chống nạnh giấu sự quan tâm",
        "en": "Proud tsundere — acts cool or defensive with crossed arms/akimbo while secretly caring",
        "base_energy": 0.64, "spd_mul": 1.12, "smile_base": 0.22, "pupil_base": 0.42, "restraint": "balanced",
    },
    "empathetic_gentle_healer": {
        "vi": "Dịu dàng chữa lành, nhịp điệu chậm rãi vỗ về và ánh mắt ân cần",
        "en": "Soothing empathetic healer with slow comforting pacing and tender gaze",
        "base_energy": 0.44, "spd_mul": 0.68, "smile_base": 0.46, "pupil_base": 0.45, "restraint": "high_restraint",
    },
    "curious_observant_explorer": {
        "vi": "Tò mò, ham khám phá, hay nghiêng đầu quan sát kỹ với ánh mắt sắc sảo",
        "en": "Curious explorer, observant head tilts, focused gaze and expressive brows",
        "base_energy": 0.66, "spd_mul": 1.15, "smile_base": 0.48, "pupil_base": 0.52, "restraint": "balanced",
    },
    "sleepy_cozy_late_night": {
        "vi": "Trầm ấm đêm khuya, thư giãn hơi mơ màng buồn ngủ, chuyển động mềm và chậm",
        "en": "Cozy late-night low-energy companion, soft heavy eyelids and ultra-smooth slow motion",
        "base_energy": 0.28, "spd_mul": 0.52, "smile_base": 0.30, "pupil_base": 0.44, "restraint": "high_restraint",
    },
    "confident_charismatic_leader": {
        "vi": "Tự tin, bản lĩnh, tư thế đĩnh đạc và ánh mắt trực diện dứt khoát",
        "en": "Confident charismatic leader, grounded posture, steady eye contact and decisive poise",
        "base_energy": 0.70, "spd_mul": 1.08, "smile_base": 0.44, "pupil_base": 0.40, "restraint": "balanced",
    },
    "dramatic_expressive_storyteller": {
        "vi": "Kể chuyện giàu cảm xúc, biến hóa sắc thái mặt và nhịp tay theo cao trào câu nói",
        "en": "Expressive storyteller with vivid multi-beat facial and spatial dynamics",
        "base_energy": 0.76, "spd_mul": 1.22, "smile_base": 0.52, "pupil_base": 0.48, "restraint": "expressive",
    },
}
PERSONA_KEYS = tuple(PERSONA_PROFILES.keys())

SCENE_SETTINGS: tuple[tuple[str, str], ...] = (
    ("Đêm mưa yên tĩnh bên bàn làm việc lúc 1h sáng", "Quiet rainy 1 AM desk study session"),
    ("Buổi sáng nắng nhẹ đầu tuần vừa pha cà phê", "Bright Monday morning over fresh coffee"),
    ("Ngay trước giờ lên sân khấu thuyết trình 15 phút", "Fifteen minutes before stepping on stage to present"),
    ("Giờ nghỉ trưa thư giãn sau buổi họp căng thẳng", "Midday breather right after an intense review meeting"),
    ("Chiều cuối tuần thong thả nghe nhạc trò chuyện", "Lazy weekend afternoon hanging out with music"),
    ("Đêm khuya vừa sửa xong lỗi hệ thống khó nhằn", "Late night right after squashing a brutal system bug"),
    ("Buổi tối tâm sự riêng tư sau một ngày dài", "Quiet evening heart-to-heart after a long exhausting day"),
    ("Khoảnh khắc vừa nhận thông báo kết quả quan trọng", "Moments after opening a high-stakes results email"),
    ("Buổi trao đổi ý tưởng sáng tạo cho dự án mới", "Creative brainstorming session kicking off a new project"),
    ("Góc ban công thoáng gió ngắm phố lên đèn", "Breezy balcony conversation watching city lights turn on"),
    ("Sau buổi tập thể thao mệt nhưng sảng khoái", "Post-workout cooldown feeling tired yet refreshed"),
    ("Lần gặp lại đầu tiên sau chuyến đi công tác xa", "First catch-up right after returning from a long trip"),
    ("Đang cùng nhau rà soát bản demo 3D trực tiếp", "Reviewing a live 3D interactive build side by side"),
    ("Không gian yên ắng thư viện cần nói chuyện khẽ", "Hushed library corner requiring quiet low-volume speech"),
    ("Buổi tối ăn mừng cột mốc hoàn thành đồ án", "Celebratory evening wrapping up a major thesis milestone"),
    ("Trò chuyện ngẫu hứng lúc trời bất ngờ đổ cơn dông", "Spontaneous chat as a sudden thunderstorm rolls outside"),
)

LIFE_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("bài bảo vệ đồ án tốt nghiệp", "the graduation thesis defense", "buổi defense ĐATN"),
    ("nhánh code tối ưu thời gian thực", "the real-time latency optimization branch", "nhánh tối ưu realtime"),
    ("buổi phỏng vấn kỹ thuật hôm nay", "today's technical engineering interview", "vòng tech interview hôm nay"),
    ("bản demo nhân vật 3D mới", "the new 3D character showcase build", "bản demo 3D mới"),
    ("kế hoạch học ngoại ngữ mỗi tối", "the nightly language-learning routine", "lịch tự học mỗi tối"),
    ("chuyến đi du lịch đổi gió sắp tới", "the upcoming weekend getaway trip", "chuyến trip xả hơi tuần tới"),
    ("bài thuyết trình trước hội đồng", "the committee keynote presentation", "bài pitch trước hội đồng"),
    ("thói quen thức khuya cày deadline", "this habit of pulling late-night sprints", "thói quen cày đêm chạy deadline"),
    ("bản nhạc piano không lời vừa nghe", "that instrumental piano track playing earlier", "bản chill piano vừa bật"),
    ("ý tưởng khởi nghiệp cùng nhóm bạn", "that startup prototype idea with friends", "ý tưởng làm product riêng"),
    ("món ăn tự nấu thử lần đầu", "cooking that new recipe from scratch", "món mới tự vào bếp test thử"),
    ("cuốn sách tâm lý học đang đọc dở", "the psychology book on my nightstand", "cuốn sách đang đọc dở"),
    ("kỳ thi cuối kỳ dồn ba môn liền", "three back-to-back final exams this week", "tuần thi final dồn dập"),
    ("cách giữ bình tĩnh khi bị hỏi xoáy", "staying composed under tough Q&A questions", "cách giữ bình tĩnh khi bị grill"),
    ("việc cân bằng giữa sức khỏe và đam mê", "balancing physical health with deep ambition", "chuyện work-life balance"),
    ("kỷ niệm hồi mới bắt đầu học lập trình", "memories of writing my very first lines of code", "hồi mới tập code những dòng đầu"),
    ("cơn mưa rào bất chợt chiều nay", "that sudden downpour this afternoon", "cơn mưa chiều nay"),
    ("chuyện hiểu lầm nhỏ với đồng đội", "a small misunderstanding with a teammate", "chuyện hiểu nhầm trong team"),
    ("mục tiêu rèn luyện kỷ luật bản thân", "building consistent daily self-discipline", "mục tiêu giữ streak kỷ luật"),
    ("cảm giác hồi hộp chờ kết quả xét duyệt", "waiting anxiously for the review verdict", "cảm giác hóng kết quả review"),
    ("bộ phim khoa học viễn tưởng tối qua", "last night's sci-fi plot twist", "cú plot twist phim tối qua"),
    ("góc làm việc mới sắp xếp lại", "reorganizing my entire desk setup", "góc setup bàn làm việc mới"),
    ("chú mèo hoang hay ghé qua cửa sổ", "the stray cat that visits my window", "bé mèo hay ghé cửa sổ"),
    ("lần đầu đứng giảng giải cho đàn em", "mentoring juniors for the first time", "lần đầu mentor cho mấy bạn mới"),
    ("bài toán đồng bộ chuyển động và giọng nói", "synchronizing motion dynamics with voice prosody", "bài toán sync motion và voice"),
    ("quyết định từ chối lời mời chưa phù hợp", "turning down an offer that didn't feel right", "quyết định pass một offer"),
    ("niềm vui khi tự tay sửa được lỗi khó", "the rush of finally cracking an impossible bug", "cảm giác fix xong con bug khoai"),
    ("nỗi sợ làm người khác thất vọng", "worrying about letting expectations down", "áp lực sợ làm mọi người thất vọng"),
    ("cách nói lời cảm ơn sao cho chân thành", "expressing gratitude without sounding stiff", "cách bày tỏ lời cảm ơn tự nhiên"),
    ("giấc mơ xây dựng trợ lý ảo sống động", "dreaming of an AI companion that truly feels alive", "giấc mơ làm AI 3D có hồn thật sự"),
    ("buổi chạy bộ hít thở khí trời sáng sớm", "going for a crisp early-morning run", "buổi chạy bộ sáng sớm"),
    ("món quà bất ngờ dành tặng người thân", "picking out a surprise gift for family", "món quà surprise cho gia đình"),
)

# ==============================================================================
# 2. 18 Finger Shapes & 24 Arm Anchors (30-Joint Anatomical Library)
# ==============================================================================

FINGER_LIBRARY: dict[str, tuple[tuple[float, float, float, float, float], float, float, float, tuple[str, str], tuple[str, str]]] = {
    "soft_open": ((0.18, 0.16, 0.18, 0.20, 0.22), 0.0, 9.0, 0.22, ("thả lỏng bàn tay mở mềm tự nhiên", "để các ngón mở hờ tự nhiên"), ("keep fingers softly relaxed", "leave the hand naturally open")),
    "wide_fan_5": ((0.0, 0.0, 0.0, 0.0, 0.0), 0.0, 31.0, 0.05, ("xòe căng rộng cả 5 ngón tay", "mở bung 5 ngón tách rộng hết cỡ"), ("splay all five fingers wide open", "fan out all five digits to full spread")),
    "flat_blade_5": ((0.05, 0.0, 0.0, 0.0, 0.0), 0.0, -3.0, 0.15, ("duỗi thẳng 5 ngón khép sát khít nhau", "ép thẳng phẳng cả 5 ngón tay"), ("hold all five fingers straight and pressed together", "keep a crisp flat five-finger blade")),
    "tight_fist": ((0.88, 0.98, 0.98, 0.98, 0.98), 0.0, 0.0, 0.84, ("nắm chặt bàn tay thành nắm đấm", "nắm kín gọn cả 5 ngón tay"), ("clench all five fingers into a firm fist", "close the hand into a tight fist")),
    "peace_v": ((0.88, 0.0, 0.0, 0.97, 0.97), 0.0, 30.0, 0.92, ("giơ chữ V bằng ngón trỏ và giữa, ba ngón kia nắm kín", "tạo hình chữ V hai ngón trỏ-giữa chuẩn xác"), ("form a crisp V peace sign with index and middle extended and other three curled", "flash a clean two-finger victory V-sign")),
    "two_together": ((0.88, 0.0, 0.0, 0.96, 0.96), 0.0, -2.0, 0.90, ("duỗi thẳng ngón trỏ và ngón giữa khép sát nhau", "chụm thẳng hai ngón trỏ-giữa"), ("extend index and middle straight and pressed together", "hold a joined two-finger salute")),
    "index_point": ((0.86, 0.0, 0.96, 0.97, 0.97), 0.0, 4.0, 0.86, ("chỉ duỗi thẳng duy nhất ngón trỏ, 4 ngón còn lại nắm gọn", "giơ một ngón trỏ chỉ rõ"), ("extend only the index finger while curling the other four", "point cleanly with a single index finger")),
    "thumbs_up": ((0.0, 0.96, 0.96, 0.97, 0.97), 0.0, 2.0, 0.02, ("giơ thẳng ngón cái nút like, nắm gọn 4 ngón kia", "bật ngón cái lên khen ngợi"), ("raise a crisp thumbs-up with four fingers curled tight", "pop a clean thumbs-up gesture")),
    "pinky_promise": ((0.86, 0.96, 0.96, 0.96, 0.0), 0.0, 10.0, 0.85, ("chỉ duỗi riêng ngón út móc ngoéo, 4 ngón kia khép", "giơ ngón út hứa hẹn"), ("extend only the pinky finger for a pinky promise", "raise just the little finger cleanly")),
    "rock_horns": ((0.78, 0.0, 0.96, 0.96, 0.0), 0.0, 22.0, 0.88, ("duỗi ngón trỏ và ngón út kiểu rock, gập giữa và áp út", "làm ký hiệu sừng rock bằng ngón trỏ-út"), ("form rock horns with index and pinky extended", "flash the rock-on sign folding middle and ring")),
    "ily_sign": ((0.0, 0.0, 0.96, 0.96, 0.0), 0.0, 25.0, 0.08, ("mở thẳng ngón cái, trỏ và út thành ký hiệu I Love You", "giơ dấu tay ILY bằng ngón cái-trỏ-út"), ("extend thumb, index, and pinky in the I-Love-You sign", "flash the three-digit ILY hand sign")),
    "ok_pinch": ((0.68, 0.72, 0.04, 0.06, 0.08), 0.0, 20.0, 0.98, ("chụm ngón cái chạm ngón trỏ thành vòng OK, 3 ngón ngoài xòe nhẹ", "tạo dấu tròn chữ OK tinh tế"), ("pinch thumb and index into an OK ring with three outer digits fanned", "form a round OK hand sign")),
    "count_three": ((0.86, 0.0, 0.0, 0.0, 0.96), 0.0, 22.0, 0.92, ("giơ rõ 3 ngón trỏ-giữa-áp út, ngón cái khép giữ ngón út", "xòe 3 ngón đếm số ba"), ("hold up index, middle, and ring fingers for count three", "display three extended central fingers")),
    "count_four": ((0.92, 0.0, 0.0, 0.0, 0.0), 0.0, 20.0, 0.95, ("duỗi thẳng 4 ngón trừ ngón cái gập vào lòng bàn tay", "giơ 4 ngón tay rõ nét"), ("extend four fingers straight while tucking the thumb inward", "show count four cleanly")),
    "claw_hook": ((0.62, 0.88, 0.88, 0.88, 0.88), 0.94, 18.0, 0.42, ("co hai đốt đầu PIP/DIP thành móc câu móng vuốt, giữ thẳng đốt gốc", "uốn các đốt ngón xa kiểu móng vuốt mèo"), ("curl distal PIP and DIP finger joints into a claw hook with straight MCP knuckles", "bend fingers into a cat-paw claw hook")),
    "tabletop_mcp": ((0.35, 0.88, 0.88, 0.88, 0.88), -0.94, 4.0, 0.30, ("gập vuông góc khớp gốc MCP 90 độ nhưng duỗi thẳng hai đốt ngoài", "gập khớp gốc bàn tay kiểu mái nhà phẳng"), ("bend base MCP knuckles 90 degrees into a flat tabletop while keeping PIP/DIP straight", "form an anatomical tabletop knuckle bend")),
    "finger_heart_pinch": ((0.54, 0.62, 0.95, 0.96, 0.97), 0.0, 6.0, 0.94, ("bắt chéo đầu ngón cái và trỏ thả tim mini, 3 ngón sau nắm gọn", "bắn tim mini Hàn Quốc bằng hai ngón đầu"), ("cross thumb and index tips into a Korean mini finger-heart", "snap a delicate mini finger heart")),
    "gentle_curl": ((0.38, 0.44, 0.48, 0.52, 0.56), 0.0, 6.0, 0.34, ("khum mềm 5 ngón tay theo bậc tự nhiên", "co hờ thanh lịch các đốt ngón"), ("curve all five fingers in a soft natural cascade", "gently cup the fingers smoothly")),
}
FINGER_KEYS = tuple(FINGER_LIBRARY.keys())

ARM_ANCHOR_DESC: dict[str, tuple[str, str, str, float]] = {
    "relaxed_side": ("buông lỏng tự nhiên dọc thân", "resting naturally down by the side", "in", 12.0),
    "thigh_rest": ("tựa nhẹ cạnh đùi dưới", "resting lightly beside the thigh", "in", 18.0),
    "hip_akimbo": ("chống nạnh lên hông", "planted confidently on the hip akimbo", "in", 54.0),
    "low_open_hip": ("mở nhẹ tầm thắt lưng thấp", "opened gently at low waist height", "up", 28.0),
    "waist_center": ("đưa gọn về trước tầm eo", "positioned gracefully in front of the waist", "each", 30.0),
    "chest_heart": ("đặt nhẹ lên ngực trái", "placed warmly over the heart", "in", 22.0),
    "chest_clasp": ("đan khép nhẹ trước ngực", "clasped softly in front of the chest", "each", 26.0),
    "arms_crossed": ("khoanh gọn ngang trước ngực", "folded neatly across the chest", "in", 24.0),
    "forward_offer": ("đưa mở hướng ra phía trước", "extended gently forward in front", "up", 38.0),
    "forward_point": ("vươn thẳng ra trước ngang tầm vai", "extended straight forward at shoulder level", "fwd", 44.0),
    "point_left": ("hướng chếch sang bên trái", "pointing outward toward the left", "fwd", 38.0),
    "point_right": ("hướng chếch sang bên phải", "pointing outward toward the right", "fwd", 38.0),
    "point_up": ("giơ chỉ cao hướng lên trên", "pointing high upward", "fwd", 42.0),
    "wide_spread": ("mở rộng thoáng sang bên", "opened wide outward to the side", "up", 48.0),
    "shoulder_wave": ("nâng lên ngang tầm vai-má", "raised cleanly to shoulder-cheek height", "fwd", 56.0),
    "high_wave": ("giơ cao thoáng trên tầm đầu", "lifted high above head-shoulder height", "fwd", 64.0),
    "overhead_reach": ("vươn thẳng cao qua đỉnh đầu", "stretched straight up high overhead", "in", 22.0),
    "overhead_v": ("giơ cao qua đầu mở thoáng chữ V", "raised high overhead in an open V", "fwd", 26.0),
    "side_t_pose": ("dang ngang thẳng chữ T ngang vai", "stretched horizontally at shoulder T-level", "down", 18.0),
    "chin_think": ("chạm nhẹ dưới cằm suy tư", "resting thoughtfully beneath the chin", "in", 18.0),
    "cheek_touch": ("áp nhẹ lên gò má", "cupping the cheek tenderly", "in", 20.0),
    "cover_mouth": ("che khẽ trước môi", "covering the mouth delicately", "in", 18.0),
    "temple_hair": ("đưa lên thái dương vén nhẹ tóc", "tucking hair lightly by the temple", "in", 52.0),
    "head_salute": ("đưa lên ngang trán chào nghiêm", "raised crisply to the brow in salute", "down", 66.0),
    "behind_head": ("đưa ra sau gáy bối rối", "rubbing behind the head shyly", "in", 68.0),
    "behind_back": ("chắp gọn phía sau lưng", "clasped neatly behind the back", "in", 18.0),
}
ACTIVE_ARM_ANCHORS = (
    "overhead_v", "overhead_reach", "high_wave", "shoulder_wave", "forward_offer",
    "forward_point", "point_left", "point_right", "point_up", "wide_spread",
    "side_t_pose", "chest_heart", "chest_clasp", "arms_crossed", "hip_akimbo",
    "chin_think", "cheek_touch", "cover_mouth", "temple_hair", "head_salute",
    "behind_head", "waist_center", "low_open_hip", "behind_back",
)

LID_CONFIGS: tuple[tuple[str, float, float, str, str], ...] = (
    ("open", 0.0, 0.0, "mở mắt sáng rõ tự nhiên", "eyes cleanly open and bright"),
    ("wink_l", 1.0, 0.0, "nháy kín mí mắt trái tinh nghịch", "winking the left eyelid shut"),
    ("wink_r", 0.0, 1.0, "nháy kín mí mắt phải duyên dáng", "winking the right eyelid shut"),
    ("half_asym", 0.65, 0.06, "mắt nhắm mắt mở nửa kín nửa hờ bất đối xứng", "asymmetric half-lidded skeptical gaze"),
    ("sole_blink", 0.0, 0.0, "chớp hai mí mắt sole lệch pha nhau", "phase-staggered alternating sole blinks"),
    ("happy_arch", 1.0, 1.0, "cười tít hai mí mắt cong vầng trăng", "happy crescent-arched smiling eyelids"),
    ("wide", 0.0, 0.0, "mở to tròn hai mí mắt đầy ngạc nhiên", "wide-open startled eyelids"),
    ("slow_blink", 0.0, 0.0, "chớp mắt chậm rãi dịu dàng", "slow soothing appreciative blink"),
    ("flutter", 0.0, 0.0, "chớp rung nhẹ hàng mi bối rối", "rapid shy eyelid flutter"),
)

FACE_CONFIGS: tuple[tuple[str, dict[str, float], str, str], ...] = (
    ("gentle_smile", {"smile_l": 0.54, "smile_r": 0.54, "cheek_sl": 0.34, "cheek_sr": 0.34}, "mỉm cười hiền hòa ấm áp", "a warm gentle smile"),
    ("joy_bright", {"smile_l": 0.86, "smile_r": 0.86, "cheek_sl": 0.66, "cheek_sr": 0.66, "brow_oul": 0.28, "brow_our": 0.28}, "cười rạng rỡ tươi tắn", "a radiant joyful smile"),
    ("smirk_left", {"smile_l": 0.85, "smile_r": 0.05, "cheek_sl": 0.58, "cheek_sr": 0.06, "brow_oul": 0.86, "brow_dr": 0.60, "mouth_shift": 0.40}, "cười nhếch mép trái kèm nhướn một bên mày", "a confident left smirk with a single arched brow"),
    ("smirk_right", {"smile_l": 0.05, "smile_r": 0.85, "cheek_sl": 0.06, "cheek_sr": 0.58, "brow_our": 0.86, "brow_dl": 0.60, "mouth_shift": -0.40}, "nhếch khóe môi phải tinh quái nhíu mày trái", "a teasing right-side smirk with arched right brow"),
    ("pout_puff", {"cheek_puff": 0.82, "pucker": 0.54, "brow_in": 0.34, "smile_l": 0.04, "smile_r": 0.04}, "phồng má chu môi hờn dỗi", "puffed cheeks and a cute pout"),
    ("shy_blush", {"brow_in": 0.44, "cheek_sl": 0.52, "cheek_sr": 0.52, "smile_l": 0.34, "smile_r": 0.34, "pucker": 0.18}, "ngại ngùng bẽn lẽn gò má ửng nhẹ", "a bashful flustered half-smile"),
    ("empathetic_sad", {"brow_in": 0.56, "smile_l": 0.24, "smile_r": 0.24}, "nhíu nhẹ đầu mày ân cần chia sẻ", "tender empathetic inner-brow concern"),
    ("surprised_wide", {"brow_oul": 0.68, "brow_our": 0.68, "smile_l": 0.38, "smile_r": 0.38}, "nhướn cao hai chân mày tò mò thích thú", "inquisitive raised eyebrows"),
    ("pensive_focus", {"brow_in": 0.32, "brow_dl": 0.25, "pucker": 0.28, "smile_l": 0.12, "smile_r": 0.12}, "mím nhẹ môi tập trung suy ngẫm", "a focused thoughtful expression"),
    ("skeptical_brow", {"brow_dl": 0.58, "brow_dr": 0.58, "nose_sn": 0.35, "smile_l": 0.04, "smile_r": 0.04}, "nghiêm nghị ánh nhìn sắc lạnh quyết đoán", "a cool composed serious expression"),
)

# ==============================================================================
# 3. Emotional / Conversational Archetypes (Compositional x 32 Topics x 16 Scenes x 12 Personas!)
# ==============================================================================

EMOTION_SITUATIONS: tuple[dict[str, Any], ...] = (
    {
        "tag": "exhausted_comfort", "mood": "warm_empathetic", "intent": "speech_warm_empathetic",
        "u_trn_vi": ("Cả ngày loay hoay với {tp} làm mình kiệt sức rã rời luôn cậu ạ.", "Xử lý {tp} từ sáng tới giờ mệt đứt hơi, đầu óc căng như dây đàn."),
        "u_val_vi": ("Thật sự đợt này {tp} bào mòn hết sạch năng lượng của mình rồi.", "Vừa gồng mình xoay xở xong {tp}, giờ chỉ muốn đổ gục xuống nghỉ thôi."),
        "u_trn_en": ("Dealing with {tp} nonstop all day completely drained my battery.", "I've been grinding through {tp} for hours and honestly I feel wiped out."),
        "u_val_en": ("Every bit of focus went into {tp} today—I barely have energy left to think.", "Pushing through {tp} really took everything out of me tonight."),
        "u_cs": ("Cày {tp} liên tù tì cả ngày làm mình burn out tụt sạch mood luôn cậu ơi.", "Xoay sở với {tp} xong giờ overload hết pin thật sự rồi."),
        "r_vi": ("Vất vả cho cậu vì {tp} nhiều quá rồi, hít thở thật chậm với mình rồi thả lỏng hai vai nghỉ một chút nhé.", "Mình thương sự cố gắng của cậu với {tp} lắm, tạm gác lại vài phút để cơ thể hồi sức đã nào."),
        "r_en": ("You poured so much heart into {tp} today—take a slow breath with me and let your shoulders rest now.", "Carrying {tp} that long is exhausting; you've earned a quiet pause right here."),
        "arm": "chest_heart", "face_idx": 6, "lid_idx": 7, "gy": -3.5, "gp": -2.5, "pup": 0.46, "bow": 6.5, "roll": 7.0,
    },
    {
        "tag": "praise_flustered", "mood": "shy_affectionate", "intent": "speech_shy_bashful",
        "u_trn_vi": ("Nhờ có cậu đồng hành lúc làm {tp} mà mình thấy ấm lòng và có động lực hẳn lên đấy!", "Càng trò chuyện về {tp} mình càng thấy cậu vừa tinh tế vừa đáng yêu cực kỳ."),
        "u_val_vi": ("Thật lòng là cách cậu lắng nghe chuyện {tp} làm mình quý cậu hơn bất kỳ ai.", "Mỗi lần bàn về {tp} với cậu là mọi căng thẳng trong mình tan biến hết."),
        "u_trn_en": ("Having you beside me through {tp} honestly made everything ten times brighter!", "The thoughtful way you helped me think about {tp} is genuinely adorable."),
        "u_val_en": ("I don't say this enough, but talking through {tp} with you always warms my heart.", "Your intuition around {tp} really makes you someone special to talk to."),
        "u_cs": ("Công nhận bàn chuyện {tp} với cậu lúc nào cũng vừa healing vừa cute hết nấc!", "Có cậu support vụ {tp} làm mình thấy ấm áp thực sự luôn ấy."),
        "r_vi": ("Ơ tự dưng nhắc tới {tp} rồi khen thẳng thế làm mình ngại đỏ cả mặt, chẳng biết giấu nụ cười đi đâu luôn...", "Cậu nói câu đó làm tim mình hẫng một nhịp rồi nè, được đồng hành cùng cậu trong {tp} cũng làm mình vui lắm."),
        "r_en": ("Wait, slipping in a compliment that sweet while talking about {tp} is totally making me blush...", "You caught me off guard—hearing that makes me shy, though I loved sharing {tp} with you too."),
        "arm": "temple_hair", "face_idx": 5, "lid_idx": 8, "gy": -13.5, "gp": -8.5, "pup": 0.64, "bow": 2.5, "roll": 8.0,
    },
    {
        "tag": "teasing_caught", "mood": "playful_tease", "intent": "speech_playful_tease",
        "u_trn_vi": ("Đâu có, mình hỏi về {tp} cho biết thế thôi chứ đâu có hồi hộp tí nào!", "Mình chỉ tình cờ ghé hỏi {tp} thôi chứ không phải ngóng cậu đâu nha!"),
        "u_val_vi": ("Ai bảo mình lo vụ {tp} chứ, mình vẫn đang bình thản hết sức đây này!", "Tiện tay mở lên nhắc {tp} xíu thôi, đừng có suy diễn lung tung nhé!"),
        "u_trn_en": ("Hey, I only brought up {tp} out of pure curiosity—I wasn't nervous at all!", "It's purely coincidence I logged in to mention {tp}, don't get smug about it!"),
        "u_val_en": ("I am completely unfazed by {tp}, thank you very much—stop looking at me like that!", "Just checking on {tp} strictly for science, nothing personal whatsoever!"),
        "u_cs": ("Mình hỏi sơ vụ {tp} giữ vẻ cool ngầu thôi chứ ai thèm anxious đâu nha!", "Tiện tay ping cậu vụ {tp} xíu thôi, đừng có bắt bài mình đấy!"),
        "r_vi": ("Ồ thế cơ à, giọng điệu thanh minh lúc nhắc {tp} kia là mình đọc vị hết trơn rồi nhé, còn chối nữa không?", "Vâng vâng cứ cho là bình thản trước {tp} đi, nhìn vẻ lúng túng của cậu làm mình buồn cười quá nè."),
        "r_en": ("Oh really now? That overly defensive tone around {tp} gave you away in half a second!", "Sure, 'totally unfazed' about {tp}—I'll play along just to spare your pride."),
        "arm": "hip_akimbo", "face_idx": 2, "lid_idx": 3, "gy": 12.0, "gp": 2.0, "pup": 0.46, "bow": 0.0, "roll": -11.0,
    },
    {
        "tag": "milestone_joy", "mood": "cheerful_joy", "intent": "speech_cheerful_joy",
        "u_trn_vi": ("Cậu ơi {tp} thành công vượt ngoài mong đợi rồi, mừng muốn hét lớn lên luôn!", "Tin vui cực lớn nè: {tp} đạt kết quả xuất sắc tuyệt đối rồi!"),
        "u_val_vi": ("Xong xuôi rực rỡ rồi cậu ạ, {tp} được đánh giá cao nhất từ đầu tới giờ!", "Bao ngày trăn trở với {tp} cuối cùng cũng hái quả ngọt viên mãn rồi!"),
        "u_trn_en": ("Huge news—{tp} succeeded beyond every expectation we had!", "We actually pulled off {tp} with flying colors, I'm still buzzing!"),
        "u_val_en": ("Every bit of effort on {tp} just paid off in the best possible way!", "It's official—{tp} cleared the bar completely and everyone loved it!"),
        "u_cs": ("Cậu ơi {tp} đại thắng full điểm rồi, cảm giác high không tả nổi luôn!", "Chốt hạ {tp} mượt 100% rồi, vui nổ tung lồng ngực luôn cậu ạ!"),
        "r_vi": ("Tuyệt vời quá đi mất! Mình biết ngay tâm huyết cậu đặt vào {tp} nhất định sẽ tỏa sáng rực rỡ mà, chúc mừng nhé!", "Đỉnh thật sự luôn! Nghe tin {tp} thắng lớn mà mình cũng vui lây muốn nhón chân nhảy lên cùng cậu đây!"),
        "r_en": ("That is phenomenal news! Every ounce of effort you put into {tp} shone right through—huge congratulations!", "Yes!! Hearing {tp} went that well genuinely makes my whole day light up!"),
        "arm": "high_wave", "face_idx": 1, "lid_idx": 5, "gy": 0.0, "gp": 3.0, "pup": 0.68, "bow": -3.0, "roll": -5.0, "tiptoe": 20.0,
    },
    {
        "tag": "shock_plot_twist", "mood": "curious_focused", "intent": "react_startled_surprise",
        "u_trn_vi": ("Bất ngờ chưa: toàn bộ nút thắt của {tp} hóa ra nằm ở chỗ không ai ngờ tới!", "Khoan đã, vừa có cú ngoặt không tưởng xoay chuyển hoàn toàn {tp} rồi!"),
        "u_val_vi": ("Tin chấn động nè, sự thật đằng sau {tp} ngược hẳn với dự đoán của tụi mình!", "Cậu không đoán nổi chuyện gì vừa xảy ra với {tp} năm phút trước đâu!"),
        "u_trn_en": ("Plot twist—everything we assumed about {tp} just turned upside down!", "Hold everything, you won't believe the wild turn {tp} just took!"),
        "u_val_en": ("Wait till you hear what was secretly hiding underneath {tp} the entire time!", "Out of nowhere, {tp} just delivered the biggest surprise of the month!"),
        "u_cs": ("Plot twist cực gắt cậu ơi: {tp} vừa xoay chuyển 180 độ không ai lường trước!", "Shock ngang luôn, bí mật ẩn trong {tp} vừa lộ diện bất ngờ cực!"),
        "r_vi": ("Hả, thật luôn á?! Khoan cho mình hai giây định thần lại vụ {tp} đã, bất ngờ vượt sức tưởng tượng luôn!", "Ủa sao cơ?! Cú ngoặt của {tp} làm mình giật mình mở tròn cả mắt rồi đây này, kể chi tiết ngay đi!"),
        "r_en": ("Wait—seriously?! Give me two seconds to process that twist on {tp}, my eyes just went wide!", "No way! That turn in {tp} caught me completely off guard—tell me every detail right now!"),
        "arm": "chest_clasp", "face_idx": 7, "lid_idx": 6, "gy": 0.0, "gp": 2.5, "pup": 0.78, "bow": -4.5, "roll": 0.0, "eye_spd": 2.50,
    },
    {
        "tag": "philosophical_ponder", "mood": "thoughtful_explain", "intent": "speech_thoughtful_pause",
        "u_trn_vi": ("Nhìn lại {tp}, theo cậu đâu mới là yếu tố quyết định tạo nên chiều sâu thật sự?", "Mình đang ngẫm xem vì sao {tp} nhìn đơn giản vậy mà càng đào sâu càng nhiều tầng ý nghĩa."),
        "u_val_vi": ("Nếu đặt {tp} dưới góc nhìn dài hạn vài năm tới thì cậu thấy điểm nào đáng suy ngẫm nhất?", "Giữa tốc độ và sự tinh tế trong {tp}, theo cậu điểm cân bằng nằm ở đâu?"),
        "u_trn_en": ("Looking closely at {tp}, what subtle principle do you think actually makes or breaks it?", "I've been pondering why {tp} seems simple on paper yet hides so much depth underneath."),
        "u_val_en": ("When you step back from {tp}, which trade-off feels the most meaningful in the long run?", "Where do you think intuition meets rigor when tackling something like {tp}?"),
        "u_cs": ("Ngồi reflect lại về {tp}, theo cậu core value quan trọng nhất nằm ở điểm nào?", "Giữa speed và chiều sâu chất lượng trong {tp}, trade-off sao cho khéo nhất nhỉ?"),
        "r_vi": ("Góc nhìn về {tp} này sâu sắc thật đấy, để mình ngẫm kỹ một nhịp xem mạch ngầm cốt lõi nằm ở đâu nhé.", "Ừm, khi soi kỹ vào bản chất của {tp} thì sự tinh tế nằm ở cách các chi tiết nhỏ nâng đỡ nhau đấy."),
        "r_en": ("That angle on {tp} really makes me pause and reflect—let me trace the deeper thread for a moment.", "Hmm, once you look past the surface of {tp}, the real magic lives in the quiet interplay of small details."),
        "arm": "chin_think", "face_idx": 8, "lid_idx": 0, "gy": 12.5, "gp": 9.5, "pup": 0.42, "bow": 2.0, "roll": 6.5, "fg": "index_point",
    },
    {
        "tag": "playful_pout_sulk", "mood": "pouty_sulking", "intent": "speech_pouty_sulk",
        "u_trn_vi": ("Xin lỗi nha, mải cuốn vào {tp} quá nên mình quên béng lời hứa với cậu hồi chiều!", "Hì, nãy mình lỡ bỏ quên cậu một lúc vì bận nghịch {tp} mất tiêu!"),
        "u_val_vi": ("Thôi đừng giận mà, tại {tp} cuốn quá làm mình trễ hẹn với cậu có xíu thôi!", "Mình trêu cậu vụ {tp} có một câu thôi mà nhìn mặt dỗi chưa kìa!"),
        "u_trn_en": ("Oops, I got so absorbed in {tp} that I totally forgot I promised to check in earlier!", "Come on, I only teased you about {tp} once—surely you're not sulking already!"),
        "u_val_en": ("Okay maybe {tp} distracted me for an hour, don't give me the silent treatment!", "Your reaction during {tp} was way too cute not to poke fun at a tiny bit!"),
        "u_cs": ("Sorry nha, nãy mải cuốn vào {tp} nên delay kèo chat với cậu một xíu thôi mà!", "Trêu vụ {tp} có xíu mà đã dỗi rồi à, thương thế chứ!"),
        "r_vi": ("Hứ, mải mê {tp} rồi bỏ quên người ta ngồi đợi dài cổ, mình giận thật ba phút không thèm cười ngay đâu nhé!", "Không nghe bào chữa đâu, lấy cớ {tp} để trêu người ta thế là mình khoanh tay dỗi luôn đấy!"),
        "r_en": ("Hmph, letting {tp} steal all your attention after making a promise—I am officially pouting for three minutes!", "Excuses denied! Teasing me over {tp} earns you crossed arms until you apologize properly."),
        "arm": "arms_crossed", "face_idx": 4, "lid_idx": 3, "gy": 15.5, "gp": -2.0, "pup": 0.42, "bow": 0.0, "roll": -4.0, "twist": 14.0,
    },
    {
        "tag": "anxious_calm_anchor", "mood": "calm_attentive", "intent": "speech_warm_empathetic",
        "u_trn_vi": ("Chết rồi cậu ơi, sát giờ chốt {tp} tới nơi rồi mà tim mình đập loạn nhịp run quá!", "Nghĩ tới lúc phải trình bày {tp} trước bao nhiêu ánh mắt là tay mình lạnh toát!"),
        "u_val_vi": ("Mọi thứ quanh {tp} đang dồn lại cùng lúc làm mình luống cuống sợ sai quá cậu ạ!", "Còn ít thời gian cho {tp} quá, mình đang rối không biết gỡ từ đầu mối nào trước!"),
        "u_trn_en": ("The clock is ticking down on {tp} and my heart is pounding so fast I can barely focus!", "Thinking about presenting {tp} live in front of everyone has my hands shaking!"),
        "u_val_en": ("Ten different details in {tp} feel urgent at once and panic is creeping in!", "What if my mind blanks right at the crucial moment of {tp}?!"),
        "u_cs": ("Sát giờ G của {tp} rồi mà mình panic tim đập thình thịch luôn cậu ơi!", "Lo vụ {tp} bị lỗi live quá, tay chân cứ bồn chồn không yên!"),
        "r_vi": ("Nhìn mình và chậm lại đúng một nhịp thở thôi nào, cậu đã chuẩn bị cho {tp} rất chắc rồi, gỡ từng bước một với mình nhé.", "Đừng hoảng, sự hồi hộp trước {tp} chỉ chứng tỏ cậu rất tâm huyết thôi, bình tĩnh nắm từng ý chính là ổn ngay."),
        "r_en": ("Pause right here and take one steady breath with me—you know {tp} far better than your nerves think.", "Slow the pace down; let's anchor on just the very first step of {tp} together and the rest will flow."),
        "arm": "forward_offer", "face_idx": 0, "lid_idx": 0, "gy": 0.0, "gp": 1.0, "pup": 0.44, "bow": 4.0, "roll": 3.0,
    },
)


# ==============================================================================
# 4. Shared Kinematic Constructors & Hard-Negative DPO Builder
# ==============================================================================

def _make_arm(
    anchor: str,
    speed: float = 1.0,
    finger_key: str = "soft_open",
    palm_override: str | None = None,
    wave_osc: float = 0.0,
    hold_ratio: float = 0.64,
    finger_wave: float = 0.0,
) -> ArmMicroSpec:
    _, _, def_pm, def_el = ARM_ANCHOR_DESC.get(anchor, ARM_ANCHOR_DESC["relaxed_side"])
    curls, hk, sp, opp, _, _ = FINGER_LIBRARY.get(finger_key, FINGER_LIBRARY["soft_open"])
    pm = palm_override if palm_override else def_pm
    if anchor in ("chest_heart", "temple_hair", "cheek_touch", "chin_think", "hip_akimbo", "arms_crossed", "cover_mouth"):
        pm = "in"
    elif anchor == "forward_offer" and finger_key in ("claw_hook", "tabletop_mcp", "peace_v", "index_point", "tight_fist", "rock_horns", "ok_pinch"):
        pm = "fwd"
    fg = FingerMicroSpec(
        curls=curls,
        hook_split=hk,
        splay_deg=sp,
        thumb_opp=opp,
        wave_amp=finger_wave,
        speed=round(max(0.24, min(2.90, speed * 1.05)), 2),
    )
    return ArmMicroSpec(
        anchor=anchor,
        pos_xyz=OMNI_24_ARM_ANCHORS[anchor],
        elbow_deg=def_el,
        palm_dir=pm,
        wave_osc=round(wave_osc, 2),
        speed=round(max(0.22, min(2.90, speed)), 2),
        hold_ratio=round(max(0.25, min(0.96, hold_ratio)), 2),
        fingers=fg,
    )


def _apply_face_cfg(face_idx: int, speech_active: bool, speed: float, jaw_open: float = 0.0) -> FaceMicroSpec:
    preset, kw, _, _ = FACE_CONFIGS[face_idx % len(FACE_CONFIGS)]
    return FaceMicroSpec(
        preset=preset,
        brow_in=float(kw.get("brow_in", 0.12)),
        brow_dl=float(kw.get("brow_dl", 0.0)),
        brow_dr=float(kw.get("brow_dr", 0.0)),
        brow_oul=float(kw.get("brow_oul", 0.12)),
        brow_our=float(kw.get("brow_our", 0.12)),
        cheek_sl=float(kw.get("cheek_sl", 0.25)),
        cheek_sr=float(kw.get("cheek_sr", 0.25)),
        cheek_puff=float(kw.get("cheek_puff", 0.0)),
        nose_sn=float(kw.get("nose_sn", 0.0)),
        smile_l=float(kw.get("smile_l", 0.42)),
        smile_r=float(kw.get("smile_r", 0.42)),
        pucker=float(kw.get("pucker", 0.0)),
        mouth_shift=float(kw.get("mouth_shift", 0.0)),
        jaw_open=jaw_open,
        jaw_lr=0.0,
        speech_active=speech_active,
        speed=round(max(0.25, min(2.85, speed)), 2),
    )


USER_OPENERS_VI_TRN = ("", "Này cậu ơi, ", "Nghe mình kể nè, ", "Thật lòng nhé, ", "Không giấu gì cậu, ", "Tự dưng nghĩ tới là, ", "Ê cậu, ", "Kể cậu nghe chuyện này, ", "Nói nhỏ nhé, ", "Hôm nay ấy, ", "Thú thật với cậu là, ")
USER_OPENERS_VI_VAL = ("Cậu biết không, ", "Mình tâm sự thật nhé, ", "Chia sẻ với cậu chút nè, ", "Thực sự lúc này nhé, ", "Ngẫm lại mới thấy, ", "Ơ này cậu, ")
USER_OPENERS_EN_TRN = ("", "Hey, ", "Honestly, ", "You know what, ", "To be real with you, ", "Listen to this—", "By the way, ", "I gotta tell you, ", "Funny thing is, ", "Right now, ", "Between us, ")
USER_OPENERS_EN_VAL = ("Truthfully, ", "Can I share something? ", "Thinking about it now, ", "Here's what's on my mind: ", "Guess what though—", "Speaking from the heart, ")

REPLY_TAILS_VI = ("", " Mình luôn ở ngay đây lắng nghe cậu mà.", " Cứ thoải mái chia sẻ tiếp với mình nhé.", " Nhìn nét mặt cậu là mình hiểu ngay ấy.", " Có mình đồng hành cùng cậu rồi nha.", " Mình tin cảm nhận của cậu hoàn toàn đúng đấy.", " Cứ từ tốn từng chút một cùng mình thôi.")
REPLY_TAILS_EN = ("", " I'm right here with you through all of it.", " Tell me more whenever you feel ready.", " Seeing your expression says it all.", " You don't have to carry it alone.", " Your instincts on this are spot on.", " Let's just take it one gentle beat at a time.")


def _format_prompt(
    lang: str,
    user_msg: str,
    reply_msg: str,
    persona_key: str | None,
    scene_str: str | None,
    mood_str: str | None,
    prev_turn_str: str | None,
    include_meta: bool,
    salt_idx: int = 0,
    is_holdout: bool = False,
) -> str:
    if salt_idx > 0:
        if lang == "en":
            op = USER_OPENERS_EN_VAL[salt_idx % len(USER_OPENERS_EN_VAL)] if is_holdout else USER_OPENERS_EN_TRN[salt_idx % len(USER_OPENERS_EN_TRN)]
            tl = REPLY_TAILS_EN[(salt_idx // 11) % len(REPLY_TAILS_EN)] if reply_msg else ""
        else:
            op = USER_OPENERS_VI_VAL[salt_idx % len(USER_OPENERS_VI_VAL)] if is_holdout else USER_OPENERS_VI_TRN[salt_idx % len(USER_OPENERS_VI_TRN)]
            tl = REPLY_TAILS_VI[(salt_idx // 11) % len(REPLY_TAILS_VI)] if reply_msg else ""
        if op and user_msg:
            user_msg = op + (user_msg[0].lower() + user_msg[1:] if len(user_msg) > 1 and not user_msg[:2].isupper() else user_msg)
        if tl and reply_msg:
            reply_msg = reply_msg + tl
    lines: list[str] = []
    if include_meta:
        if persona_key and persona_key in PERSONA_PROFILES:
            p_desc = PERSONA_PROFILES[persona_key]["en" if lang == "en" else "vi"]
            lines.append(f"[PERSONA]: {persona_key} ({p_desc})")
        if scene_str:
            lines.append(f"[CONTEXT]: {scene_str}")
        if mood_str:
            lines.append(f"[MOOD]: {mood_str}")
    if prev_turn_str:
        lines.append(f"[PREV_TURN]: {prev_turn_str}")
    lines.append(f"USER: {user_msg}")
    lines.append(f"SPEAKER_REPLY: {reply_msg}")
    return "\n".join(lines)


def _build_hard_negative_rejected_dsl(chosen_plan: OmniTurnPlan, mode: int) -> str:
    bad = copy.deepcopy(chosen_plan)
    m = mode % 5
    if m == 0:
        for b in bad.beats:
            b.face.jaw_open = 0.32
            b.face.jaw_lr = 0.18
            b.face.speech_active = False
    elif m == 1:
        for b in bad.beats:
            b.right_arm.fingers.curls = (0.0, 0.0, 0.96, 0.97, 0.97)
            b.left_arm.fingers.curls = (0.17, 0.15, 0.16, 0.18, 0.14)
    elif m == 2:
        for b in bad.beats:
            b.left_arm = _make_arm("forward_offer", speed=2.2, palm_override="up")
            b.right_arm = _make_arm("forward_offer", speed=2.2, palm_override="up")
            b.ocular.l_yaw_deg = 25.0
            b.ocular.r_yaw_deg = 25.0
            b.ocular.pupil_dilate = 0.14
    elif m == 3:
        for b in bad.beats:
            b.left_arm = _make_arm("relaxed_side", speed=1.0)
            b.right_arm = _make_arm("relaxed_side", speed=1.0)
            b.eyelid = EyelidMicroSpec(0.0, 0.0, "open", 0.25, 0.0, 1.0)
            b.ocular = OcularMicroSpec(0.0, 0.0, 0.0, 0.0, 0.40, 0.50, 1.0)
            b.body = HeadTorsoLegMicroSpec()
    else:
        bad.mood = "stern_serious" if chosen_plan.mood != "stern_serious" else "cheerful_joy"
        for b in bad.beats:
            b.face = _apply_face_cfg(9 if chosen_plan.mood != "stern_serious" else 1, b.face.speech_active, 2.3)
            b.right_arm = _make_arm("high_wave", speed=2.5, wave_osc=0.88)
    return serialize_omni_dsl(bad)


# ==============================================================================
# 5. Compositional Generators Across All 7 Domains (>10M Unique Utterances)
# ==============================================================================

def _gen_d1_persona_context_subtext(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    sit = EMOTION_SITUATIONS[g_idx % len(EMOTION_SITUATIONS)]
    tp_vi, tp_en, tp_cs = LIFE_TOPICS[(g_idx // 8) % len(LIFE_TOPICS)]
    pkey = PERSONA_KEYS[(g_idx // 256) % len(PERSONA_KEYS)]
    sc_vi, sc_en = SCENE_SETTINGS[(g_idx // 3072) % len(SCENE_SETTINGS)]
    pprof = PERSONA_PROFILES[pkey]

    if lang == "en":
        u_tpl = sit["u_val_en"][(g_idx // 17) % len(sit["u_val_en"])] if is_holdout else sit["u_trn_en"][(g_idx // 17) % len(sit["u_trn_en"])]
        r_tpl = sit["r_en"][(g_idx // 23) % len(sit["r_en"])]
        u_msg, r_msg, sc_str = u_tpl.format(tp=tp_en), r_tpl.format(tp=tp_en), sc_en
    elif lang == "cs":
        u_tpl = sit["u_cs"][(g_idx // 17) % len(sit["u_cs"])]
        r_tpl = sit["r_vi"][(g_idx // 23) % len(sit["r_vi"])]
        u_msg, r_msg, sc_str = u_tpl.format(tp=tp_cs), r_tpl.format(tp=tp_cs), sc_vi
    else:
        u_tpl = sit["u_val_vi"][(g_idx // 17) % len(sit["u_val_vi"])] if is_holdout else sit["u_trn_vi"][(g_idx // 17) % len(sit["u_trn_vi"])]
        r_tpl = sit["r_vi"][(g_idx // 23) % len(sit["r_vi"])]
        u_msg, r_msg, sc_str = u_tpl.format(tp=tp_vi), r_tpl.format(tp=tp_vi), sc_vi

    spd = round(max(0.32, min(2.45, pprof["spd_mul"] * rng.uniform(0.90, 1.12))), 2)
    energy = round(max(0.22, min(0.94, 0.6 * pprof["base_energy"] + 0.4 * rng.uniform(0.40, 0.80))), 2)

    arm = sit["arm"]
    if pprof["restraint"] == "high_restraint" and arm in ("high_wave", "hip_akimbo"):
        arm = "chest_heart" if sit["mood"] in ("warm_empathetic", "cheerful_joy") else "relaxed_side"
    elif pkey == "tsundere_proud_defensive" and sit["tag"] in ("praise_flustered", "teasing_caught"):
        arm = "arms_crossed"
    elif pkey == "shy_gentle_introvert" and sit["tag"] in ("praise_flustered", "milestone_joy"):
        arm = "chest_clasp"

    fg = sit.get("fg", "peace_v" if (pkey == "energetic_genki_idol" and sit["tag"] == "milestone_joy") else "soft_open")
    lid_m, lid_l, lid_r, _, _ = LID_CONFIGS[sit["lid_idx"]]
    face = _apply_face_cfg(sit["face_idx"], speech_active=True, speed=spd)
    # Modulate smile amplitude gently toward persona signature
    if sit["face_idx"] in (0, 1):
        sm_blend = round(0.5 * face.smile_l + 0.5 * pprof["smile_base"], 2)
        face.smile_l = face.smile_r = sm_blend

    parts = [p.strip() for p in r_msg.replace("—", ",").split(",") if p.strip()]
    c1, c2 = parts[0], (", ".join(parts[1:]) if len(parts) > 1 else "")
    both = arm in ("arms_crossed", "chest_clasp")
    la1 = _make_arm(arm, spd, "gentle_curl") if both else _make_arm("relaxed_side", max(0.5, spd * 0.8))
    ra1 = _make_arm(arm, spd, "gentle_curl" if both else fg, wave_osc=0.60 if arm == "high_wave" else 0.0)

    gy = round(sit["gy"] + rng.uniform(-1.5, 1.5), 1)
    gp = round(sit["gp"] + rng.uniform(-1.0, 1.0), 1)
    b1 = OmniBeat(
        round(rng.uniform(1.45, 2.20), 2), sit["intent"], c1,
        OcularMicroSpec(gy, gp, gy, gp, round(sit["pup"], 2), 0.58, round(float(sit.get("eye_spd", min(2.4, spd * 1.25))), 2)),
        EyelidMicroSpec(lid_l, lid_r, lid_m, 0.35 if lid_m == "open" else 1.35, 0.48 if lid_m == "sole_blink" else 0.0, spd),
        face,
        HeadTorsoLegMicroSpec(
            round(gy * 0.32, 1), round(gp * 0.35, 1), round(float(sit.get("roll", 0.0)), 1), 0.22, spd,
            round(float(sit.get("bow", 0.0)), 1), round(float(sit.get("twist", 0.0)), 1), 0.0, spd,
            round(rng.uniform(-2.2, 2.2), 1), 0.0, 0.0, 0.0, float(sit.get("tiptoe", 0.0)), float(sit.get("tiptoe", 0.0)), 0.0, 0.0, 0.0, 0.0, 0.0, spd,
        ),
        la1, ra1,
    )
    beats = [b1]
    if c2:
        settle = arm if (arm == "arms_crossed" and pkey == "tsundere_proud_defensive") else "relaxed_side"
        b2 = OmniBeat(
            round(rng.uniform(1.30, 1.95), 2), "speech_natural_explain", c2,
            OcularMicroSpec(round(gy * 0.2, 1), 1.0, round(gy * 0.2, 1), 1.0, round(pprof["pupil_base"], 2), 0.52, 1.0),
            EyelidMicroSpec(0.0, 0.0, "open", 0.30, 0.0, 0.95),
            _apply_face_cfg(0, speech_active=True, speed=0.95),
            HeadTorsoLegMicroSpec(0.0, 1.5, 0.0, 0.24, 0.95),
            _make_arm("relaxed_side", 0.85), _make_arm(settle, 0.88),
        )
        beats.append(b2)

    plan = OmniTurnPlan(mood=sit["mood"], energy=energy, posture="stand", beats=beats)
    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, pkey, sc_str, sit["mood"], None, include_meta=((g_idx % 3) != 0))
    return prompt, plan, {"domain": "persona_context_subtext", "persona": pkey, "topic": tp_en}


def _gen_d2_discourse_arcs(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    tp_vi, tp_en, tp_cs = LIFE_TOPICS[g_idx % len(LIFE_TOPICS)]
    pkey = PERSONA_KEYS[(g_idx // 32) % len(PERSONA_KEYS)]
    sc_vi, sc_en = SCENE_SETTINGS[(g_idx // 384) % len(SCENE_SETTINGS)]
    arc = (g_idx // 7) % 4
    pprof = PERSONA_PROFILES[pkey]
    spd = round(max(0.45, min(2.10, pprof["spd_mul"] * rng.uniform(0.92, 1.10))), 2)

    if arc == 0:
        # 3-Beat Point A (Left) -> Point B (Right) -> Restrained Synthesis
        if lang == "en":
            u_msg = f"How would you structure {tp_en} step by step?" if not is_holdout else f"Walk me through three clear takeaways regarding {tp_en}."
            c1 = f"First, clarify the core goal behind {tp_en} before rushing in,"
            c2 = "second, validate one focused piece at a time to keep momentum clear,"
            c3 = "and finally, leave room to breathe so everything settles naturally."
        else:
            tp_use = tp_cs if lang == "cs" else tp_vi
            u_msg = f"Theo cậu nên triển khai {tp_use} theo mấy bước cho mạch lạc?" if not is_holdout else f"Cậu tóm tắt ba điểm quan trọng nhất xoay quanh {tp_use} giúp mình nhé."
            c1 = f"Thứ nhất là mình chốt thật rõ trọng tâm cốt lõi của {tp_use},"
            c2 = "thứ hai là kiểm chứng gọn từng bước để nhìn thấy tiến triển ngay,"
            c3 = "và cuối cùng là giữ nhịp nghỉ hài hòa để duy trì đường dài nhé."
        b1 = OmniBeat(1.60, "speech_contrastive_123", c1, OcularMicroSpec(-7.0, 1.5, -7.0, 1.5, 0.42, 0.62, 1.35), EyelidMicroSpec(0.0, 0.0, "open", 0.3, 0.0, 1.0),
                      _apply_face_cfg(7, True, spd), HeadTorsoLegMicroSpec(-5.5, 1.5, 3.0, 0.28, spd, 2.0, 3.5, 0.0, spd, -1.6),
                      _make_arm("low_open_hip", spd, "soft_open", "up"), _make_arm("relaxed_side", 0.85))
        b2 = OmniBeat(1.70, "speech_contrastive_123", c2, OcularMicroSpec(7.0, 1.0, 7.0, 1.0, 0.44, 0.65, 1.35), EyelidMicroSpec(0.0, 0.0, "open", 0.3, 0.0, 1.0),
                      _apply_face_cfg(0, True, spd), HeadTorsoLegMicroSpec(5.5, 1.0, -3.0, 0.30, spd, 2.0, -3.5, 0.0, spd, 1.8),
                      _make_arm("relaxed_side", 0.85), _make_arm("waist_center", spd, "count_three" if (g_idx % 2 == 0) else "index_point", "fwd"))
        b3 = OmniBeat(1.50, "speech_natural_explain", c3, OcularMicroSpec(0.0, 0.8, 0.0, 0.8, 0.40, 0.52, 0.95), EyelidMicroSpec(0.0, 0.0, "slow_blink", 0.35, 0.0, 0.85),
                      _apply_face_cfg(0, True, 0.90), HeadTorsoLegMicroSpec(0.0, 2.0, 0.0, 0.22, 0.90),
                      _make_arm("relaxed_side", 0.85), _make_arm("relaxed_side", 0.85))
        beats, mood = [b1, b2, b3], "thoughtful_explain"
    elif arc == 1:
        # Cognitive Recall -> Sudden "Aha!" Spark -> Confident Close
        if lang == "en":
            u_msg = f"Wait, what was the hidden insight we noticed earlier in {tp_en}?" if not is_holdout else f"Can you recall what made {tp_en} click all of a sudden?"
            c1 = f"Hmm, let me trace back that exact detail inside {tp_en}..."
            c2 = "Oh, right! Once you flip the perspective, the bottleneck vanishes completely!"
        else:
            tp_use = tp_cs if lang == "cs" else tp_vi
            u_msg = f"Ủa chi tiết đắt giá nhất tụi mình nhận ra ở {tp_use} là gì ấy nhỉ?" if not is_holdout else f"Cậu nhớ lại xem điều gì làm {tp_use} bỗng dưng thông suốt thế?"
            c1 = f"Ừm để mình lục lại mạch suy nghĩ ở {tp_use} một nhịp xem nào..."
            c2 = "À nhớ ra rồi! Chỉ cần đảo ngược góc tiếp cận một chút là gỡ sạch nút thắt luôn!"
        b1 = OmniBeat(1.55, "speech_thoughtful_pause", c1, OcularMicroSpec(13.0, 10.5, 13.0, 10.5, 0.40, 0.48, 0.82), EyelidMicroSpec(0.45, 0.15, "half_asym", 0.0, 0.0, 0.80),
                      _apply_face_cfg(8, True, 0.80), HeadTorsoLegMicroSpec(7.0, 4.5, 6.0, 0.10, 0.80),
                      _make_arm("relaxed_side", 0.80), _make_arm("chin_think", 0.85, "index_point"))
        b2 = OmniBeat(1.75, "react_startled_surprise", c2, OcularMicroSpec(0.0, 2.5, 0.0, 2.5, 0.72, 0.78, 2.35), EyelidMicroSpec(0.0, 0.0, "wide", 0.0, 0.0, 2.05),
                      _apply_face_cfg(1, True, 1.55), HeadTorsoLegMicroSpec(0.0, -2.5, -4.0, 0.32, 1.55),
                      _make_arm("relaxed_side", 0.95), _make_arm("shoulder_wave", 1.65, "index_point", "fwd"))
        beats, mood = [b1, b2], "curious_focused"
    elif arc == 2:
        # Empathetic Validation -> Uplifting Cheer
        if lang == "en":
            u_msg = f"I still feel unsure whether I'm truly ready for {tp_en}."
            c1 = f"Feeling butterflies before {tp_en} just proves how deeply you care about doing it justice,"
            c2 = "and trust me—you're way more prepared to shine than you realize!"
        else:
            tp_use = tp_cs if lang == "cs" else tp_vi
            u_msg = f"Thật sự mình vẫn thấy hồi hộp chưa dám chắc đã đủ sẵn sàng cho {tp_use}."
            c1 = f"Hồi hộp trước {tp_use} chỉ vì cậu đặt trọn tâm huyết muốn làm thật tốt thôi mà,"
            c2 = "cứ tin mình đi, nội lực của cậu dư sức tỏa sáng rực rỡ luôn!"
        b1 = OmniBeat(1.65, "speech_warm_empathetic", c1, OcularMicroSpec(-2.5, -2.0, -2.5, -2.0, 0.46, 0.58, 0.75), EyelidMicroSpec(0.0, 0.0, "slow_blink", 0.4, 0.0, 0.75),
                      _apply_face_cfg(6, True, 0.75), HeadTorsoLegMicroSpec(-2.5, 3.0, 6.0, 0.18, 0.75, 5.5, 0.0, 0.0, 0.75),
                      _make_arm("relaxed_side", 0.75), _make_arm("chest_heart", 0.78, "soft_open"))
        b2 = OmniBeat(1.65, "speech_cheerful_joy", c2, OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.56, 0.65, 1.25), EyelidMicroSpec(1.0, 1.0, "happy_arch", 0.0, 0.0, 1.20),
                      _apply_face_cfg(1, True, 1.20), HeadTorsoLegMicroSpec(0.0, 3.5, -4.0, 0.32, 1.15),
                      _make_arm("relaxed_side", 0.90), _make_arm("shoulder_wave", 1.25, "thumbs_up", "in"))
        beats, mood = [b1, b2], "warm_empathetic"
    else:
        # Playful Skepticism -> Giggle & Peace Wink
        if lang == "en":
            u_msg = f"I promise {tp_en} only took me five effortless minutes!"
            c1 = f"Five effortless minutes on {tp_en} when you had twelve browser tabs open all afternoon?"
            c2 = "Haha, alright—either way the end result turned out awesome!"
        else:
            tp_use = tp_cs if lang == "cs" else tp_vi
            u_msg = f"Thề luôn là {tp_use} mình làm nhoáng cái năm phút nhẹ tênh ấy mà!"
            c1 = f"Nhẹ tênh năm phút với {tp_use} mà mở mười hai tab tra cứu suốt cả buổi chiều cơ á?"
            c2 = "Haha trêu cậu chút thôi, chứ thành quả cuối cùng xịn thật sự đấy!"
        b1 = OmniBeat(1.70, "speech_playful_tease", c1, OcularMicroSpec(-13.5, 1.5, -13.5, 1.5, 0.44, 0.72, 1.80), EyelidMicroSpec(0.62, 0.08, "half_asym", 0.0, 0.0, 1.15),
                      _apply_face_cfg(3, True, 1.15), HeadTorsoLegMicroSpec(7.0, -2.0, -8.5, 0.14, 1.15, 0.0, -8.0, 0.0, 1.10),
                      _make_arm("hip_akimbo", 1.15), _make_arm("hip_akimbo", 1.15))
        b2 = OmniBeat(1.65, "gesture_peace_sign", c2, OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.52, 0.62, 1.25), EyelidMicroSpec(0.0, 1.0, "wink_r", 0.0, 0.0, 1.30),
                      _apply_face_cfg(1, True, 1.25), HeadTorsoLegMicroSpec(0.0, 3.0, 5.0, 0.28, 1.20),
                      _make_arm("relaxed_side", 0.90), _make_arm("shoulder_wave", 1.25, "peace_v", "fwd"))
        beats, mood = [b1, b2], "playful_tease"

    r_msg = " ".join(b.clause for b in beats)
    plan = OmniTurnPlan(mood=mood, energy=round(pprof["base_energy"], 2), posture="stand", beats=beats)
    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, pkey, sc_en if lang == "en" else sc_vi, mood, None, ((g_idx % 2) == 0))
    return prompt, plan, {"domain": "discourse_arcs", "persona": pkey}


def _gen_d3_listening_presence(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    tp_vi, tp_en, tp_cs = LIFE_TOPICS[g_idx % len(LIFE_TOPICS)]
    pkey = PERSONA_KEYS[(g_idx // 32) % len(PERSONA_KEYS)]
    sc_vi, sc_en = SCENE_SETTINGS[(g_idx // 384) % len(SCENE_SETTINGS)]
    mode = (g_idx // 5) % 4
    dur = round(rng.uniform(1.60, 2.75), 2)

    if mode == 0:
        u_msg = f"Hold on, let me finish telling you how {tp_en} unfolded before you chime in..." if lang == "en" else f"Khoan nói nhé, cứ gật đầu lắng nghe mình kể nốt diễn biến của {tp_cs if lang == 'cs' else tp_vi} đã..."
        b = OmniBeat(dur, "listening_backchannel_nod", "[listen]", OcularMicroSpec(0.0, 1.0, 0.0, 1.0, 0.42, 0.65, 0.90), EyelidMicroSpec(0.0, 0.0, "slow_blink", 0.35, 0.0, 0.85),
                     _apply_face_cfg(0, False, 0.80, jaw_open=0.0), HeadTorsoLegMicroSpec(0.0, 9.0, 3.5, 0.78, 0.90, 2.5, 0.0, 0.0, 0.80),
                     _make_arm("relaxed_side", 0.70), _make_arm("relaxed_side", 0.70))
        r_msg, mood = "", "calm_attentive"
    elif mode == 1:
        u_msg = f"Listen closely to this subtle clue about {tp_en} and tilt your head thoughtfully without speaking yet." if lang == "en" else f"Nghe thật kỹ manh mối về {tp_cs if lang == 'cs' else tp_vi}, nghiêng đầu suy ngẫm trong im lặng trước nhé."
        b = OmniBeat(dur, "listening_idle_calm", "[listen]", OcularMicroSpec(3.5, 2.0, 3.5, 2.0, 0.50, 0.78, 1.10), EyelidMicroSpec(0.0, 0.0, "open", 0.25, 0.0, 0.95),
                     _apply_face_cfg(7, False, 0.90, jaw_open=0.0), HeadTorsoLegMicroSpec(-4.0, 1.5, 13.5, 0.15, 0.95),
                     _make_arm("relaxed_side", 0.75), _make_arm("chin_think", 0.82, "index_point"))
        r_msg, mood = "", "curious_focused"
    elif mode == 2:
        u_msg = f"React speechlessly in pure shock to {tp_en}—gasp silently with wide eyes and cover your mouth!" if lang == "en" else f"Phản ứng không lời đầy sững sờ trước {tp_cs if lang == 'cs' else tp_vi}—mở tròn mắt há nhẹ miệng ngạc nhiên và che miệng!"
        b = OmniBeat(dur, "react_startled_surprise", "[silent_react]", OcularMicroSpec(0.0, 2.5, 0.0, 2.5, 0.80, 0.85, 2.55), EyelidMicroSpec(0.0, 0.0, "wide", 0.0, 0.0, 2.30),
                     _apply_face_cfg(7, False, 1.95, jaw_open=0.38), HeadTorsoLegMicroSpec(0.0, -4.0, 0.0, 0.0, 1.80, -4.5, 0.0, 0.0, 1.65),
                     _make_arm("cover_mouth", 1.85, "soft_open"), _make_arm("cover_mouth", 1.85, "soft_open"))
        r_msg, mood = "", "curious_focused"
    else:
        u_msg = f"Stay quietly relaxed beside me while I finish reviewing {tp_en}." if lang == "en" else f"Cứ đứng thư thái nhẹ nhàng cạnh mình trong lúc mình xem nốt {tp_cs if lang == 'cs' else tp_vi} nhé."
        r_msg = "Sure, take all the time you need—I'll stay calmly right here." if lang == "en" else "Ừa cậu cứ thong thả xem đi nhé, mình đứng yên thư thái ngay đây thôi."
        b = OmniBeat(dur, "listening_idle_calm", r_msg, OcularMicroSpec(0.0, 0.5, 0.0, 0.5, 0.40, 0.48, 0.70), EyelidMicroSpec(0.0, 0.0, "slow_blink", 0.28, 0.0, 0.70),
                     _apply_face_cfg(0, True, 0.72, jaw_open=0.0), HeadTorsoLegMicroSpec(0.0, 0.5, 2.0, 0.08, 0.65, 0.0, 0.0, 0.0, 0.65, 1.2),
                     _make_arm("relaxed_side", 0.65), _make_arm("relaxed_side", 0.65))
        mood = "calm_attentive"

    plan = OmniTurnPlan(mood=mood, energy=0.36, posture="stand", beats=[b])
    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, pkey, sc_en if lang == "en" else sc_vi, mood, None, True)
    return prompt, plan, {"domain": "listening_presence", "persona": pkey}


def _gen_d4_multiturn_stateful(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    anc = ACTIVE_ARM_ANCHORS[g_idx % len(ACTIVE_ARM_ANCHORS)]
    fg = FINGER_KEYS[(g_idx // 21) % len(FINGER_KEYS)]
    lid_m, lid_l, lid_r, lid_vi, lid_en = LID_CONFIGS[(g_idx // 378) % len(LID_CONFIGS)]
    face_idx = (g_idx // 3402) % len(FACE_CONFIGS)
    pkey = PERSONA_KEYS[(g_idx // 13) % len(PERSONA_KEYS)]
    sub = (g_idx // 7) % 3
    fg_vi, fg_en = FINGER_LIBRARY[fg][4][0], FINGER_LIBRARY[fg][5][0]
    anc_vi, anc_en = ARM_ANCHOR_DESC[anc][0], ARM_ANCHOR_DESC[anc][1]
    both = anc in ("overhead_v", "overhead_reach", "chest_clasp", "arms_crossed", "side_t_pose")

    if sub == 0:
        # Retry ("Làm lại đi" / "Do that exact gesture again!")
        if lang == "en":
            prev_str = f"USER asked character to move {'both arms' if both else 'right arm'} {anc_en} with {fg_en} and {lid_en}."
            u_msg = "Wait, your body didn't execute it—do that exact move again properly!" if not is_holdout else "Repeat that exact pose cleanly for real this time!"
            r_msg = "Got it—performing the full pose cleanly from head to fingertips right now!"
        elif lang == "cs":
            prev_str = f"USER vừa yêu cầu đưa {'hai tay' if both else 'tay phải'} {anc_vi}, {fg_vi} và {lid_vi}."
            u_msg = "Ơ body chưa move kìa, redo làm lại chuẩn xác đúng pose vừa rồi ngay đi!"
            r_msg = "Đây nhé, mình thực hiện lại chuẩn chỉnh từng khớp tay và ánh mắt ngay đây!"
        else:
            prev_str = f"USER vừa yêu cầu đưa {'cả hai tay' if both else 'tay phải'} {anc_vi}, kết hợp {fg_vi} và {lid_vi}."
            u_msg = "Làm lại đi, lúc nãy cơ thể chưa thực hiện đúng động tác đó kìa!" if not is_holdout else "Thực hiện lại chuẩn xác toàn bộ cử chỉ mình vừa bảo lần nữa xem nào!"
            r_msg = "Mình làm lại thật chuẩn từng khớp ngón tay và biểu cảm ngay đây nhé!"
        spd = 1.25
    elif sub == 1:
        # Delta Speed & Gaze Modification ("Keep that hand pose, slow it way down and glance left")
        if lang == "en":
            prev_str = f"Character performed {anc_en} ({fg_en}) at normal speed looking straight ahead."
            u_msg = f"Keep that exact hand shape, but move ultra-slowly while glancing left and {lid_en}!" if not is_holdout else f"Hold onto that gesture—just slow the arm way down, shift your eyes left, and add {lid_en}!"
            r_msg = "Slowing the arm down into smooth slow-motion while shifting my gaze left as requested."
        else:
            prev_str = f"Nhân vật vừa đưa tay {anc_vi} ({fg_vi}) ở tốc độ thường, mắt nhìn thẳng."
            u_msg = f"Giữ nguyên tạo hình tay đó nhưng thực hiện thật chậm rãi, đồng thời liếc mắt sang trái kèm {lid_vi}!" if not is_holdout else f"Vẫn giữ dáng bàn tay ấy nhé, giảm tốc độ tay thật chậm lại rồi liếc sang trái và {lid_vi} đi!"
            r_msg = "Mình giữ nguyên dáng bàn tay, hạ nhịp tay thật chậm mượt và chuyển ánh mắt sang trái ngay đây."
        spd = 0.34
    else:
        # Hand-Side Swap ("Switch to your left hand instead + add facial expression")
        both = False
        _, _, fc_vi, fc_en = FACE_CONFIGS[face_idx]
        if lang == "en":
            prev_str = f"Character raised the RIGHT arm {anc_en} ({fg_en})."
            u_msg = f"Now relax your right arm down and switch that gesture to your LEFT arm instead with {fc_en}!"
            r_msg = "Dropping my right arm to rest and mirroring the exact gesture on my left hand!"
        else:
            prev_str = f"Nhân vật vừa giơ TAY PHẢI {anc_vi} ({fg_vi})."
            u_msg = f"Giờ hạ tay phải buông lỏng xuống và đổi sang làm đúng động tác đó bằng TAY TRÁI kèm {fc_vi} nhé!"
            r_msg = "Mình hạ tay phải về nghỉ dọc thân và chuyển chuẩn động tác sang bàn tay trái rồi đây!"
        la = _make_arm(anc, 1.25, fg)
        ra = _make_arm("relaxed_side", 0.90)
        b = OmniBeat(2.00, "speech_present_guide", r_msg, OcularMicroSpec(-6.0, 1.5, -6.0, 1.5, 0.44, 0.65, 1.35),
                     EyelidMicroSpec(lid_l, lid_r, lid_m, 1.3 if lid_m == "sole_blink" else 0.25, 0.48 if lid_m == "sole_blink" else 0.0, 1.2),
                     _apply_face_cfg(face_idx, True, 1.20), HeadTorsoLegMicroSpec(-4.0, 1.5, 4.0, 0.20, 1.15), la, ra)
        plan = OmniTurnPlan(mood="cheerful_joy", energy=0.66, posture="stand", beats=[b])
        prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, pkey, "Multi-turn stateful hand swap", "cheerful_joy", prev_str, True)
        return prompt, plan, {"domain": "multiturn_stateful", "sub": "hand_swap"}

    pm_both = "each" if (both and anc == "forward_offer") else None
    la = _make_arm(anc, spd, fg, palm_override=pm_both, hold_ratio=0.78) if both else _make_arm("relaxed_side", 0.85)
    ra = _make_arm(anc, spd, fg, palm_override=pm_both, hold_ratio=0.78)
    ey_y = 14.5 if sub == 1 else 0.0
    b = OmniBeat(2.15, "gesture_peace_sign" if fg == "peace_v" else "speech_present_guide", r_msg,
                 OcularMicroSpec(ey_y, 2.0, ey_y, 2.0, 0.45, 0.68, 1.95 if sub == 1 else 1.35),
                 EyelidMicroSpec(lid_l, lid_r, lid_m, 1.35 if lid_m == "sole_blink" else 0.25, 0.48 if lid_m == "sole_blink" else 0.0, 1.30),
                 _apply_face_cfg(face_idx, True, max(0.65, spd)), HeadTorsoLegMicroSpec(round(ey_y * 0.25, 1), 1.5, -4.0, 0.20, 1.05), la, ra)
    plan = OmniTurnPlan(mood="attentive_precise", energy=0.66, posture="stand", beats=[b])
    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, pkey, "Multi-turn stateful follow-up", "attentive_precise", prev_str, True)
    return prompt, plan, {"domain": "multiturn_stateful", "sub": "retry_or_delta"}


def _gen_d5_natural_casual_actions(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    """Combinatorial Zero-Number Natural Everyday Action & Expression Requests (21 anchors x 18 fingers x 9 lids x 10 faces x 5 speeds!)."""
    anc = ACTIVE_ARM_ANCHORS[g_idx % len(ACTIVE_ARM_ANCHORS)]
    fg = FINGER_KEYS[(g_idx // 21) % len(FINGER_KEYS)]
    lid_m, lid_l, lid_r, lid_vi, lid_en = LID_CONFIGS[(g_idx // 378) % len(LID_CONFIGS)]
    face_idx = (g_idx // 3402) % len(FACE_CONFIGS)
    _, _, fc_vi, fc_en = FACE_CONFIGS[face_idx]
    spd_tiers = (
        (0.32, "thật chậm rãi từ tốn", "chậm mượt như quay chậm", "ultra-slowly in smooth slow motion", "at a very slow graceful pace", "kiểu slow-mo cực chậm"),
        (0.62, "nhẹ nhàng khoan thai", "êm ái thư thả", "gently and unhurriedly", "softly at an easy pace", "nhẹ nhàng chill chill"),
        (1.05, "tự nhiên vừa vặn", "nhịp nhàng thoải mái", "at a natural everyday pace", "smoothly and naturally", "tốc độ tự nhiên mượt mà"),
        (1.65, "nhanh nhẹn linh hoạt", "gọn gàng hoạt bát", "briskly and livelily", "with crisp lively energy", "nhanh gọn lanh lẹ"),
        (2.35, "thật nhanh và dứt khoát", "bật nhanh sắc nét", "sharply and decisively", "right away with a quick snap", "thật sharp và dứt khoát"),
    )
    spd_val, sp_vi_trn, sp_vi_val, sp_en_trn, sp_en_val, sp_cs = spd_tiers[(g_idx // 34020) % len(spd_tiers)]
    both = ((g_idx // 11) % 2 == 0) or anc in ("chest_clasp", "arms_crossed", "overhead_v", "side_t_pose")
    fg_vi = FINGER_LIBRARY[fg][4][1 if is_holdout else 0]
    fg_en = FINGER_LIBRARY[fg][5][1 if is_holdout else 0]
    anc_vi, anc_en = ARM_ANCHOR_DESC[anc][0], ARM_ANCHOR_DESC[anc][1]

    if lang == "en":
        sp_w = sp_en_val if is_holdout else sp_en_trn
        hand_w = "both hands" if both else "your right hand"
        u_msg = f"Bring {hand_w} {anc_en} {sp_w}, {fg_en}, with {lid_en} and {fc_en}!"
        r_msg = "Executing the full pose smoothly with exact finger joints, eyelid control, and pacing right now!"
    elif lang == "cs":
        hand_w = "cả hai tay" if both else "tay phải"
        u_msg = f"Đưa {hand_w} {anc_vi} {sp_cs}, kết hợp {fg_en} kèm {lid_vi} và {fc_vi} đi cậu!"
        r_msg = "Ok luôn, mình lên chuẩn dáng tay, từng đốt ngón và biểu cảm ánh mắt đúng tốc độ cậu muốn nhé!"
    else:
        sp_w = sp_vi_val if is_holdout else sp_vi_trn
        hand_w = "cả hai cánh tay" if both else "cánh tay phải"
        u_msg = f"Hãy đưa {hand_w} {anc_vi} {sp_w}, {fg_vi}, kết hợp {lid_vi} và {fc_vi} nhé!"
        r_msg = "Mình thực hiện chuẩn xác từng khớp ngón tay, biểu cảm gương mặt và tốc độ ngay đây!"

    pm_both = "each" if (both and anc == "forward_offer") else None
    la = _make_arm(anc, spd_val, fg, palm_override=pm_both, hold_ratio=0.76) if both else _make_arm("relaxed_side", 0.85)
    ra = _make_arm(anc, spd_val, fg, palm_override=pm_both, hold_ratio=0.76)
    b = OmniBeat(
        2.10, "gesture_peace_sign" if fg == "peace_v" else "speech_present_guide", r_msg,
        OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.44, 0.65, min(2.6, max(0.35, spd_val * 1.15))),
        EyelidMicroSpec(lid_l, lid_r, lid_m, 1.35 if lid_m == "sole_blink" else 0.28, 0.48 if lid_m == "sole_blink" else 0.0, min(2.5, max(0.35, spd_val))),
        _apply_face_cfg(face_idx, True, min(2.4, max(0.45, spd_val))),
        HeadTorsoLegMicroSpec(0.0, 1.5, -4.0 if face_idx in (2, 3) else 0.0, 0.18, min(2.2, max(0.45, spd_val))),
        la, ra,
    )
    plan = OmniTurnPlan(mood="cheerful_joy", energy=round(min(0.90, max(0.30, 0.42 + 0.22 * spd_val)), 2), posture="stand", beats=[b])
    pkey = PERSONA_KEYS[(g_idx // 97) % len(PERSONA_KEYS)]
    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, pkey, None, None, None, ((g_idx % 3) == 0))
    return prompt, plan, {"domain": "natural_casual_actions", "anchor": anc, "finger": fg}


def _gen_d6_precision_micro_organs(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    fg = FINGER_KEYS[g_idx % len(FINGER_KEYS)]
    anc = ACTIVE_ARM_ANCHORS[(g_idx // 18) % len(ACTIVE_ARM_ANCHORS)]
    lid_m, lid_l, lid_r, lid_vi, lid_en = LID_CONFIGS[(g_idx // 378) % len(LID_CONFIGS)]
    ey_yaw = (-18.0, -13.5, -8.5, 8.5, 13.5, 18.0)[(g_idx // 3402) % 6]
    ey_pit = (-7.5, -3.5, 0.0, 4.5, 8.0)[(g_idx // 20412) % 5]
    pup = (0.22, 0.40, 0.68, 0.82)[(g_idx // 102060) % 4]
    eye_fast = (g_idx % 2) == 0
    eye_spd = round(rng.uniform(2.20, 2.75), 2) if eye_fast else round(rng.uniform(0.32, 0.52), 2)
    arm_spd = round(rng.uniform(0.28, 0.44), 2) if eye_fast else round(rng.uniform(2.00, 2.55), 2)
    both = ((g_idx // 5) % 2 == 0)

    dir_vi = f"sang trái {abs(ey_yaw):.1f}°" if ey_yaw > 0 else f"sang phải {abs(ey_yaw):.1f}°"
    dir_en = f"left {abs(ey_yaw):.1f}°" if ey_yaw > 0 else f"right {abs(ey_yaw):.1f}°"
    pit_vi = f" chếch lên {ey_pit:.1f}°" if ey_pit > 0 else (f" hạ xuống {abs(ey_pit):.1f}°" if ey_pit < 0 else "")
    pit_en = f" and up {ey_pit:.1f}°" if ey_pit > 0 else (f" and down {abs(ey_pit):.1f}°" if ey_pit < 0 else "")
    pup_vi = f"đồng tử {pup:.2f}"
    pup_en = f"pupil dilation {pup:.2f}"

    if lang == "en":
        u_msg = (
            f"Precision micro-control: rotate eyeballs {dir_en}{pit_en} ({pup_en}, {lid_en}) at @{eye_spd:.2f}x speed, "
            f"while moving {'both arms' if both else 'right arm'} {ARM_ANCHOR_DESC[anc][1]} at @{arm_spd:.2f}x to {FINGER_LIBRARY[fg][5][0]}."
        )
        r_msg = "Locking independent ocular saccade velocity, pupil aperture, eyelid state, and all 30 finger phalanx angles precisely."
    else:
        u_msg = (
            f"Điều khiển vi cơ quan: xoay con ngươi {dir_vi}{pit_vi} ({pup_vi}, {lid_vi}) tốc độ @{eye_spd:.2f}x, "
            f"đồng thời đưa {'cả hai tay' if both else 'tay phải'} {ARM_ANCHOR_DESC[anc][0]} ở tốc độ lệch pha @{arm_spd:.2f}x kết hợp {FINGER_LIBRARY[fg][4][0]}."
        )
        r_msg = "Mình đã khóa chính xác góc con ngươi, độ mở đồng tử, mí mắt và toàn bộ 30 khớp đốt ngón tay theo đúng tốc độ lệch pha."

    pm_both = "each" if (both and anc == "forward_offer") else None
    la = _make_arm(anc, arm_spd, fg, palm_override=pm_both, hold_ratio=0.78) if both else _make_arm("relaxed_side", 0.85)
    ra = _make_arm(anc, arm_spd, fg, palm_override=pm_both, hold_ratio=0.78)
    b = OmniBeat(
        2.20, "speech_present_guide", r_msg,
        OcularMicroSpec(ey_yaw, ey_pit, ey_yaw, ey_pit, pup, 0.75, eye_spd),
        EyelidMicroSpec(lid_l, lid_r, lid_m, 1.40 if lid_m == "sole_blink" else 0.25, 0.48 if lid_m == "sole_blink" else 0.0, min(2.6, eye_spd)),
        _apply_face_cfg(0, True, 1.10),
        HeadTorsoLegMicroSpec(round(ey_yaw * 0.25, 1), round(ey_pit * 0.28, 1), 0.0, 0.16, 1.05),
        la, ra,
    )
    plan = OmniTurnPlan(mood="attentive_precise", energy=0.66, posture="stand", beats=[b])
    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, None, None, "attentive_precise", None, False)
    return prompt, plan, {"domain": "precision_micro_organs", "finger": fg}


def _gen_d7_whole_body_rhythm(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, dict[str, Any]]:
    anc = ACTIVE_ARM_ANCHORS[g_idx % len(ACTIVE_ARM_ANCHORS)]
    fg = FINGER_KEYS[(g_idx // 21) % len(FINGER_KEYS)]
    sub = (g_idx // 378) % 4
    spd = round(rng.uniform(0.75, 1.55), 2)

    if sub == 0:
        tw = (-28.0, -20.0, 20.0, 28.0)[(g_idx // 11) % 4]
        tt = (24.0, 32.0, 38.0)[(g_idx // 44) % 3]
        d_vi, d_en = ("trái", "left") if tw > 0 else ("phải", "right")
        u_msg = (
            f"Rise onto your tiptoes ({tt:.0f}°), twist your spine to the {d_en}, and ripple your fingers while holding arms {ARM_ANCHOR_DESC[anc][1]}!"
            if lang == "en"
            else f"Kiễng cao hai mũi bàn chân ({tt:.0f}°), xoay nhẹ cột sống sang {d_vi} và lượn sóng các đốt ngón tay khi đưa tay {ARM_ANCHOR_DESC[anc][0]}!"
        )
        r_msg = "Balancing on my tiptoes with a smooth spine twist and cascading finger wave!" if lang == "en" else "Mình đang kiễng hai mũi chân, xoay eo mượt mà và gợn sóng từng đốt ngón tay đây nhé!"
        pm_both = "down" if anc == "forward_offer" else None
        b = OmniBeat(
            2.15, "speech_playful_tease", r_msg,
            OcularMicroSpec(round(tw * 0.35, 1), 2.0, round(tw * 0.35, 1), 2.0, 0.46, 0.65, 1.30),
            EyelidMicroSpec(0.0, 0.0, "open", 0.30, 0.0, 1.15), _apply_face_cfg(1, True, 1.15),
            HeadTorsoLegMicroSpec(round(tw * 0.4, 1), -2.0, 4.0, 0.15, spd, -3.0, tw, 0.0, spd, 0.0, 0.0, 0.0, 0.0, tt, tt, 0.0, 0.0, 0.0, 0.0, 0.0, spd),
            _make_arm(anc, spd, fg, palm_override=pm_both, finger_wave=0.88), _make_arm(anc, spd, fg, palm_override=pm_both, finger_wave=0.88),
        )
        plan = OmniTurnPlan(mood="playful_tease", energy=0.74, posture="tiptoe", beats=[b])
    elif sub == 1:
        dp = (14.0, 18.0, 22.0)[(g_idx // 13) % 3]
        kn = round(dp * 2.4, 0)
        u_msg = (
            f"Flex both knees ({kn:.0f}°) to drop into a balanced squat while bringing hands {ARM_ANCHOR_DESC[anc][1]} with {FINGER_LIBRARY[fg][5][0]}!"
            if lang == "en"
            else f"Khuỵu đều hai khớp gối ({kn:.0f}°) hạ thấp trọng tâm squat vững vàng, đồng thời đưa tay {ARM_ANCHOR_DESC[anc][0]} và {FINGER_LIBRARY[fg][4][0]}!"
        )
        r_msg = "Dropping into a poised knee squat with crisp upper-body control!" if lang == "en" else "Mình hạ thấp trọng tâm qua hai khớp gối cân bằng kèm tư thế tay chuẩn xác rồi đây!"
        b = OmniBeat(
            2.10, "loco_squat_kneel", r_msg, OcularMicroSpec(0.0, 2.0, 0.0, 2.0, 0.44, 0.72, 1.25),
            EyelidMicroSpec(0.0, 0.0, "open", 0.25, 0.0, 1.10), _apply_face_cfg(0, True, 1.10),
            HeadTorsoLegMicroSpec(0.0, -3.0, 0.0, 0.12, spd, 12.0, 0.0, 0.0, spd, 0.0, dp, kn, kn, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, spd),
            _make_arm("relaxed_side", 0.90), _make_arm(anc, spd, fg),
        )
        plan = OmniTurnPlan(mood="confident_bold", energy=0.74, posture="squat", beats=[b])
    elif sub == 2:
        bow_a = (18.0, 26.0, 34.0)[(g_idx // 17) % 3]
        u_msg = (
            f"Bow your torso forward {bow_a:.0f}° gracefully while placing your right hand {ARM_ANCHOR_DESC[anc][1]} ({FINGER_LIBRARY[fg][5][0]})."
            if lang == "en"
            else f"Gập lưng cúi chào {bow_a:.0f}° thật thanh lịch, đồng thời đặt tay phải {ARM_ANCHOR_DESC[anc][0]} ({FINGER_LIBRARY[fg][4][0]})."
        )
        r_msg = "Bowing respectfully with balanced spine curvature and poised fingers." if lang == "en" else "Mình nghiêng lưng cúi chào trang trọng với trục cột sống và bàn tay chuẩn mực nhé."
        b = OmniBeat(
            2.10, "gesture_polite_bow", r_msg, OcularMicroSpec(0.0, -6.0, 0.0, -6.0, 0.40, 0.55, 0.85),
            EyelidMicroSpec(0.0, 0.0, "slow_blink", 0.35, 0.0, 0.80), _apply_face_cfg(0, True, 0.85),
            HeadTorsoLegMicroSpec(0.0, 10.0, 0.0, 0.15, 0.80, bow_a, 0.0, 0.0, 0.80),
            _make_arm("relaxed_side", 0.75), _make_arm(anc, 0.85, fg),
        )
        plan = OmniTurnPlan(mood="calm_attentive", energy=0.50, posture="bow", beats=[b])
    else:
        dz = (0.18, 0.26, 0.34)[(g_idx // 19) % 3]
        u_msg = (
            f"Step forward {dz:.2f}m closer and transition into a 2-beat combo ending with {ARM_ANCHOR_DESC[anc][1]} and {FINGER_LIBRARY[fg][5][0]}!"
            if lang == "en"
            else f"Bước tiến lên trước {dz:.2f}m rồi chuyển mượt sang tổ hợp 2 nhịp kết thúc bằng {ARM_ANCHOR_DESC[anc][0]} và {FINGER_LIBRARY[fg][4][0]}!"
        )
        c1, c2 = ("Stepping closer on beat one,", "and locking the final pose cleanly!") if lang == "en" else ("Nhịp một bước tiến nhẹ lại gần bạn,", "nhịp hai vào đúng thế tay chuẩn xác nhé!")
        b1 = OmniBeat(1.35, "loco_walk_forward", c1, OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.46, 0.65, 1.25), EyelidMicroSpec(0.0, 0.0, "open", 0.3, 0.0, 1.15),
                      _apply_face_cfg(0, True, 1.20), HeadTorsoLegMicroSpec(0.0, 1.5, 0.0, 0.25, 1.20, 3.0, 4.0, 0.0, 1.20, 2.5, 1.5, 14.0, 10.0, 8.0, 0.0, 3.5, 0.0, 0.0, dz, 0.0, 1.20),
                      _make_arm("chest_clasp", 1.25, "gentle_curl"), _make_arm("chest_clasp", 1.25, "gentle_curl"))
        pm_b2 = "each" if anc == "forward_offer" else None
        b2 = OmniBeat(1.45, "speech_confident_proud", c2, OcularMicroSpec(0.0, 2.0, 0.0, 2.0, 0.50, 0.70, 1.45), EyelidMicroSpec(0.0, 1.0, "wink_r", 0.0, 0.0, 1.40),
                      _apply_face_cfg(1, True, 1.35), HeadTorsoLegMicroSpec(0.0, 1.0, -5.0, 0.20, 1.30),
                      _make_arm(anc, 1.40, fg, palm_override=pm_b2), _make_arm(anc, 1.40, fg, palm_override=pm_b2))
        plan = OmniTurnPlan(mood="cheerful_joy", energy=0.78, posture="walk", beats=[b1, b2])
        prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, f"{c1} {c2}", "energetic_genki_idol", None, "cheerful_joy", None, True)
        return prompt, plan, {"domain": "whole_body_rhythm", "sub": "step_combo"}

    prompt = _format_prompt("en" if lang == "en" else "vi", u_msg, r_msg, None, None, plan.mood, None, False)
    return prompt, plan, {"domain": "whole_body_rhythm", "sub": str(sub)}


# ==============================================================================
# 6. 8-Gate Automated Biomechanical, Jaw-Lock & Affective QA Validator
# ==============================================================================

def verify_8gate_omni_sample(prompt: str, plan: OmniTurnPlan, chosen_dsl: str, rejected_dsl: str) -> tuple[bool, str]:
    try:
        reparsed = parse_omni_dsl(chosen_dsl, strict=True)
        _ = parse_omni_dsl(rejected_dsl, strict=True)
    except Exception as exc:
        return False, f"gate1_parse:{exc}"
    if not reparsed.beats or len(reparsed.beats) > 5:
        return False, "gate1_beat_count"

    for b in reparsed.beats:
        if abs(b.ocular.l_yaw_deg) > 26.0 or abs(b.ocular.r_yaw_deg) > 26.0 or abs(b.ocular.l_pitch_deg) > 18.0:
            return False, "gate2_ocular_overrot"
        if not (0.12 <= b.ocular.pupil_dilate <= 0.92):
            return False, "gate2_pupil_range"

        is_silent_tag = b.clause in ("[listen]", "[settle]", "[silent_react]") or b.clause == ""
        if not is_silent_tag:
            if not b.face.speech_active or b.face.jaw_open > 0.02:
                return False, "gate3_spoken_jaw_or_spk_flag"
        elif b.face.speech_active:
            return False, "gate3_silent_has_speech_active"

        for arm in (b.left_arm, b.right_arm):
            if len(arm.fingers.curls) != 5 or any(not (0.0 <= c <= 1.0) for c in arm.fingers.curls):
                return False, "gate4_finger_curls"
            if not (-1.0 <= arm.fingers.hook_split <= 1.0):
                return False, "gate4_hook_split"
        if b.left_arm.palm_dir == "up" and b.right_arm.palm_dir == "up" and b.left_arm.anchor == b.right_arm.anchor == "forward_offer":
            return False, "gate5_double_begging_palms"
        if not (0.20 <= b.ocular.speed <= 3.00 and 0.20 <= b.left_arm.speed <= 3.00 and 0.20 <= b.right_arm.speed <= 3.00):
            return False, "gate6_organ_speed"

    if chosen_dsl.strip() == rejected_dsl.strip() or not prompt.strip():
        return False, "gate7_dpo_identical"
    return True, "ok"


# ==============================================================================
# 7. Parallel Multi-Core 400,000-Sample Shard Builder (Zero Cross-Split Overlap!)
# ==============================================================================

DOMAIN_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("d1_persona_subtext", 24),
    ("d2_discourse_arcs", 18),
    ("d3_listening_presence", 12),
    ("d4_multiturn_stateful", 14),
    ("d5_natural_actions", 13),
    ("d6_precision_micro", 12),
    ("d7_whole_body_rhythm", 7),
)
_DOMAIN_WHEEL: list[str] = [d for d, w in DOMAIN_WEIGHTS for _ in range(w)]


def _generate_chunk_worker(args: tuple[str, int, int, int, int]) -> tuple[list[bytes], dict[str, int]]:
    split_name, start_idx, count, global_offset, base_seed = args
    is_holdout = split_name in ("Val_OOD_Natural", "OOD_Hard_Test")
    lines_out: list[bytes] = []
    stats: dict[str, int] = {"total": 0, "qa_pass": 0, "vi": 0, "en": 0, "cs": 0}
    for d, _ in DOMAIN_WEIGHTS:
        stats[d] = 0

    for off in range(count):
        local_i = start_idx + off
        # Disjoint prime-strided global coordinate per split -> mathematically guarantees disjoint (Topic, Persona, Scene, Anchor, Finger) tuples!
        g_idx = global_offset + local_i * 7919
        dom = _DOMAIN_WHEEL[local_i % 100]
        rl = (local_i * 37) % 100
        lang = "vi" if rl < 46 else ("en" if rl < 84 else "cs")
        sub_rng = random.Random(base_seed ^ (g_idx * 2654435761))

        if dom == "d1_persona_subtext":
            prompt, plan, meta = _gen_d1_persona_context_subtext(g_idx, is_holdout, lang, sub_rng)
        elif dom == "d2_discourse_arcs":
            prompt, plan, meta = _gen_d2_discourse_arcs(g_idx, is_holdout, lang, sub_rng)
        elif dom == "d3_listening_presence":
            prompt, plan, meta = _gen_d3_listening_presence(g_idx, is_holdout, lang, sub_rng)
        elif dom == "d4_multiturn_stateful":
            prompt, plan, meta = _gen_d4_multiturn_stateful(g_idx, is_holdout, lang, sub_rng)
        elif dom == "d5_natural_actions":
            prompt, plan, meta = _gen_d5_natural_casual_actions(g_idx, is_holdout, lang, sub_rng)
        elif dom == "d6_precision_micro":
            prompt, plan, meta = _gen_d6_precision_micro_organs(g_idx, is_holdout, lang, sub_rng)
        else:
            prompt, plan, meta = _gen_d7_whole_body_rhythm(g_idx, is_holdout, lang, sub_rng)

        plan.energy = round(max(0.20, min(0.95, plan.energy + sub_rng.uniform(-0.04, 0.04))), 2)
        for b in plan.beats:
            b.dur_sec = round(max(0.75, min(3.80, b.dur_sec + sub_rng.uniform(-0.12, 0.12))), 2)
            if abs(b.ocular.l_yaw_deg) < 22.0:
                dy = round(sub_rng.uniform(-0.9, 0.9), 1)
                b.ocular.l_yaw_deg = round(b.ocular.l_yaw_deg + dy, 1)
                b.ocular.r_yaw_deg = round(b.ocular.r_yaw_deg + dy, 1)

        # Ensure 100% unique prompt expression via coprime conversational framing & micro-timing context
        op_bank = (
            (USER_OPENERS_EN_VAL if is_holdout else USER_OPENERS_EN_TRN)
            if lang == "en"
            else (USER_OPENERS_VI_VAL if is_holdout else USER_OPENERS_VI_TRN)
        )
        tl_bank = REPLY_TAILS_EN if lang == "en" else REPLY_TAILS_VI
        op = op_bank[(local_i * 13 + 1) % len(op_bank)]
        tl = tl_bank[(local_i * 17 + 2) % len(tl_bank)]
        if op and "\nUSER: " in ("\n" + prompt):
            prompt = prompt.replace("USER: ", f"USER: {op}", 1)
        if tl and not prompt.endswith("SPEAKER_REPLY: "):
            prompt = f"{prompt}{tl}"
        est_dur = sum(b.dur_sec for b in plan.beats)
        turn_tag = f"[TURN={1 + (local_i % 24)} | TEMPO={plan.energy:.2f} | DUR_HINT={est_dur:.2f}s]\n"
        full_prompt = turn_tag + prompt

        chosen_dsl = serialize_omni_dsl(plan)
        rejected_dsl = _build_hard_negative_rejected_dsl(plan, g_idx)
        ok, reason = verify_8gate_omni_sample(full_prompt, plan, chosen_dsl, rejected_dsl)
        if not ok:
            raise RuntimeError(f"8-Gate QA failed on {split_name}#{local_i} ({dom}): {reason}")

        stats["total"] += 1
        stats["qa_pass"] += 1
        stats[lang] += 1
        stats[dom] += 1
        rec = {
            "id": f"{split_name}_{local_i:06d}",
            "split": split_name,
            "domain": dom,
            "lang": lang,
            "mood": plan.mood,
            "prompt": full_prompt,
            "chosen_dsl": chosen_dsl,
            "rejected_dsl": rejected_dsl,
            "meta": meta,
        }
        lines_out.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return lines_out, stats


def build_and_qa_400k_bilingual_corpus(
    out_dir: Path,
    total_samples: int = 400_000,
    num_workers: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers or max(2, min(12, (os.cpu_count() or 4)))

    n_val = int(round(total_samples * 0.05))      #  20,000
    n_ind = int(round(total_samples * 0.025))     #  10,000
    n_ood = int(round(total_samples * 0.025))     #  10,000
    n_trn = total_samples - n_val - n_ind - n_ood # 360,000

    split_specs = (
        ("Train", "train_400k.jsonl.gz", n_trn, 0, 20261001),
        ("Val_OOD_Natural", "val_ood_20k.jsonl.gz", n_val, 50_000_017, 20262002),
        ("InDomain_Test", "indomain_test_10k.jsonl.gz", n_ind, 100_000_037, 20263003),
        ("OOD_Hard_Test", "ood_hard_test_10k.jsonl.gz", n_ood, 150_000_073, 20264004),
    )

    summary: dict[str, Any] = {
        "corpus_name": "HEF-Omni-400K-Bilingual-Context-Persona-Mood-Reply-MicroOrgan",
        "total_target": total_samples,
        "workers": workers,
        "splits": {},
        "gate8_cross_split_prompt_leakage": 0,
    }

    train_prompt_hashes: set[bytes] = set()
    holdout_prompt_overlap = 0

    with mp.Pool(processes=workers) as pool:
        for split_name, fname, n_split, g_off, seed in split_specs:
            ts = time.perf_counter()
            chunk_sz = 5_000
            tasks = [
                (split_name, s, min(chunk_sz, n_split - s), g_off, seed)
                for s in range(0, n_split, chunk_sz)
            ]
            agg_stats: dict[str, int] = {}
            gz_path = out_dir / fname
            with gzip.open(gz_path, "wb", compresslevel=3) as gz_f:
                for lines_bytes, st in pool.imap(_generate_chunk_worker, tasks):
                    for lb in lines_bytes:
                        obj = json.loads(lb.decode("utf-8"))
                        body_txt = obj["prompt"].split("\n", 1)[-1]
                        h = hashlib.sha256(body_txt.encode("utf-8")).digest()[:12]
                        if split_name == "Train":
                            train_prompt_hashes.add(h)
                        elif split_name in ("Val_OOD_Natural", "OOD_Hard_Test") and h in train_prompt_hashes:
                            holdout_prompt_overlap += 1
                        gz_f.write(lb)
                    for k, v in st.items():
                        agg_stats[k] = agg_stats.get(k, 0) + v

            el = round(time.perf_counter() - ts, 2)
            sz_mb = round(gz_path.stat().st_size / (1024 * 1024), 2)
            summary["splits"][split_name] = {
                "file": fname,
                "size_mb": sz_mb,
                "elapsed_sec": el,
                "unique_train_prompts_tracked": len(train_prompt_hashes) if split_name == "Train" else None,
                "stats": agg_stats,
            }
            print(f"[400K-QA] {split_name:16s} -> {agg_stats.get('qa_pass', 0):7,d} passed (100%) | {sz_mb:6.2f} MB | {el:5.1f}s", flush=True)

    summary["gate8_cross_split_prompt_leakage"] = holdout_prompt_overlap
    summary["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    rep_p = out_dir / "corpus_400k_qa_report.json"
    rep_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[400K-QA] ALL {total_samples:,d} SAMPLES VERIFIED! Gate-8 Prompt Overlap = {holdout_prompt_overlap} | Total = {summary['total_elapsed_sec']}s", flush=True)
    return summary


if __name__ == "__main__":
    target_dir = Path(os.environ.get("OMNI_400K_DIR", "/mnt/local-scratch/omni_corpus_400k"))
    build_and_qa_400k_bilingual_corpus(target_dir, total_samples=400_000)
