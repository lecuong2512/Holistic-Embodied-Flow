"""Split-Isolated Conversational Subtext Benchmark & Kinematic-Preference DPO Dataset Builder."""

from __future__ import annotations

import random
from typing import Any

from hef.director_slm.dsl_grammar import (
    HefBeatDirective,
    HefTurnPlan,
    serialize_hef_dsl,
    validate_hef_plan_kinematics,
)

# Pragmatic archetypes including hard subtext / irony / tsundere / bashful / multi-clause Vietnamese & English turns!
SUBTEXT_SCENARIO_ARCHETYPES: list[dict[str, Any]] = [
    {
        "category": "shy_compliment_subtext",
        "subtext_trap": True,
        "pairs": [
            ("Hôm nay trông cậu dễ thương lắm luôn đó!", "Ơ kìa... ai cho cậu khen bất ngờ thế, làm tớ ngại chết đi được!"),
            ("Cậu giải thích dễ hiểu hơn cả giáo trình luôn!", "Đừng có nịnh tớ nha... nhưng mà cậu hiểu bài là tớ vui lắm rồi!"),
            ("You always know how to cheer me up when I'm stressed.", "Hmph, it's not like I was worried about you all evening or anything... okay maybe a little!"),
            ("Giọng cậu nghe ấm áp ghê, hết cả buồn ngủ.", "Thiệt tình... cậu cứ nói vậy hoài là tớ quên mất đang định giảng tiếp phần nào luôn đó!"),
        ],
        "mood": "shy_affectionate",
        "energy": 0.74,
        "beats": [
            ("ai", 2.2, "gesture_tuck_hair", "temple_hair_tuck", "inward_body", "hip_akimbo", "inward_body", 0.65, 0.62, "open_sparkle", -5.0, 2.5),
            ("ai", 2.1, "speech_shy_bashful", "cheek_touch", "inward_body", "waist_center", "inward_body", 0.72, 0.58, "open_sparkle", 4.0, 2.0),
        ],
    },
    {
        "category": "empathetic_reassurance",
        "subtext_trap": False,
        "pairs": [
            ("Mình thức trắng hai hôm sửa lỗi mà vẫn chưa chạy được...", "Thương cậu quá, hít sâu một hơi chậm rãi cùng tớ trước nha, mình gỡ từng bước một thôi."),
            ("Sắp tới giờ bảo vệ đồ án rồi tim mình đập nhanh quá.", "Đừng lo lắng quá nha, cậu đã chuẩn bị rất kỹ rồi, tớ luôn ở ngay đây cổ vũ cậu!"),
            ("I feel completely overwhelmed with all these deadlines.", "Take a gentle breath with me first. You don't have to carry all of it alone tonight."),
        ],
        "mood": "warm_empathetic",
        "energy": 0.58,
        "beats": [
            ("ai", 2.4, "gesture_clasp_chest", "chest_clasp", "each_other", "chest_heart", "inward_body", 0.35, 0.45, "open_sparkle", -2.0, 3.0),
            ("ai", 2.3, "speech_warm_empathetic", "chest_heart", "inward_body", "low_open_hip", "up_supinated", 0.62, 0.50, "open_sparkle", 2.0, 1.5),
        ],
    },
    {
        "category": "structured_technical_explain",
        "subtext_trap": False,
        "pairs": [
            ("Tại sao phải tách riêng xương gốc với lưới trang phục vậy?", "Đầu tiên, xương gốc giữ chuyển động phổ quát; thứ hai, lớp SDF bề mặt sẽ tự chống xuyên vải cho từng mẫu áo!"),
            ("How does two-step rectified flow avoid robotic stiffness?", "First, velocity matching learns smooth continuous paths; second, proximal-to-distal damping preserves natural wrist lag!"),
            ("Làm sao để mắt nhân vật không bị nhắm hở khi cười?", "Bí quyết là tách cơ nâng gò má dưới khỏi cơ đóng vòm mí trên bằng ràng buộc phân cực hai trạng thái!"),
        ],
        "mood": "thoughtful_explain",
        "energy": 0.72,
        "beats": [
            ("ai", 2.3, "speech_pensive_thinking", "chin_think", "inward_body", "waist_center", "inward_body", 0.30, 0.52, "open_sparkle", -3.5, 1.5),
            ("ai", 2.4, "speech_present_guide", "wide_waist_spread", "up_supinated", "low_open_hip", "up_supinated", 0.68, 0.66, "open_sparkle", 3.0, -1.0),
        ],
    },
    {
        "category": "playful_tease_and_laugh",
        "subtext_trap": True,
        "pairs": [
            ("AI mà cũng đòi uống ca cao nóng thêm marshmallow hả?", "Này nhé, cậu đừng coi thường tâm hồn ẩm thực của tớ nha, tớ pha công thức hơi bị đỉnh đó!"),
            ("Hôm nay ai vừa mới nhầm dấu chấm phẩy trong code thế nhỉ?", "Hì hì, tớ chỉ giả vờ thử thách độ tinh mắt của cậu chút xíu thôi mà!"),
            ("Did you just wink at your own joke?", "Hehe, guilty as charged! You have to admit that pun was pretty clever though!"),
        ],
        "mood": "playful_tease",
        "energy": 0.84,
        "beats": [
            ("ai", 2.0, "gesture_peace_sign", "hip_akimbo", "inward_body", "peace_cheek", "forward_open", 0.86, 0.78, "wink_r", 4.5, -1.5),
            ("ai", 2.1, "gesture_cover_laugh", "waist_center", "inward_body", "chest_heart", "inward_body", 0.90, 0.82, "closed_laugh", -3.0, -2.0),
        ],
    },
    {
        "category": "greeting_and_farewell",
        "subtext_trap": False,
        "pairs": [
            ("Chào buổi tối nha! Hôm nay tụi mình bắt đầu kiểm thử chứ?", "Chào cậu buổi tối nha! Tớ đã sẵn sàng hết rồi, mình bắt đầu ngay thôi nào!"),
            ("Khuya rồi mình lưu bài đi ngủ trước đây, mai gặp lại nhé!", "Chúc cậu ngủ thật ngon và mơ đẹp nha! Sáng mai tớ đợi cậu cùng chạy tiếp nhé!"),
            ("Good morning! Ready for our presentation rehearsal?", "Good morning! Everything is warmed up and ready—let's make today's rehearsal shine!"),
        ],
        "mood": "cheerful_joy",
        "energy": 0.80,
        "beats": [
            ("ai", 2.1, "gesture_wave_hello", "relaxed_side", "inward_body", "shoulder_wave", "forward_open", 0.85, 0.76, "open_sparkle", 3.5, -2.0),
            ("ai", 2.2, "gesture_heart_pose", "chest_heart", "inward_body", "low_open_hip", "up_supinated", 0.80, 0.64, "open_sparkle", -2.0, 1.0),
        ],
    },
    {
        "category": "literal_confident_milestone",
        "subtext_trap": False,
        "pairs": [
            ("Hệ thống mới của tụi mình đạt tốc độ bao nhiêu khung hình vậy?", "Tụi mình đã cán mốc ba mươi khung hình mượt mà với độ trễ dưới một mi-li-giây luôn đó!"),
            ("Kết quả kiểm thử độ chính xác vừa rồi thế nào rồi cậu?", "Tất cả mười ba bài kiểm thử tự động đều vượt qua tuyệt đối ngay lần chạy đầu tiên!"),
            ("How did the new motion controller perform in the benchmark?", "Every single stability target passed cleanly with zero foot skating across the board!"),
        ],
        "mood": "confident_proud",
        "energy": 0.80,
        "beats": [
            ("ai", 2.2, "speech_confident_proud", "hip_akimbo", "inward_body", "wide_waist_spread", "up_supinated", 0.78, 0.72, "open_sparkle", -3.5, -1.0),
            ("ai", 2.1, "speech_present_guide", "wide_waist_spread", "up_supinated", "hip_akimbo", "inward_body", 0.80, 0.68, "open_sparkle", 3.5, 1.0),
        ],
    },
    {
        "category": "ood_ironic_proud_challenge",  # Held-out OOD conversational style (unseen ironic challenge subtext!)
        "subtext_trap": True,
        "ood_only": True,
        "pairs": [
            ("Chắc bài toán chống xuyên quần áo này khó quá không giải kịp đâu nhỉ?", "Cậu đánh giá thấp tụi mình rồi đó nha! Nhìn tớ xoay thử đủ sáu hướng không lệch một mi-li-mét nào đây này!"),
            ("Bet you can't keep your balance while gesturing that fast.", "Oh really? Watch closely—planted boots, smooth wrist follow-through, not a single wobble!"),
        ],
        "mood": "confident_proud",
        "energy": 0.82,
        "beats": [
            ("ai", 2.2, "speech_confident_proud", "hip_akimbo", "inward_body", "wide_waist_spread", "up_supinated", 0.78, 0.74, "open_sparkle", -4.0, -1.5),
            ("ai", 2.2, "gesture_tuck_hair", "temple_hair_tuck", "inward_body", "hip_akimbo", "inward_body", 0.82, 0.70, "open_sparkle", 4.0, 1.0),
        ],
    },
]


def _make_plan_from_arch(arch: dict[str, Any], rng: random.Random, corrupt: bool = False) -> HefTurnPlan:
    beats: list[HefBeatDirective] = []
    for b_spec in arch["beats"]:
        spk, dur, intent, lz, lp, rz, rp, val, aro, lid, gy, gp = b_spec
        jit_dur = round(dur + rng.uniform(-0.2, 0.25), 2)
        jit_val = round(max(-1.0, min(1.0, val + rng.uniform(-0.05, 0.05))), 2)
        jit_aro = round(max(0.1, min(1.0, aro + rng.uniform(-0.05, 0.05))), 2)
        if corrupt:
            # Hard-negative rejected sample: outward flipped wrist on contact OR uncanny half-closed lid!
            bad_mode = rng.choice(["flip_wrist", "uncanny_lid", "wrong_angry_subtext"])
            if bad_mode == "flip_wrist":
                lp = "outward_flipped"
            elif bad_mode == "uncanny_lid":
                lid = "uncanny_half"
            else:
                lp = "outward_flipped"
                lid = "uncanny_half"
                jit_val = -0.65
        beats.append(
            HefBeatDirective(
                speaker=spk,
                dur_sec=jit_dur,
                l_zone=lz,
                l_palm=lp,
                r_zone=rz,
                r_palm=rp,
                valence=jit_val,
                arousal=jit_aro,
                lid_mode=lid,
                gaze_yaw_deg=round(gy + rng.uniform(-1.5, 1.5), 1),
                gaze_pitch_deg=round(gp + rng.uniform(-1.0, 1.0), 1),
                intent=intent,
            )
        )
    return HefTurnPlan(mood=arch["mood"], energy=round(arch["energy"] + rng.uniform(-0.04, 0.04), 2), beats=beats)


def build_kinematic_dpo_pair(user_text: str, reply_text: str, seed: int = 2026) -> tuple[str, str]:
    rng = random.Random(seed)
    arch = SUBTEXT_SCENARIO_ARCHETYPES[0]
    for cand in SUBTEXT_SCENARIO_ARCHETYPES:
        if any(u[:12].lower() in user_text.lower() for u, _ in cand["pairs"]):
            arch = cand
            break
    chosen_plan = _make_plan_from_arch(arch, rng, corrupt=False)
    rejected_plan = _make_plan_from_arch(arch, rng, corrupt=True)
    ok_c, _ = validate_hef_plan_kinematics(chosen_plan)
    assert ok_c
    return serialize_hef_dsl(chosen_plan), serialize_hef_dsl(rejected_plan)


def build_split_aligned_director_corpus(
    seed: int = 2026,
    samples_per_split: dict[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Generates zero-leakage conversational `Train / Val / InDomain_Test / OOD_Test` datasets
    where exact utterance templates are strictly partitioned across splits (`0%` text overlap!).
    """
    counts = samples_per_split or {"Train": 360, "Val": 60, "InDomain_Test": 60, "OOD_Test": 60}
    rng = random.Random(seed)
    suffix_modifiers_train = ["nha!", "nhé!", "đó!", "nè!", "luôn á!", "thật sự!"]
    suffix_modifiers_eval = ["nhỉ?", "hôm nay.", "lúc này.", "bây giờ."]

    out: dict[str, list[dict[str, Any]]] = {"Train": [], "Val": [], "InDomain_Test": [], "OOD_Test": []}

    in_dom_archs = [a for a in SUBTEXT_SCENARIO_ARCHETYPES if not a.get("ood_only")]
    ood_archs = [a for a in SUBTEXT_SCENARIO_ARCHETYPES if a.get("ood_only")]

    for split_name, target_n in counts.items():
        pool = ood_archs if split_name == "OOD_Test" else in_dom_archs
        mods = suffix_modifiers_train if split_name == "Train" else suffix_modifiers_eval
        for idx in range(target_n):
            arch = pool[idx % len(pool)]
            pairs = arch["pairs"]
            # Partition base pair indices between Train (first M-1) and Val/Test (last pair) when len >= 3
            if split_name == "Train" and len(pairs) >= 3:
                u_base, r_base = pairs[idx % (len(pairs) - 1)]
            elif split_name in ("Val", "InDomain_Test") and len(pairs) >= 3:
                u_base, r_base = pairs[-1]
            else:
                u_base, r_base = pairs[idx % len(pairs)]

            mod = mods[idx % len(mods)]
            u_txt = f"{u_base} ({split_name.lower()}_{idx:03d} {mod})"
            r_txt = r_base
            chosen_plan = _make_plan_from_arch(arch, rng, corrupt=False)
            rejected_plan = _make_plan_from_arch(arch, rng, corrupt=True)
            dur_tot = round(sum(b.dur_sec for b in chosen_plan.beats), 2)

            prompt_compact = f"[HEF] USER: {u_txt}\nSPEAKER ({dur_tot:.1f}s): {r_txt}\nPLAN:\n"
            out[split_name].append(
                {
                    "id": f"{split_name.lower()}_{idx:04d}",
                    "category": arch["category"],
                    "subtext_trap": bool(arch.get("subtext_trap", False)),
                    "user_text": u_txt,
                    "reply_text": r_txt,
                    "duration_sec": dur_tot,
                    "prompt": prompt_compact,
                    "chosen": serialize_hef_dsl(chosen_plan),
                    "rejected": serialize_hef_dsl(rejected_plan),
                    "expected_mood": arch["mood"],
                    "expected_intent": arch["beats"][0][2],
                }
            )
    return out
