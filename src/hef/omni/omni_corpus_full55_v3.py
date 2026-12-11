"""HEF-Omni-Full55-v3: 150,000-Sample Full-55-Bone / Full-DoF / Multi-Step Chain / Cross-Turn Isolation Corpus
& 10-Gate Biomechanical + 55-Bone Active Variance QA Engine.

Eliminates EVERY missing joint DoF and dataset blind spot audited in `HEF-Omni-400K`:
  - F1 (22% = 33,000): Planted-Foot 3-DoF Pelvis (`pelvis_yaw/tilt/roll`) + 3-Segment Spine Isolation (`torso_lean`,
    `chest_arch`, `upper_twist`) + Torso-Head Counter-Gaze Lock vs Whole-Body Step/Pivot (`step_dx/dz/dyaw`).
  - F2 (18% = 27,000): Lower-Body 8-Bone Full-DoF (`hip_abd_l/r`, `hip_rot_l/r`, `hip_swing_l/r` kicks/extensions,
    both `foot_lift_l` & `foot_lift_r`, heel-stand dorsiflexion & asymmetric tiptoe, `ankle_roll_l/r`, `toe_curl_l/r`).
  - F3 (18% = 27,000): Independent Left/Right Clavicle Shrug & Protraction (`shrug_deg`, `protract_deg`), 3-DoF Wrists
    (`wrist_flex_deg`, `wrist_dev_deg`), True Asymmetric Bilateral Arms (`LA != RA`), & 30-Joint Finger `MCP/PIP/DIP`
    (`dip_split`) + 4-Gap Independent Splay (`splay_4` Vulcan / Scissor / Single-Digit Isolation).
  - F4 (12% = 18,000): Full-Range Head Turns/Tilts/Pitch (`±30..48 deg`) + Independent Neck Crane/Chin-Tuck
    (`neck_yaw/pitch`), Asymmetric Single-Eye Gaze, 3D Lateral/Forward Jaw (`jaw_lr`, `jaw_fwd`) & Lip Stretch/Press/Shrug.
  - F5 (16% = 24,000): Multi-Step Sequential Physical Action Chains (`2..5` Beats in One Turn, `'A sau đó B rồi C...'`,
    including elliptical subject inheritance across head, eyes, hips/torso, shoulders, arms, fingers, and legs).
  - F6 (14% = 21,000): Cross-Turn `[PREV_TURN]` Pose-Release (70% unrelated turn -> release old arms/hips to neutral,
    with bled old pose as DPO `rejected_dsl`!) vs Explicit Stateful Continuation (30% `'giữ nguyên...'`).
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

import numpy as np

from hef_omni.omni_corpus_400k_bilingual import (
    ACTIVE_ARM_ANCHORS,
    ARM_ANCHOR_DESC,
    FACE_CONFIGS,
    FINGER_KEYS,
    FINGER_LIBRARY,
    LID_CONFIGS,
    OMNI_400K_SYSTEM_PROMPT,
    PERSONA_KEYS,
    PERSONA_PROFILES,
    SCENE_SETTINGS,
    _apply_face_cfg,
    _make_arm,
)
from hef_omni.omni_schema import (
    ArmMicroSpec,
    CANONICAL_52_BONES,
    EyelidMicroSpec,
    FaceMicroSpec,
    FingerMicroSpec,
    HeadTorsoLegMicroSpec,
    OMNI_24_ARM_ANCHORS,
    OcularMicroSpec,
    OmniBeat,
    OmniTurnPlan,
    compile_omni_plan_to_144d_and_381d,
    parse_omni_dsl,
    serialize_omni_dsl,
)


def _fmt_ctx_prompt(
    lang: str,
    user_msg: str,
    reply_msg: str,
    est_dur: float,
    turn_no: int = 1,
    tempo: float = 0.64,
    persona_key: str | None = None,
    scene_str: str | None = None,
    mood_str: str | None = None,
    prev_turn_str: str | None = None,
) -> str:
    lines = [f"[TURN={turn_no} | TEMPO={tempo:.2f} | DUR_HINT={est_dur:.2f}s]"]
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


def _build_full55_hard_negative_dpo(chosen_plan: OmniTurnPlan, g_idx: int, prev_bled_arm: str | None = None) -> str:
    bad = copy.deepcopy(chosen_plan)
    if prev_bled_arm:
        # Directly penalize cross-turn previous-pose arm/torso bleed!
        for b in bad.beats:
            b.left_arm = _make_arm(prev_bled_arm, 1.15)
            b.right_arm = _make_arm(prev_bled_arm, 1.15)
            b.body.torso_twist = 26.0
        return serialize_omni_dsl(bad)

    m = g_idx % 5
    if m == 0:
        # Turntable error: rotating whole-body step_dyaw when planted-foot pelvis_yaw was requested (or vice versa)
        for b in bad.beats:
            if abs(b.body.pelvis_yaw_deg) > 1.0:
                b.body.step_dyaw_deg = b.body.pelvis_yaw_deg
                b.body.pelvis_yaw_deg = 0.0
            else:
                b.body.torso_lean = 0.0
                b.body.torso_twist = 0.0
                b.body.head_yaw = 0.0
                b.left_arm = _make_arm("relaxed_side", 0.9)
                b.right_arm = _make_arm("relaxed_side", 0.9)
    elif m == 1:
        # Multi-beat collapse / stuck Beat 1 pose failing to transition to Beat 2!
        if len(bad.beats) >= 2:
            bad.beats = [copy.deepcopy(bad.beats[0])]
        else:
            bad.beats[0].left_arm.shrug_deg = 0.0
            bad.beats[0].right_arm.shrug_deg = 0.0
            bad.beats[0].right_arm.wrist_flex_deg = 0.0
            bad.beats[0].body = HeadTorsoLegMicroSpec()
    elif m == 2:
        # Jaw stuck open + wrong direction flip
        for b in bad.beats:
            b.face.jaw_open = 0.34
            b.face.speech_active = False
            b.body.head_yaw = -b.body.head_yaw if abs(b.body.head_yaw) > 2 else 28.0
    elif m == 3:
        # Wrong symmetrical arms when asymmetric or neutral arms were required
        for b in bad.beats:
            b.left_arm = _make_arm("side_t_pose", 1.8)
            b.right_arm = _make_arm("side_t_pose", 1.8)
    else:
        # Ocular white-sclera over-rotation + zero lower-body joint activation
        for b in bad.beats:
            b.ocular.l_yaw_deg = 25.5
            b.ocular.r_yaw_deg = 25.5
            b.body.hip_abd_l_deg = 0.0
            b.body.hip_abd_r_deg = 0.0
            b.body.hip_swing_l_deg = 0.0
            b.body.hip_swing_r_deg = 0.0
    out_rej = serialize_omni_dsl(bad)
    if out_rej == serialize_omni_dsl(chosen_plan):
        b0 = bad.beats[0]
        b0.face.jaw_open = 0.36
        b0.face.speech_active = False
        alt_anc = "high_wave" if b0.right_arm.anchor != "high_wave" else "relaxed_side"
        b0.right_arm = _make_arm(alt_anc, 2.45, wave_osc=0.82 if alt_anc == "high_wave" else 0.0)
        out_rej = serialize_omni_dsl(bad)
    return out_rej


# ==============================================================================
# F1: Planted-Foot 3-DoF Pelvis + 3-Segment Spine Isolation + Whole-Body Step
# ==============================================================================

def _gen_f1_pelvis_spine(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, str | None, dict[str, Any]]:
    sub = g_idx % 6
    is_left = ((g_idx // 6) % 2) == 0
    sgn = 1.0 if is_left else -1.0
    d_vi = ("bên trái" if is_holdout else "sang trái") if is_left else ("bên phải" if is_holdout else "sang phải")
    d_en = "to the left" if is_left else "to the right"
    spd = round(rng.uniform(0.82, 1.48), 2)
    pkey = PERSONA_KEYS[(g_idx // 19) % len(PERSONA_KEYS)]

    if sub == 0:
        # Planted-foot hip yaw + upper-torso twist + horizontal T-pose or raised arms (exact user case!)
        arm_mode = (g_idx // 12) % 3
        pyaw = round(sgn * rng.uniform(22.0, 30.0), 0)
        tw = round(sgn * rng.uniform(22.0, 30.0), 0)
        utw = round(sgn * rng.uniform(6.0, 12.0), 0)
        shf = round(sgn * rng.uniform(2.0, 3.2), 1)
        if arm_mode == 0:
            la = _make_arm("side_t_pose", spd, "soft_open", "fwd")
            ra = _make_arm("side_t_pose", spd, "soft_open", "fwd")
            a_vi = "giơ hai tay sang ngang" if not is_holdout else "dang thẳng hai cánh tay ngang vai"
            a_en = "spread both arms horizontally out to the sides"
        elif arm_mode == 1:
            la = _make_arm("hip_akimbo", spd)
            ra = _make_arm("hip_akimbo", spd)
            a_vi = "chống hai tay lên hông"
            a_en = "place both hands on your hips"
        else:
            la = _make_arm("overhead_v", spd, "peace_v", "fwd")
            ra = _make_arm("overhead_v", spd, "peace_v", "fwd")
            a_vi = "giơ cao hai tay chữ V qua đầu"
            a_en = "raise both hands overhead in a V-sign"

        if lang == "en":
            u_msg = f"Please {a_en} while rotating your hips and upper torso {d_en}, keeping both feet planted forward!"
            r_msg = f"Spreading into pose and rotating my pelvis and upper torso {d_en} while anchoring both feet firmly forward."
        elif lang == "cs":
            u_msg = f"Hãy {a_vi} đồng thời rotate phần hông và upper torso {d_vi}, giữ hai bàn chân trụ thẳng nhé!"
            r_msg = f"Mình đã {a_vi} và xoay hông kèm thân trên {d_vi} với hai bàn chân vẫn bám trụ thẳng rồi đây!"
        else:
            u_msg = f"Hãy {a_vi} đồng thời xoay hông và cả thân trên {d_vi} nhé!"
            r_msg = f"Mình vừa {a_vi} vừa xoay phần hông và thân trên {d_vi}, hai chân vẫn giữ trụ vững vàng đây ạ."
        bd = HeadTorsoLegMicroSpec(
            head_yaw=round(sgn * 6.0, 1), head_pitch=1.5, head_roll=round(sgn * 3.0, 1), head_nod=0.15, head_speed=spd,
            torso_bow=0.0, torso_twist=tw, torso_lean=0.0, torso_speed=spd,
            hip_shift_cm=shf, pelvis_yaw_deg=pyaw, upper_twist_deg=utw, leg_speed=spd,
        )
    elif sub == 1:
        # Torso-vs-Head Gaze Isolation: rotate hips & torso left/right while head & eyes keep looking straight at camera!
        pyaw = round(sgn * rng.uniform(20.0, 26.0), 0)
        tw = round(sgn * rng.uniform(20.0, 26.0), 0)
        counter_hy = float(np.clip(-(pyaw + tw) * 0.85, -48.0, 48.0))
        la = _make_arm("behind_back", spd)
        ra = _make_arm("chest_heart", spd)
        if lang == "en":
            u_msg = f"Twist your hips and torso {d_en}, but keep your face and eyes looking straight ahead at me!"
            r_msg = "Twisting my waist and hips away while keeping my head and gaze locked right on you!"
        else:
            u_msg = f"Xoay hông và thân trên {d_vi} nhưng đầu và ánh mắt vẫn giữ nhìn thẳng chính diện về phía mình nhé!"
            r_msg = "Mình xoay nghiêng hông và thân trên nhưng vẫn giữ gương mặt và ánh mắt nhìn thẳng vào cậu đây!"
        bd = HeadTorsoLegMicroSpec(
            head_yaw=round(counter_hy, 1), head_pitch=1.5, head_roll=0.0, head_nod=0.12, head_speed=spd,
            torso_twist=tw, torso_speed=spd, pelvis_yaw_deg=pyaw, hip_shift_cm=round(sgn * 2.2, 1), leg_speed=spd,
        )
    elif sub == 2:
        # Lateral Torso Side-Bend (`torso_lean` != 0 — was 0% in 400K!) + Contrapposto Hip Roll (`pelvis_roll_deg`)
        lean_v = round(sgn * rng.uniform(14.0, 23.0), 1)
        proll_v = round(-sgn * rng.uniform(8.0, 14.0), 0)
        la = _make_arm("hip_akimbo" if not is_left else "relaxed_side", spd)
        ra = _make_arm("shoulder_wave" if is_left else "hip_akimbo", spd, "peace_v" if is_left else "soft_open")
        if lang == "en":
            u_msg = f"Lean your upper torso laterally {d_en} with a relaxed hip shift and playful pose!"
            r_msg = f"Tilting my waist and leaning my upper body smoothly {d_en}!"
        else:
            u_msg = f"Nghiêng lườn và phần thân trên {d_vi} kết hợp đánh nhẹ hông đối trọng thật tự nhiên nhé!"
            r_msg = f"Mình nghiêng lườn sang {d_vi} kèm hạ nhẹ trục hông đối trọng mềm mại rồi đây!"
        bd = HeadTorsoLegMicroSpec(
            head_yaw=0.0, head_pitch=1.5, head_roll=round(sgn * 10.0, 1), head_nod=0.18, head_speed=spd,
            torso_lean=lean_v, torso_speed=spd, hip_shift_cm=round(-sgn * 4.5, 1), pelvis_roll_deg=proll_v, leg_speed=spd,
        )
    elif sub == 3:
        # Independent Upper-Chest Arch (`chest_arch_deg`) + Anterior/Posterior Pelvic Tilt (`pelvis_tilt_deg`)
        arch_up = ((g_idx // 24) % 2) == 0
        c_arch = round(rng.uniform(14.0, 22.0) if arch_up else -rng.uniform(12.0, 18.0), 0)
        p_tilt = round(rng.uniform(10.0, 18.0) if arch_up else -rng.uniform(10.0, 16.0), 0)
        la = _make_arm("hip_akimbo" if arch_up else "chest_clasp", spd)
        ra = _make_arm("hip_akimbo" if arch_up else "chest_clasp", spd)
        la.protract_deg = ra.protract_deg = -14.0 if arch_up else 14.0
        if lang == "en":
            u_msg = "Open and arch your upper chest proudly while drawing your shoulder blades back!" if arch_up else "Round your upper chest inward slightly and tuck your pelvis back in a shy posture."
            r_msg = "Lifting my sternum and drawing my shoulders back proudly!" if arch_up else "Rounding my upper chest and shoulders inward softly."
        else:
            u_msg = "Ưỡn mở căng lồng ngực trên đầy tự tin, ép nhẹ hai bả vai ra sau và đổ nhẹ xương chậu ra trước!" if arch_up else "Khom nhẹ ngực trên, cuộn hai vai ra trước và thu nhẹ xương chậu về sau vẻ e dè nhé."
            r_msg = "Mình mở rộng lồng ngực, ép vai ra sau đĩnh đạc rồi đây!" if arch_up else "Mình khép nhẹ ngực và cuộn vai thu mình lại như cậu bảo nè."
        bd = HeadTorsoLegMicroSpec(
            head_pitch=-4.0 if arch_up else 8.0, head_speed=spd,
            torso_bow=-4.0 if arch_up else 8.0, torso_speed=spd,
            chest_arch_deg=c_arch, pelvis_tilt_deg=p_tilt, leg_speed=spd,
        )
    elif sub == 4:
        # Whole-Body Pivot (`step_dyaw_deg` != 0 — pivots entire avatar including feet!)
        dyaw = round(sgn * rng.uniform(28.0, 48.0), 0)
        la = _make_arm("relaxed_side", spd)
        ra = _make_arm("forward_offer", spd, "soft_open", "up")
        if lang == "en":
            u_msg = f"Pivot your whole body including your feet {d_en} to face that direction!"
            r_msg = f"Pivoting my entire stance and feet {d_en}!"
        else:
            u_msg = f"Xoay cả người và bước chuyển hướng toàn thân {d_vi} nhé!"
            r_msg = f"Mình đã xoay chuyển hướng toàn bộ cơ thể và bàn chân {d_vi} rồi nhé!"
        bd = HeadTorsoLegMicroSpec(
            head_yaw=round(sgn * 5.0, 1), head_speed=spd,
            torso_twist=round(sgn * 12.0, 1), torso_speed=spd,
            step_dyaw_deg=dyaw, leg_speed=spd,
        )
    else:
        # Lateral Sidestep (`step_dx_m` != 0 — was 0% in 400K!) or Backward Step (`step_dz_m < 0`)
        is_side = ((g_idx // 18) % 2) == 0
        dx = round(sgn * rng.uniform(0.18, 0.34), 2) if is_side else 0.0
        dz = 0.0 if is_side else round(-rng.uniform(0.18, 0.30), 2)
        la = _make_arm("low_open_hip", spd)
        ra = _make_arm("low_open_hip", spd)
        if lang == "en":
            u_msg = f"Take a clean sidestep {d_en}!" if is_side else "Take one poised step backward to create space!"
            r_msg = f"Sidestepping smoothly {d_en}!" if is_side else "Stepping cleanly back by one pace!"
        else:
            u_msg = f"Bước dịch sang ngang {d_vi} một bước gọn gàng nhé!" if is_side else "Bước lùi nhẹ về phía sau một bước giữ khoảng cách thanh lịch nhé!"
            r_msg = f"Mình vừa bước dịch ngang {d_vi} rồi đây!" if is_side else "Mình lùi nhẹ một bước về sau ngay đây nhé!"
        bd = HeadTorsoLegMicroSpec(
            hip_shift_cm=round(sgn * 3.0, 1) if is_side else 0.0,
            knee_l_deg=12.0, knee_r_deg=12.0,
            foot_lift_l_cm=4.0 if is_left else 0.0, foot_lift_r_cm=0.0 if is_left else 4.0,
            step_dx_m=dx, step_dz_m=dz, leg_speed=spd,
        )

    b = OmniBeat(
        round(rng.uniform(1.85, 2.45), 2), "speech_present_guide", r_msg,
        OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.42, 0.65, 1.25),
        EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.10),
        _apply_face_cfg(0, True, 1.10),
        bd, la, ra,
    )
    plan = OmniTurnPlan(mood="confident_bold", energy=0.66, posture="stand", beats=[b])
    prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, b.dur_sec, persona_key=pkey if (g_idx % 2 == 0) else None)
    return prompt, plan, None, {"domain": "f1_pelvis_spine", "sub": sub}


# ==============================================================================
# F2: Lower-Body 8-Bone Full-DoF (Thigh Abduction/Rotation/Kick, Ankles, Toes)
# ==============================================================================

def _gen_f2_lower_body(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, str | None, dict[str, Any]]:
    sub = g_idx % 6
    use_right = ((g_idx // 6) % 2) == 1
    leg_vi = "chân phải" if use_right else "chân trái"
    leg_en = "right leg" if use_right else "left leg"
    spd = round(rng.uniform(0.80, 1.50), 2)

    if sub == 0:
        # Wide stance abduction (`hip_abd_l/r > 0`) vs Cross-legged adduction (`hip_abd < 0`)
        wide = ((g_idx // 12) % 2) == 0
        abd = round(rng.uniform(16.0, 26.0) if wide else -rng.uniform(10.0, 15.0), 0)
        if lang == "en":
            u_msg = "Stand in a confident wide shoulder-width stance with hands on hips!" if wide else "Cross your legs lightly in a relaxed poised stance!"
            r_msg = "Setting a wide grounded stance!" if wide else "Crossing my legs lightly in an easy pose!"
        else:
            u_msg = "Đứng dang rộng hai chân vững chãi hơn vai kèm chống nạnh tự tin nhé!" if wide else "Đứng khép bắt chéo nhẹ hai chân dáng thư thái thanh lịch nhé!"
            r_msg = "Mình đứng mở rộng hai chân trụ vững vàng rồi đây!" if wide else "Mình đứng khép chéo chân nhẹ nhàng ngay đây!"
        bd = HeadTorsoLegMicroSpec(squat_drop_cm=3.0 if wide else 0.0, hip_abd_l_deg=abd, hip_abd_r_deg=abd if wide else 4.0, leg_speed=spd)
        la = _make_arm("hip_akimbo" if wide else "relaxed_side", spd)
        ra = _make_arm("hip_akimbo" if wide else "waist_center", spd)
    elif sub == 1:
        # Side leg lift (`hip_abd` unilateral + `foot_lift_l` OR `foot_lift_r`)
        abd_v = round(rng.uniform(24.0, 36.0), 0)
        if lang == "en":
            u_msg = f"Lift and abduct your {leg_en} outward to the side while balancing on the standing leg!"
            r_msg = f"Balancing steadily while lifting my {leg_en} out to the side!"
        else:
            u_msg = f"Nhấc dạng {leg_vi} mở sang ngang đồng thời giữ thăng bằng trên chân trụ còn lại nhé!"
            r_msg = f"Mình giữ thăng bằng và đưa {leg_vi} mở sang ngang chuẩn xác rồi đây!"
        bd = HeadTorsoLegMicroSpec(
            hip_shift_cm=-4.0 if use_right else 4.0,
            foot_lift_l_cm=0.0 if use_right else 12.0,
            foot_lift_r_cm=12.0 if use_right else 0.0,
            hip_abd_l_deg=0.0 if use_right else abd_v,
            hip_abd_r_deg=abd_v if use_right else 0.0,
            leg_speed=spd,
        )
        la = _make_arm("side_t_pose", spd, "soft_open", "down")
        ra = _make_arm("side_t_pose", spd, "soft_open", "down")
    elif sub == 2:
        # Forward leg kick / high thigh raise (`hip_swing > 0`) vs Backward leg extension (`hip_swing < 0`)
        is_fwd = ((g_idx // 12) % 2) == 0
        sw_v = round(rng.uniform(28.0, 48.0) if is_fwd else -rng.uniform(20.0, 30.0), 0)
        kn_v = 10.0 if is_fwd else 16.0
        if lang == "en":
            u_msg = f"Extend and kick your {leg_en} cleanly forward!" if is_fwd else f"Extend your {leg_en} gracefully backward behind you!"
            r_msg = f"Extending my {leg_en} smoothly forward!" if is_fwd else f"Reaching my {leg_en} gracefully back!"
        else:
            u_msg = f"Đưa duỗi {leg_vi} đá nhẹ ra phía trước giữ thẳng gối nhé!" if is_fwd else f"Đưa {leg_vi} duỗi nhẹ ra phía sau giữ dáng thanh thoát nhé!"
            r_msg = f"Mình đưa {leg_vi} duỗi ra phía trước mượt mà rồi đây!" if is_fwd else f"Mình duỗi {leg_vi} ra phía sau giữ thăng bằng ổn định nhé!"
        bd = HeadTorsoLegMicroSpec(
            torso_bow=-4.0 if is_fwd else 8.0,
            knee_l_deg=0.0 if use_right else kn_v,
            knee_r_deg=kn_v if use_right else 0.0,
            foot_lift_l_cm=0.0 if use_right else 10.0,
            foot_lift_r_cm=10.0 if use_right else 0.0,
            hip_swing_l_deg=0.0 if use_right else sw_v,
            hip_swing_r_deg=sw_v if use_right else 0.0,
            leg_speed=spd,
        )
        la, ra = _make_arm("low_open_hip", spd), _make_arm("low_open_hip", spd)
    elif sub == 3:
        # Single-leg high knee raise (`knee_r_deg = 65` + `foot_lift_r_cm = 18`!)
        if lang == "en":
            u_msg = f"Raise your {leg_en} knee up high while balancing cleanly!"
            r_msg = f"Lifting my {leg_en} knee up in a balanced single-leg stand!"
        else:
            u_msg = f"Co cao đầu gối {leg_vi} nhấc bàn chân lên khỏi sàn và giữ thăng bằng nhé!"
            r_msg = f"Mình nhấc co cao khớp gối {leg_vi} đứng trụ vững vàng rồi đây!"
        bd = HeadTorsoLegMicroSpec(
            knee_l_deg=0.0 if use_right else 62.0,
            knee_r_deg=62.0 if use_right else 0.0,
            foot_lift_l_cm=0.0 if use_right else 18.0,
            foot_lift_r_cm=18.0 if use_right else 0.0,
            hip_swing_l_deg=0.0 if use_right else 34.0,
            hip_swing_r_deg=34.0 if use_right else 0.0,
            leg_speed=spd,
        )
        la, ra = _make_arm("hip_akimbo", spd), _make_arm("hip_akimbo", spd)
    elif sub == 4:
        # Hip internal / external toe turnout (`hip_rot_l/r_deg`) + Ankle inversion/eversion (`ankle_roll_l/r_deg`)
        turn_out = ((g_idx // 12) % 2) == 0
        hrot = round(rng.uniform(20.0, 30.0) if turn_out else -rng.uniform(18.0, 26.0), 0)
        aroll = round(rng.uniform(10.0, 18.0) if turn_out else -rng.uniform(10.0, 18.0), 0)
        if lang == "en":
            u_msg = "Turn both knees and toes outward in a ballet first-position turnout with subtle ankle roll!" if turn_out else "Turn your toes inward pigeon-toed shyly while rolling your ankles slightly!"
            r_msg = "Rotating both hip joints and toes cleanly outward!" if turn_out else "Turning my toes inward shyly!"
        else:
            u_msg = "Xoay khớp đùi mở hai mũi bàn chân hướng ra ngoài hình chữ V kèm nghiêng nhẹ cổ chân nhé!" if turn_out else "Xoay khép hai mũi bàn chân hướng vào nhau vẻ bẽn lẽn kèm nghiêng nhẹ cạnh bàn chân nhé!"
            r_msg = "Mình xoay mở hai mũi chân hướng ra ngoài chuẩn khớp háng và cổ chân rồi nhé!" if turn_out else "Mình khép hai mũi chân hướng vào trong bẽn lẽn như cậu muốn nè!"
        bd = HeadTorsoLegMicroSpec(
            hip_rot_l_deg=-hrot, hip_rot_r_deg=-hrot,
            ankle_roll_l_deg=aroll, ankle_roll_r_deg=aroll,
            leg_speed=spd,
        )
        la = _make_arm("relaxed_side" if turn_out else "behind_back", spd)
        ra = _make_arm("relaxed_side" if turn_out else "chest_clasp", spd)
    else:
        # Asymmetric single-foot tiptoe OR heel-stand dorsiflexion (`tiptoe_deg < 0`) + independent `toe_curl_deg`
        heel_mode = ((g_idx // 12) % 2) == 1
        tt_v = round(-rng.uniform(15.0, 22.0) if heel_mode else rng.uniform(30.0, 40.0), 0)
        tc_v = round(-rng.uniform(18.0, 26.0) if heel_mode else rng.uniform(18.0, 28.0), 0)
        if lang == "en":
            u_msg = "Flex your ankles upward to lift your forefeet and curl your toes up!" if heel_mode else f"Pop just your {leg_en} heel up onto tiptoe while keeping the other foot flat!"
            r_msg = "Dorsiflexing my ankles and lifting my toes upward!" if heel_mode else f"Popping my {leg_en} crisply onto tiptoe!"
        else:
            u_msg = "Gập cổ chân nhấc ngóc hai mũi bàn chân và các đốt ngón chân hướng lên trên nhé!" if heel_mode else f"Kiễng riêng gót {leg_vi} lên mũi chân trong khi chân kia vẫn đặt phẳng trên sàn nhé!"
            r_msg = "Mình gập cổ chân và ngóc các đốt ngón chân lên ngay đây!" if heel_mode else f"Mình kiễng riêng gót {leg_vi} lên mượt mà rồi nhé!"
        bd = HeadTorsoLegMicroSpec(
            tiptoe_l_deg=tt_v if (heel_mode or not use_right) else 0.0,
            tiptoe_r_deg=tt_v if (heel_mode or use_right) else 0.0,
            toe_curl_l_deg=tc_v if (heel_mode or not use_right) else 0.0,
            toe_curl_r_deg=tc_v if (heel_mode or use_right) else 0.0,
            knee_l_deg=0.0 if (heel_mode or use_right) else 18.0,
            knee_r_deg=18.0 if (not heel_mode and use_right) else 0.0,
            leg_speed=spd,
        )
        la, ra = _make_arm("relaxed_side", spd), _make_arm("waist_center", spd)

    b = OmniBeat(
        round(rng.uniform(1.85, 2.35), 2), "speech_present_guide", r_msg,
        OcularMicroSpec(0.0, 1.0, 0.0, 1.0, 0.42, 0.62, 1.20),
        EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.10),
        _apply_face_cfg(0 if sub != 4 else 5, True, 1.10),
        bd, la, ra,
    )
    plan = OmniTurnPlan(mood="cheerful_joy", energy=0.64, posture="stand", beats=[b])
    prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, b.dur_sec)
    return prompt, plan, None, {"domain": "f2_lower_body", "sub": sub}


# ==============================================================================
# F3: Clavicle Shrugs, 3-DoF Wrists, Asymmetric Arms, & MCP/PIP/DIP + 4-Gap Splay
# ==============================================================================

def _gen_f3_shoulders_wrists_asym_fingers(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, str | None, dict[str, Any]]:
    sub = g_idx % 5
    spd = round(rng.uniform(0.75, 1.65), 2)

    if sub == 0:
        # Independent Shoulder Shrug / Single-Shoulder Shrug / Sigh Drop (`shrug_deg`, `protract_deg`)
        mode_sh = (g_idx // 5) % 3
        la = _make_arm("relaxed_side" if mode_sh == 2 else "low_open_hip", spd, "soft_open", "up" if mode_sh != 2 else "in")
        ra = _make_arm("relaxed_side" if mode_sh == 2 else "low_open_hip", spd, "soft_open", "up" if mode_sh != 2 else "in")
        if mode_sh == 0:
            la.shrug_deg = ra.shrug_deg = 22.0
            u_msg = "Shrug both shoulders up high playfully with palms open!" if lang == "en" else "Nhún cao cả hai bờ vai lên đầy vẻ ngơ ngác đáng yêu kèm mở nhẹ hai bàn tay nhé!"
            r_msg = "Shrugging both shoulders high with a playful grin!" if lang == "en" else "Mình nhún cao hai vai lên rồi đây, đâu có biết gì đâu nè!"
        elif mode_sh == 1:
            la.shrug_deg, ra.shrug_deg = 22.0, -4.0
            ra = _make_arm("relaxed_side", spd)
            u_msg = "Shrug ONLY your left shoulder up while keeping your right shoulder relaxed!" if lang == "en" else "Nhún riêng một bên vai trái lên cao trong khi vai phải giữ thả lỏng tự nhiên nhé!"
            r_msg = "Raising just my left shoulder independently!" if lang == "en" else "Mình điều khiển nhún riêng khớp bả vai trái lên chuẩn xác nhé!"
        else:
            la.shrug_deg = ra.shrug_deg = -11.0
            la.protract_deg = ra.protract_deg = 10.0
            u_msg = "Drop both shoulders low in a long relieved exhale!" if lang == "en" else "Hạ trĩu cả hai vai xuống thả lỏng hết cỡ như vừa trút được gánh nặng nhé!"
            r_msg = "Letting both shoulders sink completely relaxed." if lang == "en" else "Mình buông hạ mềm hai khớp vai xuống nhẹ nhõm hẳn rồi đây."
        bd = HeadTorsoLegMicroSpec(head_roll=8.0 if mode_sh == 0 else 0.0, torso_bow=4.0 if mode_sh == 2 else 0.0, head_speed=spd, torso_speed=spd)
    elif sub == 1:
        # 3-DoF Wrist Flexion/Extension (`wrist_flex_deg`) & Radial/Ulnar Deviation (`wrist_dev_deg`)
        stop_sign = ((g_idx // 5) % 2) == 0
        la = _make_arm("relaxed_side", 0.9)
        ra = _make_arm("forward_offer", spd, "flat_blade_5" if stop_sign else "gentle_curl", "fwd" if stop_sign else "down")
        ra.wrist_flex_deg = -56.0 if stop_sign else 52.0
        ra.wrist_dev_deg = 0.0 if stop_sign else 22.0
        if lang == "en":
            u_msg = "Extend your right arm forward and bend your wrist sharply upward 90 degrees in a crisp STOP gesture!" if stop_sign else "Raise your right forearm and flex your wrist gracefully downward with a slight side tilt!"
            r_msg = "Holding my palm flat with wrist extended crisply upward!" if stop_sign else "Flexing and tilting my wrist joint smoothly!"
        else:
            u_msg = "Đưa tay phải ra trước và bẻ ngửa khớp cổ tay dựng đứng lên ra hiệu DỪNG LẠI thật rõ nhé!" if stop_sign else "Đưa tay phải lên trước rồi gập mềm khớp cổ tay xuống kèm nghiêng nhẹ cổ tay sang bên nhé!"
            r_msg = "Mình dựng ngửa cổ tay vuông góc ra hiệu dừng lại chuẩn khớp cổ tay rồi đây!" if stop_sign else "Mình gập mềm và nghiêng khớp cổ tay uyển chuyển theo ý cậu nhé!"
        bd = HeadTorsoLegMicroSpec(head_speed=spd)
    elif sub == 2:
        # True Asymmetric Bilateral Arms (`LA != RA` across diverse pairs!)
        pairs = (
            ("hip_akimbo", "soft_open", "overhead_v", "peace_v", "tay trái chống hông còn tay phải giơ cao chữ V qua đầu", "left hand on your hip while raising your right hand high overhead in a V-sign"),
            ("behind_back", "gentle_curl", "head_salute", "flat_blade_5", "tay trái để gọn sau lưng đồng thời tay phải đưa lên trán chào kiểu quân đội", "left arm behind your back while saluting crisply at your brow with your right hand"),
            ("chest_heart", "soft_open", "forward_point", "index_point", "tay trái đặt lên ngực trái trong khi tay phải duỗi thẳng chỉ một ngón trỏ ra trước", "left hand over your heart while pointing straight ahead with your right index finger"),
            ("side_t_pose", "wide_fan_5", "chin_think", "index_point", "tay trái dang thẳng sang ngang xòe 5 ngón còn tay phải đặt nhẹ dưới cằm suy tư", "left arm stretched horizontally with five fingers wide while resting your right hand under your chin"),
            ("overhead_reach", "tight_fist", "hip_akimbo", "soft_open", "tay trái vươn thẳng qua đầu nắm đấm quyết tâm còn tay phải chống nạnh ở hông", "left fist raised straight overhead while planting your right hand on your hip"),
        )
        la_k, lf_k, ra_k, rf_k, desc_vi, desc_en = pairs[(g_idx // 5) % len(pairs)]
        la = _make_arm(la_k, spd, lf_k)
        ra = _make_arm(ra_k, spd, rf_k)
        u_msg = f"Coordinate asymmetrically: put your {desc_en}!" if lang == "en" else f"Phối hợp bất đối xứng hai tay: hãy để {desc_vi} nhé!"
        r_msg = "Coordinating two distinct asymmetric arm and finger poses simultaneously!" if lang == "en" else "Mình đã điều khiển độc lập hai cánh tay và hai bàn tay ở hai tư thế hoàn toàn khác nhau rồi đây!"
        bd = HeadTorsoLegMicroSpec(head_roll=5.0, torso_twist=-8.0, head_speed=spd, torso_speed=spd)
    elif sub == 3:
        # 4-Gap Independent Finger Splay (`splay_4`: Vulcan Salute vs Index-Middle Wide Scissor)
        vulcan = ((g_idx // 5) % 2) == 0
        la = _make_arm("relaxed_side", 0.9)
        ra = _make_arm("shoulder_wave", spd, "flat_blade_5", "fwd")
        if vulcan:
            ra.fingers.curls = (0.05, 0.0, 0.0, 0.0, 0.0)
            ra.fingers.splay_4 = (-18.0, -14.0, 14.0, 18.0)
            u_msg = "Raise your right palm forward in the Vulcan salute: press index-and-middle together, press ring-and-pinky together, and split a wide V gap in the center!" if lang == "en" else "Giơ lòng bàn tay phải hướng ra trước tạo thế chào Vulcan: khép sát ngón trỏ với ngón giữa, khép sát ngón áp út với ngón út, và tách rộng khe chữ V ở chính giữa!"
            r_msg = "Splitting the central finger gap cleanly into a Vulcan salute!" if lang == "en" else "Mình đã tách riêng khe giữa và khép từng cặp ngón tay tạo thế chào Vulcan chuẩn xác!"
        else:
            ra.fingers.curls = (0.90, 0.0, 0.0, 0.98, 0.98)
            ra.fingers.splay_4 = (-26.0, 26.0, 0.0, 0.0)
            u_msg = "Spread your index and middle fingers extra wide apart like open scissors while curling the other three digits tight!" if lang == "en" else "Mở tách thật rộng khe giữa ngón trỏ và ngón giữa như chiếc kéo trong khi nắm kín ba ngón còn lại nhé!"
            r_msg = "Spreading index and middle extra wide like crisp scissors!" if lang == "en" else "Mình tách rộng hết cỡ hai khớp gốc ngón trỏ và ngón giữa như hình chiếc kéo rồi đây!"
        bd = HeadTorsoLegMicroSpec(head_speed=spd)
    else:
        # Independent `DIP` Distal Fingertip Curl (`dip_split = +0.88` vs `-0.88`)
        tip_only = ((g_idx // 5) % 2) == 0
        la = _make_arm("relaxed_side", 0.9)
        ra = _make_arm("forward_offer", spd, "soft_open", "fwd")
        ra.fingers.curls = (0.45, 0.90, 0.90, 0.90, 0.90)
        ra.fingers.hook_split = 0.55 if tip_only else 0.0
        ra.fingers.dip_split = 0.88 if tip_only else -0.88
        if lang == "en":
            u_msg = "Keep your base knuckles straight and curl mainly the outermost distal fingertip joints (DIP)!" if tip_only else "Bend your middle PIP finger knuckles while keeping the outermost DIP fingertips straight!"
            r_msg = "Isolating the distal DIP fingertip joints cleanly!" if tip_only else "Flexing PIP joints while holding distal DIP tips straight!"
        else:
            u_msg = "Giữ thẳng đốt gốc ngón tay và tập trung gập riêng các đốt đầu ngón tay ngoài cùng (DIP) nhé!" if tip_only else "Gập khớp đốt giữa (PIP) của các ngón tay nhưng giữ thẳng đốt đầu ngón ngoài cùng (DIP) nhé!"
            r_msg = "Mình đã cô lập gập chuẩn các đốt đầu ngón tay ngoài cùng rồi đây!" if tip_only else "Mình điều khiển gập đốt giữa PIP và giữ thẳng đốt ngọn DIP chuẩn xác nhé!"
        bd = HeadTorsoLegMicroSpec(head_speed=spd)

    b = OmniBeat(
        round(rng.uniform(1.80, 2.35), 2), "speech_present_guide", r_msg,
        OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.42, 0.65, 1.25),
        EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.10),
        _apply_face_cfg(1 if sub in (0, 2) else 0, True, 1.15),
        bd, la, ra,
    )
    plan = OmniTurnPlan(mood="attentive_precise", energy=0.64, posture="stand", beats=[b])
    prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, b.dur_sec)
    return prompt, plan, None, {"domain": "f3_shoulders_wrists_asym_fingers", "sub": sub}


# ==============================================================================
# F4: Full-Range Head vs Neck, Single-Eye Ocular, 3D Jaw Lateral/Fwd & Lip FACS
# ==============================================================================

def _gen_f4_head_neck_ocular_jaw(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, str | None, dict[str, Any]]:
    sub = g_idx % 5
    is_left = ((g_idx // 5) % 2) == 0
    sgn = 1.0 if is_left else -1.0
    d_vi = "sang trái" if is_left else "sang phải"
    d_en = "to the left" if is_left else "to the right"
    spd = round(rng.uniform(0.85, 1.60), 2)
    la, ra = _make_arm("relaxed_side", 0.85), _make_arm("relaxed_side", 0.85)
    oc = OcularMicroSpec(0.0, 1.0, 0.0, 1.0, 0.40, 0.62, 1.30)
    fc = _apply_face_cfg(0, True, 1.10)
    bd = HeadTorsoLegMicroSpec(head_speed=spd)

    if sub == 0:
        # Full-range natural Head Turn (`±34..42 deg`) keeping both arms relaxed!
        hy = round(sgn * rng.uniform(32.0, 42.0), 1)
        bd.head_yaw = hy
        oc.l_yaw_deg = oc.r_yaw_deg = round(sgn * 11.0, 1)
        u_msg = f"Turn your head cleanly {d_en} while keeping both arms relaxed down at your sides!" if lang == "en" else f"Quay đầu {d_vi} thật rõ nét, hai tay giữ buông lỏng tự nhiên dọc thân nhé!"
        r_msg = f"Turning my head smoothly {d_en} with arms completely relaxed." if lang == "en" else f"Mình quay đầu {d_vi} rõ ràng và giữ hai tay thả lỏng dọc thân đây nhé."
    elif sub == 1:
        # Independent Neck Crane Forward (`neck_pitch > 0`) vs Chin-Tuck Retraction (`neck_pitch < 0`)
        crane = is_left
        bd.neck_pitch_deg = 18.0 if crane else -16.0
        bd.head_pitch = -8.0 if crane else 8.0
        u_msg = "Lean your neck curiously forward while keeping your gaze level!" if (lang == "en" and crane) else (
            "Tuck your chin neatly back to lengthen the back of your neck!" if lang == "en" else (
                "Rướn nhẹ đốt cổ về phía trước tò mò quan sát nhưng mặt vẫn ngẩng nhìn thẳng nhé!" if crane else "Thu nhẹ cằm về phía sau giữ trục gáy thẳng thanh lịch nhé!"
            )
        )
        r_msg = "Adjusting my cervical neck posture independently from my head angle!" if lang == "en" else "Mình điều chỉnh riêng khớp cổ tách biệt mượt mà với góc đầu rồi đây!"
    elif sub == 2:
        # Head Tilt (`head_roll = ±18..24 deg`) or Head Pitch Up/Down (`head_pitch = ±22 deg`)
        do_tilt = ((g_idx // 10) % 2) == 0
        if do_tilt:
            bd.head_roll = round(sgn * 20.0, 1)
            u_msg = f"Tilt your head {d_en} cutely!" if lang == "en" else f"Nghiêng đầu {d_vi} thật duyên dáng nhé!"
            r_msg = f"Tilting my head {d_en}!" if lang == "en" else f"Mình nghiêng đầu {d_vi} ngay đây nè!"
        else:
            bd.head_pitch = -22.0 if is_left else 22.0
            oc.l_pitch_deg = oc.r_pitch_deg = 8.5 if is_left else -9.5
            u_msg = "Look up toward the sky by lifting your chin and head!" if (lang == "en" and is_left) else (
                "Lower your head downward thoughtfully!" if lang == "en" else (
                    "Ngước đầu và hướng ánh mắt nhìn lên bầu trời nhé!" if is_left else "Cúi nhẹ đầu nhìn xuống dưới trầm ngâm nhé!"
                )
            )
            r_msg = "Adjusting my head pitch and vertical gaze smoothly!" if lang == "en" else "Mình chuyển góc ngẩng/cúi đầu phối hợp nhịp nhàng với ánh mắt rồi đây!"
    elif sub == 3:
        # Asymmetric Single-Eye Gaze (one eye steady forward 0°, other eye shifts inward/outward safely)
        oc.l_yaw_deg = 0.0 if is_left else -14.0
        oc.r_yaw_deg = 14.0 if is_left else 0.0
        oc.pupil_dilate = 0.56
        u_msg = "Hold one eyeball steady straight ahead while shifting the opposite eyeball inward independently!" if lang == "en" else "Điều khiển độc lập hai nhãn cầu: giữ một mắt nhìn thẳng chính diện trong khi mắt kia xoay chụm nhẹ vào trong!"
        r_msg = "Controlling left and right eyeball yaw angles independently!" if lang == "en" else "Mình đã tách điều khiển góc xoay hai nhãn cầu trái-phải độc lập rồi nhé!"
    else:
        # 3D Jaw Lateral Shift (`jaw_lr != 0`) or Forward Jaw + Pressed/Shrugged Lips (`lip_press`, `lip_shrug`, `lip_stretch`)
        fc.jaw_lr = round(sgn * 0.55, 2)
        fc.jaw_fwd = 0.42
        fc.lip_press = 0.65
        fc.lip_shrug = 0.48
        fc.lip_stretch = 0.36
        fc.jaw_open = 0.0
        u_msg = f"Shift your lower jaw slightly {d_en} while pressing and shrugging your lips in a wry expression!" if lang == "en" else f"Đưa lệch nhẹ xương hàm dưới {d_vi} đồng thời mím và bĩu nhẹ môi vẻ suy tư hóm hỉnh nhé!"
        r_msg = "Shifting my jaw laterally with pressed wry lips while speaking cleanly!" if lang == "en" else "Mình điều khiển trượt nhẹ khớp hàm dưới và cơ môi vi mô chuẩn xác rồi đây!"

    b = OmniBeat(
        round(rng.uniform(1.75, 2.25), 2), "speech_natural_explain", r_msg,
        oc, EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.15), fc, bd, la, ra,
    )
    plan = OmniTurnPlan(mood="curious_focused", energy=0.58, posture="stand", beats=[b])
    prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, b.dur_sec)
    return prompt, plan, None, {"domain": "f4_head_neck_ocular_jaw", "sub": sub}


# ==============================================================================
# F5: Multi-Step Sequential Physical Action Chains (2..5 Beats, Elliptical!)
# ==============================================================================

def _gen_f5_sequential_chains(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, str | None, dict[str, Any]]:
    chain_id = g_idx % 6
    spd = round(rng.uniform(0.95, 1.35), 2)

    def _nb(cls_s: str, hy: float = 0.0, py: float = 0.0, tw: float = 0.0, la_a: str = "relaxed_side", ra_a: str = "relaxed_side", fg: str = "soft_open", ey: float = 0.0, lid_m: str = "open", tt: float = 0.0) -> OmniBeat:
        ll = 1.0 if lid_m == "wink_l" else 0.0
        lr = 1.0 if lid_m == "wink_r" else 0.0
        return OmniBeat(
            1.45, "speech_present_guide", cls_s,
            OcularMicroSpec(ey, 1.2, ey, 1.2, 0.40, 0.65, 1.35),
            EyelidMicroSpec(ll, lr, lid_m, 0.28, 0.0, 1.25),
            _apply_face_cfg(0, True, 1.15),
            HeadTorsoLegMicroSpec(head_yaw=hy, head_speed=spd, torso_twist=tw, torso_speed=spd, pelvis_yaw_deg=py, tiptoe_l_deg=tt, tiptoe_r_deg=tt, leg_speed=spd),
            _make_arm(la_a, spd, fg if la_a != "relaxed_side" else "soft_open"),
            _make_arm(ra_a, spd, fg if ra_a != "relaxed_side" else "soft_open"),
        )

    if chain_id == 0:
        # Elliptical Head Turn Left -> Right (exact user Turn B!)
        u_msg = "Turn your head to the left and then turn to the right!" if lang == "en" else ("Quay đầu sang trái sau đó quay sang phải" if not is_holdout else "Ngoảnh đầu sang bên trái rồi quay sang bên phải nhé")
        r_msg = "Turning my head left first, then smoothly turning right!" if lang == "en" else "Mình quay đầu sang trái rồi chuyển mượt sang bên phải theo đúng yêu cầu của bạn nhé."
        beats = [_nb("quay đầu sang trái", hy=34.0, ey=10.5), _nb("quay đầu sang phải", hy=-34.0, ey=-10.5)]
    elif chain_id == 1:
        # 3-Step Head Left -> Right -> Center + Wink
        u_msg = "Turn your head left, then right, and finally face straight ahead with a right wink!" if lang == "en" else "Quay đầu sang trái, sau đó quay sang phải rồi quay về giữa nhìn thẳng và nháy mắt phải!"
        r_msg = "Left, right, and back to center with a crisp wink!" if lang == "en" else "Trái, phải rồi quay về chính diện nháy mắt phải chuẩn 3 nhịp liên hoàn nhé!"
        beats = [_nb("quay đầu trái", hy=34.0, ey=10.5), _nb("quay đầu phải", hy=-34.0, ey=-10.5), _nb("nhìn thẳng nháy mắt", hy=0.0, ey=0.0, lid_m="wink_r")]
    elif chain_id == 2:
        # 4-Step Full Arm Chain: Forward -> Horizontal T-pose -> Overhead V -> Relaxed Down
        u_msg = "Raise both arms forward, then spread horizontally, next reach overhead in a V-sign, and finally lower both arms down!" if lang == "en" else "Giơ hai tay ra trước sau đó dang sang ngang rồi giơ cao chữ V qua đầu cuối cùng hạ xuống!"
        r_msg = "Executing all four sequential arm transitions cleanly from start to finish!" if lang == "en" else "Mình thực hiện liên hoàn đủ 4 nhịp tay: đưa ra trước, dang sang ngang, vươn chữ V qua đầu rồi hạ về nghỉ nhé!"
        beats = [
            _nb("hai tay ra trước", la_a="forward_offer", ra_a="forward_offer"),
            _nb("dang sang ngang", la_a="side_t_pose", ra_a="side_t_pose"),
            _nb("chữ V qua đầu", la_a="overhead_v", ra_a="overhead_v", fg="peace_v"),
            _nb("hạ hai tay xuống", la_a="relaxed_side", ra_a="relaxed_side"),
        ]
    elif chain_id == 3:
        # 3-Step Planted-Foot Hip + Torso Left -> Right -> Center Bow
        u_msg = "Rotate your hips and torso left, then rotate right, and finally return to center with a polite bow!" if lang == "en" else "Xoay hông và thân trên sang trái, sau đó xoay sang phải rồi về giữa cúi chào nhẹ!"
        r_msg = "Rotating hips and torso left, sweeping right, and finishing with a centered bow!" if lang == "en" else "Mình xoay hông-thân sang trái, đảo sang phải trên hai chân trụ rồi về giữa cúi chào nhé!"
        b3 = _nb("về giữa cúi chào", py=0.0, tw=0.0, ra_a="chest_heart")
        b3.body.torso_bow = 26.0
        beats = [_nb("xoay hông trái", py=26.0, tw=26.0, la_a="side_t_pose", ra_a="side_t_pose"), _nb("xoay hông phải", py=-26.0, tw=-26.0, la_a="side_t_pose", ra_a="side_t_pose"), b3]
    elif chain_id == 4:
        # 5-Step Whole-Body Showcase Chain
        u_msg = "5-step combo: raise arms forward, cross arms on chest, rise onto tiptoes with overhead V-sign, salute at brow, then relax arms down!" if lang == "en" else "Chuỗi 5 động tác: đưa hai tay ra trước, sau đó khoanh tay trước ngực, tiếp theo kiễng chân giơ chữ V qua đầu, rồi chào kiểu quân đội, cuối cùng hạ tay buông lỏng!"
        r_msg = "Flowing cleanly through all five consecutive body poses!" if lang == "en" else "Mình đi mượt trọn vẹn cả 5 nhịp động tác nối tiếp nhau không sót nhịp nào đây!"
        beats = [
            _nb("đưa tay ra trước", la_a="forward_offer", ra_a="forward_offer"),
            _nb("khoanh tay", la_a="arms_crossed", ra_a="arms_crossed"),
            _nb("kiễng chân chữ V", la_a="overhead_v", ra_a="overhead_v", fg="peace_v", tt=36.0),
            _nb("chào quân đội", la_a="relaxed_side", ra_a="head_salute", fg="flat_blade_5"),
            _nb("hạ tay nghỉ", la_a="relaxed_side", ra_a="relaxed_side"),
        ]
    else:
        # 3-Step Ocular Gaze Left -> Right -> Cross-Eye Convergence (Arms strictly relaxed!)
        u_msg = "Glance your eyes left, then glance right, and finally converge your eyes toward your nose tip!" if lang == "en" else "Liếc mắt sang trái, sau đó liếc sang phải rồi nhìn chụm hai con ngươi vào sống mũi nhé!"
        r_msg = "Shifting gaze left, right, and converging smoothly while my body stays poised!" if lang == "en" else "Mình đảo ánh mắt sang trái, sang phải rồi hội tụ về sống mũi trong khi hai tay giữ nghỉ tự nhiên nhé!"
        b3 = _nb("nhìn chụm sống mũi", ey=0.0)
        b3.ocular.l_yaw_deg, b3.ocular.r_yaw_deg = -13.5, 13.5
        beats = [_nb("liếc trái", ey=15.0, hy=4.0), _nb("liếc phải", ey=-15.0, hy=-4.0), b3]

    plan = OmniTurnPlan(mood="cheerful_joy", energy=0.68, posture="stand", beats=beats)
    prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, sum(x.dur_sec for x in beats))
    return prompt, plan, None, {"domain": "f5_sequential_chains", "beats": len(beats)}


# ==============================================================================
# F6: Cross-Turn `[PREV_TURN]` Pose-Release (70%) vs Explicit Hold/Edit (30%)
# ==============================================================================

def _gen_f6_cross_turn_isolation(g_idx: int, is_holdout: bool, lang: str, rng: random.Random) -> tuple[str, OmniTurnPlan, str | None, dict[str, Any]]:
    prev_anchors = ("side_t_pose", "overhead_v", "overhead_reach", "arms_crossed", "hip_akimbo", "high_wave")
    p_anc = prev_anchors[g_idx % len(prev_anchors)]
    p_desc_vi, p_desc_en = ARM_ANCHOR_DESC[p_anc][0], ARM_ANCHOR_DESC[p_anc][1]
    release_mode = (g_idx % 10) < 7  # 70% release previous pose on unrelated new command!

    if release_mode:
        prev_str = (
            f"USER previously asked: spread both arms {p_desc_en} and twist torso left."
            if lang == "en"
            else f"USER trước đó: giơ hai tay {p_desc_vi} đồng thời xoay hông và thân trên sang trái"
        )
        new_case = (g_idx // 10) % 4
        if new_case == 0:
            u_msg = "Turn your head left and then turn right." if lang == "en" else "Quay đầu sang trái sau đó quay sang phải."
            r_msg = "Turning my head left then right with both arms relaxed cleanly at my sides." if lang == "en" else "Mình quay đầu sang trái rồi sang phải, hai tay đã thả lỏng tự nhiên không giữ thế tay câu trước."
            b1 = OmniBeat(1.50, "speech_present_guide", "quay đầu trái", OcularMicroSpec(10.5, 1.0, 10.5, 1.0, 0.40, 0.65, 1.35),
                          EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.15), _apply_face_cfg(0, True, 1.15),
                          HeadTorsoLegMicroSpec(head_yaw=34.0, head_speed=1.20), _make_arm("relaxed_side", 0.9), _make_arm("relaxed_side", 0.9))
            b2 = OmniBeat(1.50, "speech_natural_explain", "quay đầu phải", OcularMicroSpec(-10.5, 1.0, -10.5, 1.0, 0.40, 0.65, 1.35),
                          EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.15), _apply_face_cfg(0, True, 1.15),
                          HeadTorsoLegMicroSpec(head_yaw=-34.0, head_speed=1.20), _make_arm("relaxed_side", 0.9), _make_arm("relaxed_side", 0.9))
            beats = [b1, b2]
        elif new_case == 1:
            u_msg = "Blink your eyelids in an alternating sole rhythm and smile gently." if lang == "en" else "Chớp hai mí mắt sole lệch nhịp và mỉm cười hiền hòa nhé."
            r_msg = "Blinking in a gentle alternating rhythm with relaxed arms." if lang == "en" else "Mình chớp mắt sole nhẹ nhàng với đôi tay buông thư thái nhé."
            beats = [OmniBeat(2.0, "speech_warm_empathetic", r_msg, OcularMicroSpec(0.0, 1.0, 0.0, 1.0, 0.42, 0.62, 1.2),
                              EyelidMicroSpec(0.0, 0.0, "sole_blink", 1.35, 0.48, 1.3), _apply_face_cfg(0, True, 1.1),
                              HeadTorsoLegMicroSpec(), _make_arm("relaxed_side", 0.9), _make_arm("relaxed_side", 0.9))]
        elif new_case == 2:
            u_msg = "Shrug both shoulders lightly." if lang == "en" else "Nhún nhẹ cả hai bờ vai một cái nhé."
            r_msg = "Giving a light shoulder shrug with arms resting down." if lang == "en" else "Mình nhún nhẹ hai bờ vai trong tư thế tay buông tự nhiên đây."
            la_s, ra_s = _make_arm("relaxed_side", 1.1), _make_arm("relaxed_side", 1.1)
            la_s.shrug_deg = ra_s.shrug_deg = 20.0
            beats = [OmniBeat(1.9, "speech_playful_tease", r_msg, OcularMicroSpec(0.0, 1.5, 0.0, 1.5, 0.42, 0.62, 1.2),
                              EyelidMicroSpec(0.0, 0.0, "open", 0.3, 0.0, 1.1), _apply_face_cfg(1, True, 1.1),
                              HeadTorsoLegMicroSpec(head_roll=6.0), la_s, ra_s)]
        else:
            u_msg = "So how are you feeling tonight?" if lang == "en" else "Tối nay cậu thấy tâm trạng thế nào rồi?"
            r_msg = "Feeling calm, refreshed, and really happy chatting with you!" if lang == "en" else "Mình thấy thư thái, dễ chịu và vui lắm khi được trò chuyện cùng cậu!"
            beats = [OmniBeat(2.1, "speech_warm_empathetic", r_msg, OcularMicroSpec(0.0, 1.0, 0.0, 1.0, 0.42, 0.60, 1.0),
                              EyelidMicroSpec(0.0, 0.0, "slow_blink", 0.35, 0.0, 0.95), _apply_face_cfg(0, True, 0.95),
                              HeadTorsoLegMicroSpec(head_roll=4.0, head_nod=0.25), _make_arm("relaxed_side", 0.85), _make_arm("low_open_hip", 0.90))]
        plan = OmniTurnPlan(mood="calm_attentive", energy=0.56, posture="stand", beats=beats)
        prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, sum(x.dur_sec for x in beats), turn_no=2, prev_turn_str=prev_str)
        return prompt, plan, p_anc, {"domain": "f6_cross_turn_release", "released_from": p_anc}

    # 30%: Explicit Stateful Hold + Additive Organ Edit ("Giữ nguyên hai tay đó và xoay thêm hông sang trái")
    prev_str = f"USER previously asked: hold both arms {p_desc_en}." if lang == "en" else f"USER trước đó: đưa cả hai tay {p_desc_vi}"
    u_msg = "Keep holding that exact arm pose and also rotate your hips to the left!" if lang == "en" else "Giữ nguyên tư thế hai tay đó và xoay thêm phần hông sang trái nhé!"
    r_msg = "Keeping my arms locked in place while swiveling my hips to the left!" if lang == "en" else "Mình vẫn giữ nguyên thế hai tay vừa rồi và xoay thêm hông sang trái trên chân trụ ngay đây!"
    b = OmniBeat(
        2.05, "speech_present_guide", r_msg,
        OcularMicroSpec(6.0, 1.5, 6.0, 1.5, 0.44, 0.68, 1.25),
        EyelidMicroSpec(0.0, 0.0, "open", 0.28, 0.0, 1.15), _apply_face_cfg(1, True, 1.15),
        HeadTorsoLegMicroSpec(head_yaw=6.0, torso_twist=16.0, pelvis_yaw_deg=26.0, hip_shift_cm=2.4, leg_speed=1.15),
        _make_arm(p_anc, 1.10), _make_arm(p_anc, 1.10),
    )
    plan = OmniTurnPlan(mood="cheerful_joy", energy=0.68, posture="stand", beats=[b])
    prompt = _fmt_ctx_prompt("en" if lang == "en" else "vi", u_msg, r_msg, b.dur_sec, turn_no=2, prev_turn_str=prev_str)
    return prompt, plan, None, {"domain": "f6_cross_turn_hold", "held": p_anc}


# ==============================================================================
# 10-Gate Biomechanical + 55/55 Bone Active Variance QA Engine
# ==============================================================================

FULL55_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("f1_pelvis_spine", 22),
    ("f2_lower_body", 18),
    ("f3_shoulders_wrists_asym_fingers", 18),
    ("f4_head_neck_ocular_jaw", 12),
    ("f5_sequential_chains", 16),
    ("f6_cross_turn_isolation", 14),
)
_FULL55_WHEEL: list[str] = [d for d, w in FULL55_WEIGHTS for _ in range(w)]


def _worker_build_full55_chunk(args: tuple[str, int, int, int, int]) -> tuple[list[bytes], dict[str, int]]:
    split_name, start_idx, count, global_offset, base_seed = args
    is_holdout = split_name in ("Val_OOD_Full55", "OOD_Hard_Full55")
    out_lines: list[bytes] = []
    stats: dict[str, int] = {"total": 0, "qa_pass": 0, "vi": 0, "en": 0, "cs": 0}
    for d, _ in FULL55_WEIGHTS:
        stats[d] = 0

    openers_vi = ("", "Này cậu, ", "Thử bài này nhé: ", "Giúp mình động tác này: ", "Ê cậu ơi, ", "Kiểm tra khớp nhé: ") if not is_holdout else ("Bạn ơi, ", "Làm thử giúp mình nhé: ", "Quan sát kỹ nè: ", "Thực hiện chuẩn nhé: ")
    openers_en = ("", "Hey, ", "Try this move: ", "Quick joint check: ", "Now, ") if not is_holdout else ("Alright, ", "Show me this cleanly: ", "Let's test this: ")

    for off in range(count):
        local_i = start_idx + off
        g_idx = global_offset + local_i * 6151
        dom = _FULL55_WHEEL[local_i % 100]
        rl = (local_i * 41) % 100
        lang = "vi" if rl < 48 else ("en" if rl < 84 else "cs")
        rng = random.Random(base_seed ^ (g_idx * 2654435761))

        if dom == "f1_pelvis_spine":
            prompt, plan, bled_anc, meta = _gen_f1_pelvis_spine(g_idx, is_holdout, lang, rng)
        elif dom == "f2_lower_body":
            prompt, plan, bled_anc, meta = _gen_f2_lower_body(g_idx, is_holdout, lang, rng)
        elif dom == "f3_shoulders_wrists_asym_fingers":
            prompt, plan, bled_anc, meta = _gen_f3_shoulders_wrists_asym_fingers(g_idx, is_holdout, lang, rng)
        elif dom == "f4_head_neck_ocular_jaw":
            prompt, plan, bled_anc, meta = _gen_f4_head_neck_ocular_jaw(g_idx, is_holdout, lang, rng)
        elif dom == "f5_sequential_chains":
            prompt, plan, bled_anc, meta = _gen_f5_sequential_chains(g_idx, is_holdout, lang, rng)
        else:
            prompt, plan, bled_anc, meta = _gen_f6_cross_turn_isolation(g_idx, is_holdout, lang, rng)

        op_bank = openers_en if lang == "en" else openers_vi
        op = op_bank[(local_i * 7 + 3) % len(op_bank)]
        if op:
            prompt = prompt.replace("\nUSER: ", f"\nUSER: {op}", 1)
        for b in plan.beats:
            b.dur_sec = round(max(0.85, min(3.60, b.dur_sec + rng.uniform(-0.14, 0.14))), 2)

        chosen_dsl = serialize_omni_dsl(plan)
        rejected_dsl = _build_full55_hard_negative_dpo(plan, g_idx, prev_bled_arm=bled_anc)

        # Strict round-trip lossless parse & biomechanical sanity check
        rep = parse_omni_dsl(chosen_dsl, strict=True)
        _ = parse_omni_dsl(rejected_dsl, strict=True)
        assert 1 <= len(rep.beats) <= 6
        for rb in rep.beats:
            assert abs(rb.ocular.l_yaw_deg) <= 22.0 and abs(rb.ocular.r_yaw_deg) <= 22.0
            assert rb.face.jaw_open <= 0.02 and rb.face.speech_active
        assert chosen_dsl != rejected_dsl

        stats["total"] += 1
        stats["qa_pass"] += 1
        stats[lang] += 1
        stats[dom] += 1
        rec = {
            "id": f"Full55_{split_name}_{local_i:06d}",
            "split": split_name,
            "domain": dom,
            "lang": lang,
            "mood": plan.mood,
            "prompt": prompt,
            "chosen_dsl": chosen_dsl,
            "rejected_dsl": rejected_dsl,
            "meta": meta,
        }
        out_lines.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return out_lines, stats


def audit_55_bone_active_variance(sample_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Gate 9: Compiles diverse Full55-v3 plans to 381D trajectories and verifies EVERY SINGLE ONE of the
    55 VRM 1.0 Humanoid Bones (52 body/finger bones + jaw + leftEye + rightEye) exhibits active > 0 variance!"""
    hol_list = []
    for rec in sample_records[:240]:
        pl = parse_omni_dsl(rec["chosen_dsl"], strict=True)
        comp = compile_omni_plan_to_144d_and_381d(pl, fps=20.0, total_frames=24, seed=7)
        hol_list.append(comp["holistic"])
    all_hol = np.concatenate(hol_list, axis=0)  # [N*24, 381]
    r6 = all_hol[:, :312].reshape(-1, 52, 6)
    bone_stds = np.std(r6, axis=0).max(axis=-1)  # [52]
    inactive_52 = [CANONICAL_52_BONES[i] for i in range(52) if float(bone_stds[i]) < 1e-4]
    jaw_std = float(np.std(all_hol[:, 372:375], axis=0).max())
    leye_std = float(np.std(all_hol[:, 375:378], axis=0).max())
    reye_std = float(np.std(all_hol[:, 378:381], axis=0).max())
    if jaw_std < 1e-4:
        inactive_52.append("jaw")
    if leye_std < 1e-4:
        inactive_52.append("leftEye")
    if reye_std < 1e-4:
        inactive_52.append("rightEye")
    return {
        "total_vrm_humanoid_bones_checked": 55,
        "active_bones_count": 55 - len(inactive_52),
        "inactive_bones": inactive_52,
        "min_bone_rot6d_std": round(float(bone_stds.min()), 5),
        "jaw_std_rad": round(jaw_std, 5),
        "left_eye_std_rad": round(leye_std, 5),
        "right_eye_std_rad": round(reye_std, 5),
        "all_55_bones_active": len(inactive_52) == 0,
    }


def build_and_qa_full55_v3_corpus(out_dir: Path, total_samples: int = 150_000, num_workers: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers or max(2, min(12, os.cpu_count() or 4))

    n_val = int(round(total_samples * 0.05))       #   7,500
    n_ind = int(round(total_samples * 0.025))      #   3,750
    n_ood = int(round(total_samples * 0.025))      #   3,750
    n_trn = total_samples - n_val - n_ind - n_ood  # 135,000

    splits = (
        ("Train_Full55", "train_full55_135k.jsonl.gz", n_trn, 0, 20265501),
        ("Val_OOD_Full55", "val_ood_full55_7k5.jsonl.gz", n_val, 30_000_019, 20265502),
        ("InDomain_Full55", "indomain_full55_3k75.jsonl.gz", n_ind, 60_000_041, 20265503),
        ("OOD_Hard_Full55", "ood_hard_full55_3k75.jsonl.gz", n_ood, 90_000_083, 20265504),
    )

    train_hashes: set[bytes] = set()
    leakage = 0
    audit_sample_buf: list[dict[str, Any]] = []
    report: dict[str, Any] = {"corpus": "HEF-Omni-Full55-v3", "total_target": total_samples, "splits": {}}

    with mp.Pool(processes=workers) as pool:
        for sp_name, fname, n_sp, g_off, seed in splits:
            ts = time.perf_counter()
            tasks = [(sp_name, s, min(5_000, n_sp - s), g_off, seed) for s in range(0, n_sp, 5_000)]
            agg: dict[str, int] = {}
            gz_p = out_dir / fname
            with gzip.open(gz_p, "wb", compresslevel=3) as gf:
                for lines_b, st in pool.imap(_worker_build_full55_chunk, tasks):
                    for lb in lines_b:
                        obj = json.loads(lb.decode("utf-8"))
                        if len(audit_sample_buf) < 300:
                            audit_sample_buf.append(obj)
                        body_txt = obj["prompt"].split("\n", 1)[-1]
                        h = hashlib.sha256(body_txt.encode("utf-8")).digest()[:12]
                        if sp_name == "Train_Full55":
                            train_hashes.add(h)
                        elif sp_name in ("Val_OOD_Full55", "OOD_Hard_Full55") and h in train_hashes:
                            leakage += 1
                        gf.write(lb)
                    for k, v in st.items():
                        agg[k] = agg.get(k, 0) + v
            report["splits"][sp_name] = {
                "file": fname,
                "size_mb": round(gz_p.stat().st_size / (1024 * 1024), 2),
                "elapsed_sec": round(time.perf_counter() - ts, 2),
                "stats": agg,
            }
            print(f"[FULL55-QA] {sp_name:16s} -> {agg['qa_pass']:7,d} passed (100%) | {report['splits'][sp_name]['size_mb']:.2f} MB", flush=True)

    bone_audit = audit_55_bone_active_variance(audit_sample_buf)
    if not bone_audit["all_55_bones_active"]:
        raise RuntimeError(f"Gate-9 55-Bone Variance QA FAILED! Inactive bones: {bone_audit['inactive_bones']}")
    report["gate9_55_bone_variance_audit"] = bone_audit
    report["gate10_cross_split_leakage"] = leakage
    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (out_dir / "corpus_full55_v3_qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[FULL55-QA] ALL {total_samples:,d} SAMPLES & 55/55 VRM BONES VERIFIED ACTIVE! Leakage={leakage} | {report['total_elapsed_sec']}s", flush=True)
    return report
