"""Pre-Colab Bio-IK Grounded HEF-DSL Grammar, Human Restraint Validator, and 30Hz 32D Trajectory Compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np

from hef.schema import HEF_32_INTENTS, SEM_COND_DIM

VALID_ZONES = (
    "relaxed_side",
    "low_open_hip",
    "waist_center",
    "hip_front_flutter",
    "chest_heart",
    "chest_clasp",
    "wide_waist_spread",
    "hip_akimbo",
    "temple_hair_tuck",
    "chin_think",
    "cheek_touch",
    "shoulder_wave",
    "peace_cheek",
)

RESTRAINED_COMFORT_ZONES = {
    "relaxed_side",
    "low_open_hip",
    "waist_center",
    "hip_front_flutter",
}

HIGH_THEATRICAL_ZONES = {
    "shoulder_wave",
    "peace_cheek",
    "temple_hair_tuck",
    "cheek_touch",
    "wide_waist_spread",
}

INWARD_REQUIRED_ZONES = {"temple_hair_tuck", "cheek_touch", "chest_heart", "hip_akimbo", "chin_think"}
LOW_TUCKED_ZONES = {"low_open_hip", "waist_center", "hip_front_flutter"}

VALID_ELBOWS = ("tucked_rib", "natural_drape", "flared_out", "raised_side")
VALID_PALMS = ("inward_body", "up_supinated", "forward_open", "down_pronated", "each_other", "outward_flipped")
VALID_FINGERS = ("soft_open", "spread_expressive", "gentle_curl", "lightly_grazing", "peace_v", "index_point")
VALID_FACES = (
    "gentle_smile",
    "joy_bright",
    "shy_blush",
    "empathetic_sad",
    "anxious_worried",
    "curious_wide",
    "pensive",
    "confident_smile",
)
VALID_LID_MODES = ("open_sparkle", "closed_laugh", "wink_r", "uncanny_half")


def _norm3(x: float, y: float, z: float) -> np.ndarray:
    v = np.asarray([x, y, z], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / (n if n > 1e-6 else 1.0)


@dataclass
class HefBeatDirective:
    speaker: str = "ai"  # "ai" | "user"
    dur_sec: float = 1.85
    intent: str = "speech_natural_explain"
    l_zone: str = "waist_center"
    l_elbow: str = "tucked_rib"
    l_palm: str = "each_other"
    l_finger: str = "soft_open"
    l_pulse: float = 0.35
    r_zone: str = "low_open_hip"
    r_elbow: str = "tucked_rib"
    r_palm: str = "up_supinated"
    r_finger: str = "soft_open"
    r_pulse: float = 0.42
    shift_cm: float = -1.0
    face_expr: str = "gentle_smile"
    valence: float = 0.48
    arousal: float = 0.52
    brow_raise: float = 0.32
    lid_mode: str = "open_sparkle"
    gaze_yaw_deg: float = 0.0
    gaze_pitch_deg: float = 0.0
    gaze_tilt_deg: float = 0.0
    nod_beat: float = 0.35
    clause: str = ""


@dataclass
class HefTurnPlan:
    mood: str = "warm_empathetic"
    energy: float = 0.62
    beats: list[HefBeatDirective] = field(default_factory=list)


def serialize_hef_dsl(plan: HefTurnPlan) -> str:
    lines = [f"MOOD={plan.mood} ENERGY={plan.energy:.2f}"]
    for idx, b in enumerate(plan.beats, start=1):
        lines.append(
            f"B{idx} SPK={b.speaker} DUR={b.dur_sec:.2f} INTENT={b.intent} "
            f"L={b.l_zone}:{b.l_elbow}:{b.l_palm}:{b.l_finger}:{b.l_pulse:.2f} "
            f"R={b.r_zone}:{b.r_elbow}:{b.r_palm}:{b.r_finger}:{b.r_pulse:.2f} "
            f"SHIFT={b.shift_cm:.1f} FACE={b.face_expr}:{b.valence:.2f}:{b.arousal:.2f}:{b.brow_raise:.2f}:{b.lid_mode} "
            f"GAZE={b.gaze_yaw_deg:.1f},{b.gaze_pitch_deg:.1f},{b.gaze_tilt_deg:.1f},{b.nod_beat:.2f}"
        )
    return "\n".join(lines)


def _parse_arm_token(raw: str, default_zone: str = "waist_center") -> tuple[str, str, str, str, float]:
    parts = raw.split(":")
    if len(parts) >= 5:
        z, el, pm, fg, pl = parts[0], parts[1], parts[2], parts[3], parts[4]
    elif len(parts) == 2:
        # Backward-compatible 2-part token `zone:palm`
        z, pm = parts[0], parts[1]
        el = "flared_out" if z == "hip_akimbo" else ("raised_side" if z in ("temple_hair_tuck", "shoulder_wave") else "tucked_rib")
        fg = "lightly_grazing" if z in ("temple_hair_tuck", "cheek_touch", "chest_heart") else "soft_open"
        pl = "0.42"
    else:
        z = parts[0] if parts else default_zone
        el, pm, fg, pl = "tucked_rib", "inward_body", "soft_open", "0.38"
    zone = z if z in VALID_ZONES else default_zone
    elbow = el if el in VALID_ELBOWS else "tucked_rib"
    palm = pm if pm in VALID_PALMS else "inward_body"
    finger = fg if fg in VALID_FINGERS else "soft_open"
    try:
        pulse = max(0.0, min(1.0, float(pl)))
    except ValueError:
        pulse = 0.38
    return zone, elbow, palm, finger, pulse


def parse_hef_dsl(text: str) -> HefTurnPlan:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty HEF-DSL output")
    mood = "warm_empathetic"
    energy = 0.62
    beats: list[HefBeatDirective] = []

    for ln in lines:
        tokens = ln.split()
        kv: dict[str, str] = {}
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.upper()] = v
        if "MOOD" in kv:
            mood = kv["MOOD"]
            try:
                energy = max(0.15, min(1.0, float(kv.get("ENERGY", "0.62"))))
            except ValueError:
                energy = 0.62
            continue
        if "L" in kv and "R" in kv:
            lz, lel, lp, lfg, lpl = _parse_arm_token(kv["L"], "waist_center")
            rz, rel, rp, rfg, rpl = _parse_arm_token(kv["R"], "low_open_hip")

            face_expr = "gentle_smile"
            val = float(kv.get("VAL", "0.45")) if "VAL" in kv else 0.45
            aro = float(kv.get("ARO", "0.52")) if "ARO" in kv else 0.52
            brow = 0.32
            lid = kv.get("LID", "open_sparkle")
            if "FACE" in kv:
                fp = kv["FACE"].split(":")
                if len(fp) >= 5:
                    face_expr = fp[0] if fp[0] in VALID_FACES else "gentle_smile"
                    val = float(fp[1])
                    aro = float(fp[2])
                    brow = float(fp[3])
                    lid = fp[4]

            gz = kv.get("GAZE", "0.0,0.0,0.0,0.35").split(",")
            gy = float(gz[0]) if len(gz) >= 1 else 0.0
            gp = float(gz[1]) if len(gz) >= 2 else 0.0
            gt = float(gz[2]) if len(gz) >= 3 else (-gy * 0.35)
            gn = float(gz[3]) if len(gz) >= 4 else 0.35
            sh = float(kv.get("SHIFT", "0.0"))

            beats.append(
                HefBeatDirective(
                    speaker=kv.get("SPK", "ai"),
                    dur_sec=max(0.6, min(5.5, float(kv.get("DUR", "1.9")))),
                    intent=kv.get("INTENT", "speech_natural_explain"),
                    l_zone=lz,
                    l_elbow=lel,
                    l_palm=lp,
                    l_finger=lfg,
                    l_pulse=lpl,
                    r_zone=rz,
                    r_elbow=rel,
                    r_palm=rp,
                    r_finger=rfg,
                    r_pulse=rpl,
                    shift_cm=max(-2.5, min(2.5, sh)),
                    face_expr=face_expr,
                    valence=max(-1.0, min(1.0, val)),
                    arousal=max(0.0, min(1.0, aro)),
                    brow_raise=max(0.0, min(1.0, brow)),
                    lid_mode=lid,
                    gaze_yaw_deg=max(-24.0, min(24.0, gy)),
                    gaze_pitch_deg=max(-16.0, min(18.0, gp)),
                    gaze_tilt_deg=max(-12.0, min(12.0, gt)),
                    nod_beat=max(0.0, min(1.0, gn)),
                )
            )
    if not beats:
        raise ValueError("HEF-DSL contained zero beat lines")
    return HefTurnPlan(mood=mood, energy=energy, beats=beats)


def compute_plan_restraint_ratio(plan: HefTurnPlan) -> float:
    """
    Computes the Natural Conversational Restraint Ratio `[0.0 .. 1.0]`:
    Fraction of speaking hand-time spent in calm/restrained conversational zones (or asymmetric
    one-hand comfort support) rather than bilateral high theatrical waving.
    Real human speakers sit in `0.60 .. 0.78`.
    """
    if not plan.beats:
        return 0.0
    total_w = 0.0
    restrained_w = 0.0
    for b in plan.beats:
        dur = max(0.2, b.dur_sec)
        l_rest = 1.0 if b.l_zone in RESTRAINED_COMFORT_ZONES else (0.35 if b.l_zone not in HIGH_THEATRICAL_ZONES else 0.0)
        r_rest = 1.0 if b.r_zone in RESTRAINED_COMFORT_ZONES else (0.35 if b.r_zone not in HIGH_THEATRICAL_ZONES else 0.0)
        bilateral_pen = 0.15 if (l_rest < 0.5 and r_rest < 0.5) else 0.0
        pulse_pen = 0.20 if max(b.l_pulse, b.r_pulse) > 0.80 and b.intent != "gesture_wave_hello" else 0.0
        beat_score = max(0.0, min(1.0, min(l_rest, r_rest) - bilateral_pen - pulse_pen))
        restrained_w += dur * beat_score
        total_w += dur
    return float(restrained_w / max(1e-6, total_w))


def validate_hef_plan_kinematics(plan: HefTurnPlan, check_restraint: bool = False) -> tuple[bool, list[str]]:
    """
    Deterministic Biomechanical, Eyelid & Anti-Overacting Validator:
    1. Rejects outward flipped wrists on head/cheek/chest/hip self-contact.
    2. Rejects uncanny half-closed eyelids (`uncanny_half`).
    3. Rejects chicken-wing flared elbows on low waist/hip comfort zones.
    4. When `check_restraint=True`, rejects frozen mirror-robot poses AND theatrical arm-waving spam!
    """
    violations: list[str] = []
    if not plan.beats:
        return False, ["empty_beats"]

    for i, b in enumerate(plan.beats):
        if b.l_palm == "outward_flipped" or b.r_palm == "outward_flipped":
            violations.append(f"beat_{i}_outward_flipped_palm")
        if b.l_zone in INWARD_REQUIRED_ZONES and b.l_palm != "inward_body":
            violations.append(f"beat_{i}_left_contact_requires_inward_palm")
        if b.r_zone in INWARD_REQUIRED_ZONES and b.r_palm != "inward_body":
            violations.append(f"beat_{i}_right_contact_requires_inward_palm")
        if b.lid_mode == "uncanny_half":
            violations.append(f"beat_{i}_uncanny_half_closed_eyelid")
        if b.lid_mode not in ("open_sparkle", "closed_laugh", "wink_r"):
            violations.append(f"beat_{i}_invalid_lid_mode")
        if b.l_zone in LOW_TUCKED_ZONES and b.l_elbow in ("flared_out", "raised_side"):
            violations.append(f"beat_{i}_left_chicken_wing_elbow")
        if b.r_zone in LOW_TUCKED_ZONES and b.r_elbow in ("flared_out", "raised_side"):
            violations.append(f"beat_{i}_right_chicken_wing_elbow")

    if check_restraint and len(plan.beats) >= 2:
        restraint = compute_plan_restraint_ratio(plan)
        if restraint < 0.35 and plan.mood not in ("cheerful_joy", "playful_tease"):
            violations.append(f"theatrical_overacting_low_restraint_{restraint:.2f}")
        all_frozen = all(
            b.l_zone == b.r_zone
            and b.l_pulse < 0.12
            and b.r_pulse < 0.12
            and abs(b.gaze_yaw_deg) < 0.5
            for b in plan.beats
        )
        if all_frozen:
            violations.append("stiff_frozen_mirror_pose")

    return len(violations) == 0, violations


def resolve_bio_ik_arm_anchor(
    side: str,
    zone: str,
    elbow_style: str = "tucked_rib",
    palm_facing: str = "inward_body",
    finger_shape: str = "soft_open",
) -> dict[str, Any]:
    """
    Exact Python port of `resolveArmAnchor` from pre-Colab `llmEmbodiedControlCompiler.ts`:
    Returns 3D unit chain `(u_dir, f_dir, h_dir, palm_n)`, normalized landmarks `(wr_rel)`,
    and 5-finger curl radians matching `buildMiraiFlowGoalCond32x32` 1:1!
    """
    s = 1.0 if side == "L" else -1.0
    el_add = (
        -0.06
        if elbow_style == "tucked_rib"
        else (0.28 if elbow_style == "flared_out" else (0.36 if elbow_style == "raised_side" else 0.0))
    )

    if zone == "low_open_hip":
        u_dir = _norm3(s * (0.24 + el_add), -0.93, 0.14)
        f_dir = _norm3(s * 0.46, -0.54, 0.70)
        h_dir = _norm3(s * 0.48, -0.68, 0.55)
        wr_rel = 0.5 * (u_dir + f_dir)
    elif zone == "waist_center":
        u_dir = _norm3(s * (0.28 + el_add), -0.92, -0.04)
        f_dir = _norm3(-s * 0.48, -0.25, 0.84)
        h_dir = _norm3(-s * 0.56, -0.34, 0.75)
        wr_rel = 0.5 * (u_dir + f_dir)
    elif zone == "hip_front_flutter":
        u_dir = _norm3(s * (0.30 + el_add), -0.92, 0.04)
        f_dir = _norm3(-s * 0.52, -0.58, 0.63)
        h_dir = _norm3(-s * 0.40, -0.72, 0.56)
        wr_rel = 0.5 * (u_dir + f_dir)
    elif zone == "chest_heart":
        u_dir = _norm3(s * (0.32 + el_add), -0.78, 0.52)
        f_dir = _norm3(-s * 0.66, 0.42, 0.62)
        h_dir = _norm3(-s * 0.72, 0.48, 0.50)
        wr_rel = np.asarray([s * 0.12, -0.06, 0.24], dtype=np.float32)
    elif zone == "chest_clasp":
        u_dir = _norm3(s * (0.28 + el_add), -0.82, 0.48)
        f_dir = _norm3(-s * 0.68, 0.34, 0.65)
        h_dir = _norm3(-s * 0.62, 0.52, 0.58)
        wr_rel = np.asarray([s * 0.10, -0.10, 0.26], dtype=np.float32)
    elif zone == "wide_waist_spread":
        u_dir = _norm3(s * (0.30 + el_add), -0.92, 0.14)
        f_dir = _norm3(s * 0.68, -0.22, 0.70)
        h_dir = _norm3(s * 0.84, -0.06, 0.54)
        wr_rel = 0.5 * (u_dir + f_dir)
    elif zone == "hip_akimbo":
        u_dir = _norm3(s * 0.82, -0.54, -0.16)
        f_dir = _norm3(-s * 0.42, -0.32, 0.85)
        h_dir = _norm3(-s * 0.68, -0.48, 0.55)
        wr_rel = np.asarray([s * 0.24, -0.22, 0.13], dtype=np.float32)
    elif zone == "temple_hair_tuck":
        u_dir = _norm3(s * 0.76, -0.42, 0.48)
        f_dir = _norm3(-s * 0.48, 0.87, -0.06)
        h_dir = _norm3(-s * 0.38, 0.92, -0.08)
        wr_rel = np.asarray([s * 0.07, 0.30, 0.10], dtype=np.float32)
    elif zone == "chin_think":
        u_dir = _norm3(s * 0.32, -0.74, 0.58)
        f_dir = _norm3(-s * 0.52, 0.80, 0.30)
        h_dir = _norm3(-s * 0.35, 0.90, 0.25)
        wr_rel = np.asarray([s * 0.10, 0.08, 0.18], dtype=np.float32)
    elif zone == "cheek_touch":
        u_dir = _norm3(s * 0.46, -0.66, 0.58)
        f_dir = _norm3(-s * 0.44, 0.86, 0.24)
        h_dir = _norm3(-s * 0.28, 0.94, 0.18)
        wr_rel = np.asarray([s * 0.12, 0.15, 0.13], dtype=np.float32)
    elif zone == "shoulder_wave":
        u_dir = _norm3(s * 0.72, -0.46, 0.52)
        f_dir = _norm3(s * 0.14, 0.94, 0.30)
        h_dir = _norm3(s * 0.08, 0.98, 0.18)
        wr_rel = np.asarray([s * 0.37, 0.21, 0.22], dtype=np.float32)
    elif zone == "peace_cheek":
        u_dir = _norm3(s * 0.56, -0.60, 0.57)
        f_dir = _norm3(-s * 0.32, 0.90, 0.30)
        h_dir = _norm3(-s * 0.18, 0.96, 0.20)
        wr_rel = np.asarray([s * 0.15, 0.17, 0.18], dtype=np.float32)
    else:  # relaxed_side
        u_dir = _norm3(s * 0.24, -0.96, 0.08)
        f_dir = _norm3(s * 0.14, -0.92, 0.36)
        h_dir = _norm3(s * 0.10, -0.95, 0.28)
        wr_rel = 0.5 * (u_dir + f_dir)

    if palm_facing == "outward_flipped":
        palm_n = _norm3(s * 0.92, 0.15, -0.35)
    elif palm_facing == "inward_body" or zone in INWARD_REQUIRED_ZONES:
        if zone in ("temple_hair_tuck", "cheek_touch"):
            palm_n = _norm3(-s * 0.90, -0.14, 0.41)
        elif zone == "hip_akimbo":
            palm_n = _norm3(-s * 0.80, -0.50, 0.32)
        elif zone == "chest_heart":
            palm_n = _norm3(-s * 0.32, -0.18, -0.93)
        else:
            palm_n = _norm3(-s * 0.78, 0.18, 0.60)
    elif palm_facing == "each_other":
        palm_n = _norm3(-s * 0.88, 0.28, 0.38)
    elif palm_facing == "up_supinated":
        palm_n = _norm3(-s * 0.56, 0.56, 0.61)
    elif palm_facing == "forward_open":
        palm_n = _norm3(-s * 0.26, 0.22, 0.94)
    else:
        palm_n = _norm3(-s * 0.35, -0.82, 0.45)

    curl_map = {
        "spread_expressive": 0.20,
        "soft_open": 0.34,
        "lightly_grazing": 0.39,
        "gentle_curl": 0.52,
        "peace_v": 0.65,
        "index_point": 0.77,
    }
    curl_mean = float(curl_map.get(finger_shape, 0.34))
    return {
        "wr_rel": wr_rel.astype(np.float32),
        "u_dir": u_dir,
        "f_dir": f_dir,
        "h_dir": h_dir,
        "palm_n": palm_n,
        "curl_mean": curl_mean,
    }


def compile_hef_plan_to_sem_cond_30hz(plan: HefTurnPlan, fps: int = 30) -> np.ndarray:
    """
    Compiles `HefTurnPlan` into the exact `30 Hz` `[T, 32]` Bio-IK conditioning stream
    matching both `corpus_builder.py` AND `miraiFlowOnnxRuntime.ts` (`buildMiraiFlowGoalCond32x32`):
    - [0:3] lWrRel, [3:6] lUpperDir, [6:9] lPalmNormal, [9:12] lHandDir
    - [12:15] rWrRel, [15:18] rUpperDir, [18:21] rPalmNormal, [21:24] rHandDir
    - [24:27] headRotRad (pitch, yaw, roll/tilt)
    - [27] lCurlMean, [28] rCurlMean, [29] valence, [30] arousal, [31] speakingGate
    """
    total_dur = max(0.5, sum(b.dur_sec for b in plan.beats))
    total_frames = max(2, int(round(total_dur * fps)))
    raw_goal = np.zeros((total_frames, SEM_COND_DIM), dtype=np.float32)

    rest_l = resolve_bio_ik_arm_anchor("L", "waist_center", "tucked_rib", "each_other", "soft_open")
    rest_r = resolve_bio_ik_arm_anchor("R", "waist_center", "tucked_rib", "each_other", "soft_open")

    cursor = 0
    for b in plan.beats:
        nf = max(1, int(round(b.dur_sec * fps)))
        end_f = min(total_frames, cursor + nf)
        if end_f <= cursor:
            continue
        seg_len = end_f - cursor
        u = np.linspace(0.0, 1.0, seg_len, dtype=np.float32)
        stroke_env = np.maximum(0.0, np.sin(np.clip(u, 0.0, 1.0) * math.pi)) ** 0.62

        la = resolve_bio_ik_arm_anchor("L", b.l_zone, b.l_elbow, b.l_palm, b.l_finger)
        ra = resolve_bio_ik_arm_anchor("R", b.r_zone, b.r_elbow, b.r_palm, b.r_finger)

        t_loc = np.arange(seg_len, dtype=np.float32) / fps
        fig8_x = np.sin(t_loc * 2.15) * 0.65 + np.sin(t_loc * 1.18 + 0.9) * 0.35
        fig8_y = np.sin(t_loc * 4.30 + 0.4) * 0.45 + np.cos(t_loc * 1.85) * 0.55
        l_wave = (0.16 * np.sin(t_loc * 9.2)) if b.l_zone == "shoulder_wave" else 0.0
        r_wave = (0.16 * np.sin(t_loc * 9.2)) if b.r_zone == "shoulder_wave" else 0.0

        for k in range(seg_len):
            idx = cursor + k
            ew = 0.54 + 0.46 * float(stroke_env[k])
            lp_amp = b.l_pulse * (0.55 + 0.45 * plan.energy)
            rp_amp = b.r_pulse * (0.55 + 0.45 * plan.energy)
            fx, fy = float(fig8_x[k]), float(fig8_y[k])
            lw_s = float(l_wave[k]) if isinstance(l_wave, np.ndarray) else 0.0
            rw_s = float(r_wave[k]) if isinstance(r_wave, np.ndarray) else 0.0

            l_wr = rest_l["wr_rel"] * (1.0 - ew) + la["wr_rel"] * ew + np.asarray([fx * 0.06 * lp_amp + lw_s, fy * 0.05 * lp_amp, 0.0], dtype=np.float32)
            r_wr = rest_r["wr_rel"] * (1.0 - ew) + ra["wr_rel"] * ew + np.asarray([-fy * 0.06 * rp_amp - rw_s, fx * 0.05 * rp_amp, 0.0], dtype=np.float32)
            l_u = _norm3(*(rest_l["u_dir"] * (1.0 - ew) + la["u_dir"] * ew))
            r_u = _norm3(*(rest_r["u_dir"] * (1.0 - ew) + ra["u_dir"] * ew))
            l_h = _norm3(*(rest_l["h_dir"] * (1.0 - ew) + la["h_dir"] * ew + np.asarray([fx * 0.09 * lp_amp + lw_s, fy * 0.09 * lp_amp, 0.0], dtype=np.float32)))
            r_h = _norm3(*(rest_r["h_dir"] * (1.0 - ew) + ra["h_dir"] * ew + np.asarray([-fy * 0.09 * rp_amp - rw_s, fx * 0.09 * rp_amp, 0.0], dtype=np.float32)))

            nod_rad = math.radians(2.2 * math.sin(float(t_loc[k]) * 3.8) * b.nod_beat)
            raw_goal[idx, 0:3] = np.clip(l_wr, -1.2, 1.2)
            raw_goal[idx, 3:6] = l_u
            raw_goal[idx, 6:9] = la["palm_n"]
            raw_goal[idx, 9:12] = l_h
            raw_goal[idx, 12:15] = np.clip(r_wr, -1.2, 1.2)
            raw_goal[idx, 15:18] = r_u
            raw_goal[idx, 18:21] = ra["palm_n"]
            raw_goal[idx, 21:24] = r_h
            raw_goal[idx, 24] = np.clip(math.radians(b.gaze_pitch_deg) + nod_rad, -0.55, 0.55)
            raw_goal[idx, 25] = np.clip(math.radians(b.gaze_yaw_deg), -0.75, 0.75)
            raw_goal[idx, 26] = np.clip(math.radians(b.gaze_tilt_deg), -0.45, 0.45)
            raw_goal[idx, 27] = la["curl_mean"]
            raw_goal[idx, 28] = ra["curl_mean"]
            raw_goal[idx, 29] = b.valence
            raw_goal[idx, 30] = b.arousal
            raw_goal[idx, 31] = 0.0 if b.speaker == "user" else (1.0 if b.lid_mode == "closed_laugh" else 0.92)
        cursor = end_f

    # Proximal-to-distal critically-damped smoothing (`omega = 6.2 rad/s`)
    smoothed = np.zeros_like(raw_goal)
    pos = raw_goal[0].copy()
    vel = np.zeros(SEM_COND_DIM, dtype=np.float32)
    dt = 1.0 / fps
    om = 6.2
    exp_f = math.exp(-om * dt)
    for f in range(total_frames):
        err = pos - raw_goal[f]
        c1 = vel + om * err
        pos = raw_goal[f] + (err + c1 * dt) * exp_f
        vel = (vel - om * c1 * dt) * exp_f
        smoothed[f] = pos
    return smoothed


def plan_to_mirai_web_json(plan: HefTurnPlan, clauses: list[str] | None = None) -> dict[str, Any]:
    """Exports a Teacher/Student `HefTurnPlan` directly to `MiraiLlmEmbodiedControlPlan` for WebGL stage rendering."""
    beats_json = []
    for idx, b in enumerate(plan.beats):
        cl = clauses[idx] if clauses and idx < len(clauses) else b.clause
        beats_json.append(
            {
                "id": f"b{idx + 1}_{b.intent}",
                "speaker": "user" if b.speaker == "user" else "mirai",
                "clause": cl,
                "durationSec": round(float(b.dur_sec), 2),
                "weightShiftCm": round(float(b.shift_cm), 2),
                "leftArm": {
                    "targetZone": b.l_zone,
                    "elbowStyle": b.l_elbow,
                    "palmFacing": b.l_palm if b.l_palm != "outward_flipped" else "inward_body",
                    "fingerShape": b.l_finger,
                    "beatPulse": round(float(b.l_pulse), 2),
                },
                "rightArm": {
                    "targetZone": b.r_zone,
                    "elbowStyle": b.r_elbow,
                    "palmFacing": b.r_palm if b.r_palm != "outward_flipped" else "inward_body",
                    "fingerShape": b.r_finger,
                    "beatPulse": round(float(b.r_pulse), 2),
                },
                "headGaze": {
                    "yawDeg": round(float(b.gaze_yaw_deg), 1),
                    "pitchDeg": round(float(b.gaze_pitch_deg), 1),
                    "tiltDeg": round(float(b.gaze_tilt_deg), 1),
                    "nodBeat": round(float(b.nod_beat), 2),
                },
                "face": {
                    "expression": b.face_expr,
                    "intensity": round(float(b.arousal), 2),
                    "browRaise": round(float(b.brow_raise), 2),
                },
            }
        )
    return {
        "version": "mirai_holistic_control",
        "turnMeta": {
            "mood": plan.mood,
            "energy": round(float(plan.energy), 2),
            "posture": "standing",
            "locomotion": "stay",
        },
        "beats": beats_json,
    }
