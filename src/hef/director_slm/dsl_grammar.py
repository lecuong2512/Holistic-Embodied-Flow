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
    Real human speakers sit in `0.55 .. 0.78`.
    """
    if not plan.beats:
        return 0.0
    total_w = 0.0
    restrained_w = 0.0
    for b in plan.beats:
        dur = max(0.2, b.dur_sec)
        def _zone_rest(z: str) -> float:
            if z == "relaxed_side":
                return 1.00
            if z in RESTRAINED_COMFORT_ZONES:
                return 0.72
            if z not in HIGH_THEATRICAL_ZONES:
                return 0.42
            return 0.10
        l_rest = _zone_rest(b.l_zone)
        r_rest = _zone_rest(b.r_zone)
        bilateral_pen = 0.22 if (l_rest < 0.5 and r_rest < 0.5) else 0.0
        pulse_pen = 0.20 if max(b.l_pulse, b.r_pulse) > 0.80 and b.intent != "gesture_wave_hello" else 0.0
        beat_score = max(0.0, min(1.0, 0.5 * (l_rest + r_rest) - bilateral_pen - pulse_pen))
        restrained_w += dur * beat_score
        total_w += dur
    return float(restrained_w / max(1e-6, total_w))


def validate_hef_plan_kinematics(plan: HefTurnPlan, check_restraint: bool = True) -> tuple[bool, list[str]]:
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
        if (b.l_zone, b.r_zone) in {("chest_heart", "chest_heart"), ("chin_think", "chin_think")}:
            violations.append(f"beat_{i}_bilateral_centerline_hand_collision")

    if check_restraint and len(plan.beats) >= 2:
        restraint = compute_plan_restraint_ratio(plan)
        if restraint < 0.40:
            violations.append(f"theatrical_overacting_low_restraint_{restraint:.2f}")
        for i, b in enumerate(plan.beats):
            if b.l_palm == "up_supinated" and b.r_palm == "up_supinated":
                violations.append(f"beat_{i}_bilateral_supinated_begging_pose")
            if i > 0:
                bp = plan.beats[i - 1]
                if (bp.l_zone, bp.r_zone) == (b.l_zone, b.r_zone) and (b.l_zone, b.r_zone) != ("relaxed_side", "relaxed_side"):
                    violations.append(f"beat_{i}_repetitive_consecutive_arm_zones")
        gravity_grounded_beats = sum(
            1 for b in plan.beats if b.l_zone == "relaxed_side" or b.r_zone == "relaxed_side"
        )
        if gravity_grounded_beats == 0:
            violations.append("no_gravity_relaxed_side_grounding_across_turn")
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
        f_dir = _norm3(s * 0.46, -0.50, 0.73)
        h_dir = _norm3(s * 0.48, -0.62, 0.62)
        wr_rel = 0.5 * (u_dir + f_dir)
    elif zone == "waist_center":
        u_dir = _norm3(s * (0.28 + el_add), -0.92, -0.04)
        f_dir = _norm3(-s * 0.48, -0.25, 0.84)
        h_dir = _norm3(-s * 0.56, -0.34, 0.75)
        wr_rel = 0.5 * (u_dir + f_dir)
    elif zone == "hip_front_flutter":
        u_dir = _norm3(s * (0.30 + el_add), -0.92, 0.04)
        f_dir = _norm3(-s * 0.50, -0.54, 0.68)
        h_dir = _norm3(-s * 0.40, -0.68, 0.61)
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
    else:  # relaxed_side (true human gravity hang alongside outer thigh)
        u_dir = _norm3(s * 0.20, -0.978, 0.03)
        f_dir = _norm3(s * 0.11, -0.978, 0.17)
        h_dir = _norm3(s * 0.08, -0.982, 0.15)
        wr_rel = 0.5 * (u_dir + f_dir)

    if palm_facing == "outward_flipped":
        palm_n = _norm3(s * 0.92, 0.15, -0.35)
    elif palm_facing == "inward_body" or zone in INWARD_REQUIRED_ZONES or zone == "relaxed_side":
        if zone in ("temple_hair_tuck", "cheek_touch"):
            palm_n = _norm3(-s * 0.90, -0.14, 0.41)
        elif zone == "hip_akimbo":
            palm_n = _norm3(-s * 0.80, -0.50, 0.32)
        elif zone == "chest_heart":
            palm_n = _norm3(-s * 0.32, -0.18, -0.93)
        elif zone == "relaxed_side":
            palm_n = _norm3(-s * 0.92, -0.06, 0.38)
        else:
            palm_n = _norm3(-s * 0.84, 0.08, 0.53)
    elif palm_facing == "each_other":
        palm_n = _norm3(-s * 0.90, 0.12, 0.42)
    elif palm_facing == "up_supinated":
        palm_n = _norm3(-s * 0.72, 0.30, 0.62)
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

    rest_l = resolve_bio_ik_arm_anchor("L", "relaxed_side", "natural_drape", "inward_body", "soft_open")
    rest_r = resolve_bio_ik_arm_anchor("R", "relaxed_side", "natural_drape", "inward_body", "soft_open")

    # Pre-resolve beat anchors and timing windows for C2 minimum-jerk cross-beat interpolation (zero per-beat pumping!)
    beat_Windows: list[tuple[float, float, HefBeatSpec, dict[str, Any], dict[str, Any]]] = []
    acc_t = 0.0
    for b in plan.beats:
        d_s = max(0.35, float(b.dur_sec))
        if b.speaker == "user":
            la = rest_l
            ra = rest_r
        else:
            la = resolve_bio_ik_arm_anchor("L", b.l_zone, b.l_elbow, b.l_palm, b.l_finger)
            ra = resolve_bio_ik_arm_anchor("R", b.r_zone, b.r_elbow, b.r_palm, b.r_finger)
            if (b.l_zone, b.r_zone) in {("chest_heart", "chest_heart"), ("chin_think", "chin_think")}:
                # Automatic sagittal Z-depth + vertical Y layering so crossing hands never occupy one 3D point
                la = dict(la)
                ra = dict(ra)
                la["wr_rel"] = (la["wr_rel"] + np.asarray([0.0, -0.04, -0.01], dtype=np.float32)).astype(np.float32)
                ra["wr_rel"] = (ra["wr_rel"] + np.asarray([0.0, 0.05, 0.09], dtype=np.float32)).astype(np.float32)
        beat_Windows.append((acc_t, acc_t + d_s, b, la, ra))
        acc_t += d_s

    def _quintic01(x: float) -> float:
        c = max(0.0, min(1.0, x))
        return c * c * c * (c * (c * 6.0 - 15.0) + 10.0)

    phi = 1.61803398875
    for idx in range(total_frames):
        t_g = idx / float(fps)
        b_i = len(beat_Windows) - 1
        for wi, (ts, te, _, _, _) in enumerate(beat_Windows):
            if t_g < te or wi == len(beat_Windows) - 1:
                b_i = wi
                break
        ts, te, cur_b, cur_la, cur_ra = beat_Windows[b_i]
        prev_la = beat_Windows[b_i - 1][3] if b_i > 0 else rest_l
        prev_ra = beat_Windows[b_i - 1][4] if b_i > 0 else rest_r
        prev_b = beat_Windows[b_i - 1][2] if b_i > 0 else cur_b

        trans_dur = min(0.72, max(0.28, (te - ts) * 0.45))
        w_tr = _quintic01((t_g - ts) / trans_dur) if b_i > 0 else 1.0

        # Non-periodic golden-ratio organic micro-emphasis (zero 2s sinusoidal loop!)
        is_user = cur_b.speaker == "user"
        lp_amp = 0.0 if is_user else cur_b.l_pulse * (0.42 + 0.38 * plan.energy)
        rp_amp = 0.0 if is_user else cur_b.r_pulse * (0.42 + 0.38 * plan.energy)
        drift_x = math.sin(t_g * 1.35 + 0.4) * 0.58 + math.sin(t_g * (1.35 * phi) + 1.7) * 0.42
        drift_y = math.cos(t_g * 1.12 + 0.9) * 0.55 + math.sin(t_g * (1.12 * phi) + 2.3) * 0.45
        lw_s = (0.14 * math.sin(t_g * 8.4)) if (not is_user and cur_b.l_zone == "shoulder_wave") else 0.0
        rw_s = (0.14 * math.sin(t_g * 8.4)) if (not is_user and cur_b.r_zone == "shoulder_wave") else 0.0

        l_wr_base = prev_la["wr_rel"] * (1.0 - w_tr) + cur_la["wr_rel"] * w_tr
        r_wr_base = prev_ra["wr_rel"] * (1.0 - w_tr) + cur_ra["wr_rel"] * w_tr
        l_wr = l_wr_base + np.asarray([drift_x * 0.038 * lp_amp + lw_s, drift_y * 0.032 * lp_amp, 0.0], dtype=np.float32)
        r_wr = r_wr_base + np.asarray([-drift_y * 0.038 * rp_amp - rw_s, drift_x * 0.032 * rp_amp, 0.0], dtype=np.float32)
        l_u = _norm3(*(prev_la["u_dir"] * (1.0 - w_tr) + cur_la["u_dir"] * w_tr))
        r_u = _norm3(*(prev_ra["u_dir"] * (1.0 - w_tr) + cur_ra["u_dir"] * w_tr))
        l_p = _norm3(*(prev_la["palm_n"] * (1.0 - w_tr) + cur_la["palm_n"] * w_tr))
        r_p = _norm3(*(prev_ra["palm_n"] * (1.0 - w_tr) + cur_ra["palm_n"] * w_tr))
        l_h = _norm3(*(prev_la["h_dir"] * (1.0 - w_tr) + cur_la["h_dir"] * w_tr + np.asarray([drift_x * 0.055 * lp_amp + lw_s, drift_y * 0.050 * lp_amp, 0.0], dtype=np.float32)))
        r_h = _norm3(*(prev_ra["h_dir"] * (1.0 - w_tr) + cur_ra["h_dir"] * w_tr + np.asarray([-drift_y * 0.055 * rp_amp - rw_s, drift_x * 0.050 * rp_amp, 0.0], dtype=np.float32)))

        gaze_p = prev_b.gaze_pitch_deg * (1.0 - w_tr) + cur_b.gaze_pitch_deg * w_tr
        gaze_y = prev_b.gaze_yaw_deg * (1.0 - w_tr) + cur_b.gaze_yaw_deg * w_tr
        gaze_t = prev_b.gaze_tilt_deg * (1.0 - w_tr) + cur_b.gaze_tilt_deg * w_tr
        nod_rad = math.radians(1.8 * math.sin(t_g * 2.65) * cur_b.nod_beat)

        raw_goal[idx, 0:3] = np.clip(l_wr, -1.2, 1.2)
        raw_goal[idx, 3:6] = l_u
        raw_goal[idx, 6:9] = l_p
        raw_goal[idx, 9:12] = l_h
        raw_goal[idx, 12:15] = np.clip(r_wr, -1.2, 1.2)
        raw_goal[idx, 15:18] = r_u
        raw_goal[idx, 18:21] = r_p
        raw_goal[idx, 21:24] = r_h
        raw_goal[idx, 24] = np.clip(math.radians(gaze_p) + nod_rad, -0.55, 0.55)
        raw_goal[idx, 25] = np.clip(math.radians(gaze_y), -0.75, 0.75)
        raw_goal[idx, 26] = np.clip(math.radians(gaze_t), -0.45, 0.45)
        raw_goal[idx, 27] = prev_la["curl_mean"] * (1.0 - w_tr) + cur_la["curl_mean"] * w_tr
        raw_goal[idx, 28] = prev_ra["curl_mean"] * (1.0 - w_tr) + cur_ra["curl_mean"] * w_tr
        raw_goal[idx, 29] = prev_b.valence * (1.0 - w_tr) + cur_b.valence * w_tr
        raw_goal[idx, 30] = prev_b.arousal * (1.0 - w_tr) + cur_b.arousal * w_tr
        raw_goal[idx, 31] = 0.0 if is_user else (1.0 if cur_b.lid_mode == "closed_laugh" else 0.92)

    # Responsive proximal-to-distal critically-damped smoothing (`omega = 5.6 rad/s` matching browser muscle cascade!)
    smoothed = np.zeros_like(raw_goal)
    pos = raw_goal[0].copy()
    vel = np.zeros(SEM_COND_DIM, dtype=np.float32)
    dt = 1.0 / fps
    om = 5.6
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
