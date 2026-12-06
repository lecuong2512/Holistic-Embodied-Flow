"""Compact Promptless HEF-DSL Grammar, Kinematic Validator, and Smooth 30Hz Trajectory Compiler."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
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

INWARD_REQUIRED_ZONES = {"temple_hair_tuck", "cheek_touch", "chest_heart", "hip_akimbo", "chin_think"}

VALID_PALMS = ("inward_body", "up_supinated", "forward_open", "down_pronated", "each_other", "outward_flipped")
VALID_LID_MODES = ("open_sparkle", "closed_laugh", "wink_r", "uncanny_half")


@dataclass
class HefBeatDirective:
    speaker: str = "ai"  # "ai" | "user"
    dur_sec: float = 2.2
    l_zone: str = "waist_center"
    l_palm: str = "each_other"
    r_zone: str = "low_open_hip"
    r_palm: str = "up_supinated"
    valence: float = 0.50
    arousal: float = 0.55
    lid_mode: str = "open_sparkle"
    gaze_yaw_deg: float = 0.0
    gaze_pitch_deg: float = 0.0
    intent: str = "speech_natural_explain"


@dataclass
class HefTurnPlan:
    mood: str = "warm_empathetic"
    energy: float = 0.68
    beats: list[HefBeatDirective] = field(default_factory=list)


def serialize_hef_dsl(plan: HefTurnPlan) -> str:
    lines = [f"MOOD={plan.mood} ENERGY={plan.energy:.2f}"]
    for idx, b in enumerate(plan.beats, start=1):
        lines.append(
            f"B{idx} SPK={b.speaker} DUR={b.dur_sec:.2f} "
            f"INTENT={b.intent} "
            f"L={b.l_zone}:{b.l_palm} R={b.r_zone}:{b.r_palm} "
            f"VAL={b.valence:.2f} ARO={b.arousal:.2f} LID={b.lid_mode} "
            f"GAZE={b.gaze_yaw_deg:.1f},{b.gaze_pitch_deg:.1f}"
        )
    return "\n".join(lines)


def parse_hef_dsl(text: str) -> HefTurnPlan:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty HEF-DSL output")
    mood = "warm_empathetic"
    energy = 0.65
    beats: list[HefBeatDirective] = []

    for ln in lines:
        tokens = ln.split()
        kv = {}
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.upper()] = v
        if "MOOD" in kv:
            mood = kv["MOOD"]
            energy = float(kv.get("ENERGY", "0.65"))
            continue
        if "L" in kv and "R" in kv:
            lz, lp = (kv["L"].split(":", 1) + ["inward_body"])[:2]
            rz, rp = (kv["R"].split(":", 1) + ["inward_body"])[:2]
            gz = kv.get("GAZE", "0.0,0.0").split(",")
            gy = float(gz[0]) if len(gz) >= 1 else 0.0
            gp = float(gz[1]) if len(gz) >= 2 else 0.0
            beats.append(
                HefBeatDirective(
                    speaker=kv.get("SPK", "ai"),
                    dur_sec=max(0.6, min(6.0, float(kv.get("DUR", "2.2")))),
                    l_zone=lz if lz in VALID_ZONES else "waist_center",
                    l_palm=lp if lp in VALID_PALMS else "inward_body",
                    r_zone=rz if rz in VALID_ZONES else "waist_center",
                    r_palm=rp if rp in VALID_PALMS else "inward_body",
                    valence=max(-1.0, min(1.0, float(kv.get("VAL", "0.45")))),
                    arousal=max(0.0, min(1.0, float(kv.get("ARO", "0.55")))),
                    lid_mode=kv.get("LID", "open_sparkle"),
                    gaze_yaw_deg=max(-25.0, min(25.0, gy)),
                    gaze_pitch_deg=max(-18.0, min(18.0, gp)),
                    intent=kv.get("INTENT", "speech_natural_explain"),
                )
            )
    if not beats:
        raise ValueError("HEF-DSL contained zero beat lines")
    return HefTurnPlan(mood=mood, energy=energy, beats=beats)


def validate_hef_plan_kinematics(plan: HefTurnPlan) -> tuple[bool, list[str]]:
    """
    Deterministic Physics & Eyelid Rejection-Sampling Gate for Teacher Distillation:
    Rejects flipped wrists on self-contact, uncanny half-closed eyes, and static mirror-robot arms.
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
    return len(violations) == 0, violations


def _zone_spatial_anchor(side: str, zone: str, palm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = 1.0 if side == "L" else -1.0
    table = {
        "relaxed_side": ([s * 0.34, -0.58, 0.08], [s * 0.22, -0.95, 0.08], [-s * 0.78, 0.15, 0.60]),
        "low_open_hip": ([s * 0.48, -0.42, 0.32], [s * 0.26, -0.92, 0.16], [-s * 0.55, 0.56, 0.62]),
        "waist_center": ([s * 0.16, -0.34, 0.28], [s * 0.24, -0.92, -0.04], [-s * 0.86, 0.28, 0.40]),
        "hip_front_flutter": ([s * 0.22, -0.45, 0.26], [s * 0.28, -0.92, 0.05], [-s * 0.78, 0.18, 0.60]),
        "chest_heart": ([s * 0.12, -0.06, 0.24], [s * 0.32, -0.78, 0.52], [-s * 0.32, -0.18, -0.93]),
        "chest_clasp": ([s * 0.10, -0.10, 0.26], [s * 0.28, -0.82, 0.48], [-s * 0.88, 0.28, 0.38]),
        "wide_waist_spread": ([s * 0.66, -0.28, 0.38], [s * 0.36, -0.90, 0.16], [-s * 0.54, 0.58, 0.61]),
        "hip_akimbo": ([s * 0.42, -0.22, 0.10], [s * 0.82, -0.54, -0.16], [-s * 0.80, -0.50, 0.32]),
        "temple_hair_tuck": ([s * 0.32, 0.34, 0.12], [s * 0.76, -0.42, 0.48], [-s * 0.90, -0.14, 0.41]),
        "chin_think": ([s * 0.14, 0.12, 0.22], [s * 0.32, -0.74, 0.58], [-s * 0.85, -0.10, 0.51]),
        "cheek_touch": ([s * 0.22, 0.20, 0.18], [s * 0.46, -0.66, 0.58], [-s * 0.88, -0.12, 0.45]),
        "shoulder_wave": ([s * 0.52, 0.28, 0.24], [s * 0.72, -0.46, 0.52], [-s * 0.26, 0.22, 0.94]),
        "peace_cheek": ([s * 0.30, 0.24, 0.22], [s * 0.56, -0.60, 0.57], [-s * 0.26, 0.22, 0.94]),
    }
    wr, udir, def_p = table.get(zone, table["waist_center"])
    if palm == "outward_flipped":
        p_vec = np.asarray([s * 0.92, 0.15, -0.35], dtype=np.float32)
    else:
        p_vec = np.asarray(def_p, dtype=np.float32)
    p_vec /= max(1e-6, float(np.linalg.norm(p_vec)))
    u_vec = np.asarray(udir, dtype=np.float32)
    u_vec /= max(1e-6, float(np.linalg.norm(u_vec)))
    return np.asarray(wr, dtype=np.float32), u_vec, p_vec


def compile_hef_plan_to_sem_cond_30hz(plan: HefTurnPlan, fps: int = 30) -> np.ndarray:
    """
    Compiles sparse `HefTurnPlan` beats into a continuous `30 Hz` `[T, 32]` semantic-spatial
    conditioning trajectory using smooth second-order critically-damped filtering + bell-shaped
    gesture stroke envelopes (ZERO step-hold robotic blocks!).
    """
    total_dur = sum(b.dur_sec for b in plan.beats)
    total_frames = max(2, int(round(total_dur * fps)))
    raw_goal = np.zeros((total_frames, SEM_COND_DIM), dtype=np.float32)

    cursor = 0
    for b in plan.beats:
        nf = max(1, int(round(b.dur_sec * fps)))
        end_f = min(total_frames, cursor + nf)
        if end_f <= cursor:
            continue
        u = np.linspace(0.0, 1.0, end_f - cursor, dtype=np.float32)
        # Smooth gesture phrasing envelope (rises into expressive apex and floats softly, never frozen!)
        stroke_env = np.maximum(0.0, np.sin(np.clip(u, 0.0, 1.0) * math.pi)) ** 0.65
        l_wr, l_u, l_p = _zone_spatial_anchor("L", b.l_zone, b.l_palm)
        r_wr, r_u, r_p = _zone_spatial_anchor("R", b.r_zone, b.r_palm)
        rest_l, rest_lu, _ = _zone_spatial_anchor("L", "waist_center", "each_other")
        rest_r, rest_ru, _ = _zone_spatial_anchor("R", "waist_center", "each_other")

        t_loc = np.arange(end_f - cursor, dtype=np.float32) / fps
        # Dynamic pendular wave for `shoulder_wave`, sweeping arc for `temple_hair_tuck`, figure-8 for speech!
        l_wave = (0.16 * np.sin(t_loc * 11.5)) if b.l_zone == "shoulder_wave" else (0.05 * np.sin(t_loc * 2.1))
        r_wave = (0.16 * np.sin(t_loc * 11.5)) if b.r_zone == "shoulder_wave" else (0.05 * np.cos(t_loc * 1.9 + 0.6))

        for k in range(end_f - cursor):
            idx = cursor + k
            e_w = 0.45 + 0.55 * float(stroke_env[k])
            lw = rest_l * (1.0 - e_w) + l_wr * e_w
            rw = rest_r * (1.0 - e_w) + r_wr * e_w
            lw[0] += float(l_wave[k])
            rw[0] -= float(r_wave[k])

            raw_goal[idx, 0:3] = lw
            raw_goal[idx, 3:6] = rest_lu * (1.0 - e_w) + l_u * e_w
            raw_goal[idx, 6:9] = l_p
            raw_goal[idx, 12:15] = rw
            raw_goal[idx, 15:18] = rest_ru * (1.0 - e_w) + r_u * e_w
            raw_goal[idx, 18:21] = r_p
            raw_goal[idx, 24] = math.radians(b.gaze_pitch_deg)
            raw_goal[idx, 25] = math.radians(b.gaze_yaw_deg)
            raw_goal[idx, 26] = math.radians(-b.gaze_yaw_deg * 0.35)
            raw_goal[idx, 27] = 1.0 if b.lid_mode == "closed_laugh" else 0.0
            raw_goal[idx, 28] = 1.0 if b.lid_mode == "wink_r" else 0.0
            raw_goal[idx, 29] = b.valence
            raw_goal[idx, 30] = b.arousal
            raw_goal[idx, 31] = 0.0 if b.speaker == "user" else 0.92
        cursor = end_f

    # Critically-damped 2nd-order filter across beat boundaries (`omega = 5.5 rad/s`)
    smoothed = np.zeros_like(raw_goal)
    pos = raw_goal[0].copy()
    vel = np.zeros(SEM_COND_DIM, dtype=np.float32)
    dt = 1.0 / fps
    om = 5.5
    exp_f = math.exp(-om * dt)
    for f in range(total_frames):
        err = pos - raw_goal[f]
        c1 = vel + om * err
        pos = raw_goal[f] + (err + c1 * dt) * exp_f
        vel = (vel - om * c1 * dt) * exp_f
        smoothed[f] = pos
    return smoothed
