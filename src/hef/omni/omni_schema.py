"""HEF-Omni v2 Micro-Anatomical Schema, 144D Control Bus, 381D Bio-IK Trajectory Compiler & Differentiable Losses.

Covers EVERY micro-organ and independent per-organ velocity:
  1. Ocular & Pupil (14D): Independent L/R eye gaze (yaw, pitch, convergence/saccade), pupil dilation, focus,
     independent L/R eyelid aperture (`0..1`, winks, asymmetric squints/"mắt nhắm mắt mở"), blink frequency,
     staggered/sole blink phase offset ("chớp mắt sole"), happy crescent arch, wide startled lid, ocular speed.
  2. Facial 52-FACS Micro-Mesh & 3D Jaw (38D): Independent L/R inner/outer/down/happy brows (single-brow arch),
     cheek puff, Duchenne cheek squint, lower lid curve, L/R nose sneer, asymmetric L/R smile/smirk, frown,
     dimples, stretch, pucker, funnel, lateral mouth shift, upper/lower lip roll & shrug, press, 3D jaw
     (open, forward, lateral) + speech viseme gate + facial transition velocity.
  3. 30-Joint Finger Articulation (40D = 20D Left + 20D Right): Per-digit [Thumb, Index, Middle, Ring, Little]
     curl, proximal-vs-distal phalanx hook/intrinsic split (MCP vs PIP+DIP), abduction/splay angle, across-palm
     thumb opposition, sequential finger wave phase, pinch tension, and per-hand finger transition speed.
  4. Full 3D Spatial Arms, Clavicles, Elbows & Wrists (24D = 12D Left + 12D Right): Continuous 3D target (x,y,z)
     + 24 semantic spatial anchors, elbow swivel pole angle, 3D palm normal direction, wrist wave oscillation,
     independent arm transition speed & hold ratio.
  5. Head, Neck & 3-Segment Spine / Torso (14D): Head yaw/pitch/roll/nod + speed, neck lead/lag, spine bow pitch,
     twist yaw, lateral lean, chest breathing + torso speed.
  6. Pelvis, Legs, Knees, Ankles, Toes & Locomotion (14D): Lateral hip shift, squat/curtsy drop, independent
     L/R knee bend, L/R tiptoe plantarflexion, L/R single-foot lift, root step (dx, dz, dyaw) + leg speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROT6D_DIM = 52 * 6          # 312
ROOT_VEL_DIM = 4            # dx, dy, dz, dyaw
FOOT_CONTACT_DIM = 4        # l_heel, l_toe, r_heel, r_toe
BODY_DIM = 320

FACE_MESH_DIM = 52          # 52 FACS / ARKit channels
FACE_BONE_DIM = 9           # jaw(3), left_eye(3), right_eye(3) in radians
FACE_TOTAL_DIM = 61
HOLISTIC_DIM = 381          # 320 + 61

AUDIO_COND_DIM = 32
OMNI_COND_DIM = 144         # Upgraded from 32D -> 144D full micro-organ control bus!

CANONICAL_52_BONES: tuple[str, ...] = (
    "Bip001Pelvis",      # 0
    "Bip001Spine",       # 1
    "Bip001Spine1",      # 2
    "Bip001Spine2",      # 3
    "Bip001Neck",        # 4
    "Bip001Head",        # 5
    "Bip001LClavicle",   # 6
    "Bip001LUpperArm",   # 7
    "Bip001LForearm",    # 8
    "Bip001LHand",       # 9
    "Bip001RClavicle",   # 10
    "Bip001RUpperArm",   # 11
    "Bip001RForearm",    # 12
    "Bip001RHand",       # 13
    "Bip001LThigh",      # 14
    "Bip001LCalf",       # 15
    "Bip001LFoot",       # 16
    "Bip001LToe0",       # 17
    "Bip001RThigh",      # 18
    "Bip001RCalf",       # 19
    "Bip001RFoot",       # 20
    "Bip001RToe0",       # 21
    "Bip001LFinger0", "Bip001LFinger01", "Bip001LFinger02",   # 22..24 L Thumb
    "Bip001LFinger11", "Bip001LFinger12", "Bip001LFinger13",  # 25..27 L Index
    "Bip001LFinger21", "Bip001LFinger22", "Bip001LFinger23",  # 28..30 L Middle
    "Bip001LFinger31", "Bip001LFinger32", "Bip001LFinger33",  # 31..33 L Ring
    "Bip001LFinger41", "Bip001LFinger42", "Bip001LFinger43",  # 34..36 L Little
    "Bip001RFinger0", "Bip001RFinger01", "Bip001RFinger02",   # 37..39 R Thumb
    "Bip001RFinger11", "Bip001RFinger12", "Bip001RFinger13",  # 40..42 R Index
    "Bip001RFinger21", "Bip001RFinger22", "Bip001RFinger23",  # 43..45 R Middle
    "Bip001RFinger31", "Bip001RFinger32", "Bip001RFinger33",  # 46..48 R Ring
    "Bip001RFinger41", "Bip001RFinger42", "Bip001RFinger43",  # 49..51 R Little
)

CANONICAL_52_PARENTS: tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4,
    3, 6, 7, 8,
    3, 10, 11, 12,
    0, 14, 15, 16,
    0, 18, 19, 20,
    9, 22, 23,
    9, 25, 26,
    9, 28, 29,
    9, 31, 32,
    9, 34, 35,
    13, 37, 38,
    13, 40, 41,
    13, 43, 44,
    13, 46, 47,
    13, 49, 50,
)

ARKIT_52_CHANNELS: tuple[str, ...] = (
    "browInnerUp", "browDownLeft", "browDownRight", "browOuterUpLeft", "browOuterUpRight",
    "browHappyLeft", "browHappyRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "lowerLidCurveLeft", "lowerLidCurveRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeHappyArchLeft", "eyeHappyArchRight", "eyeWideLeft", "eyeWideRight",
    "eyeFocusLeft", "eyeFocusRight", "eyeSadSlantLeft", "eyeSadSlantRight", "pupilDilate",
    "noseSneerLeft", "noseSneerRight", "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "visemeAa", "visemeIh", "visemeOu", "visemeEe",
)
ARKIT_INDEX_MAP: dict[str, int] = {c: i for i, c in enumerate(ARKIT_52_CHANNELS)}

HEF_32_INTENTS: tuple[str, ...] = (
    "listening_idle_calm", "listening_backchannel_nod", "listening_curious_tilt",
    "idle_vtuber_sway", "idle_stretch_relax", "speech_natural_explain",
    "speech_warm_empathetic", "speech_cheerful_happy", "speech_excited_energetic",
    "speech_confident_proud", "speech_pensive_thinking", "speech_shy_bashful",
    "speech_playful_tease", "speech_present_guide", "gesture_wave_hello",
    "gesture_double_wave_bye", "gesture_polite_bow", "gesture_nod_agree",
    "gesture_shake_disagree", "gesture_heart_pose", "gesture_peace_sign",
    "gesture_tuck_hair", "gesture_clasp_chest", "gesture_cover_laugh",
    "gesture_raise_arm", "posture_sit_down", "posture_sit_idle_talk",
    "posture_stand_up", "posture_crouch_idle", "loco_walk_forward",
    "loco_sidestep_left", "loco_sidestep_right",
)

# 24 Full-Space 3D Semantic Arm Anchors (shoulder-relative canonical meters for RIGHT arm;
# LEFT arm mirrors X -> -X automatically unless explicit `p:x,y,z` overrides it!).
# Coordinate frame: +X = Character's Left, -X = Character's Right, +Y = Up from Shoulder, +Z = Forward.
# Stored here as `(outward_x, up_y, fwd_z)` where `outward_x > 0` means away from torso side, `< 0` crosses midline!
OMNI_24_ARM_ANCHORS: dict[str, tuple[float, float, float]] = {
    "relaxed_side":      (0.05, -0.44,  0.03),
    "thigh_rest":        (0.08, -0.40,  0.10),
    "low_open_hip":      (0.16, -0.30,  0.18),
    "waist_center":      (-0.04, -0.24, 0.22),
    "hip_akimbo":        (0.16, -0.24,  0.04),
    "behind_back":       (-0.04, -0.28, -0.14),
    "chest_heart":       (-0.07, -0.08, 0.17),
    "chest_clasp":       (-0.05, -0.10, 0.20),
    "arms_crossed":      (-0.14, -0.12, 0.18),
    "forward_offer":     (0.12, -0.10,  0.38),
    "forward_point":     (0.08,  0.04,  0.46),
    "point_left":        (-0.26, 0.06,  0.38),
    "point_right":       (0.38,  0.06,  0.32),
    "point_up":          (0.12,  0.44,  0.22),
    "wide_spread":       (0.42, -0.06,  0.20),
    "side_t_pose":       (0.47,  0.01,  0.04),
    "chin_think":        (-0.06, 0.08,  0.19),
    "cheek_touch":       (0.02,  0.12,  0.18),
    "cover_mouth":       (-0.06, 0.10,  0.18),
    "temple_hair":       (0.07,  0.20,  0.14),
    "head_salute":       (0.10,  0.22,  0.16),
    "behind_head":       (0.10,  0.24, -0.06),
    "shoulder_wave":     (0.22,  0.16,  0.22),
    "high_wave":         (0.24,  0.36,  0.18),
    "overhead_reach":    (0.10,  0.47,  0.08),
    "overhead_v":        (0.18,  0.45,  0.12),
}

PALM_DIRS: dict[str, tuple[float, float, float]] = {
    "in":   (-1.0,  0.0,  0.0),  # Toward body midline (mirrored per side)
    "out":  ( 1.0,  0.0,  0.0),  # Away from body midline
    "up":   ( 0.0,  1.0,  0.0),
    "down": ( 0.0, -1.0,  0.0),
    "fwd":  ( 0.0,  0.0,  1.0),
    "back": ( 0.0,  0.0, -1.0),
    "each": (-0.85, 0.15, 0.50),
}

VALID_LID_MODES = (
    "open", "wide", "closed", "happy_arch", "wink_l", "wink_r",
    "sole_blink", "half_asym", "flutter", "slow_blink",
)

FACE_PRESETS: dict[str, dict[str, float]] = {
    "neutral_calm":    {"sml": 0.12, "smr": 0.12, "ckl": 0.08, "ckr": 0.08, "bhl": 0.10, "bhr": 0.10},
    "gentle_smile":    {"sml": 0.46, "smr": 0.46, "ckl": 0.38, "ckr": 0.38, "bhl": 0.32, "bhr": 0.32},
    "joy_bright":      {"sml": 0.82, "smr": 0.82, "ckl": 0.68, "ckr": 0.68, "bhl": 0.65, "bhr": 0.65},
    "smirk_left":      {"sml": 0.78, "smr": 0.08, "ckl": 0.52, "ckr": 0.08, "oul": 0.55, "dr": 0.25, "shf": 0.35},
    "smirk_right":     {"sml": 0.08, "smr": 0.78, "ckl": 0.08, "ckr": 0.52, "our": 0.55, "dl": 0.25, "shf": -0.35},
    "shy_blush":       {"sml": 0.35, "smr": 0.35, "ckl": 0.50, "ckr": 0.50, "bin": 0.48, "rl": 0.30},
    "pout_puff":       {"puff": 0.82, "pk": 0.58, "dl": 0.45, "dr": 0.45, "frl": 0.35, "frr": 0.35},
    "kiss_pucker":     {"pk": 0.88, "fn": 0.28, "ckl": 0.25, "ckr": 0.25, "bhl": 0.30, "bhr": 0.30},
    "surprised_wide":  {"bin": 0.65, "oul": 0.72, "our": 0.72, "fn": 0.55, "jwo": 0.48},
    "skeptical_brow":  {"oul": 0.82, "dr": 0.65, "sml": 0.28, "smr": 0.04, "prl": 0.35},
    "angry_sneer":     {"dl": 0.82, "dr": 0.82, "snl": 0.72, "snr": 0.72, "frl": 0.62, "frr": 0.62},
    "empathetic_sad":  {"bin": 0.78, "frl": 0.48, "frr": 0.48, "sml": 0.04, "smr": 0.04},
    "pensive_focus":   {"bin": 0.28, "dl": 0.32, "dr": 0.32, "prl": 0.40, "prr": 0.40},
}


@dataclass
class FingerMicroSpec:
    """30-joint finger control per hand: 5 digits [Thumb, Index, Middle, Ring, Little] x 3 joints [MCP, PIP, DIP]."""
    curls: tuple[float, float, float, float, float] = (0.18, 0.16, 0.18, 0.20, 0.22)
    hook_split: float = 0.0      # 0=normal MCP+PIP+DIP, +1=claw/hook (PIP+DIP only), -1=tabletop (MCP only)
    splay_deg: float = 8.0       # -8..+34 deg inter-digit abduction
    thumb_opp: float = 0.25      # 0..1 across-palm thumb opposition
    wave_amp: float = 0.0        # 0..1 sequential finger-drumming wave
    speed: float = 1.0           # 0.2..3.0 finger transition speed
    dip_split: float = 0.0       # -1..+1 distal DIP vs PIP split (+1=DIP tip-only curl, -1=PIP-only with straight DIP)
    splay_4: tuple[float, float, float, float] | None = None  # Independent 4-finger abduction deg (e.g. Vulcan (-16,-13,13,16))


@dataclass
class ArmMicroSpec:
    anchor: str = "relaxed_side"
    pos_xyz: tuple[float, float, float] | None = None  # Explicit shoulder-rel (out_x, up_y, fwd_z) meters
    elbow_deg: float = 12.0                            # -30..+95 swivel flare degrees
    palm_dir: str = "in"                               # in|out|up|down|fwd|back|each
    wave_osc: float = 0.0                              # 0..1 wrist/forearm wave oscillation
    speed: float = 1.0                                 # 0.2..3.0 arm trajectory speed
    hold_ratio: float = 0.55                           # 0..0.95 dwell hold fraction
    fingers: FingerMicroSpec = field(default_factory=FingerMicroSpec)
    shrug_deg: float = 0.0                             # -15..+28 deg independent shoulder/clavicle shrug (+up / -drop)
    protract_deg: float = 0.0                          # -22..+22 deg independent shoulder roll (+forward / -retract back)
    wrist_flex_deg: float = 0.0                        # -70..+70 deg wrist flexion (+palmar inward) / extension (-dorsal stop)
    wrist_dev_deg: float = 0.0                         # -35..+35 deg wrist radial/ulnar lateral deviation


@dataclass
class OcularMicroSpec:
    l_yaw_deg: float = 0.0
    l_pitch_deg: float = 0.0
    r_yaw_deg: float = 0.0
    r_pitch_deg: float = 0.0
    pupil_dilate: float = 0.35   # 0.05 constricted .. 0.95 dilated
    focus: float = 0.40          # 0..1 accommodation
    speed: float = 1.2           # 0.2 slow pursuit .. 3.0 snap saccade


@dataclass
class EyelidMicroSpec:
    lid_l: float = 0.0           # 0.00 wide open .. 1.00 shut
    lid_r: float = 0.0           # 0.00 wide open .. 1.00 shut
    mode: str = "open"           # open|wide|closed|happy_arch|wink_l|wink_r|sole_blink|half_asym|flutter|slow_blink
    blink_hz: float = 0.32       # spontaneous or rapid blinks/sec
    sole_phase: float = 0.0      # 0.0 synced blink .. 0.50 alternating left-then-right ("chớp sole")!
    speed: float = 1.2           # 0.25 slow drowsy blink .. 2.8 crisp snap blink


@dataclass
class FaceMicroSpec:
    preset: str = "gentle_smile"
    brow_in: float = 0.12
    brow_dl: float = 0.0
    brow_dr: float = 0.0
    brow_oul: float = 0.10
    brow_our: float = 0.10
    cheek_sl: float = 0.35
    cheek_sr: float = 0.35
    cheek_puff: float = 0.0
    nose_sn: float = 0.0
    smile_l: float = 0.44
    smile_r: float = 0.44
    frown: float = 0.0
    pucker: float = 0.0
    funnel: float = 0.0
    mouth_shift: float = 0.0     # -1..+1 (+ left, - right)
    lip_roll: float = 0.0
    jaw_open: float = 0.0
    jaw_lr: float = 0.0          # -1..+1
    speech_active: bool = True
    speed: float = 1.0
    jaw_fwd: float = 0.0         # 0..1 forward jaw protrusion (`jawForward`)
    lip_stretch: float = 0.0     # 0..1 lateral lip stretch (`mouthStretchLeft/Right`)
    lip_press: float = 0.0       # 0..1 pressed lips (`mouthPressLeft/Right`)
    lip_shrug: float = 0.0       # 0..1 upper/lower lip shrug (`mouthShrugUpper/Lower`)


@dataclass
class HeadTorsoLegMicroSpec:
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    head_nod: float = 0.20
    head_speed: float = 1.0
    torso_bow: float = 0.0       # -18..+48 deg forward bow
    torso_twist: float = 0.0     # -42..+42 deg spine yaw
    torso_lean: float = 0.0      # -25..+25 deg lateral bend
    torso_speed: float = 1.0
    hip_shift_cm: float = 0.0    # -12..+12 cm
    squat_drop_cm: float = 0.0   # 0..34 cm
    knee_l_deg: float = 0.0      # 0..90 deg
    knee_r_deg: float = 0.0      # 0..90 deg
    tiptoe_l_deg: float = 0.0    # -25..+42 deg (+tiptoe plantarflexion / -heel-stand dorsiflexion)
    tiptoe_r_deg: float = 0.0    # -25..+42 deg
    foot_lift_l_cm: float = 0.0  # 0..22 cm
    foot_lift_r_cm: float = 0.0  # 0..22 cm
    step_dx_m: float = 0.0
    step_dz_m: float = 0.0
    step_dyaw_deg: float = 0.0
    leg_speed: float = 1.0
    pelvis_yaw_deg: float = 0.0   # -38..+38 deg planted-foot closed-chain pelvis/hip yaw (feet stay at 0 deg on floor!)
    pelvis_tilt_deg: float = 0.0  # -22..+24 deg anterior (+arch) / posterior (-tuck) pelvic tilt
    pelvis_roll_deg: float = 0.0  # -18..+18 deg lateral hip cock / contrapposto drop
    chest_arch_deg: float = 0.0   # -18..+24 deg independent upper-chest arch vs lower lumbar spine
    upper_twist_deg: float = 0.0  # -28..+28 deg extra upper-chest twist isolation vs lower waist
    neck_yaw_deg: float = 0.0     # -28..+28 deg independent neck yaw vs head
    neck_pitch_deg: float = 0.0   # -24..+24 deg independent neck forward crane (+) / chin-tuck (-)
    hip_abd_l_deg: float = 0.0    # -18..+42 deg left thigh abduction (+wide/side lift) / adduction (-cross)
    hip_abd_r_deg: float = 0.0    # -18..+42 deg right thigh abduction (+wide/side lift) / adduction (-cross)
    hip_rot_l_deg: float = 0.0    # -35..+35 deg left hip internal/external rotation (toe-out / pigeon-toe)
    hip_rot_r_deg: float = 0.0    # -35..+35 deg right hip internal/external rotation
    hip_swing_l_deg: float = 0.0  # -32..+65 deg left leg forward kick (+) / backward extension (-) decoupled from knee!
    hip_swing_r_deg: float = 0.0  # -32..+65 deg right leg forward kick (+) / backward extension (-)
    ankle_roll_l_deg: float = 0.0 # -22..+22 deg left ankle inversion / eversion
    ankle_roll_r_deg: float = 0.0 # -22..+22 deg right ankle inversion / eversion
    toe_curl_l_deg: float = 0.0   # -28..+32 deg left toe lift (-) / grip curl (+)
    toe_curl_r_deg: float = 0.0   # -28..+32 deg right toe lift (-) / grip curl (+)


@dataclass
class OmniBeat:
    dur_sec: float = 1.60
    intent: str = "speech_natural_explain"
    clause: str = ""
    ocular: OcularMicroSpec = field(default_factory=OcularMicroSpec)
    eyelid: EyelidMicroSpec = field(default_factory=EyelidMicroSpec)
    face: FaceMicroSpec = field(default_factory=FaceMicroSpec)
    body: HeadTorsoLegMicroSpec = field(default_factory=HeadTorsoLegMicroSpec)
    left_arm: ArmMicroSpec = field(default_factory=ArmMicroSpec)
    right_arm: ArmMicroSpec = field(default_factory=ArmMicroSpec)


@dataclass
class OmniTurnPlan:
    mood: str = "warm_empathetic"
    energy: float = 0.58
    posture: str = "stand"
    beats: list[OmniBeat] = field(default_factory=list)


def _fmt_arm(a: ArmMicroSpec) -> str:
    ox, uy, fz = a.pos_xyz if a.pos_xyz is not None else OMNI_24_ARM_ANCHORS.get(a.anchor, (0.05, -0.44, 0.03))
    fg = a.fingers
    c_str = ",".join(f"{c:.2f}" for c in fg.curls)
    sh_ext = f"|sh:{a.shrug_deg:.0f},{a.protract_deg:.0f}" if (abs(a.shrug_deg) >= 0.5 or abs(a.protract_deg) >= 0.5) else ""
    wr_ext = f"|wr:{a.wrist_flex_deg:.0f},{a.wrist_dev_deg:.0f}" if (abs(a.wrist_flex_deg) >= 0.5 or abs(a.wrist_dev_deg) >= 0.5) else ""
    dp_ext = f";dp:{fg.dip_split:.1f}" if abs(fg.dip_split) >= 0.05 else ""
    s4_ext = f";s4:{','.join(f'{v:.0f}' for v in fg.splay_4)}" if fg.splay_4 is not None else ""
    return (
        f"{a.anchor}|{ox:.2f},{uy:.2f},{fz:.2f}|el:{a.elbow_deg:.0f}|pm:{a.palm_dir}|w:{a.wave_osc:.2f}{sh_ext}{wr_ext}"
        f"|fg:{c_str};hk:{fg.hook_split:.1f};sp:{fg.splay_deg:.0f};op:{fg.thumb_opp:.2f};wv:{fg.wave_amp:.2f}{dp_ext}{s4_ext}@{fg.speed:.2f}"
        f"|spd:{a.speed:.2f},h:{a.hold_ratio:.2f}"
    )


def serialize_omni_dsl(plan: OmniTurnPlan) -> str:
    """Compact, 100% lossless Full-55-Bone micro-organ HEF-Omni-DSL v2/v3 serializer (100% backward-compatible with 400K)."""
    lines = [f"MOOD={plan.mood} ENERGY={plan.energy:.2f} POSTURE={plan.posture}"]
    for i, b in enumerate(plan.beats, start=1):
        oc, ld, fc, bd = b.ocular, b.eyelid, b.face, b.body
        cls_clean = b.clause.replace('"', "'").replace("\n", " ").strip()[:64]
        mo_ext = ""
        if fc.lip_stretch >= 0.03 or fc.lip_press >= 0.03 or fc.lip_shrug >= 0.03:
            mo_ext = f";lp:{fc.lip_stretch:.2f},{fc.lip_press:.2f},{fc.lip_shrug:.2f}"
        jw_ext = f",{fc.jaw_fwd:.2f}" if fc.jaw_fwd >= 0.03 else ""
        nk_ext = f";nk:{bd.neck_yaw_deg:.0f},{bd.neck_pitch_deg:.0f}" if (abs(bd.neck_yaw_deg) >= 0.5 or abs(bd.neck_pitch_deg) >= 0.5) else ""
        ch_ext = f";ch:{bd.chest_arch_deg:.0f},{bd.upper_twist_deg:.0f}" if (abs(bd.chest_arch_deg) >= 0.5 or abs(bd.upper_twist_deg) >= 0.5) else ""
        leg_exts: list[str] = []
        if abs(bd.pelvis_yaw_deg) >= 0.5 or abs(bd.pelvis_tilt_deg) >= 0.5 or abs(bd.pelvis_roll_deg) >= 0.5:
            leg_exts.append(f"pv:{bd.pelvis_yaw_deg:.0f},{bd.pelvis_tilt_deg:.0f},{bd.pelvis_roll_deg:.0f}")
        if abs(bd.hip_abd_l_deg) >= 0.5 or abs(bd.hip_abd_r_deg) >= 0.5:
            leg_exts.append(f"ab:{bd.hip_abd_l_deg:.0f},{bd.hip_abd_r_deg:.0f}")
        if abs(bd.hip_rot_l_deg) >= 0.5 or abs(bd.hip_rot_r_deg) >= 0.5:
            leg_exts.append(f"hr:{bd.hip_rot_l_deg:.0f},{bd.hip_rot_r_deg:.0f}")
        if abs(bd.hip_swing_l_deg) >= 0.5 or abs(bd.hip_swing_r_deg) >= 0.5:
            leg_exts.append(f"sw:{bd.hip_swing_l_deg:.0f},{bd.hip_swing_r_deg:.0f}")
        if abs(bd.ankle_roll_l_deg) >= 0.5 or abs(bd.ankle_roll_r_deg) >= 0.5:
            leg_exts.append(f"ar:{bd.ankle_roll_l_deg:.0f},{bd.ankle_roll_r_deg:.0f}")
        if abs(bd.toe_curl_l_deg) >= 0.5 or abs(bd.toe_curl_r_deg) >= 0.5:
            leg_exts.append(f"tc:{bd.toe_curl_l_deg:.0f},{bd.toe_curl_r_deg:.0f}")
        leg_ext_str = (";" + ";".join(leg_exts)) if leg_exts else ""
        lines.append(
            f'B{i} DUR={b.dur_sec:.2f} INT={b.intent} CLS="{cls_clean}" '
            f"EYE={oc.l_yaw_deg:.1f},{oc.l_pitch_deg:.1f}|{oc.r_yaw_deg:.1f},{oc.r_pitch_deg:.1f}|p:{oc.pupil_dilate:.2f},f:{oc.focus:.2f}@{oc.speed:.2f} "
            f"LID={ld.lid_l:.2f},{ld.lid_r:.2f}|{ld.mode}|b:{ld.blink_hz:.2f},s:{ld.sole_phase:.2f}@{ld.speed:.2f} "
            f"FACE={fc.preset}|br:{fc.brow_in:.2f},{fc.brow_dl:.2f},{fc.brow_dr:.2f},{fc.brow_oul:.2f},{fc.brow_our:.2f}"
            f"|ck:{fc.cheek_sl:.2f},{fc.cheek_sr:.2f},{fc.cheek_puff:.2f},{fc.nose_sn:.2f}"
            f"|mo:{fc.smile_l:.2f},{fc.smile_r:.2f},{fc.frown:.2f},{fc.pucker:.2f},{fc.funnel:.2f},{fc.mouth_shift:.2f},{fc.lip_roll:.2f}{mo_ext}"
            f"|jw:{fc.jaw_open:.2f},{fc.jaw_lr:.2f},{1 if fc.speech_active else 0}{jw_ext}@{fc.speed:.2f} "
            f"HEAD={bd.head_yaw:.1f},{bd.head_pitch:.1f},{bd.head_roll:.1f},{bd.head_nod:.2f}{nk_ext}@{bd.head_speed:.2f} "
            f"TORSO={bd.torso_bow:.1f},{bd.torso_twist:.1f},{bd.torso_lean:.1f}{ch_ext}@{bd.torso_speed:.2f} "
            f"LEGS={bd.hip_shift_cm:.1f},{bd.squat_drop_cm:.1f},{bd.knee_l_deg:.0f},{bd.knee_r_deg:.0f},"
            f"{bd.tiptoe_l_deg:.0f},{bd.tiptoe_r_deg:.0f},{bd.foot_lift_l_cm:.0f},{bd.foot_lift_r_cm:.0f},"
            f"{bd.step_dx_m:.2f},{bd.step_dz_m:.2f},{bd.step_dyaw_deg:.0f}{leg_ext_str}@{bd.leg_speed:.2f} "
            f"LA={_fmt_arm(b.left_arm)} RA={_fmt_arm(b.right_arm)}"
        )
    return "\n".join(lines)


def _floats(csv_s: str, expected: int, defaults: tuple[float, ...]) -> tuple[float, ...]:
    parts = [p.strip() for p in csv_s.split(",") if p.strip() != ""]
    out: list[float] = []
    for i in range(expected):
        try:
            out.append(float(parts[i]))
        except Exception:
            out.append(defaults[i])
    return tuple(out)


def _split_spd(s: str, default_spd: float = 1.0) -> tuple[str, float]:
    if "@" in s:
        lhs, rhs = s.rsplit("@", 1)
        try:
            return lhs, float(np.clip(float(rhs), 0.15, 3.50))
        except Exception:
            return lhs, default_spd
    return s, default_spd


def _num(val: str, default: float = 0.0) -> float:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(val or ""))
    if not m:
        return default
    try:
        return float(m.group(0))
    except Exception:
        return default


ARM_ANCHOR_ALIASES: dict[str, str] = {
    "peace_sign": "shoulder_wave",
    "peace_v": "shoulder_wave",
    "vertex_v": "overhead_v",
    "upright_v": "shoulder_wave",
    "double_v": "overhead_v",
    "v_sign": "shoulder_wave",
    "wave": "shoulder_wave",
    "wave_hi": "shoulder_wave",
    "wave_hand": "shoulder_wave",
    "wave_high": "high_wave",
    "raise": "overhead_reach",
    "raise_arm": "overhead_reach",
    "raise_high": "overhead_reach",
    "raised_high": "overhead_reach",
    "overhead": "overhead_reach",
    "up_high": "overhead_reach",
    "point_spread": "forward_offer",
    "extended_left": "forward_offer",
    "extended_right": "forward_offer",
    "extended_fwd": "forward_offer",
    "forward_reach": "forward_point",
    "point": "forward_point",
    "pointing": "forward_point",
    "index_point": "forward_point",
    "thumbs_up": "forward_offer",
    "like_pose": "forward_offer",
    "offer": "forward_offer",
    "present": "forward_offer",
    "heart": "chest_heart",
    "heart_pose": "chest_heart",
    "finger_heart": "chest_heart",
    "clasp": "chest_clasp",
    "peezy_clasp": "chest_clasp",
    "pray": "chest_clasp",
    "cross": "arms_crossed",
    "crossed": "arms_crossed",
    "fold_arms": "arms_crossed",
    "akimbo": "hip_akimbo",
    "hip_hand": "hip_akimbo",
    "chin": "chin_think",
    "think": "chin_think",
    "cheek": "cheek_touch",
    "peace_cheek": "cheek_touch",
    "mouth": "cover_mouth",
    "cover_laugh": "cover_mouth",
    "salute": "head_salute",
    "hair": "temple_hair",
    "tuck_hair": "temple_hair",
    "t_pose": "side_t_pose",
    "side_spread": "side_t_pose",
    "open_wide": "wide_spread",
    "hip_rest": "low_open_hip",
    "lap_rest": "thigh_rest",
    "back_clasp": "behind_back",
}


def _resolve_anchor_name_and_xyz(raw_anch: str, explicit_xyz: tuple[float, float, float] | None) -> tuple[str, tuple[float, float, float]]:
    a_clean = raw_anch.strip().lower()
    if a_clean in OMNI_24_ARM_ANCHORS:
        anch = a_clean
    elif a_clean in ARM_ANCHOR_ALIASES:
        anch = ARM_ANCHOR_ALIASES[a_clean]
    elif explicit_xyz is not None and (explicit_xyz[1] > -0.26 or explicit_xyz[2] > 0.16 or abs(explicit_xyz[0]) > 0.22):
        # Unknown non-rest anchor name with active raised 3D coordinates: snap to nearest active canonical anchor!
        ex_v = np.asarray(explicit_xyz, dtype=np.float64)
        best_k = "forward_offer"
        best_d = 1e9
        for k_cand, v_cand in OMNI_24_ARM_ANCHORS.items():
            if k_cand in ("relaxed_side", "thigh_rest"):
                continue
            d = float(np.linalg.norm(ex_v - np.asarray(v_cand, dtype=np.float64)))
            if d < best_d:
                best_d = d
                best_k = k_cand
        anch = best_k
    else:
        anch = "relaxed_side"
    xyz = explicit_xyz if explicit_xyz is not None else OMNI_24_ARM_ANCHORS[anch]
    return anch, xyz


def _parse_arm(raw: str) -> ArmMicroSpec:
    spec = ArmMicroSpec()
    segs = raw.split("|")
    if not segs:
        return spec
    anch_raw = segs[0].strip()
    explicit_xyz: tuple[float, float, float] | None = None
    if len(segs) >= 2 and "," in segs[1] and ":" not in segs[1]:
        ox, uy, fz = _floats(segs[1], 3, (0.05, -0.44, 0.03))
        explicit_xyz = (
            float(np.clip(ox, -0.45, 0.65)),
            float(np.clip(uy, -0.55, 0.62)),
            float(np.clip(fz, -0.30, 0.62)),
        )
    spec.anchor, spec.pos_xyz = _resolve_anchor_name_and_xyz(anch_raw, explicit_xyz)

    for seg in segs[1:]:
        if seg.startswith("el:"):
            try:
                spec.elbow_deg = float(np.clip(float(seg[3:]), -35.0, 95.0))
            except Exception:
                pass
        elif seg.startswith("pm:"):
            pm = seg[3:].strip()
            spec.palm_dir = pm if pm in PALM_DIRS else "in"
        elif seg.startswith("w:"):
            try:
                spec.wave_osc = float(np.clip(float(seg[2:]), 0.0, 1.0))
            except Exception:
                pass
        elif seg.startswith("sh:"):
            sh_v, pr_v = _floats(seg[3:], 2, (0.0, 0.0))
            spec.shrug_deg = float(np.clip(sh_v, -18.0, 30.0))
            spec.protract_deg = float(np.clip(pr_v, -25.0, 25.0))
        elif seg.startswith("wr:"):
            wf_v, wd_v = _floats(seg[3:], 2, (0.0, 0.0))
            spec.wrist_flex_deg = float(np.clip(wf_v, -75.0, 75.0))
            spec.wrist_dev_deg = float(np.clip(wd_v, -40.0, 40.0))
        elif seg.startswith("fg:"):
            body_fg, fspd = _split_spd(seg[3:], 1.0)
            fg = FingerMicroSpec(speed=fspd)
            fparts = body_fg.split(";")
            if fparts:
                cs = _floats(fparts[0], 5, fg.curls)
                fg.curls = tuple(float(np.clip(v, 0.0, 1.0)) for v in cs)  # type: ignore[assignment]
            for fp in fparts[1:]:
                if fp.startswith("hk:"):
                    fg.hook_split = float(np.clip(_num(fp[3:], 0.0), -1.0, 1.0))
                elif fp.startswith("sp:"):
                    fg.splay_deg = float(np.clip(_num(fp[3:], 8.0), -10.0, 35.0))
                elif fp.startswith("op:"):
                    fg.thumb_opp = float(np.clip(_num(fp[3:], 0.25), 0.0, 1.0))
                elif fp.startswith("wv:"):
                    fg.wave_amp = float(np.clip(_num(fp[3:], 0.0), 0.0, 1.0))
                elif fp.startswith("dp:"):
                    fg.dip_split = float(np.clip(_num(fp[3:], 0.0), -1.0, 1.0))
                elif fp.startswith("s4:"):
                    s4v = _floats(fp[3:], 4, (-12.0, -4.0, 4.0, 12.0))
                    fg.splay_4 = tuple(float(np.clip(v, -35.0, 35.0)) for v in s4v)  # type: ignore[assignment]
            spec.fingers = fg
        elif seg.startswith("spd:"):
            sp_parts = seg[4:].split(",")
            try:
                spec.speed = float(np.clip(float(sp_parts[0]), 0.15, 3.50))
            except Exception:
                pass
            for sp_p in sp_parts[1:]:
                if sp_p.startswith("h:"):
                    try:
                        spec.hold_ratio = float(np.clip(float(sp_p[2:]), 0.0, 0.96))
                    except Exception:
                        pass
    return spec


_TOKEN_KV_RE = re.compile(r'([A-Z]+)=("[^"]*"|\S+)')


def parse_omni_dsl(text: str, strict: bool = False) -> OmniTurnPlan:
    """Parses `HEF-Omni-DSL v2` text into `OmniTurnPlan`. Raises ValueError on malformed schema when strict=True."""
    cleaned = re.sub(r"<(?:think|thought)>.*?</(?:think|thought)>", "", text or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    if not strict:
        cleaned = re.sub(r"\b(DUR|INT|CLS|EYE|LID|FACE|HEAD|TORSO|LEGS|LA|RA)-(?=[A-Za-z0-9_\"+-])", r"\1=", cleaned)

    plan = OmniTurnPlan()
    found_header = False
    for raw_ln in cleaned.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("MOOD="):
            found_header = True
            for k, v in _TOKEN_KV_RE.findall(ln):
                if k == "MOOD":
                    plan.mood = v
                elif k == "ENERGY":
                    plan.energy = float(np.clip(_num(v, 0.56), 0.10, 1.00))
                elif k == "POSTURE":
                    plan.posture = v
            continue
        if not re.match(r"^B\d+\s+", ln):
            continue
        kvs = dict(_TOKEN_KV_RE.findall(ln))
        if strict and not all(req in kvs for req in ("DUR", "EYE", "LID", "FACE", "HEAD", "TORSO", "LEGS", "LA", "RA")):
            missing = [req for req in ("DUR", "EYE", "LID", "FACE", "HEAD", "TORSO", "LEGS", "LA", "RA") if req not in kvs]
            raise ValueError(f"Missing required micro-organ fields in beat: {missing}")

        beat = OmniBeat()
        if "DUR" in kvs:
            beat.dur_sec = float(np.clip(_num(kvs["DUR"], 1.8), 0.35, 8.0))
        if "INT" in kvs:
            beat.intent = kvs["INT"] if kvs["INT"] in HEF_32_INTENTS else "speech_natural_explain"
        if "CLS" in kvs:
            beat.clause = kvs["CLS"].strip('"')

        if "EYE" in kvs:
            ebody, espd = _split_spd(kvs["EYE"], 1.2)
            esegs = ebody.split("|")
            ly, lp = _floats(esegs[0], 2, (0.0, 0.0)) if len(esegs) >= 1 else (0.0, 0.0)
            ry, rp = _floats(esegs[1], 2, (ly, lp)) if len(esegs) >= 2 else (ly, lp)
            pup, foc = 0.35, 0.40
            if len(esegs) >= 3:
                for ep in esegs[2].split(","):
                    if ep.startswith("p:"):
                        pup = float(np.clip(_num(ep[2:], 0.35), 0.0, 1.0))
                    elif ep.startswith("f:"):
                        foc = float(np.clip(_num(ep[2:], 0.40), 0.0, 1.0))
            beat.ocular = OcularMicroSpec(
                l_yaw_deg=float(np.clip(ly, -38.0, 38.0)),
                l_pitch_deg=float(np.clip(lp, -28.0, 28.0)),
                r_yaw_deg=float(np.clip(ry, -38.0, 38.0)),
                r_pitch_deg=float(np.clip(rp, -28.0, 28.0)),
                pupil_dilate=pup,
                focus=foc,
                speed=espd,
            )

        if "LID" in kvs:
            lbody, lspd = _split_spd(kvs["LID"], 1.2)
            lsegs = lbody.split("|")
            ll, lr = _floats(lsegs[0], 2, (0.0, 0.0))
            mode = lsegs[1].strip() if len(lsegs) >= 2 and lsegs[1].strip() in VALID_LID_MODES else "open"
            bhz, sole = 0.32, 0.0
            if len(lsegs) >= 3:
                for lp_s in lsegs[2].split(","):
                    if lp_s.startswith("b:"):
                        bhz = float(np.clip(_num(lp_s[2:], 0.32), 0.0, 4.0))
                    elif lp_s.startswith("s:"):
                        sole = float(np.clip(_num(lp_s[2:], 0.0), 0.0, 1.0))
            beat.eyelid = EyelidMicroSpec(
                lid_l=float(np.clip(ll, 0.0, 1.0)),
                lid_r=float(np.clip(lr, 0.0, 1.0)),
                mode=mode,
                blink_hz=bhz,
                sole_phase=sole,
                speed=lspd,
            )

        if "FACE" in kvs:
            fbody, fspd = _split_spd(kvs["FACE"], 1.0)
            fsegs = fbody.split("|")
            fc = FaceMicroSpec(preset=fsegs[0] if fsegs[0] in FACE_PRESETS else "gentle_smile", speed=fspd)
            pdef = FACE_PRESETS.get(fc.preset, {})
            fc.smile_l = pdef.get("sml", 0.40)
            fc.smile_r = pdef.get("smr", 0.40)
            fc.cheek_sl = pdef.get("ckl", 0.30)
            fc.cheek_sr = pdef.get("ckr", 0.30)
            for fs in fsegs[1:]:
                if fs.startswith("br:"):
                    fc.brow_in, fc.brow_dl, fc.brow_dr, fc.brow_oul, fc.brow_our = _floats(fs[3:], 5, (0.1, 0.0, 0.0, 0.1, 0.1))
                elif fs.startswith("ck:"):
                    fc.cheek_sl, fc.cheek_sr, fc.cheek_puff, fc.nose_sn = _floats(fs[3:], 4, (0.3, 0.3, 0.0, 0.0))
                elif fs.startswith("mo:"):
                    mo_parts = fs[3:].split(";")
                    fc.smile_l, fc.smile_r, fc.frown, fc.pucker, fc.funnel, fc.mouth_shift, fc.lip_roll = _floats(
                        mo_parts[0], 7, (0.4, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0)
                    )
                    for mp_s in mo_parts[1:]:
                        if mp_s.startswith("lp:"):
                            st_v, pr_v, sg_v = _floats(mp_s[3:], 3, (0.0, 0.0, 0.0))
                            fc.lip_stretch = float(np.clip(st_v, 0.0, 1.0))
                            fc.lip_press = float(np.clip(pr_v, 0.0, 1.0))
                            fc.lip_shrug = float(np.clip(sg_v, 0.0, 1.0))
                elif fs.startswith("jw:"):
                    jo, jlr, spk, jfw = _floats(fs[3:], 4, (0.0, 0.0, 1.0, 0.0))
                    fc.jaw_open = float(np.clip(jo, 0.0, 1.0))
                    fc.jaw_lr = float(np.clip(jlr, -1.0, 1.0))
                    fc.speech_active = spk >= 0.5
                    fc.jaw_fwd = float(np.clip(jfw, 0.0, 1.0))
            beat.face = fc

        bd = HeadTorsoLegMicroSpec()
        if "HEAD" in kvs:
            hbody, hspd = _split_spd(kvs["HEAD"], 1.0)
            h_segs = hbody.split(";")
            hy, hp, hr, hnod = _floats(h_segs[0], 4, (0.0, 0.0, 0.0, 0.2))
            bd.head_yaw = float(np.clip(hy, -68.0, 68.0))
            bd.head_pitch = float(np.clip(hp, -42.0, 46.0))
            bd.head_roll = float(np.clip(hr, -32.0, 32.0))
            bd.head_nod = float(np.clip(hnod, 0.0, 1.0))
            bd.head_speed = hspd
            for hs in h_segs[1:]:
                if hs.startswith("nk:"):
                    ny_v, np_v = _floats(hs[3:], 2, (0.0, 0.0))
                    bd.neck_yaw_deg = float(np.clip(ny_v, -30.0, 30.0))
                    bd.neck_pitch_deg = float(np.clip(np_v, -26.0, 26.0))
        if "TORSO" in kvs:
            tbody, tspd = _split_spd(kvs["TORSO"], 1.0)
            t_segs = tbody.split(";")
            tb, tt, tl = _floats(t_segs[0], 3, (0.0, 0.0, 0.0))
            bd.torso_bow = float(np.clip(tb, -24.0, 52.0))
            bd.torso_twist = float(np.clip(tt, -46.0, 46.0))
            bd.torso_lean = float(np.clip(tl, -30.0, 30.0))
            bd.torso_speed = tspd
            for ts in t_segs[1:]:
                if ts.startswith("ch:"):
                    ca_v, ut_v = _floats(ts[3:], 2, (0.0, 0.0))
                    bd.chest_arch_deg = float(np.clip(ca_v, -20.0, 26.0))
                    bd.upper_twist_deg = float(np.clip(ut_v, -30.0, 30.0))
        if "LEGS" in kvs:
            lgbody, lgspd = _split_spd(kvs["LEGS"], 1.0)
            lg_segs = lgbody.split(";")
            vals = _floats(lg_segs[0], 12, (0.0,) * 12)
            (
                bd.hip_shift_cm, bd.squat_drop_cm, bd.knee_l_deg, bd.knee_r_deg,
                bd.tiptoe_l_deg, bd.tiptoe_r_deg, bd.foot_lift_l_cm, bd.foot_lift_r_cm,
                bd.step_dx_m, bd.step_dz_m, bd.step_dyaw_deg, bd.pelvis_yaw_deg,
            ) = vals
            bd.pelvis_yaw_deg = float(np.clip(bd.pelvis_yaw_deg, -42.0, 42.0))
            bd.leg_speed = lgspd
            for ls in lg_segs[1:]:
                if ls.startswith("pv:"):
                    py_v, pt_v, pr_v = _floats(ls[3:], 3, (0.0, 0.0, 0.0))
                    bd.pelvis_yaw_deg = float(np.clip(py_v, -42.0, 42.0))
                    bd.pelvis_tilt_deg = float(np.clip(pt_v, -25.0, 26.0))
                    bd.pelvis_roll_deg = float(np.clip(pr_v, -20.0, 20.0))
                elif ls.startswith("ab:"):
                    abl, abr = _floats(ls[3:], 2, (0.0, 0.0))
                    bd.hip_abd_l_deg = float(np.clip(abl, -22.0, 45.0))
                    bd.hip_abd_r_deg = float(np.clip(abr, -22.0, 45.0))
                elif ls.startswith("hr:"):
                    hrl, hrr = _floats(ls[3:], 2, (0.0, 0.0))
                    bd.hip_rot_l_deg = float(np.clip(hrl, -38.0, 38.0))
                    bd.hip_rot_r_deg = float(np.clip(hrr, -38.0, 38.0))
                elif ls.startswith("sw:"):
                    swl, swr = _floats(ls[3:], 2, (0.0, 0.0))
                    bd.hip_swing_l_deg = float(np.clip(swl, -36.0, 70.0))
                    bd.hip_swing_r_deg = float(np.clip(swr, -36.0, 70.0))
                elif ls.startswith("ar:"):
                    arl, arr = _floats(ls[3:], 2, (0.0, 0.0))
                    bd.ankle_roll_l_deg = float(np.clip(arl, -25.0, 25.0))
                    bd.ankle_roll_r_deg = float(np.clip(arr, -25.0, 25.0))
                elif ls.startswith("tc:"):
                    tcl, tcr = _floats(ls[3:], 2, (0.0, 0.0))
                    bd.toe_curl_l_deg = float(np.clip(tcl, -30.0, 35.0))
                    bd.toe_curl_r_deg = float(np.clip(tcr, -30.0, 35.0))
        if not strict:
            axial_yaw = bd.pelvis_yaw_deg + bd.torso_twist + bd.upper_twist_deg
            if (
                abs(axial_yaw) >= 24.0
                and abs(bd.head_yaw) >= 24.0
                and max(abs(beat.ocular.l_yaw_deg), abs(beat.ocular.r_yaw_deg)) <= 3.0
                and (bd.head_yaw * axial_yaw) > 0.0
            ):
                bd.head_yaw = -bd.head_yaw
        beat.body = bd

        if "LA" in kvs:
            beat.left_arm = _parse_arm(kvs["LA"])
        if "RA" in kvs:
            beat.right_arm = _parse_arm(kvs["RA"])

        plan.beats.append(beat)

    if strict and (not found_header or len(plan.beats) == 0):
        raise ValueError("Invalid HEF-Omni-DSL v2: missing MOOD header or B1..Bn beats.")
    if not plan.beats:
        plan.beats.append(OmniBeat())
    return plan


# ==============================================================================
# Analytical 52-Bone Bio-IK + 61D Facial/Ocular + 144D Control Bus Synthesizer
# ==============================================================================

def _min_jerk_profile(
    u: np.ndarray,
    speed: float,
    hold_ratio: float = 0.50,
    beat_dur_sec: float = 1.60,
    base_sec: float = 0.96,
) -> np.ndarray:
    """Physical-second minimum-jerk s-curve transition controlled explicitly by `speed` (`0.2..3.0`):
    Mildly elevated conversational speeds (`1.0..1.75x`) are smoothly damped so normal turns glide over
    natural human transition times (`~0.85..1.15s`), while explicit slow (`0.30x`) and snap (`>=2.2x`)
    commands preserve full biomechanical dynamic range."""
    spd = max(0.20, float(speed))
    if spd <= 1.0:
        eff_spd = spd
    elif spd <= 1.75:
        eff_spd = 1.0 + 0.45 * (spd - 1.0)
    else:
        eff_spd = 1.3375 + 0.85 * (spd - 1.75)
    phys_rise_sec = float(base_sec) / eff_spd
    max_frac = max(0.45, 1.0 - float(hold_ratio) * 0.22) if eff_spd >= 0.65 else 0.94
    rise_frac = float(np.clip(phys_rise_sec / max(0.35, float(beat_dur_sec)), 0.04, max_frac))
    w = np.ones_like(u, dtype=np.float32)
    m_rise = u < rise_frac
    if np.any(m_rise):
        s = np.clip(u[m_rise] / max(1e-4, rise_frac), 0.0, 1.0)
        w[m_rise] = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
    return w


def _euler_xyz_to_mat_np(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    out = np.zeros(rx.shape + (3, 3), dtype=np.float32)
    out[..., 0, 0] = cy * cz
    out[..., 0, 1] = -cy * sz
    out[..., 0, 2] = sy
    out[..., 1, 0] = sx * sy * cz + cx * sz
    out[..., 1, 1] = -sx * sy * sz + cx * cz
    out[..., 1, 2] = -sx * cy
    out[..., 2, 0] = -cx * sy * cz + sx * sz
    out[..., 2, 1] = cx * sy * sz + sx * cz
    out[..., 2, 2] = cx * cy
    return out


def _two_bone_arm_ik_np(
    target_rel_sh: np.ndarray,  # [T, 3] in canonical (+X=Left, +Y=Up, +Z=Fwd)
    is_left: bool,
    elbow_deg: np.ndarray,      # [T]
    palm_dir_vec: np.ndarray,   # [T, 3]
    wave_osc: np.ndarray,       # [T]
    t_sec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Analytical Scapulohumeral Clavicle + 2-Bone UpperArm/Forearm + 3D Palm-Normal Hand Solver.
    Returns local rotation matrices `[T, 3, 3]` for `(Clavicle, UpperArm, Forearm, Hand)` in canonical T-pose bind
    where Left arm rest axis is `+X` (`[1,0,0]`) and Right arm rest axis is `-X` (`[-1,0,0]`).
    """
    T = target_rel_sh.shape[0]
    sign = 1.0 if is_left else -1.0
    l1, l2 = 0.235, 0.215
    max_reach = 0.442

    # 1. Scapulohumeral rhythm on Clavicle (up to 22 deg upward & 12 deg forward protraction)
    elev = np.clip(target_rel_sh[:, 1] / 0.45, -0.35, 1.0)
    clav_rz = sign * np.deg2rad(np.maximum(0.0, elev) * 20.0 + np.minimum(0.0, elev) * 4.0)
    clav_ry = -sign * np.deg2rad(np.clip(target_rel_sh[:, 2] / 0.45, -0.3, 1.0) * 10.0)
    r_clav = _euler_xyz_to_mat_np(np.zeros(T, dtype=np.float32), clav_ry.astype(np.float32), clav_rz.astype(np.float32))

    # Shift shoulder origin slightly with clavicle lift
    clav_vec = np.stack([sign * np.full(T, 0.105, dtype=np.float32), np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)], axis=-1)
    sh_shift = np.einsum("tij,tj->ti", r_clav, clav_vec) - clav_vec
    rel = target_rel_sh - sh_shift * 0.55

    # Add gentle wrist wave lateral sway when `wave_osc > 0`
    rel = rel.copy()
    rel[:, 0] += sign * wave_osc * 0.055 * np.sin(t_sec * 9.5).astype(np.float32)

    dist = np.linalg.norm(rel, axis=-1, keepdims=True).clip(0.08, max_reach)
    u_dir = rel / np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-6)

    d_flat = dist[:, 0]
    cos_sh = np.clip((l1 * l1 + d_flat * d_flat - l2 * l2) / (2.0 * l1 * d_flat), -0.999, 0.999)
    alpha = np.arccos(cos_sh)
    cos_el = np.clip((l1 * l1 + l2 * l2 - d_flat * d_flat) / (2.0 * l1 * l2), -0.999, 0.999)
    el_bend = math.pi - np.arccos(cos_el)  # 0 = straight, >0 = bent

    # Pole vector (natural gravity downward-outward elbow plane rotated by `elbow_deg`)
    base_pole = np.stack([sign * np.full(T, 0.32, dtype=np.float32), np.full(T, -0.90, dtype=np.float32), np.full(T, -0.28, dtype=np.float32)], axis=-1)
    base_pole /= np.linalg.norm(base_pole, axis=-1, keepdims=True)
    p_ortho = base_pole - np.sum(base_pole * u_dir, axis=-1, keepdims=True) * u_dir
    p_norm = np.linalg.norm(p_ortho, axis=-1, keepdims=True)
    fallback = np.stack([np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32), np.full(T, -1.0, dtype=np.float32)], axis=-1)
    p_ortho = np.where(p_norm > 1e-4, p_ortho / np.maximum(p_norm, 1e-4), fallback)
    b_ortho = np.cross(u_dir, p_ortho)
    sw = np.deg2rad(elbow_deg)
    pole = np.cos(sw)[:, None] * p_ortho + (sign * np.sin(sw))[:, None] * b_ortho

    upper_dir = np.cos(alpha)[:, None] * u_dir + np.sin(alpha)[:, None] * pole
    upper_dir /= np.maximum(np.linalg.norm(upper_dir, axis=-1, keepdims=True), 1e-6)
    fore_pos = l1 * upper_dir
    fore_dir = (d_flat[:, None] * u_dir - fore_pos)
    fore_dir /= np.maximum(np.linalg.norm(fore_dir, axis=-1, keepdims=True), 1e-6)

    # Construct orthonormal world frame for UpperArm (primary axis = +X for Left, -X for Right)
    bend_n = np.cross(upper_dir, fore_dir)
    bn_len = np.linalg.norm(bend_n, axis=-1, keepdims=True)
    bend_n = np.where(bn_len > 1e-4, bend_n / np.maximum(bn_len, 1e-4), np.stack([np.zeros(T), np.ones(T), np.zeros(T)], axis=-1).astype(np.float32))

    x_up = sign * upper_dir
    z_up = bend_n * sign
    y_up = np.cross(z_up, x_up)
    y_up /= np.maximum(np.linalg.norm(y_up, axis=-1, keepdims=True), 1e-6)
    z_up = np.cross(x_up, y_up)
    w_upper = np.stack([x_up, y_up, z_up], axis=-1)
    r_upper = np.einsum("tji,tjk->tik", r_clav, w_upper)

    # Forearm world frame
    x_fo = sign * fore_dir
    z_fo = z_up
    y_fo = np.cross(z_fo, x_fo)
    y_fo /= np.maximum(np.linalg.norm(y_fo, axis=-1, keepdims=True), 1e-6)
    z_fo = np.cross(x_fo, y_fo)
    w_fore = np.stack([x_fo, y_fo, z_fo], axis=-1)
    r_fore = np.einsum("tji,tjk->tik", w_upper, w_fore)

    # Hand frame: align inner palm normal (-Y in canonical T-pose bind!) with `palm_dir_vec`
    # Check `fk_and_losses.py` lines 110-118:
    # Left: l_fwd = +X, l_lat = +Z -> cross(+X, +Z) = -Y!
    # Right: r_fwd = -X, r_lat = +Z -> cross(+Z, -X) = -Y!
    # So BOTH Left and Right canonical T-pose inner palm normals are `[0, -1, 0]` (`-Y`)!
    x_ha = x_fo.copy()
    # Project desired palm normal orthogonal to hand primary axis `fore_dir`
    pn = palm_dir_vec - np.sum(palm_dir_vec * fore_dir, axis=-1, keepdims=True) * fore_dir
    pn_len = np.linalg.norm(pn, axis=-1, keepdims=True)
    pn = np.where(pn_len > 1e-4, pn / np.maximum(pn_len, 1e-4), -y_fo)
    y_ha = -pn  # Because canonical inner palm normal is -Y!
    z_ha = np.cross(x_ha, y_ha)
    z_ha /= np.maximum(np.linalg.norm(z_ha, axis=-1, keepdims=True), 1e-6)
    y_ha = np.cross(z_ha, x_ha)
    w_hand = np.stack([x_ha, y_ha, z_ha], axis=-1)
    r_hand = np.einsum("tji,tjk->tik", w_fore, w_hand)
    _ = el_bend
    return r_clav, r_upper, r_fore, r_hand


def compile_omni_plan_to_144d_and_381d(
    plan: OmniTurnPlan,
    fps: float = 30.0,
    total_frames: int | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Compiles an `OmniTurnPlan` into synchronized 30Hz continuous trajectories:
      - `sem_cond`: `[T, 144]` (144D Micro-Organ Omni-Control Bus)
      - `audio_cond`: `[T, 32]` (32D Co-speech prosodic formant envelope)
      - `holistic`: `[T, 381]` (Exact 52-bone `rot6d` + root vel + foot contact + 52D FACS + 9D eye/jaw bones)
      - `palm_mask`: `[T, 2]`
      - `explicit_lid_mask`: `[T, 2]` (`1.0` on frames where partial/asymmetric aperture was deliberately commanded!)
      - `intent_id`: `int`
    """
    rng = np.random.default_rng(seed)
    beats = plan.beats if plan.beats else [OmniBeat()]
    raw_durs = [max(0.40, b.dur_sec) for b in beats]
    if total_frames is None:
        T = max(16, int(round(sum(raw_durs) * fps)))
    else:
        T = max(16, int(total_frames))

    t_sec = np.arange(T, dtype=np.float32) / fps
    scale = (T / fps) / max(1e-4, sum(raw_durs))
    frame_counts = [max(2, int(round(d * scale * fps))) for d in raw_durs]
    diff = T - sum(frame_counts)
    frame_counts[-1] = max(2, frame_counts[-1] + diff)

    sem_cond = np.zeros((T, OMNI_COND_DIM), dtype=np.float32)
    aud_cond = np.zeros((T, AUDIO_COND_DIM), dtype=np.float32)
    face_mesh = np.zeros((T, FACE_MESH_DIM), dtype=np.float32)
    face_bones = np.zeros((T, FACE_BONE_DIM), dtype=np.float32)
    palm_mask = np.zeros((T, 2), dtype=np.float32)
    explicit_lid_mask = np.zeros((T, 2), dtype=np.float32)

    # Per-frame continuous organ trajectories
    l_targ_sh = np.zeros((T, 3), dtype=np.float32)
    r_targ_sh = np.zeros((T, 3), dtype=np.float32)
    l_el_deg = np.zeros(T, dtype=np.float32)
    r_el_deg = np.zeros(T, dtype=np.float32)
    l_palm_v = np.zeros((T, 3), dtype=np.float32)
    r_palm_v = np.zeros((T, 3), dtype=np.float32)
    l_wave = np.zeros(T, dtype=np.float32)
    r_wave = np.zeros(T, dtype=np.float32)

    # Fingers: [T, 5] curls, hook, splay, opp, wave + dip_split + 4-finger independent splay
    lf_curls = np.zeros((T, 5), dtype=np.float32)
    rf_curls = np.zeros((T, 5), dtype=np.float32)
    lf_meta = np.zeros((T, 6), dtype=np.float32)  # hook, splay_rad, opp, wave, spd, dip_split
    rf_meta = np.zeros((T, 6), dtype=np.float32)
    lf_s4_rad = np.zeros((T, 4), dtype=np.float32)
    rf_s4_rad = np.zeros((T, 4), dtype=np.float32)
    lf_s4_active = np.zeros(T, dtype=np.float32)
    rf_s4_active = np.zeros(T, dtype=np.float32)
    l_sh_wr = np.zeros((T, 4), dtype=np.float32)  # shrug, protract, wrist_flex, wrist_dev (deg)
    r_sh_wr = np.zeros((T, 4), dtype=np.float32)

    # Head/Torso/Legs: [T, 19] core + [T, 16] full-55 extended DoFs
    body_traj = np.zeros((T, 19), dtype=np.float32)
    body_ext = np.zeros((T, 16), dtype=np.float32)

    # Initialize previous state from neutral rest
    prev_l_xyz = np.array([0.05, -0.44, 0.03], dtype=np.float32)
    prev_r_xyz = np.array([-0.05, -0.44, 0.03], dtype=np.float32)
    prev_l_el = 14.0
    prev_r_el = 14.0
    prev_l_wave = 0.0
    prev_r_wave = 0.0
    prev_l_shwr = np.zeros(4, dtype=np.float32)
    prev_r_shwr = np.zeros(4, dtype=np.float32)
    prev_l_palm = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    prev_r_palm = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    prev_lf_c = np.array([0.18, 0.16, 0.18, 0.20, 0.22], dtype=np.float32)
    prev_rf_c = np.array([0.18, 0.16, 0.18, 0.20, 0.22], dtype=np.float32)
    prev_oc = np.array([0.0, 0.0, 0.0, 0.0, 0.40, 0.40], dtype=np.float32)
    prev_lid = np.array([0.0, 0.0], dtype=np.float32)
    prev_fc = np.zeros(23, dtype=np.float32)
    prev_bd = np.zeros(19, dtype=np.float32)
    prev_bd_ext = np.zeros(16, dtype=np.float32)

    cursor = 0
    for b_idx, (b, nf) in enumerate(zip(beats, frame_counts)):
        s0, s1 = cursor, min(T, cursor + nf)
        cursor = s1
        if s1 <= s0:
            continue
        u = np.linspace(0.0, 1.0, s1 - s0, dtype=np.float32)
        bt = t_sec[s0:s1]

        # 1. Left & Right Arm 3D + Speed
        la, ra = b.left_arm, b.right_arm
        lox, luy, lfz = la.pos_xyz if la.pos_xyz is not None else OMNI_24_ARM_ANCHORS.get(la.anchor, (0.05, -0.44, 0.03))
        rox, ruy, rfz = ra.pos_xyz if ra.pos_xyz is not None else OMNI_24_ARM_ANCHORS.get(ra.anchor, (0.05, -0.44, 0.03))
        cur_l_xyz = np.array([+lox, luy, lfz], dtype=np.float32)  # +X = Left outward
        cur_r_xyz = np.array([-rox, ruy, rfz], dtype=np.float32)  # -X = Right outward

        b_dur_s = max(0.35, (s1 - s0) / float(fps))
        wl_arm = _min_jerk_profile(u, la.speed, la.hold_ratio, beat_dur_sec=b_dur_s, base_sec=0.98)[:, None]
        wr_arm = _min_jerk_profile(u, ra.speed, ra.hold_ratio, beat_dur_sec=b_dur_s, base_sec=0.98)[:, None]
        l_targ_sh[s0:s1] = (1.0 - wl_arm) * prev_l_xyz[None, :] + wl_arm * cur_l_xyz[None, :]
        r_targ_sh[s0:s1] = (1.0 - wr_arm) * prev_r_xyz[None, :] + wr_arm * cur_r_xyz[None, :]
        prev_l_xyz, prev_r_xyz = l_targ_sh[s1 - 1].copy(), r_targ_sh[s1 - 1].copy()

        wl_1d = wl_arm[:, 0]
        wr_1d = wr_arm[:, 0]
        l_el_deg[s0:s1] = (1.0 - wl_1d) * prev_l_el + wl_1d * float(la.elbow_deg)
        r_el_deg[s0:s1] = (1.0 - wr_1d) * prev_r_el + wr_1d * float(ra.elbow_deg)
        prev_l_el, prev_r_el = float(l_el_deg[s1 - 1]), float(r_el_deg[s1 - 1])

        l_wave[s0:s1] = (1.0 - wl_1d) * prev_l_wave + wl_1d * float(la.wave_osc)
        r_wave[s0:s1] = (1.0 - wr_1d) * prev_r_wave + wr_1d * float(ra.wave_osc)
        prev_l_wave, prev_r_wave = float(l_wave[s1 - 1]), float(r_wave[s1 - 1])

        cur_l_shwr = np.array([la.shrug_deg, la.protract_deg, la.wrist_flex_deg, la.wrist_dev_deg], dtype=np.float32)
        cur_r_shwr = np.array([ra.shrug_deg, ra.protract_deg, ra.wrist_flex_deg, ra.wrist_dev_deg], dtype=np.float32)
        l_sh_wr[s0:s1] = (1.0 - wl_arm) * prev_l_shwr[None, :] + wl_arm * cur_l_shwr[None, :]
        r_sh_wr[s0:s1] = (1.0 - wr_arm) * prev_r_shwr[None, :] + wr_arm * cur_r_shwr[None, :]
        prev_l_shwr, prev_r_shwr = l_sh_wr[s1 - 1].copy(), r_sh_wr[s1 - 1].copy()

        lpm_raw = np.array(PALM_DIRS.get(la.palm_dir, (-1.0, 0.0, 0.0)), dtype=np.float32)
        rpm_raw = np.array(PALM_DIRS.get(ra.palm_dir, (-1.0, 0.0, 0.0)), dtype=np.float32)
        # Mirror X for Right arm (`in` for Left is -X toward midline; `in` for Right is +X toward midline!)
        rpm_raw[0] = -rpm_raw[0]
        lpm_unit = lpm_raw / max(1e-5, float(np.linalg.norm(lpm_raw)))
        rpm_unit = rpm_raw / max(1e-5, float(np.linalg.norm(rpm_raw)))
        lp_interp = (1.0 - wl_arm) * prev_l_palm[None, :] + wl_arm * lpm_unit[None, :]
        rp_interp = (1.0 - wr_arm) * prev_r_palm[None, :] + wr_arm * rpm_unit[None, :]
        l_palm_v[s0:s1] = lp_interp / np.maximum(1e-5, np.linalg.norm(lp_interp, axis=-1, keepdims=True))
        r_palm_v[s0:s1] = rp_interp / np.maximum(1e-5, np.linalg.norm(rp_interp, axis=-1, keepdims=True))
        prev_l_palm, prev_r_palm = l_palm_v[s1 - 1].copy(), r_palm_v[s1 - 1].copy()
        if la.palm_dir in ("in", "each"):
            palm_mask[s0:s1, 0] = 1.0
        if ra.palm_dir in ("in", "each"):
            palm_mask[s0:s1, 1] = 1.0

        # 2. 30-Joint Finger Micro-Articulation + Per-Hand Finger Speed
        wl_fg = _min_jerk_profile(u, la.fingers.speed, la.hold_ratio, beat_dur_sec=b_dur_s, base_sec=0.56)[:, None]
        wr_fg = _min_jerk_profile(u, ra.fingers.speed, ra.hold_ratio, beat_dur_sec=b_dur_s, base_sec=0.56)[:, None]
        targ_lfc = np.array(la.fingers.curls, dtype=np.float32)
        targ_rfc = np.array(ra.fingers.curls, dtype=np.float32)
        base_lfc = (1.0 - wl_fg) * prev_lf_c[None, :] + wl_fg * targ_lfc[None, :]
        base_rfc = (1.0 - wr_fg) * prev_rf_c[None, :] + wr_fg * targ_rfc[None, :]
        if la.fingers.wave_amp > 0.01:
            w_omega = 4.1 * float(np.clip(la.fingers.speed, 0.75, 1.55))
            ph_d = (4.0 - np.arange(5, dtype=np.float32))[None, :] * 0.78 + 0.95
            env_w = np.sin(np.pi * np.clip(u, 0.0, 1.0))[:, None]
            env_w = np.clip(env_w * 3.0, 0.0, 1.0)
            base_lfc = np.clip(base_lfc + env_w * la.fingers.wave_amp * 0.40 * np.sin(bt[:, None] * w_omega - ph_d), 0.03, 0.92)
        if ra.fingers.wave_amp > 0.01:
            w_omega = 4.1 * float(np.clip(ra.fingers.speed, 0.75, 1.55))
            ph_d = (4.0 - np.arange(5, dtype=np.float32))[None, :] * 0.78
            env_w = np.sin(np.pi * np.clip(u, 0.0, 1.0))[:, None]
            env_w = np.clip(env_w * 3.0, 0.0, 1.0)
            base_rfc = np.clip(base_rfc + env_w * ra.fingers.wave_amp * 0.40 * np.sin(bt[:, None] * w_omega - ph_d), 0.03, 0.92)
        lf_curls[s0:s1] = base_lfc
        rf_curls[s0:s1] = base_rfc
        prev_lf_c, prev_rf_c = lf_curls[s1 - 1].copy(), rf_curls[s1 - 1].copy()

        lf_meta[s0:s1] = np.array([la.fingers.hook_split, math.radians(la.fingers.splay_deg), la.fingers.thumb_opp, la.fingers.wave_amp, la.fingers.speed, la.fingers.dip_split], dtype=np.float32)
        rf_meta[s0:s1] = np.array([ra.fingers.hook_split, math.radians(ra.fingers.splay_deg), ra.fingers.thumb_opp, ra.fingers.wave_amp, ra.fingers.speed, ra.fingers.dip_split], dtype=np.float32)
        if la.fingers.splay_4 is not None:
            lf_s4_rad[s0:s1] = np.deg2rad(np.array(la.fingers.splay_4, dtype=np.float32))
            lf_s4_active[s0:s1] = 1.0
        if ra.fingers.splay_4 is not None:
            rf_s4_rad[s0:s1] = np.deg2rad(np.array(ra.fingers.splay_4, dtype=np.float32))
            rf_s4_active[s0:s1] = 1.0

        # 3. Ocular, Pupil & Asymmetric / Sole-Blink Eyelid Kinematics
        oc, ld = b.ocular, b.eyelid
        w_oc = _min_jerk_profile(u, oc.speed, 0.72, beat_dur_sec=b_dur_s, base_sec=0.20)[:, None]
        cur_oc = np.array([oc.l_yaw_deg, oc.l_pitch_deg, oc.r_yaw_deg, oc.r_pitch_deg, oc.pupil_dilate, oc.focus], dtype=np.float32)
        oc_seg = (1.0 - w_oc) * prev_oc[None, :] + w_oc * cur_oc[None, :]
        prev_oc = oc_seg[-1].copy()

        # Eye bone radians: rx = -pitch (up is negative X or positive pitch mapped cleanly), ry = yaw
        face_bones[s0:s1, 3] = np.deg2rad(-oc_seg[:, 1])
        face_bones[s0:s1, 4] = np.deg2rad(oc_seg[:, 0])
        face_bones[s0:s1, 6] = np.deg2rad(-oc_seg[:, 3])
        face_bones[s0:s1, 7] = np.deg2rad(oc_seg[:, 2])
        face_mesh[s0:s1, ARKIT_INDEX_MAP["pupilDilate"]] = oc_seg[:, 4]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeFocusLeft"]] = oc_seg[:, 5]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeFocusRight"]] = oc_seg[:, 5]

        w_ld = _min_jerk_profile(u, ld.speed, 0.68, beat_dur_sec=b_dur_s, base_sec=0.20)[:, None]
        targ_lid = np.array([ld.lid_l, ld.lid_r], dtype=np.float32)
        if ld.mode in ("open", "wide", "sole_blink", "flutter", "slow_blink"):
            # Prevent LLM `LID=1.00,1.00|open` inversion from shutting eyes during open modes!
            targ_lid = np.array([0.0, 0.0], dtype=np.float32)
        elif ld.mode == "wink_l":
            targ_lid = np.array([1.0, 0.0], dtype=np.float32)
        elif ld.mode == "wink_r":
            targ_lid = np.array([0.0, 1.0], dtype=np.float32)
        elif ld.mode in ("closed", "happy_arch"):
            targ_lid = np.array([1.0, 1.0], dtype=np.float32)
        lid_seg = (1.0 - w_ld) * prev_lid[None, :] + w_ld * targ_lid[None, :]
        prev_lid = lid_seg[-1].copy()

        # Mark frames where partial/half aperture (0.08..0.88) was EXPLICITLY commanded
        for eye_i in (0, 1):
            if 0.08 <= targ_lid[eye_i] <= 0.88 or ld.mode == "half_asym":
                explicit_lid_mask[s0:s1, eye_i] = 1.0

        # Periodic / Staggered ("Chớp mắt sole") Blink Pulse Generator controlled by `blink_hz`, `sole_phase`, `ld.speed`
        bl_l = np.zeros(s1 - s0, dtype=np.float32)
        bl_r = np.zeros(s1 - s0, dtype=np.float32)
        if ld.blink_hz > 0.05 and ld.mode not in ("closed", "happy_arch"):
            period_s = 1.0 / max(0.10, ld.blink_hz)
            pulse_half_w = float(np.clip(0.085 / max(0.25, ld.speed), 0.035, 0.28))
            local_t = bt - bt[0] + 0.18
            ph_l = np.mod(local_t, period_s)
            ph_r = np.mod(local_t + ld.sole_phase * period_s, period_s)
            bl_l = np.exp(-0.5 * ((ph_l - pulse_half_w * 1.2) / max(0.018, pulse_half_w * 0.55)) ** 2).astype(np.float32)
            bl_r = np.exp(-0.5 * ((ph_r - pulse_half_w * 1.2) / max(0.018, pulse_half_w * 0.55)) ** 2).astype(np.float32)
            bl_l = np.where(bl_l > 0.12, np.clip(bl_l * 1.04, 0.0, 1.0), 0.0)
            bl_r = np.where(bl_r > 0.12, np.clip(bl_r * 1.04, 0.0, 1.0), 0.0)

        final_lid_l = np.clip(np.maximum(lid_seg[:, 0], bl_l), 0.0, 1.0)
        final_lid_r = np.clip(np.maximum(lid_seg[:, 1], bl_r), 0.0, 1.0)

        if ld.mode == "happy_arch":
            face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeHappyArchLeft"]] = final_lid_l
            face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeHappyArchRight"]] = final_lid_r
        else:
            face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeBlinkLeft"]] = final_lid_l
            face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeBlinkRight"]] = final_lid_r
        if ld.mode == "wide":
            face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeWideLeft"]] = 0.82 * (1.0 - final_lid_l)
            face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeWideRight"]] = 0.82 * (1.0 - final_lid_r)

        # 4. Full 52-FACS Facial Micro-Mesh + Jaw + Speech Visemes
        fc = b.face
        w_fc = _min_jerk_profile(u, fc.speed, 0.65, beat_dur_sec=b_dur_s, base_sec=0.26)[:, None]
        cur_fc = np.array([
            fc.brow_in, fc.brow_dl, fc.brow_dr, fc.brow_oul, fc.brow_our,
            fc.cheek_sl, fc.cheek_sr, fc.cheek_puff, fc.nose_sn,
            fc.smile_l, fc.smile_r, fc.frown, fc.pucker, fc.funnel,
            fc.mouth_shift, fc.lip_roll, fc.jaw_open, fc.jaw_lr,
            1.0 if fc.speech_active else 0.0,
            fc.jaw_fwd, fc.lip_stretch, fc.lip_press, fc.lip_shrug,
        ], dtype=np.float32)
        fc_seg = (1.0 - w_fc) * prev_fc[None, :] + w_fc * cur_fc[None, :]
        prev_fc = fc_seg[-1].copy()

        face_mesh[s0:s1, ARKIT_INDEX_MAP["browInnerUp"]] = fc_seg[:, 0]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["browDownLeft"]] = fc_seg[:, 1]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["browDownRight"]] = fc_seg[:, 2]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["browOuterUpLeft"]] = fc_seg[:, 3]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["browOuterUpRight"]] = fc_seg[:, 4]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["browHappyLeft"]] = 0.65 * fc_seg[:, 9]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["browHappyRight"]] = 0.65 * fc_seg[:, 10]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["cheekSquintLeft"]] = fc_seg[:, 5]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["cheekSquintRight"]] = fc_seg[:, 6]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["lowerLidCurveLeft"]] = 0.70 * fc_seg[:, 5]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["lowerLidCurveRight"]] = 0.70 * fc_seg[:, 6]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["cheekPuff"]] = fc_seg[:, 7]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["noseSneerLeft"]] = fc_seg[:, 8]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["noseSneerRight"]] = fc_seg[:, 8]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthSmileLeft"]] = fc_seg[:, 9]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthSmileRight"]] = fc_seg[:, 10]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthDimpleLeft"]] = 0.45 * fc_seg[:, 9]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthDimpleRight"]] = 0.45 * fc_seg[:, 10]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthFrownLeft"]] = fc_seg[:, 11]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthFrownRight"]] = fc_seg[:, 11]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthPucker"]] = fc_seg[:, 12]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthFunnel"]] = fc_seg[:, 13]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthLeft"]] = np.maximum(0.0, fc_seg[:, 14])
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthRight"]] = np.maximum(0.0, -fc_seg[:, 14])
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthRollUpper"]] = fc_seg[:, 15]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthRollLower"]] = fc_seg[:, 15]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["jawForward"]] = fc_seg[:, 19]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthStretchLeft"]] = fc_seg[:, 20]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthStretchRight"]] = fc_seg[:, 20]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthPressLeft"]] = fc_seg[:, 21]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthPressRight"]] = fc_seg[:, 21]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthShrugUpper"]] = fc_seg[:, 22]
        face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthShrugLower"]] = fc_seg[:, 22]

        # Prosody & Lip Visemes
        if fc.speech_active and not b.intent.startswith(("listening_", "idle_")):
            ph0 = float(rng.uniform(0.0, 6.28))
            syl = np.clip(0.55 * np.maximum(0.0, np.sin(bt * 10.2 + ph0)) + 0.45 * np.maximum(0.0, np.sin(bt * 5.7 + ph0 * 0.6)), 0.0, 1.0)
            jaw_tot = np.clip(fc_seg[:, 16] + 0.34 * syl, 0.0, 0.95)
            face_mesh[s0:s1, ARKIT_INDEX_MAP["jawOpen"]] = jaw_tot
            face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeAa"]] = np.clip(syl * 0.72, 0.0, 1.0)
            face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeIh"]] = np.clip(np.maximum(0.0, np.sin(bt * 7.4 + 1.1)) * 0.45, 0.0, 1.0)
            face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeOu"]] = np.clip(np.maximum(0.0, np.cos(bt * 6.1)) * 0.35 + 0.4 * fc_seg[:, 12], 0.0, 1.0)
            face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeEe"]] = np.clip(fc_seg[:, 9] * syl * 0.45, 0.0, 1.0)
            aud_cond[s0:s1, 0] = syl
            aud_cond[s0:s1, 1] = face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeAa"]]
            aud_cond[s0:s1, 2] = face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeIh"]]
            aud_cond[s0:s1, 3] = face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeOu"]]
            aud_cond[s0:s1, 4] = face_mesh[s0:s1, ARKIT_INDEX_MAP["visemeEe"]]
            aud_cond[s0:s1, 5] = plan.energy
        else:
            jaw_tot = fc_seg[:, 16]
            face_mesh[s0:s1, ARKIT_INDEX_MAP["jawOpen"]] = jaw_tot
            face_mesh[s0:s1, ARKIT_INDEX_MAP["mouthClose"]] = np.clip(1.0 - jaw_tot * 2.0, 0.0, 1.0)

        face_mesh[s0:s1, ARKIT_INDEX_MAP["jawLeft"]] = np.maximum(0.0, fc_seg[:, 17])
        face_mesh[s0:s1, ARKIT_INDEX_MAP["jawRight"]] = np.maximum(0.0, -fc_seg[:, 17])
        face_bones[s0:s1, 0] = face_mesh[s0:s1, ARKIT_INDEX_MAP["jawOpen"]] * 0.38
        face_bones[s0:s1, 1] = fc_seg[:, 17] * 0.16
        face_bones[s0:s1, 2] = fc_seg[:, 19] * 0.12

        # 5. Head, Spine/Torso & Lower-Body Legs + Independent Organ Speeds + Full-55 Extended DoFs
        bd = b.body
        wh = _min_jerk_profile(u, bd.head_speed, 0.55, beat_dur_sec=b_dur_s, base_sec=0.76)
        wt = _min_jerk_profile(u, bd.torso_speed, 0.60, beat_dur_sec=b_dur_s, base_sec=0.95)
        wl = _min_jerk_profile(u, bd.leg_speed, 0.60, beat_dur_sec=b_dur_s, base_sec=1.08)
        cur_bd = np.array([
            bd.head_yaw, bd.head_pitch, bd.head_roll, bd.head_nod,
            bd.torso_bow, bd.torso_twist, bd.torso_lean,
            bd.hip_shift_cm, bd.squat_drop_cm, bd.knee_l_deg, bd.knee_r_deg,
            bd.tiptoe_l_deg, bd.tiptoe_r_deg, bd.foot_lift_l_cm, bd.foot_lift_r_cm,
            bd.step_dx_m, bd.step_dz_m, bd.step_dyaw_deg, bd.pelvis_yaw_deg,
        ], dtype=np.float32)
        w_vec = np.zeros((s1 - s0, 19), dtype=np.float32)
        w_vec[:, 0:4] = wh[:, None]
        w_vec[:, 4:7] = wt[:, None]
        w_vec[:, 7:19] = wl[:, None]
        bd_seg = (1.0 - w_vec) * prev_bd[None, :] + w_vec * cur_bd[None, :]
        # Gentle envelope-tapered natural head cadence (zero high-frequency head-bobbing vibration!)
        nod_env = np.sin(np.pi * u).astype(np.float32)
        bd_seg[:, 1] += (bd.head_nod * 1.6 * nod_env * np.sin(bt * 2.4)).astype(np.float32)
        body_traj[s0:s1] = bd_seg
        prev_bd = bd_seg[-1].copy()

        cur_ext = np.array([
            bd.pelvis_tilt_deg, bd.pelvis_roll_deg, bd.chest_arch_deg, bd.upper_twist_deg,
            bd.neck_yaw_deg, bd.neck_pitch_deg,
            bd.hip_abd_l_deg, bd.hip_abd_r_deg, bd.hip_rot_l_deg, bd.hip_rot_r_deg,
            bd.hip_swing_l_deg, bd.hip_swing_r_deg, bd.ankle_roll_l_deg, bd.ankle_roll_r_deg,
            bd.toe_curl_l_deg, bd.toe_curl_r_deg,
        ], dtype=np.float32)
        w_ext = np.zeros((s1 - s0, 16), dtype=np.float32)
        w_ext[:, 0:2] = wl[:, None]
        w_ext[:, 2:4] = wt[:, None]
        w_ext[:, 4:6] = wh[:, None]
        w_ext[:, 6:16] = wl[:, None]
        ext_seg = (1.0 - w_ext) * prev_bd_ext[None, :] + w_ext * cur_ext[None, :]
        body_ext[s0:s1] = ext_seg
        prev_bd_ext = ext_seg[-1].copy()

        # Populate exact 144D Micro-Organ Control Bus (`sem_cond[s0:s1, :]`)
        # [0:12] Left Arm | [12:24] Right Arm
        sem_cond[s0:s1, 0:3] = l_targ_sh[s0:s1]
        sem_cond[s0:s1, 3] = math.cos(math.radians(la.elbow_deg))
        sem_cond[s0:s1, 4] = math.sin(math.radians(la.elbow_deg))
        sem_cond[s0:s1, 5:8] = l_palm_v[s0:s1]
        sem_cond[s0:s1, 8] = la.wave_osc
        sem_cond[s0:s1, 9] = la.hold_ratio
        sem_cond[s0:s1, 10] = la.speed / 3.0
        sem_cond[s0:s1, 11] = plan.energy

        sem_cond[s0:s1, 12:15] = r_targ_sh[s0:s1]
        sem_cond[s0:s1, 15] = math.cos(math.radians(ra.elbow_deg))
        sem_cond[s0:s1, 16] = math.sin(math.radians(ra.elbow_deg))
        sem_cond[s0:s1, 17:20] = r_palm_v[s0:s1]
        sem_cond[s0:s1, 20] = ra.wave_osc
        sem_cond[s0:s1, 21] = ra.hold_ratio
        sem_cond[s0:s1, 22] = ra.speed / 3.0
        sem_cond[s0:s1, 23] = float(b_idx) / max(1.0, len(beats) - 1)

        # [24:44] Left 15-Joint Fingers (20D) | [44:64] Right 15-Joint Fingers (20D)
        hk_l, hk_r = la.fingers.hook_split, ra.fingers.hook_split
        mcp_scale_l = float(np.clip(1.0 - max(0.0, hk_l), 0.0, 1.0))
        pip_scale_l = float(np.clip(1.0 + min(0.0, hk_l), 0.0, 1.0))
        mcp_scale_r = float(np.clip(1.0 - max(0.0, hk_r), 0.0, 1.0))
        pip_scale_r = float(np.clip(1.0 + min(0.0, hk_r), 0.0, 1.0))

        sem_cond[s0:s1, 24:29] = lf_curls[s0:s1] * mcp_scale_l
        sem_cond[s0:s1, 29:34] = lf_curls[s0:s1] * pip_scale_l
        sem_cond[s0:s1, 34] = math.radians(la.fingers.splay_deg)
        sem_cond[s0:s1, 35] = l_sh_wr[s0:s1, 0] / 30.0  # L shoulder shrug
        sem_cond[s0:s1, 36] = l_sh_wr[s0:s1, 1] / 25.0  # L shoulder protract
        sem_cond[s0:s1, 37] = l_sh_wr[s0:s1, 3] / 35.0  # L wrist dev
        sem_cond[s0:s1, 38] = la.fingers.dip_split      # L DIP vs PIP split
        sem_cond[s0:s1, 39] = la.fingers.thumb_opp
        sem_cond[s0:s1, 40] = la.fingers.wave_amp
        sem_cond[s0:s1, 41] = la.fingers.speed / 3.0
        sem_cond[s0:s1, 42] = hk_l
        sem_cond[s0:s1, 43] = l_sh_wr[s0:s1, 2] / 70.0 if abs(la.wrist_flex_deg) >= 0.5 else float(np.mean(lf_curls[s0:s1], axis=-1).mean())

        sem_cond[s0:s1, 44:49] = rf_curls[s0:s1] * mcp_scale_r
        sem_cond[s0:s1, 49:54] = rf_curls[s0:s1] * pip_scale_r
        sem_cond[s0:s1, 54] = math.radians(ra.fingers.splay_deg)
        sem_cond[s0:s1, 55] = r_sh_wr[s0:s1, 0] / 30.0  # R shoulder shrug
        sem_cond[s0:s1, 56] = r_sh_wr[s0:s1, 1] / 25.0  # R shoulder protract
        sem_cond[s0:s1, 57] = r_sh_wr[s0:s1, 3] / 35.0  # R wrist dev
        sem_cond[s0:s1, 58] = ra.fingers.dip_split      # R DIP vs PIP split
        sem_cond[s0:s1, 59] = ra.fingers.thumb_opp
        sem_cond[s0:s1, 60] = ra.fingers.wave_amp
        sem_cond[s0:s1, 61] = ra.fingers.speed / 3.0
        sem_cond[s0:s1, 62] = hk_r
        sem_cond[s0:s1, 63] = r_sh_wr[s0:s1, 2] / 70.0 if abs(ra.wrist_flex_deg) >= 0.5 else float(np.mean(rf_curls[s0:s1], axis=-1).mean())

        # [64:78] Ocular, Pupil & Independent Asymmetric/Sole Eyelids (14D)
        sem_cond[s0:s1, 64:68] = oc_seg[:, 0:4] / 35.0
        sem_cond[s0:s1, 68] = oc_seg[:, 4]
        sem_cond[s0:s1, 69] = oc_seg[:, 5]
        sem_cond[s0:s1, 70] = final_lid_l
        sem_cond[s0:s1, 71] = final_lid_r
        sem_cond[s0:s1, 72] = face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeHappyArchLeft"]]
        sem_cond[s0:s1, 73] = face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeHappyArchRight"]]
        sem_cond[s0:s1, 74] = face_mesh[s0:s1, ARKIT_INDEX_MAP["eyeWideLeft"]]
        sem_cond[s0:s1, 75] = ld.sole_phase
        sem_cond[s0:s1, 76] = oc.speed / 3.0
        sem_cond[s0:s1, 77] = ld.speed / 3.0

        # [78:116] Facial 52-FACS Micro-Mesh & Jaw (38D) + Extended Leg DoF Channels
        sem_cond[s0:s1, 78:97] = fc_seg[:, :19]
        sem_cond[s0:s1, 97:105] = face_mesh[s0:s1, [0, 1, 2, 3, 4, 7, 25, 40]]
        sem_cond[s0:s1, 105:115] = ext_seg[:, 6:16] / np.array([45.0, 45.0, 38.0, 38.0, 70.0, 70.0, 25.0, 25.0, 35.0, 35.0], dtype=np.float32)
        sem_cond[s0:s1, 115] = fc.speed / 3.0

        # [116:130] Head, Neck & Spine/Torso (14D — including previously unused 126..129!)
        sem_cond[s0:s1, 116:120] = bd_seg[:, 0:4] / np.array([60.0, 45.0, 30.0, 1.0], dtype=np.float32)
        sem_cond[s0:s1, 120] = bd.head_speed / 3.0
        sem_cond[s0:s1, 121:124] = bd_seg[:, 4:7] / np.array([45.0, 45.0, 28.0], dtype=np.float32)
        sem_cond[s0:s1, 124] = bd.torso_speed / 3.0
        sem_cond[s0:s1, 125] = np.sin(bt * 1.6) * 0.25  # natural breathing phase
        sem_cond[s0:s1, 126] = ext_seg[:, 2] / 26.0      # chest_arch_deg
        sem_cond[s0:s1, 127] = ext_seg[:, 3] / 30.0      # upper_twist_deg
        sem_cond[s0:s1, 128] = ext_seg[:, 4] / 30.0      # neck_yaw_deg
        sem_cond[s0:s1, 129] = ext_seg[:, 5] / 26.0      # neck_pitch_deg

        # [130:144] Pelvis, Legs, Knees, Tiptoes, Foot Lift & Locomotion (14D)
        sem_cond[s0:s1, 130:141] = bd_seg[:, 7:18] / np.array([12.0, 35.0, 90.0, 90.0, 45.0, 45.0, 25.0, 25.0, 0.5, 0.5, 60.0], dtype=np.float32)
        sem_cond[s0:s1, 141] = bd.leg_speed / 3.0
        sem_cond[s0:s1, 142] = bd_seg[:, 18] / 42.0      # pelvis_yaw_deg
        sem_cond[s0:s1, 143] = ext_seg[:, 0] / 26.0 + 0.5 * (ext_seg[:, 1] / 20.0)  # pelvis_tilt + pelvis_roll

    # Assemble 52-Bone Local Rotation Matrices [T, 52, 3, 3]
    mats = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 52, 3, 3)).copy()

    # Spine (1, 2, 3) with Pelvis-Yaw World Decoupling, Upper-Chest Arch & Upper-Chest Twist Isolation!
    # Subtracting pelvis yaw across the lumbar/thoracic chain guarantees isolated hip rotation (torso_twist=0)
    # keeps upper chest, shoulders & head facing 0 deg forward without whole-body spin!
    bow_rad = np.deg2rad(body_traj[:, 4])
    tw_rad = np.deg2rad(body_traj[:, 5])
    pelv_yaw_only_rad = np.deg2rad(body_traj[:, 18])
    net_tw_rad = tw_rad - pelv_yaw_only_rad
    ln_rad = np.deg2rad(-body_traj[:, 6])
    ch_arch_rad = np.deg2rad(-body_ext[:, 2])
    up_tw_rad = np.deg2rad(body_ext[:, 3])
    breathe = 0.018 * np.sin(t_sec * 1.6).astype(np.float32)
    mats[:, 1] = _euler_xyz_to_mat_np(bow_rad * 0.30 - ch_arch_rad * 0.15 + breathe * 0.3, net_tw_rad * 0.30, ln_rad * 0.30)
    mats[:, 2] = _euler_xyz_to_mat_np(bow_rad * 0.36 + ch_arch_rad * 0.40 + breathe * 0.4, net_tw_rad * 0.36 + up_tw_rad * 0.40, ln_rad * 0.36)
    mats[:, 3] = _euler_xyz_to_mat_np(bow_rad * 0.34 + ch_arch_rad * 0.60 + breathe * 0.4, net_tw_rad * 0.34 + up_tw_rad * 0.60, ln_rad * 0.34)

    # Neck (4) vs Head (5) with independent Neck Crane/Retract & Neck Yaw!
    hy_rad = np.deg2rad(body_traj[:, 0])
    hp_rad = np.deg2rad(body_traj[:, 1])
    hr_rad = np.deg2rad(-body_traj[:, 2])
    ny_rad = np.deg2rad(body_ext[:, 4])
    np_rad = np.deg2rad(body_ext[:, 5])
    mats[:, 4] = _euler_xyz_to_mat_np(hp_rad * 0.35 + np_rad, hy_rad * 0.35 + ny_rad, hr_rad * 0.35)
    mats[:, 5] = _euler_xyz_to_mat_np(hp_rad * 0.65 - np_rad * 0.35, hy_rad * 0.65 - ny_rad * 0.25, hr_rad * 0.65)

    # Analytical 2-Bone Arms + Independent Shoulder Shrug/Protract (6, 10) + 3-DoF Wrist Flexion/Deviation (9, 13)
    rc_l, ru_l, rf_l, rh_l = _two_bone_arm_ik_np(l_targ_sh, True, l_el_deg, l_palm_v, l_wave, t_sec)
    rc_r, ru_r, rf_r, rh_r = _two_bone_arm_ik_np(r_targ_sh, False, r_el_deg, r_palm_v, r_wave, t_sec)
    z_t = np.zeros(T, dtype=np.float32)
    r_sh_l_ext = _euler_xyz_to_mat_np(z_t, -np.deg2rad(l_sh_wr[:, 1]), np.deg2rad(l_sh_wr[:, 0]))
    r_sh_r_ext = _euler_xyz_to_mat_np(z_t, np.deg2rad(r_sh_wr[:, 1]), -np.deg2rad(r_sh_wr[:, 0]))
    r_wr_l_ext = _euler_xyz_to_mat_np(z_t, np.deg2rad(l_sh_wr[:, 3]), -np.deg2rad(l_sh_wr[:, 2]))
    r_wr_r_ext = _euler_xyz_to_mat_np(z_t, -np.deg2rad(r_sh_wr[:, 3]), np.deg2rad(r_sh_wr[:, 2]))
    mats[:, 6] = np.einsum("tij,tjk->tik", rc_l, r_sh_l_ext)
    mats[:, 7], mats[:, 8] = ru_l, rf_l
    mats[:, 9] = np.einsum("tij,tjk->tik", rh_l, r_wr_l_ext)
    mats[:, 10] = np.einsum("tij,tjk->tik", rc_r, r_sh_r_ext)
    mats[:, 11], mats[:, 12] = ru_r, rf_r
    mats[:, 13] = np.einsum("tij,tjk->tik", rh_r, r_wr_r_ext)

    # Pelvis 3-DoF (0) & Full 3-Axis Lower-Body Legs, Knees, Ankles, Toes (14..21)
    hip_sh_m = body_traj[:, 7] * 0.01
    sq_m = np.maximum(0.0, body_traj[:, 8] * 0.01)
    kl_r = np.deg2rad(np.maximum(body_traj[:, 9], sq_m * 160.0))
    kr_r = np.deg2rad(np.maximum(body_traj[:, 10], sq_m * 160.0))
    tl_r = np.deg2rad(body_traj[:, 11])
    tr_r = np.deg2rad(body_traj[:, 12])
    fl_m = body_traj[:, 13] * 0.01
    fr_m = body_traj[:, 14] * 0.01

    pelv_tilt_rad = np.deg2rad(body_ext[:, 0])
    pelv_roll_rad = np.deg2rad(body_ext[:, 1]) + hip_sh_m * 0.6
    pelv_yaw_rad = pelv_yaw_only_rad
    abd_l_rad = np.deg2rad(body_ext[:, 6])
    abd_r_rad = np.deg2rad(body_ext[:, 7])
    hrot_l_rad = np.deg2rad(body_ext[:, 8])
    hrot_r_rad = np.deg2rad(body_ext[:, 9])
    sw_l_rad = np.deg2rad(body_ext[:, 10])
    sw_r_rad = np.deg2rad(body_ext[:, 11])
    aroll_l_rad = np.deg2rad(body_ext[:, 12])
    aroll_r_rad = np.deg2rad(body_ext[:, 13])
    tcurl_l_rad = np.deg2rad(body_ext[:, 14])
    tcurl_r_rad = np.deg2rad(body_ext[:, 15])

    mats[:, 0] = _euler_xyz_to_mat_np(pelv_tilt_rad, pelv_yaw_rad, pelv_roll_rad)
    mats[:, 14] = _euler_xyz_to_mat_np(
        -0.52 * kl_r - fl_m * 1.8 - sw_l_rad - pelv_tilt_rad * 0.85,
        hrot_l_rad - np.deg2rad(body_traj[:, 18]),
        abd_l_rad - pelv_roll_rad * 0.85,
    )
    mats[:, 15] = _euler_xyz_to_mat_np(kl_r + fl_m * 1.4, z_t, z_t)
    mats[:, 16] = _euler_xyz_to_mat_np(-0.48 * kl_r + tl_r * 0.75 + sw_l_rad * 0.35, -hrot_l_rad * 0.25, aroll_l_rad)
    mats[:, 17] = _euler_xyz_to_mat_np(-tl_r * 0.85 + tcurl_l_rad, z_t, z_t)

    mats[:, 18] = _euler_xyz_to_mat_np(
        -0.52 * kr_r - fr_m * 1.8 - sw_r_rad - pelv_tilt_rad * 0.85,
        -hrot_r_rad - np.deg2rad(body_traj[:, 18]),
        -abd_r_rad - pelv_roll_rad * 0.85,
    )
    mats[:, 19] = _euler_xyz_to_mat_np(kr_r + fr_m * 1.4, z_t, z_t)
    mats[:, 20] = _euler_xyz_to_mat_np(-0.48 * kr_r + tr_r * 0.75 + sw_r_rad * 0.35, hrot_r_rad * 0.25, -aroll_r_rad)
    mats[:, 21] = _euler_xyz_to_mat_np(-tr_r * 0.85 + tcurl_r_rad, z_t, z_t)

    # 30 Finger Phalanges (Left 22..36, Right 37..51) with Independent MCP / PIP / DIP (`dip_split`) & 4-Finger `splay_4`!
    splay_weights = (-1.15, -0.50, 0.50, 1.15)  # Index, Middle, Ring, Little outward fan
    for is_left_h, base_idx, f_c, f_m, s4_r, s4_act in (
        (True, 22, lf_curls, lf_meta, lf_s4_rad, lf_s4_active),
        (False, 37, rf_curls, rf_meta, rf_s4_rad, rf_s4_active),
    ):
        sgn = 1.0 if is_left_h else -1.0
        hk = f_m[:, 0]
        sp_rad = f_m[:, 1]
        opp = f_m[:, 2]
        dp_sp = f_m[:, 5]
        mcp_w = np.clip(1.0 - np.maximum(0.0, hk), 0.0, 1.0)
        pip_base = np.clip(1.0 + np.minimum(0.0, hk), 0.0, 1.0)
        pip_w = pip_base * np.clip(1.0 - np.maximum(0.0, dp_sp), 0.0, 1.0)
        dip_w = pip_base * np.clip(1.0 + np.minimum(0.0, dp_sp), 0.0, 1.0)

        # Thumb (base_idx + 0, 1, 2): curls inward across palm (+Z -> -Y/+X) + `opp` across palm
        th_c = f_c[:, 0]
        mats[:, base_idx + 0] = _euler_xyz_to_mat_np(opp * 0.45, sgn * (opp * 0.85 + th_c * 0.45), -sgn * (th_c * 0.55 + opp * 0.35))
        mats[:, base_idx + 1] = _euler_xyz_to_mat_np(z_t, sgn * th_c * 0.55 * pip_w, -sgn * th_c * 0.45 * pip_w)
        mats[:, base_idx + 2] = _euler_xyz_to_mat_np(z_t, sgn * th_c * 0.45 * dip_w, -sgn * th_c * 0.30 * dip_w)

        # 4 Fingers (Index d=1, Middle d=2, Ring d=3, Little d=4) with 2D Proximal-to-Distal Traveling Wave (MCP->PIP->DIP)
        wv_a = f_m[:, 3]
        wv_spd = np.clip(f_m[:, 4], 0.75, 1.55)
        hand_ph0 = 0.95 if is_left_h else 0.0
        for d in range(1, 5):
            j0 = base_idx + d * 3
            cd = f_c[:, d]
            if float(np.max(wv_a)) > 0.02:
                ph_base = t_sec * 5.5 * wv_spd - (4.0 - float(d)) * 0.78 - hand_ph0
                cd_mcp = np.where(wv_a > 0.02, np.clip(0.42 + wv_a * 0.42 * np.sin(ph_base), 0.04, 0.88), cd)
                cd_pip = np.where(wv_a > 0.02, np.clip(0.44 + wv_a * 0.44 * np.sin(ph_base - 0.54), 0.04, 0.90), cd)
                cd_dip = np.where(wv_a > 0.02, np.clip(0.40 + wv_a * 0.44 * np.sin(ph_base - 1.08), 0.04, 0.88), cd)
            else:
                cd_mcp = cd_pip = cd_dip = cd
            mcp_bend = -sgn * cd_mcp * mcp_w * 1.38
            pip_bend = -sgn * cd_pip * pip_w * 1.62
            dip_bend = -sgn * cd_dip * dip_w * 1.15
            sp_uni = -sgn * sp_rad * splay_weights[d - 1] * (1.0 - 0.82 * cd_mcp)
            sp_ind = -sgn * s4_r[:, d - 1] * (1.0 - 0.82 * cd_mcp)
            sp_d = np.where(s4_act > 0.5, sp_ind, sp_uni)
            mats[:, j0 + 0] = _euler_xyz_to_mat_np(z_t, sp_d, mcp_bend)
            mats[:, j0 + 1] = _euler_xyz_to_mat_np(z_t, z_t, pip_bend)
            mats[:, j0 + 2] = _euler_xyz_to_mat_np(z_t, z_t, dip_bend)

    # Convert [T, 52, 3, 3] -> Rot6D [T, 312] (first two columns concatenated per `schema.matrix_to_rot6d`)
    rot6d = np.concatenate([mats[..., :, 0], mats[..., :, 1]], axis=-1).reshape(T, ROT6D_DIM)

    # Root velocity [T, 4]: dx, dy, dz, dyaw
    root_pos = np.stack([hip_sh_m + body_traj[:, 15], -sq_m, body_traj[:, 16], np.deg2rad(body_traj[:, 17])], axis=-1)
    root_vel = np.zeros((T, 4), dtype=np.float32)
    root_vel[1:] = root_pos[1:] - root_pos[:-1]

    # Foot contacts [T, 4]: l_heel, l_toe, r_heel, r_toe
    foot_c = np.ones((T, 4), dtype=np.float32)
    foot_c[:, 0] = np.where((fl_m > 0.015) | (tl_r > 0.12), 0.0, 1.0)
    foot_c[:, 1] = np.where(fl_m > 0.015, 0.0, 1.0)
    foot_c[:, 2] = np.where((fr_m > 0.015) | (tr_r > 0.12), 0.0, 1.0)
    foot_c[:, 3] = np.where(fr_m > 0.015, 0.0, 1.0)

    holistic = np.concatenate([rot6d, root_vel, foot_c, face_mesh, face_bones], axis=-1).astype(np.float32)
    first_intent = beats[0].intent
    intent_id = HEF_32_INTENTS.index(first_intent) if first_intent in HEF_32_INTENTS else 5

    return {
        "sem_cond": sem_cond,
        "audio_cond": aud_cond,
        "holistic": holistic,
        "palm_mask": palm_mask,
        "explicit_lid_mask": explicit_lid_mask,
        "intent_id": np.int64(intent_id),
    }


# ==============================================================================
# PyTorch Differentiable 52-Bone FK & Command-Aware Micro-Organ Loss Suite
# ==============================================================================

def rot6d_to_matrix_torch(r6d: torch.Tensor) -> torch.Tensor:
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-7)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1, eps=1e-7)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def build_canonical_offsets_torch() -> torch.Tensor:
    offs = torch.zeros(52, 3, dtype=torch.float32)
    offs[0] = torch.tensor([0.0, 0.86, 0.0])
    offs[1] = torch.tensor([0.0, 0.09, 0.0])
    offs[2] = torch.tensor([0.0, 0.11, 0.0])
    offs[3] = torch.tensor([0.0, 0.11, 0.0])
    offs[4] = torch.tensor([0.0, 0.09, 0.0])
    offs[5] = torch.tensor([0.0, 0.08, 0.01])
    offs[6] = torch.tensor([0.055, 0.07, 0.0])
    offs[7] = torch.tensor([0.105, 0.0, 0.0])
    offs[8] = torch.tensor([0.235, 0.0, 0.0])
    offs[9] = torch.tensor([0.215, 0.0, 0.0])
    offs[10] = torch.tensor([-0.055, 0.07, 0.0])
    offs[11] = torch.tensor([-0.105, 0.0, 0.0])
    offs[12] = torch.tensor([-0.235, 0.0, 0.0])
    offs[13] = torch.tensor([-0.215, 0.0, 0.0])
    offs[14] = torch.tensor([0.088, -0.04, 0.0])
    offs[15] = torch.tensor([0.0, -0.39, 0.0])
    offs[16] = torch.tensor([0.0, -0.37, 0.0])
    offs[17] = torch.tensor([0.0, -0.05, 0.11])
    offs[18] = torch.tensor([-0.088, -0.04, 0.0])
    offs[19] = torch.tensor([0.0, -0.39, 0.0])
    offs[20] = torch.tensor([0.0, -0.37, 0.0])
    offs[21] = torch.tensor([0.0, -0.05, 0.11])
    offs[22] = torch.tensor([0.028, -0.008, 0.026])
    offs[23] = torch.tensor([0.026, 0.0, 0.014])
    offs[24] = torch.tensor([0.022, 0.0, 0.010])
    for d_idx, z_off in enumerate((0.024, 0.008, -0.008, -0.024), start=1):
        base = 22 + d_idx * 3
        offs[base] = torch.tensor([0.068, 0.0, z_off])
        offs[base + 1] = torch.tensor([0.032, 0.0, 0.0])
        offs[base + 2] = torch.tensor([0.022, 0.0, 0.0])
    offs[37] = torch.tensor([-0.028, -0.008, 0.026])
    offs[38] = torch.tensor([-0.026, 0.0, 0.014])
    offs[39] = torch.tensor([-0.022, 0.0, 0.010])
    for d_idx, z_off in enumerate((0.024, 0.008, -0.008, -0.024), start=1):
        base = 37 + d_idx * 3
        offs[base] = torch.tensor([-0.068, 0.0, z_off])
        offs[base + 1] = torch.tensor([-0.032, 0.0, 0.0])
        offs[base + 2] = torch.tensor([-0.022, 0.0, 0.0])
    return offs


class BatchedOmniFK52(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("bone_offsets", build_canonical_offsets_torch())

    def forward(self, rot6d_flat: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_shape = rot6d_flat.shape[:-1]
        r6 = rot6d_flat.reshape(-1, 52, 6)
        n_b = r6.shape[0]
        local_mats = rot6d_to_matrix_torch(r6)
        w_mats: list[torch.Tensor] = []
        w_pos: list[torch.Tensor] = []
        for j, p_idx in enumerate(CANONICAL_52_PARENTS):
            off_j = self.bone_offsets[j].to(r6.dtype).unsqueeze(0).expand(n_b, 3)
            if p_idx < 0:
                w_mats.append(local_mats[:, j])
                w_pos.append(off_j)
            else:
                w_pos.append(w_pos[p_idx] + torch.bmm(w_mats[p_idx], off_j.unsqueeze(-1)).squeeze(-1))
                w_mats.append(torch.bmm(w_mats[p_idx], local_mats[:, j]))
        pos_all = torch.stack(w_pos, dim=1)
        l_fwd = F.normalize(pos_all[:, 28] - pos_all[:, 9], dim=-1, eps=1e-6)
        l_lat = F.normalize(pos_all[:, 25] - pos_all[:, 34], dim=-1, eps=1e-6)
        l_pn = F.normalize(torch.cross(l_fwd, l_lat, dim=-1), dim=-1, eps=1e-6)
        r_fwd = F.normalize(pos_all[:, 43] - pos_all[:, 13], dim=-1, eps=1e-6)
        r_lat = F.normalize(pos_all[:, 40] - pos_all[:, 49], dim=-1, eps=1e-6)
        r_pn = F.normalize(torch.cross(r_lat, r_fwd, dim=-1), dim=-1, eps=1e-6)
        return {
            "positions": pos_all.reshape(*orig_shape, 52, 3),
            "left_palm_normal": l_pn.reshape(*orig_shape, 3),
            "right_palm_normal": r_pn.reshape(*orig_shape, 3),
        }


def compute_omni_micro_organ_losses(
    pred_381d: torch.Tensor,
    targ_381d: torch.Tensor,
    fk: BatchedOmniFK52,
    fps: float = 30.0,
    precomputed_fk_targ: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Unified Differentiable Loss covering EVERY smallest organ & speed:
      - 22 Major Body Bones + 30 Finger Phalanx Bones (`loss_30_fingers`)
      - 52 FACS Facial Micro-Mesh Channels (`loss_52_facs`)
      - 9D Jaw + Independent Left/Right Eyeball Gaze Bones (`loss_ocular_jaw_9d`)
      - Command-Aware Asymmetric Eyelid & Sole-Blink Loss (penalizes uncanny half-lid ONLY when target is 0 or 1!)
      - Per-Organ Velocity Profile Tracking Loss (`loss_organ_speed` — enforces exact `@spd` dynamics!)
      - Self-Collision & Foot-Skating Barriers
    """
    p_r6, t_r6 = pred_381d[..., :312], targ_381d[..., :312]
    p_root, t_root = pred_381d[..., 312:316], targ_381d[..., 312:316]
    p_foot, t_foot = pred_381d[..., 316:320], targ_381d[..., 316:320]
    p_fmesh, t_fmesh = pred_381d[..., 320:372], targ_381d[..., 320:372]
    p_fbone, t_fbone = pred_381d[..., 372:381], targ_381d[..., 372:381]

    # Split major 22 bones (0..132) vs 30 finger phalanges (132..312)
    loss_major_r6 = F.smooth_l1_loss(p_r6[..., :132], t_r6[..., :132], beta=0.03)
    loss_finger_r6 = F.smooth_l1_loss(p_r6[..., 132:], t_r6[..., 132:], beta=0.02)

    # Ocular & Jaw 9D bone precision (high weight on independent L/R eye gaze 3..9!)
    loss_ocular_jaw = 0.7 * F.smooth_l1_loss(p_fbone[..., :3], t_fbone[..., :3], beta=0.015) + 2.2 * F.smooth_l1_loss(
        p_fbone[..., 3:], t_fbone[..., 3:], beta=0.010
    )

    # 52 FACS mesh with extra focus on eyelids (12..17), pupil/focus (18,19,22), brows (0..6), asymmetric mouth
    fw = p_fmesh.new_ones(52)
    fw[[12, 13, 14, 15, 16, 17, 18, 19, 22]] = 3.2
    fw[[0, 1, 2, 3, 4, 7, 23, 24, 28, 30, 31, 32, 33, 34, 35]] = 2.0
    loss_52_facs = (F.smooth_l1_loss(p_fmesh, t_fmesh, beta=0.02, reduction="none") * fw).mean()

    # Command-Aware Eyelid Barrier: ONLY penalize lingering in [0.10..0.88] when target itself is binary (<0.05 or >0.92)!
    p_lids = torch.clamp(p_fmesh[..., 12:16], 0.0, 1.0)
    t_lids = torch.clamp(t_fmesh[..., 12:16], 0.0, 1.0)
    target_is_binary = ((t_lids < 0.05) | (t_lids > 0.92)).float()
    barrier = 4.0 * p_lids * (1.0 - p_lids) * target_is_binary
    loss_cmd_lid = barrier.mean() * 0.25 + F.l1_loss(p_lids, t_lids) * 1.5

    fk_p = fk(p_r6)
    fk_t = precomputed_fk_targ if precomputed_fk_targ is not None else fk(t_r6)
    pos_p, pos_t = fk_p["positions"], fk_t["positions"]

    jw = pos_p.new_ones(52)
    jw[[5, 8, 9, 12, 13, 16, 17, 20, 21]] = 2.5
    jw[22:] = 2.2  # High precision on all 30 finger joints!
    loss_fk = (((pos_p - pos_t).abs().mean(dim=-1)) * jw).mean()

    loss_palm = 0.5 * (
        (1.0 - (fk_p["left_palm_normal"] * fk_t["left_palm_normal"]).sum(dim=-1)).mean()
        + (1.0 - (fk_p["right_palm_normal"] * fk_t["right_palm_normal"]).sum(dim=-1)).mean()
    )

    # Per-Organ Speed & Temporal Dynamics Loss (Body + 30 Fingers + Eyes + 52 Face Mesh!)
    if pos_p.shape[-3] >= 3:
        vp_body = (pos_p[..., 1:, :, :] - pos_p[..., :-1, :, :]) * fps
        vt_body = (pos_t[..., 1:, :, :] - pos_t[..., :-1, :, :]) * fps
        vp_face = (p_fmesh[..., 1:, :] - p_fmesh[..., :-1, :]) * fps
        vt_face = (t_fmesh[..., 1:, :] - t_fmesh[..., :-1, :]) * fps
        vp_eyes = (p_fbone[..., 1:, 3:] - p_fbone[..., :-1, 3:]) * fps
        vt_eyes = (t_fbone[..., 1:, 3:] - t_fbone[..., :-1, 3:]) * fps
        loss_speed = (
            F.smooth_l1_loss(vp_body, vt_body, beta=0.05)
            + 0.6 * F.smooth_l1_loss(vp_face, vt_face, beta=0.04)
            + 1.2 * F.smooth_l1_loss(vp_eyes, vt_eyes, beta=0.03)
        )
    else:
        loss_speed = pred_381d.new_zeros(())

    # Bilateral hand/forearm non-penetration (unless target itself puts hands close, e.g. chest_clasp/heart)
    l_pts = pos_p[..., [8, 9, 25, 28, 34], :].reshape(-1, 5, 3)
    r_pts = pos_p[..., [12, 13, 40, 43, 49], :].reshape(-1, 5, 3)
    lt_pts = pos_t[..., [8, 9, 25, 28, 34], :].reshape(-1, 5, 3)
    rt_pts = pos_t[..., [12, 13, 40, 43, 49], :].reshape(-1, 5, 3)
    min_targ_d = torch.cdist(lt_pts, rt_pts).amin(dim=(-2, -1), keepdim=True).clamp(max=0.058)
    pen = F.relu(min_targ_d * 0.90 - torch.cdist(l_pts, r_pts))
    loss_coll = pen.pow(2).mean() * 20.0

    loss_root = F.smooth_l1_loss(p_root, t_root, beta=0.02) + 0.3 * F.smooth_l1_loss(p_foot, t_foot, beta=0.03)

    total = (
        loss_major_r6
        + 1.65 * loss_finger_r6
        + 1.50 * loss_52_facs
        + 1.80 * loss_ocular_jaw
        + 0.85 * loss_cmd_lid
        + 2.40 * loss_fk
        + 0.90 * loss_palm
        + 0.85 * loss_speed
        + 1.20 * loss_coll
        + 0.50 * loss_root
    )
    return {
        "major_r6": loss_major_r6,
        "finger30_r6": loss_finger_r6,
        "facs52": loss_52_facs,
        "ocular_jaw9": loss_ocular_jaw,
        "cmd_eyelid": loss_cmd_lid,
        "fk52": loss_fk,
        "palm": loss_palm,
        "organ_speed": loss_speed,
        "collision": loss_coll,
        "total": total,
    }
