"""Canonical 381D Holistic State Space: 320D Body+30F + 52D FACS/ARKit Mesh + 9D Facial Bones."""

from __future__ import annotations

import torch
import torch.nn.functional as F

ROT6D_DIM = 52 * 6  # 312
ROOT_VEL_DIM = 4    # dx, dy, dz, dyaw
FOOT_CONTACT_DIM = 4  # l_heel, l_toe, r_heel, r_toe
BODY_DIM = ROT6D_DIM + ROOT_VEL_DIM + FOOT_CONTACT_DIM  # 320

FACE_MESH_DIM = 52
FACE_BONE_DIM = 9   # jaw(3), left_eye(3), right_eye(3) in radians
FACE_TOTAL_DIM = FACE_MESH_DIM + FACE_BONE_DIM  # 61

HOLISTIC_DIM = BODY_DIM + FACE_TOTAL_DIM  # 381

AUDIO_COND_DIM = 32
SEM_COND_DIM = 32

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
    "Bip001LFinger0",    # 22
    "Bip001LFinger01",   # 23
    "Bip001LFinger02",   # 24
    "Bip001LFinger11",   # 25
    "Bip001LFinger12",   # 26
    "Bip001LFinger13",   # 27
    "Bip001LFinger21",   # 28
    "Bip001LFinger22",   # 29
    "Bip001LFinger23",   # 30
    "Bip001LFinger31",   # 31
    "Bip001LFinger32",   # 32
    "Bip001LFinger33",   # 33
    "Bip001LFinger41",   # 34
    "Bip001LFinger42",   # 35
    "Bip001LFinger43",   # 36
    "Bip001RFinger0",    # 37
    "Bip001RFinger01",   # 38
    "Bip001RFinger02",   # 39
    "Bip001RFinger11",   # 40
    "Bip001RFinger12",   # 41
    "Bip001RFinger13",   # 42
    "Bip001RFinger21",   # 43
    "Bip001RFinger22",   # 44
    "Bip001RFinger23",   # 45
    "Bip001RFinger31",   # 46
    "Bip001RFinger32",   # 47
    "Bip001RFinger33",   # 48
    "Bip001RFinger41",   # 49
    "Bip001RFinger42",   # 50
    "Bip001RFinger43",   # 51
)

BONE_INDEX_MAP: dict[str, int] = {b: i for i, b in enumerate(CANONICAL_52_BONES)}

# Parent indices in CANONICAL_52_BONES (-1 = root)
CANONICAL_52_PARENTS: tuple[int, ...] = (
    -1,  # 0 Pelvis
    0,   # 1 Spine
    1,   # 2 Spine1
    2,   # 3 Spine2
    3,   # 4 Neck
    4,   # 5 Head
    3,   # 6 LClavicle
    6,   # 7 LUpperArm
    7,   # 8 LForearm
    8,   # 9 LHand
    3,   # 10 RClavicle
    10,  # 11 RUpperArm
    11,  # 12 RForearm
    12,  # 13 RHand
    0,   # 14 LThigh
    14,  # 15 LCalf
    15,  # 16 LFoot
    16,  # 17 LToe0
    0,   # 18 RThigh
    18,  # 19 RCalf
    19,  # 20 RFoot
    20,  # 21 RToe0
    9, 22, 23,      # L Thumb
    9, 25, 26,      # L Index
    9, 28, 29,      # L Middle
    9, 31, 32,      # L Ring
    9, 34, 35,      # L Little
    13, 37, 38,     # R Thumb
    13, 40, 41,     # R Index
    13, 43, 44,     # R Middle
    13, 46, 47,     # R Ring
    13, 49, 50,     # R Little
)

# 52 Anatomical FACS / ARKit Micro-Mesh Channels
# Crucially separates open-eye Duchenne cheek lift (`cheekSquintLeft/Right`, `lowerLidCurveLeft/Right`)
# from full binary eyelid closure (`eyeBlinkLeft/Right`, `eyeHappyArchLeft/Right`).
ARKIT_52_CHANNELS: tuple[str, ...] = (
    "browInnerUp",            # 0
    "browDownLeft",           # 1
    "browDownRight",          # 2
    "browOuterUpLeft",        # 3
    "browOuterUpRight",       # 4
    "browHappyLeft",          # 5
    "browHappyRight",         # 6
    "cheekPuff",              # 7
    "cheekSquintLeft",        # 8  (Open-eye Duchenne cheek lift L — never drops upper lid!)
    "cheekSquintRight",       # 9  (Open-eye Duchenne cheek lift R — never drops upper lid!)
    "lowerLidCurveLeft",      # 10 (Open-eye warm lower lid curve L -> E_Blephar / Fcl_EYE_Fun)
    "lowerLidCurveRight",     # 11 (Open-eye warm lower lid curve R -> E_Blephar / Fcl_EYE_Fun)
    "eyeBlinkLeft",           # 12 (Full eyelid blink closure L)
    "eyeBlinkRight",          # 13 (Full eyelid blink closure R)
    "eyeHappyArchLeft",       # 14 (100% closed-eye happy arch L — bimodal {0, 1}!)
    "eyeHappyArchRight",      # 15 (100% closed-eye happy arch R — bimodal {0, 1}!)
    "eyeWideLeft",            # 16
    "eyeWideRight",           # 17
    "eyeFocusLeft",           # 18
    "eyeFocusRight",          # 19
    "eyeSadSlantLeft",        # 20
    "eyeSadSlantRight",       # 21
    "pupilDilate",            # 22
    "noseSneerLeft",          # 23
    "noseSneerRight",         # 24
    "jawForward",             # 25
    "jawLeft",                # 26
    "jawRight",               # 27
    "jawOpen",                # 28
    "mouthClose",             # 29
    "mouthFunnel",            # 30
    "mouthPucker",            # 31
    "mouthLeft",              # 32
    "mouthRight",             # 33
    "mouthSmileLeft",         # 34
    "mouthSmileRight",        # 35
    "mouthFrownLeft",         # 36
    "mouthFrownRight",        # 37
    "mouthDimpleLeft",        # 38
    "mouthDimpleRight",       # 39
    "mouthStretchLeft",       # 40
    "mouthStretchRight",      # 41
    "mouthRollLower",         # 42
    "mouthRollUpper",         # 43
    "mouthShrugLower",        # 44
    "mouthShrugUpper",        # 45
    "mouthPressLeft",         # 46
    "mouthPressRight",        # 47
    "visemeAa",               # 48
    "visemeIh",               # 49
    "visemeOu",               # 50
    "visemeEe",               # 51  (visemeOh co-represented via mouthFunnel + jawOpen)
)

ARKIT_INDEX_MAP: dict[str, int] = {c: i for i, c in enumerate(ARKIT_52_CHANNELS)}

# Indices subject to Bimodal Eyelid Aperture Barrier (must be 0.0 open or ~1.0 closed, never stuck half-shut!)
EYE_CLOSURE_INDICES: tuple[int, ...] = (12, 13, 14, 15)

FACIAL_9D_BONE_CHANNELS: tuple[str, ...] = (
    "jaw_rx",
    "jaw_ry",
    "jaw_rz",
    "left_eye_rx",
    "left_eye_ry",
    "left_eye_rz",
    "right_eye_rx",
    "right_eye_ry",
    "right_eye_rz",
)

HEF_32_INTENTS: tuple[str, ...] = (
    "listening_idle_calm",       # 0
    "listening_backchannel_nod", # 1
    "listening_curious_tilt",    # 2
    "idle_vtuber_sway",          # 3
    "idle_stretch_relax",        # 4
    "speech_natural_explain",    # 5
    "speech_warm_empathetic",    # 6
    "speech_cheerful_happy",     # 7
    "speech_excited_energetic",  # 8
    "speech_confident_proud",    # 9
    "speech_pensive_thinking",   # 10
    "speech_shy_bashful",        # 11
    "speech_playful_tease",      # 12
    "speech_present_guide",      # 13
    "gesture_wave_hello",        # 14
    "gesture_double_wave_bye",   # 15
    "gesture_polite_bow",        # 16
    "gesture_nod_agree",         # 17
    "gesture_shake_disagree",    # 18
    "gesture_heart_pose",        # 19
    "gesture_peace_sign",        # 20
    "gesture_tuck_hair",         # 21
    "gesture_clasp_chest",       # 22
    "gesture_cover_laugh",       # 23
    "gesture_raise_arm",         # 24
    "posture_sit_down",          # 25
    "posture_sit_idle_talk",     # 26
    "posture_stand_up",          # 27
    "posture_crouch_idle",       # 28
    "loco_walk_forward",         # 29
    "loco_sidestep_left",        # 30
    "loco_sidestep_right",       # 31
)


def rot6d_to_matrix(r6d: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthonormal SO(3) reconstruction from continuous 6D representation."""
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-7)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1, eps=1e-7)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)  # columns [b1, b2, b3] -> [..., 3, 3]


def matrix_to_rot6d(mat: torch.Tensor) -> torch.Tensor:
    """Extracts first two orthonormal column vectors [..., 6] from [..., 3, 3]."""
    return torch.cat((mat[..., :, 0], mat[..., :, 1]), dim=-1)


def intrinsic_xyz_rad_to_matrix(euler_xyz: torch.Tensor) -> torch.Tensor:
    """Intrinsic XYZ Euler radians [..., 3] -> R = Rx @ Ry @ Rz [..., 3, 3]."""
    rx, ry, rz = euler_xyz.unbind(dim=-1)
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    r00 = cy * cz
    r01 = -cy * sz
    r02 = sy
    r10 = sx * sy * cz + cx * sz
    r11 = -sx * sy * sz + cx * cz
    r12 = -sx * cy
    r20 = -cx * sy * cz + sx * sz
    r21 = cx * sy * sz + sx * cz
    r22 = cx * cy
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def intrinsic_xyz_rad_to_rot6d(euler_xyz: torch.Tensor) -> torch.Tensor:
    return matrix_to_rot6d(intrinsic_xyz_rad_to_matrix(euler_xyz))


def matrix_to_intrinsic_xyz_rad(mat: torch.Tensor) -> torch.Tensor:
    """Inverse of R = Rx @ Ry @ Rz -> intrinsic XYZ Euler radians [..., 3]."""
    sy = torch.clamp(mat[..., 0, 2], -0.999999, 0.999999)
    ry = torch.asin(sy)
    cy = torch.sqrt(torch.clamp(1.0 - sy * sy, min=1e-12))
    usual = cy > 1e-4
    rx = torch.where(usual, torch.atan2(-mat[..., 1, 2], mat[..., 2, 2]), torch.atan2(mat[..., 2, 1], mat[..., 1, 1]))
    rz = torch.where(usual, torch.atan2(-mat[..., 0, 1], mat[..., 0, 0]), torch.zeros_like(ry))
    return torch.stack((rx, ry, rz), dim=-1)
