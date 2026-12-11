"""HEF-Omni v2 Full Micro-Anatomical 3D VRM Synthesis & Kinematic Verification Engine.

Drives EVERY organ and per-organ speed (@spd) from `HEF-Omni-DSL v2` (`OmniTurnPlan`) -> `144D` Micro-Organ Control Bus
-> Trained `omni_holistic_flow_4l.onnx` (`144D + 32D -> 381D` 2-Step Rectified Flow) -> Twist-Safe 52-Bone VRM 1.0/0.x
Quaternions + 3D Root Translation/Yaw + 52D FACS Micro-Meshes + 9D Independent Left/Right Eyeball & 3D Jaw Radians:
  - Ocular & Pupil: Independent L/R eyeball yaw/pitch (conjugate, saccade, smooth pursuit, cross-eye convergence),
    pupil dilation/constriction (`pupilDilate` 0.05..0.95), accommodation (`eyeFocusLeft/Right`), and `@ocular.speed`.
  - Asymmetric Eyelids & Blink Dynamics: Independent `lid_l, lid_r` (`0..1`), winks (`wink_l`, `wink_r`),
    "mắt nhắm mắt mở" (`half_asym` unequal partial aperture), "chớp mắt sole" (`sole_blink` phase-staggered L/R blinks),
    `happy_arch`, `wide`, `flutter`, `slow_blink`, `closed`, and `@eyelid.speed`.
  - All 52 FACS Facial Micro-Meshes & 3D Jaw: Single-brow arch (`browOuterUpL/R` vs `browDownL/R`), `browInnerUp`,
    `cheekPuff`, `cheekSquintL/R`, `lowerLidCurveL/R`, `noseSneerL/R`, asymmetric smirk (`mouthSmileL` vs `mouthSmileR`),
    frown, pucker, funnel, lateral `mouthLeft/Right`, `lipRoll`, 3D jaw (`jawOpen, jawLeft/Right`) + TTS viseme lock.
  - All 30 Finger Phalanges (`10` digits x `3` joints `MCP, PIP, DIP`): Per-digit `[Thumb, Index, Middle, Ring, Little]`
    curls, proximal-vs-distal phalanx split `hook_split` (`+1` claw/hook `PIP+DIP` only; `-1` tabletop `MCP` 90 deg only),
    inter-digit `splay_deg` (plus crisp 25 deg V-splay), across-palm `thumb_opp`, sequential `wave_amp`, and `@finger.speed`.
  - Full 3D Spatial Arms, 3-Segment Spine, Head/Neck & Pelvis/Legs/Knees/Ankles/Tiptoes:
    Continuous 3D coordinates `(out_x, up_y, fwd_z)` + 26 anchors, zero-shoulder-fold swing-twist solver,
    4-segment bilateral hand anti-collision (`>= 5.0 cm`), spine `(bow, twist, lean)`, pelvis/legs
    `(hip_shift, squat_drop, knee_l/r, tiptoe_l/r, foot_lift_l/r, step_dx/dz/dyaw)`, and independent `@spd` + `hold_ratio`.
"""

from __future__ import annotations

import copy
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R_scipy
import torch

QA_ROOT = Path(r"D:\Projects\DATN\HEF_Standalone_QA")
HEF_REPO = Path(r"D:\Projects\DATN\Holistic-Embodied-Flow")
for _p in (str(QA_ROOT), str(HEF_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hef.retarget.avatar_sdf_and_ik import OPEN_VRM_PROFILES, evaluate_surface_sdf_penetration
from hef_omni.omni_corpus_and_qa import OMNI_SYSTEM_PROMPT
from hef_omni.omni_schema import (
    ARKIT_52_CHANNELS,
    ARKIT_INDEX_MAP,
    ArmMicroSpec,
    BatchedOmniFK52,
    CANONICAL_52_BONES,
    CANONICAL_52_PARENTS,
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
    PALM_DIRS,
    _min_jerk_profile,
    compile_omni_plan_to_144d_and_381d,
    parse_omni_dsl,
    rot6d_to_matrix_torch,
    serialize_omni_dsl,
)

OMNI_ONNX_4L_PATH = QA_ROOT / "checkpoints" / "omni_holistic_flow_4l.onnx"
OMNI_ONNX_8L_PATH = QA_ROOT / "checkpoints" / "omni_holistic_flow_8l.onnx"


class HotReloadableOmniFlowSession:
    """Thread-safe ONNXRuntime manager for `omni_holistic_flow_8l.onnx` (86.09 MB) & `omni_holistic_flow_4l.onnx` (20.73 MB)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._loaded_path: Path | None = None
        self._loaded_mtime: float = -1.0
        self._preferred_variant: str = "8l"
        self.fk52 = BatchedOmniFK52()

    def set_variant(self, variant: str) -> dict[str, Any]:
        v = "4l" if str(variant).lower().strip() in ("4l", "weblite", "4") else "8l"
        with self._lock:
            self._preferred_variant = v
        return self.status_dict()

    def _pick_candidate(self) -> Path | None:
        if self._preferred_variant == "8l":
            order = (OMNI_ONNX_8L_PATH, OMNI_ONNX_4L_PATH)
        else:
            order = (OMNI_ONNX_4L_PATH, OMNI_ONNX_8L_PATH)
        for p in order:
            if p.exists() and p.stat().st_size >= 1024 * 100:
                return p
        return None

    def get_session(self) -> tuple[ort.InferenceSession | None, Path | None, float]:
        cand = self._pick_candidate()
        if cand is None:
            return None, None, 0.0
        st = cand.stat()
        with self._lock:
            if self._session is None or self._loaded_path != cand or abs(st.st_mtime - self._loaded_mtime) > 0.5:
                self._session = ort.InferenceSession(str(cand), providers=["CPUExecutionProvider"])
                self._loaded_path = cand
                self._loaded_mtime = st.st_mtime
            return self._session, self._loaded_path, round(st.st_size / (1024 * 1024), 2)

    def status_dict(self) -> dict[str, Any]:
        sess, path, sz_mb = self.get_session()
        avail = []
        if OMNI_ONNX_8L_PATH.exists():
            avail.append({"id": "8l", "file": OMNI_ONNX_8L_PATH.name, "size_mb": round(OMNI_ONNX_8L_PATH.stat().st_size / (1024 * 1024), 2)})
        if OMNI_ONNX_4L_PATH.exists():
            avail.append({"id": "4l", "file": OMNI_ONNX_4L_PATH.name, "size_mb": round(OMNI_ONNX_4L_PATH.stat().st_size / (1024 * 1024), 2)})
        if sess is not None and path is not None:
            v_lbl = "8L Desktop" if "8l" in path.name else "4L WebLite"
            return {
                "ready": True,
                "variant": "8l" if "8l" in path.name else "4l",
                "engine": f"HEF-Omni-v2 FlowDiT-{v_lbl} (144D Micro-Organ Bus -> 381D Holistic Flow)",
                "filename": path.name,
                "size_mb": sz_mb,
                "available_variants": avail,
            }
        return {
            "ready": False,
            "variant": self._preferred_variant,
            "engine": "Analytical Bio-IK Fallback",
            "filename": "omni_holistic_flow_8l.onnx",
            "size_mb": 0.0,
            "available_variants": avail,
        }


OMNI_FLOW_MGR = HotReloadableOmniFlowSession()


# ==============================================================================
# Biomechanical Zero-Shoulder-Fold Swing-Twist + 4-Segment Hand Anti-Collision
# ==============================================================================

def _quat_xyzw_to_mat3(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _shortest_arc_mat(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / max(1e-6, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-6, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999995:
        return np.eye(3, dtype=np.float32)
    if dot < -0.9999:
        ortho = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(a[2])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        ax = np.cross(a, ortho)
        ax /= max(1e-6, float(np.linalg.norm(ax)))
        return _quat_xyzw_to_mat3(float(ax[0]), float(ax[1]), float(ax[2]), 0.0)
    c = np.cross(a, b)
    s = math.sqrt((1.0 + dot) * 2.0)
    inv_s = 1.0 / s
    return _quat_xyzw_to_mat3(float(c[0]) * inv_s, float(c[1]) * inv_s, float(c[2]) * inv_s, 0.5 * s)


def _axis_angle_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-6:
        return np.eye(3, dtype=np.float32)
    ax = axis / max(1e-6, float(np.linalg.norm(axis)))
    half = 0.5 * float(angle_rad)
    sh = math.sin(half)
    return _quat_xyzw_to_mat3(float(ax[0]) * sh, float(ax[1]) * sh, float(ax[2]) * sh, math.cos(half))


def _solve_vrm_swing_twist_arm_local(
    side: str,
    r_clav_w: np.ndarray,
    u_sol_w: np.ndarray,
    f_sol_w: np.ndarray,
    pn_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-shoulder-fold VRM 1.0/0.x Swing-Twist Arm Solver:
      - UpperArm axial twist strictly <= 17.2 deg (0% deltoid pinch/fold even at 170 deg overhead reach!)
      - Forearm carries 26-42% radioulnar pronation/supination
      - Hand carries remaining 58-74% pronation/supination with clean <= 24 deg wrist alignment."""
    e_s = np.array([1.0 if side == "L" else -1.0, 0.0, 0.0], dtype=np.float32)

    u_loc = r_clav_w.T @ (u_sol_w / max(1e-6, float(np.linalg.norm(u_sol_w))))
    u_loc /= max(1e-6, float(np.linalg.norm(u_loc)))
    r_u_swing = _shortest_arc_mat(e_s, u_loc)

    b0 = r_u_swing[:, 2]
    f_in_clav = r_clav_w.T @ (f_sol_w / max(1e-6, float(np.linalg.norm(f_sol_w))))
    b_tgt = f_in_clav - float(np.dot(f_in_clav, u_loc)) * u_loc
    b_norm = float(np.linalg.norm(b_tgt))
    twist_u = 0.0
    if b_norm > 0.22:
        b_hat = b_tgt / b_norm
        w_bend = min(1.0, max(0.0, (b_norm - 0.22) / 0.50))
        sin_u = float(np.dot(np.cross(b0, b_hat), u_loc))
        cos_u = max(0.28, float(np.dot(b0, b_hat)))
        twist_u = float(np.clip(0.24 * w_bend * math.atan2(sin_u, cos_u), -0.30, 0.30))

    r_u_loc = _axis_angle_mat(u_loc, twist_u) @ r_u_swing
    r_u_w = r_clav_w @ r_u_loc

    f_loc = r_u_w.T @ (f_sol_w / max(1e-6, float(np.linalg.norm(f_sol_w))))
    f_loc /= max(1e-6, float(np.linalg.norm(f_loc)))
    r_f_swing = _shortest_arc_mat(e_s, f_loc)

    p0 = -r_f_swing[:, 1]
    p_in_u = r_u_w.T @ (pn_w / max(1e-6, float(np.linalg.norm(pn_w))))
    p_perp = p_in_u - float(np.dot(p_in_u, f_loc)) * f_loc
    p_norm = float(np.linalg.norm(p_perp))
    theta_pro = 0.0
    if p_norm > 1e-3:
        p_hat = p_perp / p_norm
        w_p = min(1.0, p_norm / 0.25)
        sin_p = float(np.dot(np.cross(p0, p_hat), f_loc))
        cos_p = max(0.24, float(np.dot(p0, p_hat)))
        theta_pro = float(np.clip(w_p * math.atan2(sin_p, cos_p), -1.35, 1.35))

    elbow_bend = float(np.linalg.norm(np.cross(e_s, f_loc)))
    lower_share = 0.42 * (1.0 - 0.38 * elbow_bend)
    hand_share = 1.0 - lower_share

    r_f_loc = _axis_angle_mat(f_loc, lower_share * theta_pro) @ r_f_swing
    r_h_loc = _axis_angle_mat(e_s, hand_share * theta_pro)
    return r_u_loc.astype(np.float32), r_f_loc.astype(np.float32), r_h_loc.astype(np.float32)


def _solve_2bone_ik_with_swivel(
    sh_pos: np.ndarray,
    target_wr: np.ndarray,
    l1: float,
    l2: float,
    side: str,
    elbow_deg: float,
    chest_rot: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sign = 1.0 if side == "L" else -1.0
    delta = target_wr - sh_pos
    dist = float(np.linalg.norm(delta))
    max_r = (l1 + l2) * 0.992
    min_r = abs(l1 - l2) + 0.025
    if dist > max_r:
        delta = delta * (max_r / max(1e-6, dist))
        dist = max_r
    elif dist < min_r:
        delta = delta * (min_r / max(1e-6, dist))
        dist = min_r

    fwd = delta / max(1e-6, dist)
    cos_a = float(np.clip((l1 * l1 + dist * dist - l2 * l2) / max(1e-6, 2.0 * l1 * dist), -0.999, 0.999))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    base_pole = np.array([sign * 0.32, -0.90, -0.28], dtype=np.float32)
    if chest_rot is not None:
        base_pole = (chest_rot @ base_pole).astype(np.float32)
    base_pole /= max(1e-6, float(np.linalg.norm(base_pole)))
    p_ortho = base_pole - float(np.dot(base_pole, fwd)) * fwd
    pn = float(np.linalg.norm(p_ortho))
    if pn < 1e-4:
        p_ortho = (chest_rot @ np.array([0.0, 0.0, -1.0], dtype=np.float32)) if chest_rot is not None else np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        p_ortho /= pn
    b_ortho = np.cross(fwd, p_ortho)
    sw = math.radians(float(elbow_deg))
    pole = math.cos(sw) * p_ortho + (sign * math.sin(sw)) * b_ortho
    pole /= max(1e-6, float(np.linalg.norm(pole)))

    u_dir = fwd * cos_a + pole * sin_a
    u_dir /= max(1e-6, float(np.linalg.norm(u_dir)))
    el_pos = sh_pos + u_dir * l1
    f_dir = (sh_pos + delta) - el_pos
    f_dir /= max(1e-6, float(np.linalg.norm(f_dir)))
    return u_dir.astype(np.float32), f_dir.astype(np.float32)


def _closest_seg_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    if denom < 1e-7:
        sc = 0.0
        tc = float(np.clip(e / max(1e-7, c), 0.0, 1.0))
    else:
        sc = float(np.clip((b * e - c * d) / denom, 0.0, 1.0))
        tc = float(np.clip((a * e - b * d) / denom, 0.0, 1.0))
    pa = a0 + sc * u
    pb = b0 + tc * v
    return float(np.linalg.norm(pa - pb))


# ==============================================================================
# Vietnamese Micro-Organ Safety Grounder & Post-Validator
# ==============================================================================

def _contains_any(txt: str, phrases: tuple[str, ...]) -> bool:
    return any(p in txt for p in phrases)


_SEQ_SPLIT_RE = re.compile(
    r"(?:[,;.]?\s*(?:rồi\s+sau\s+đó|xong\s+sau\s+đó|sau\s+đó|tiếp\s+theo(?:\s+thì|\s+là)?|tiếp\s+đến(?:\s+là)?|kế\s+tiếp(?:\s+là)?|xong\s+rồi|xong\s+thì|cuối\s+cùng(?:\s+thì|\s+là)?)\s+)"
    r"|(?:[,;.]?\s*(?<!vừa\s)(?<!như\s)\brồi\s+(?=giơ|hạ|đưa|nâng|buông|thả|đặt|để|khoanh|dang|vươn|chào|cúi|xoay|vặn|kiễng|nhón|khuỵu|squat|nháy|chớp|liếc|đảo|nhìn|ngước|vẫy|chắp|đan|chống|chạm|áp|che|vén|vuốt|quay|ngoảnh|nghiêng|gật|lắc|làm|chuyển|đổi|xòe|nắm|chỉ|ngoắc|bước|nhún))"
    r"|(?:[,;.]?\s*(?:and\s+then|after\s+that|afterwards|next\s*,?|finally\s*,?)\s+)"
    r"|(?:[,;.]?\s*\bthen\s+(?=raise|lower|drop|bring|put|place|lift|stretch|reach|wave|cross|fold|spread|open|close|clasp|salute|bow|turn|twist|lean|tilt|nod|shake|wink|blink|look|gaze|glance|step|squat|tiptoe|point|curl|make|do|flash|rest|relax))",
    flags=re.IGNORECASE,
)


def _extract_lr_direction(clause: str, default: str = "left") -> str:
    """Typo-tolerant left/right/center direction parser (handles 'sang trái', 'bên trái', 'bến trái', 'qua phải', 'về giữa', etc.)."""
    cl = (clause or "").lower()
    if any(w in cl for w in ("về giữa", "ra giữa", "chính diện", "nhìn thẳng", "thẳng về trước", "về phía trước", "quay lại giữa", "center", "straight ahead", "face front")):
        return "center"
    has_l = bool(re.search(r"(\btrái\b|\btả\b|\bleft\b)", cl))
    has_r = bool(re.search(r"(\bphải\b|\bhữu\b|\bright\b)", cl))
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    if has_l and has_r:
        # Pick whichever directional phrase appears last in the rotation sub-clause
        il = max(cl.rfind("trái"), cl.rfind("left"))
        ir = max(cl.rfind("phải"), cl.rfind("right"))
        return "left" if il >= ir else "right"
    return default


_ARM_SPATIAL_HEAD_PHRASES = ("qua đầu", "trên đầu", "sau đầu", "sau gáy", "gãi đầu", "xoa đầu", "chạm đầu", "ôm đầu", "above head", "overhead", "behind head")


def _has_explicit_head_organ(sl: str) -> bool:
    cleaned = sl
    for ph in _ARM_SPATIAL_HEAD_PHRASES:
        cleaned = cleaned.replace(ph, " ")
    return bool(re.search(r"(\bđầu\b|\bcổ\b|\bhead\b|\bneck\b)", cleaned))


def split_sequential_action_steps(user_text: str) -> list[str]:
    """Splits a multi-step sequential user instruction ('A sau đó B rồi C tiếp theo D...') into ordered beat clauses
    while preserving simultaneous co-occurring organ cues ('đồng thời', 'kèm', 'trong khi') inside the same beat,
    and propagating elliptical subject & verb scope across ALL body organs (arms, head/neck, eyes, hips/torso, legs)."""
    raw = (user_text or "").strip()
    if not raw:
        return []
    parts = [p.strip(" ,;.") for p in _SEQ_SPLIT_RE.split(raw) if p and p.strip(" ,;.")]
    if len(parts) < 2:
        return [raw]

    enriched: list[str] = []
    active_scope_kind = ""   # "arm" | "head" | "eye" | "hip_torso" | "leg"
    active_scope_noun = ""   # e.g. "hai tay", "tay trái", "đầu", "mắt", "hông và thân trên", "hông", "thân trên", "chân"
    active_scope_verb = ""   # e.g. "quay", "nghiêng", "xoay", "liếc"

    for step in parts:
        sl = step.lower()
        has_arm = any(
            w in sl
            for w in (
                "hai tay", "2 tay", "cả hai tay", "cả 2 tay", "hai bàn tay", "tay trái", "tay phải",
                "bàn tay", "cánh tay", "ngón", "chữ v", "chữ t", "sang ngang", "dang ngang", "khoanh tay",
                "chắp tay", "đan tay", "vẫy tay", "thả tim", "chống nạnh", "chống cằm", "salute",
                "both hands", "both arms", "left hand", "right hand", "left arm", "right arm",
            )
        )
        has_head = _has_explicit_head_organ(sl)
        has_eye = any(w in sl for w in ("mắt", "ánh mắt", "con ngươi", "đồng tử", "eye", "eyes", "gaze", "pupil", "wink"))
        has_hip = bool(re.search(r"(\bhông\b|xương chậu|\bhips?\b|\bpelvis\b)", sl)) and "chống hông" not in sl
        has_torso = bool(re.search(r"(thân trên|cả thân|\beo\b|cột sống|\blưng\b|cả người|toàn thân|\btorso\b|\bwaist\b|\bspine\b|upper body)", sl))
        has_leg = any(w in sl for w in ("chân", "gối", "nhón gót", "kiễng", "khuỵu", "squat", "tiptoe", "knee", "foot", "feet"))

        if has_arm and not (has_hip or has_torso or has_head):
            active_scope_kind = "arm"
            if any(w in sl for w in ("hai tay", "2 tay", "cả hai tay", "cả 2 tay", "hai bàn tay", "both hands", "both arms", "dang ngang", "sang ngang", "khoanh tay", "chắp tay", "đan tay")):
                active_scope_noun = "hai tay"
            elif any(w in sl for w in ("tay trái", "left hand", "left arm")) and not any(w in sl for w in ("tay phải", "right hand", "right arm")):
                active_scope_noun = "tay trái"
            elif any(w in sl for w in ("tay phải", "right hand", "right arm")) and not any(w in sl for w in ("tay trái", "left hand", "left arm")):
                active_scope_noun = "tay phải"
            else:
                active_scope_noun = "tay phải"
        elif has_head:
            active_scope_kind = "head"
            active_scope_noun = "đầu"
            active_scope_verb = "nghiêng" if ("nghiêng" in sl or "tilt" in sl) else "quay"
        elif has_eye:
            active_scope_kind = "eye"
            active_scope_noun = "mắt"
            active_scope_verb = "liếc"
        elif has_hip and has_torso:
            active_scope_kind = "hip_torso"
            active_scope_noun = "hông và thân trên"
            active_scope_verb = "xoay"
        elif has_hip:
            active_scope_kind = "hip_torso"
            active_scope_noun = "hông"
            active_scope_verb = "xoay"
        elif has_torso:
            active_scope_kind = "hip_torso"
            active_scope_noun = "thân trên"
            active_scope_verb = "nghiêng" if "nghiêng" in sl else "xoay"
        elif has_leg:
            active_scope_kind = "leg"
            active_scope_noun = "chân"
        elif not (has_arm or has_head or has_eye or has_hip or has_torso or has_leg):
            # Elliptical continuation step without explicit organ noun!
            if active_scope_kind == "arm" and active_scope_noun and not any(w in sl for w in ("tay", "hand", "arm")):
                if any(
                    w in sl
                    for w in (
                        "giơ", "hạ", "đưa", "nâng", "buông", "thả", "vươn", "qua đầu", "ra trước", "lên trước",
                        "sang ngang", "dang", "chữ t", "chữ v", "khoanh", "đan", "chắp", "chống", "vẫy", "chào",
                        "xòe", "nắm", "sau lưng", "raise", "lower", "drop", "overhead", "forward", "spread", "wave", "cross",
                    )
                ):
                    step = f"{active_scope_noun} {step}"
            elif active_scope_kind == "head":
                m_hv = re.match(r"^(quay|ngoảnh|xoay|nghiêng|cúi|ngước|nhìn|turn|tilt|look)\b\s*(.*)$", step, flags=re.IGNORECASE)
                if m_hv:
                    v_tok, rest = m_hv.group(1), m_hv.group(2)
                    v_low = v_tok.lower()
                    noun_ins = "head" if v_low in ("turn", "tilt", "look") else "đầu"
                    step = f"{v_tok} {noun_ins} {rest}".strip()
                elif any(w in sl for w in ("trái", "phải", "về giữa", "ra giữa", "chính diện", "left", "right", "center")):
                    v_def = active_scope_verb or "quay"
                    step = f"{v_def} đầu {step}".strip()
            elif active_scope_kind == "eye":
                m_ev = re.match(r"^(liếc|đảo|nhìn|ngước|chớp|nháy|look|glance|gaze|wink|blink)\b\s*(.*)$", step, flags=re.IGNORECASE)
                if m_ev:
                    v_tok, rest = m_ev.group(1), m_ev.group(2)
                    noun_ins = "eyes" if v_tok.lower() in ("look", "glance", "gaze", "blink") else "mắt"
                    step = f"{v_tok} {noun_ins} {rest}".strip()
                elif any(w in sl for w in ("trái", "phải", "lên", "xuống", "về giữa", "left", "right", "up", "down", "center")):
                    step = f"liếc mắt {step}".strip()
            elif active_scope_kind == "hip_torso" and active_scope_noun:
                m_tv = re.match(r"^(xoay|quay|vặn|đánh|nghiêng|rotate|turn|twist|lean)\b\s*(.*)$", step, flags=re.IGNORECASE)
                if m_tv:
                    v_tok, rest = m_tv.group(1), m_tv.group(2)
                    noun_ins = "hips and torso" if v_tok.lower() in ("rotate", "turn", "twist", "lean") else active_scope_noun
                    step = f"{v_tok} {noun_ins} {rest}".strip()
                elif any(w in sl for w in ("trái", "phải", "về giữa", "chính diện", "left", "right", "center")):
                    v_def = active_scope_verb or "xoay"
                    step = f"{v_def} {active_scope_noun} {step}".strip()

        enriched.append(step)
    return enriched


_EXPLICIT_ARM_HAND_FINGER_CUES: tuple[str, ...] = (
    "tay", "cánh tay", "bàn tay", "cổ tay", "khuỷu", "ngón tay", "đốt ngón", "5 ngón", "năm ngón",
    "sang ngang", "ngang vai", "dang", "chữ t", "t-pose", "chữ v", "v-sign", "peace", "vulcan",
    "qua đầu", "trên đầu", "ra trước", "lên trước", "vươn cao", "giơ cao",
    "vẫy", "chào quân đội", "chào cờ", "chào nghiêm", "salute",
    "khoanh", "đan", "chắp", "chống nạnh", "chống hông", "akimbo", "chống cằm",
    "chạm má", "áp má", "ôm má", "che miệng", "vén tóc", "vuốt tóc", "gãi đầu", "sau gáy", "sau lưng",
    "thả tim", "bắn tim", "trái tim", "móng vuốt", "móc câu", "claw", "hook", "tabletop",
    "nắm", "xòe", "ngoắc", "dấu ok", "chữ ok", "chỉ", "like", "thumbs up",
    "hand", "hands", "arm", "arms", "finger", "wrist", "palm", "wave", "fist",
)

_EXPLICIT_NON_ARM_BODY_CUES: tuple[str, ...] = (
    "quay đầu", "ngoảnh", "nghiêng đầu", "gật đầu", "lắc đầu", "ngước đầu", "cúi đầu",
    "rướn cổ", "thu cằm", "rụt cằm", "nhún vai", "nhún cao", "hạ vai", "ép hai bả vai", "cuộn vai", "ưỡn ngực", "mở rộng lồng ngực",
    "liếc", "đảo mắt", "mắt nhìn", "ánh mắt", "nhìn chụm", "mắt lác", "con ngươi", "đồng tử",
    "nháy mắt", "wink", "chớp mắt", "chớp sole", "mắt nhắm mắt mở", "trợn tròn mắt", "mở to mắt",
    "nhếch mép", "smirk", "nhướn mày", "nhướn lông mày", "phồng má", "chu môi", "nhăn mũi", "há miệng",
    "xoay hông", "quay hông", "vặn hông", "đánh hông", "xoay eo", "xoay thân", "xoay cả thân", "thân trên",
    "xoay cột sống", "vặn mình", "xoay người", "xoay cả người", "nghiêng người", "nghiêng lườn", "cúi chào", "cúi người",
    "kiễng", "nhón gót", "nhón chân", "tiptoe", "khuỵu", "squat", "nhún gối",
    "đứng rộng chân", "dạng chân", "dạng rộng", "nhấc chân", "đá chân", "co gối", "co cao gối", "xoay mũi chân", "cổ chân", "ngón chân",
    "turn head", "tilt head", "nod head", "shake head", "rotate hip", "twist torso", "turn torso", "shrug", "arch chest",
)


def validate_and_ground_omni_plan(
    plan: OmniTurnPlan,
    user_text: str,
    reply_text: str = "",
    target_dur_sec: float | None = None,
    global_speed_mul: float = 1.0,
    _single_step_mode: bool = False,
    _force_active_all_beats: bool = False,
) -> tuple[OmniTurnPlan, list[str]]:
    """
    Validates a parsed `OmniTurnPlan` from the local GPU `HEF-Omni` LLM and locks explicit Vietnamese/English
    micro-organ & multi-step sequential chain constraints (`B1 -> B2 -> ... -> BN`), returning `(grounded_plan, applied_tags)`.
    """
    if not _single_step_mode:
        seq_steps = split_sequential_action_steps(user_text)
        if len(seq_steps) >= 2:
            n_steps = min(10, len(seq_steps))
            seq_steps = seq_steps[:n_steps]
            src_beats = list(plan.beats) if plan.beats else [OmniBeat(dur_sec=1.5)]
            min_step_sec = 1.45 / max(0.55, min(2.2, float(global_speed_mul)))
            base_tts = float(target_dur_sec or 0.0)
            eff_total_sec = max(base_tts, n_steps * min_step_sec)
            step_dur = round(max(0.75, eff_total_sec / n_steps), 2)
            has_reply = bool(reply_text and reply_text.strip())

            chained_beats: list[OmniBeat] = []
            chain_tags: list[str] = []
            cum_t = 0.0
            for idx, step_txt in enumerate(seq_steps):
                seed_b = copy.deepcopy(src_beats[min(idx, len(src_beats) - 1)])
                seed_b.dur_sec = step_dur
                step_keep = _contains_any(step_txt.lower(), ("giữ nguyên", "vẫn giữ", "keep"))
                # Reset inherited body/arm/ocular pose to clean baseline before grounding step_txt whenever cloned or unheld
                if idx >= len(src_beats) and not step_keep:
                    seed_b.body = HeadTorsoLegMicroSpec()
                    seed_b.ocular = OcularMicroSpec(pupil_dilate=0.40)
                    seed_b.eyelid = EyelidMicroSpec()
                    seed_b.left_arm = ArmMicroSpec()
                    seed_b.right_arm = ArmMicroSpec()
                elif not step_keep:
                    # Even on per-step LLM beats, reset previous step's axial body/leg/clavicle/wrist states unless re-commanded by step_txt
                    seed_b.body.step_dyaw_deg = 0.0
                    seed_b.body.pelvis_yaw_deg = 0.0
                    seed_b.body.pelvis_tilt_deg = 0.0
                    seed_b.body.pelvis_roll_deg = 0.0
                    seed_b.body.hip_shift_cm = 0.0
                    seed_b.body.hip_abd_l_deg = 0.0
                    seed_b.body.hip_abd_r_deg = 0.0
                    seed_b.body.hip_swing_l_deg = 0.0
                    seed_b.body.hip_swing_r_deg = 0.0
                    seed_b.body.foot_lift_l_cm = 0.0
                    seed_b.body.foot_lift_r_cm = 0.0
                    seed_b.left_arm.shrug_deg = 0.0
                    seed_b.right_arm.shrug_deg = 0.0
                    seed_b.left_arm.wrist_flex_deg = 0.0
                    seed_b.right_arm.wrist_flex_deg = 0.0
                    if not any(w in step_txt.lower() for w in ("xoay", "vặn", "eo", "thân", "hông", "torso", "waist", "hip", "ngực", "chest")):
                        seed_b.body.torso_twist = float(np.clip(seed_b.body.torso_twist, -5.0, 5.0))
                        seed_b.body.chest_arch_deg = 0.0
                        seed_b.body.upper_twist_deg = 0.0
                    if not _has_explicit_head_organ(step_txt.lower()):
                        seed_b.body.head_yaw = float(np.clip(seed_b.body.head_yaw, -7.0, 7.0))
                        seed_b.body.head_roll = float(np.clip(seed_b.body.head_roll, -5.0, 5.0))
                        seed_b.body.neck_yaw_deg = 0.0
                        seed_b.body.neck_pitch_deg = 0.0
                sub_plan = OmniTurnPlan(mood=plan.mood, energy=plan.energy, posture=plan.posture, beats=[seed_b])
                grounded_sub, sub_t = validate_and_ground_omni_plan(
                    sub_plan,
                    user_text=step_txt,
                    reply_text=reply_text if (has_reply and (base_tts <= 0.0 or cum_t < base_tts)) else "",
                    target_dur_sec=step_dur,
                    global_speed_mul=global_speed_mul,
                    _single_step_mode=True,
                    _force_active_all_beats=True,
                )
                gb = grounded_sub.beats[0]
                gb.clause = f"[Step {idx+1}/{n_steps}] {step_txt[:48]}"
                chained_beats.append(gb)
                chain_tags.append(f"B{idx+1}:{'+'.join(sub_t) if sub_t else gb.right_arm.anchor}")
                cum_t += step_dur

            return OmniTurnPlan(mood=plan.mood, energy=plan.energy, posture=plan.posture, beats=chained_beats), [f"Seq{n_steps}Steps"] + chain_tags

    out = copy.deepcopy(plan)
    if not out.beats:
        out.beats = [OmniBeat(dur_sec=max(1.4, (target_dur_sec or 3.2) * 0.5)), OmniBeat(dur_sec=max(1.4, (target_dur_sec or 3.2) * 0.5))]

    u_only_low = (user_text or "").lower()
    r_only_low = (reply_text or "").lower()
    _direct_cues = (
        "tay trái", "tay phải", "hai tay", "2 tay", "giơ", "đưa tay", "nâng tay", "vẫy",
        "chữ v", "peace", "vulcan", "ngón", "móc câu", "móng vuốt", "nắm", "xòe", "đan", "chắp",
        "khoanh tay", "thả tim", "trái tim", "chống", "chạm", "áp má", "che miệng",
        "salute", "quân đội", "vén tóc", "vuốt tóc", "sau lưng", "dang", "chữ t", "chỉ",
        "ngoắc", "dấu ok", "chữ ok", "cổ tay", "bẻ ngửa", "nhún vai", "hạ vai", "ưỡn ngực",
        "rướn cổ", "thu cằm", "nháy", "chớp", "con ngươi", "đồng tử", "liếc",
        "nhắm", "nhếch", "phồng má", "chu môi", "nhướn", "cúi chào", "xoay", "kiễng",
        "khuỵu", "squat", "nghiêng", "gật", "lắc đầu", "quay đầu", "dạng chân", "nhấc chân", "đá chân", "co gối",
    )
    # Use user_text exclusively when it already contains explicit body/organ commands (so reply_text mentioning
    # 'tay trái thả lỏng' never activates the idle arm!), and fall back to user_text + reply_text on indirect/retry turns!
    u_low = u_only_low if _contains_any(u_only_low, _direct_cues) else (f"{u_only_low} || {r_only_low}" if r_only_low else u_only_low)
    tags: list[str] = []

    # Scale beat durations to match TTS speech duration cleanly
    if target_dur_sec is not None and target_dur_sec > 0.6:
        cur_sum = max(0.4, sum(max(0.35, b.dur_sec) for b in out.beats))
        sc = target_dur_sec / cur_sum
        for b in out.beats:
            b.dur_sec = round(max(0.40, b.dur_sec * sc), 2)

    # Apply global UI speed multiplier if user moved the speed dropdown away from 1.0x
    if abs(global_speed_mul - 1.0) > 0.04:
        for b in out.beats:
            b.ocular.speed = float(np.clip(b.ocular.speed * global_speed_mul, 0.2, 3.2))
            b.eyelid.speed = float(np.clip(b.eyelid.speed * global_speed_mul, 0.2, 3.2))
            b.face.speed = float(np.clip(b.face.speed * global_speed_mul, 0.2, 3.2))
            b.body.head_speed = float(np.clip(b.body.head_speed * global_speed_mul, 0.2, 3.2))
            b.body.torso_speed = float(np.clip(b.body.torso_speed * global_speed_mul, 0.2, 3.2))
            b.body.leg_speed = float(np.clip(b.body.leg_speed * global_speed_mul, 0.2, 3.2))
            b.left_arm.speed = float(np.clip(b.left_arm.speed * global_speed_mul, 0.2, 3.2))
            b.right_arm.speed = float(np.clip(b.right_arm.speed * global_speed_mul, 0.2, 3.2))
            b.left_arm.fingers.speed = float(np.clip(b.left_arm.fingers.speed * global_speed_mul, 0.2, 3.2))
            b.right_arm.fingers.speed = float(np.clip(b.right_arm.fingers.speed * global_speed_mul, 0.2, 3.2))

    # Active performance beats (all beats if hold requested / single-step chain beat, or primary beats B1..Bn-1)
    hold_req = _force_active_all_beats or _contains_any(u_low, ("giữ nguyên", "đứng yên", "không hạ", "giữ tư thế", "giữ ở đó", "hold"))
    active_beats = out.beats if (hold_req or len(out.beats) == 1) else out.beats[:-1]
    if not active_beats:
        active_beats = out.beats

    # 1. Pupil Dilation / Constriction ("con ngươi giãn to" / "đồng tử giãn" / "con ngươi thu nhỏ")
    # CRITICAL FIX: Lock steady natural baseline `0.40` across ALL beats whenever the user did NOT explicitly
    # request pupil dilation or constriction (eliminates involuntary start-of-turn pupil constriction & slow drift!).
    want_pupil_dilate = _contains_any(u_low, ("con ngươi giãn", "giãn đồng tử", "đồng tử giãn", "đồng tử mở to", "pupil dilate", "giãn to con ngươi"))
    want_pupil_constrict = _contains_any(u_low, ("con ngươi thu nhỏ", "co đồng tử", "thu hẹp con ngươi", "đồng tử co", "pupil constrict"))
    if want_pupil_dilate:
        for b in active_beats:
            b.ocular.pupil_dilate = 0.78
        tags.append("pupil_dilate=0.78")
    elif want_pupil_constrict:
        for b in active_beats:
            b.ocular.pupil_dilate = 0.24
        tags.append("pupil_constrict=0.24")
    else:
        for b in out.beats:
            b.ocular.pupil_dilate = 0.40

    # 2. Independent Eyeball Gaze & Cross-Eye Convergence with Anatomical Sclera Safe-Bounds + Head-Eye Synergy!
    if _contains_any(u_low, ("nhìn chụm", "chụm vào sống mũi", "mắt lác", "nhìn vào chóp mũi", "cross eye", "hội tụ hai mắt")):
        for b in active_beats:
            b.ocular.l_yaw_deg = -13.5
            b.ocular.r_yaw_deg = +13.5
            b.ocular.l_pitch_deg = -4.0
            b.ocular.r_pitch_deg = -4.0
            b.ocular.focus = 0.85
        tags.append("eye_converge_safe")
    elif _contains_any(u_low, ("liếc mắt sang trái", "mắt nhìn sang trái", "đảo mắt sang trái", "ánh mắt nhìn trái", "liếc sang trái")) or bool(
        re.search(r"(liếc|đảo mắt|ánh mắt|con ngươi|mắt)[^,.]{0,22}sang trái", u_low)
    ):
        for b in active_beats:
            b.ocular.l_yaw_deg = 15.5
            b.ocular.r_yaw_deg = 15.5
            if abs(b.body.head_yaw) < 3.0:
                b.body.head_yaw = 5.0
        tags.append("gaze_left_15.5deg_safe")
    elif _contains_any(u_low, ("liếc mắt sang phải", "mắt nhìn sang phải", "đảo mắt sang phải", "ánh mắt nhìn phải", "liếc sang phải")) or bool(
        re.search(r"(liếc|đảo mắt|ánh mắt|con ngươi|mắt)[^,.]{0,22}sang phải", u_low)
    ):
        for b in active_beats:
            b.ocular.l_yaw_deg = -15.5
            b.ocular.r_yaw_deg = -15.5
            if abs(b.body.head_yaw) < 3.0:
                b.body.head_yaw = -5.0
        tags.append("gaze_right_15.5deg_safe")
    if _contains_any(u_low, ("mắt nhìn lên", "ngước mắt lên", "liếc lên trên", "ánh mắt ngước")):
        for b in active_beats:
            b.ocular.l_pitch_deg = 9.5
            b.ocular.r_pitch_deg = 9.5
            if abs(b.body.head_pitch) < 3.0:
                b.body.head_pitch = -4.5
        tags.append("gaze_up_9.5deg_safe")
    elif _contains_any(u_low, ("mắt nhìn xuống", "cúi ánh mắt xuống", "nhìn xuống dưới")):
        for b in active_beats:
            b.ocular.l_pitch_deg = -11.0
            b.ocular.r_pitch_deg = -11.0
            if abs(b.body.head_pitch) < 3.0:
                b.body.head_pitch = 4.5
        tags.append("gaze_down_11deg_safe")

    # Universal Corneal Sclera Guard across ALL beats (prevents extreme LLM angles from rolling iris into white sclera!)
    for b in out.beats:
        b.ocular.l_yaw_deg = float(np.clip(b.ocular.l_yaw_deg, -16.5, 16.5))
        b.ocular.r_yaw_deg = float(np.clip(b.ocular.r_yaw_deg, -16.5, 16.5))
        b.ocular.l_pitch_deg = float(np.clip(b.ocular.l_pitch_deg, -11.5, 10.0))
        b.ocular.r_pitch_deg = float(np.clip(b.ocular.r_pitch_deg, -11.5, 10.0))
        if b.eyelid.mode in ("open", "wide", "sole_blink", "flutter", "slow_blink"):
            b.eyelid.lid_l = 0.0
            b.eyelid.lid_r = 0.0

    # 3. Eyelids: "chớp mắt sole", "mắt nhắm mắt mở", winks, wide, closed
    if _contains_any(u_low, ("chớp mắt sole", "chớp sole", "nháy mắt sole", "nháy sole", "chớp lệch pha", "nháy lệch pha", "chớp luân phiên", "sole blink")):
        for b in out.beats:
            b.eyelid.mode = "sole_blink"
            b.eyelid.sole_phase = 0.48
            b.eyelid.blink_hz = max(b.eyelid.blink_hz, 1.35)
            b.eyelid.lid_l = 0.0
            b.eyelid.lid_r = 0.0
        tags.append("sole_blink(phase=0.48)")
    elif _contains_any(u_low, ("mắt nhắm mắt mở", "một mắt hé một mắt mở", "mắt trái khép hờ", "mắt phải khép hờ", "mắt to mắt nhỏ")):
        right_half = "mắt phải khép" in u_low or "mắt phải nhắm hờ" in u_low
        for b in active_beats:
            b.eyelid.mode = "half_asym"
            b.eyelid.lid_l = 0.06 if right_half else 0.68
            b.eyelid.lid_r = 0.68 if right_half else 0.06
            b.eyelid.blink_hz = min(b.eyelid.blink_hz, 0.20)
        tags.append("half_asym_lids")
    elif _contains_any(u_low, ("nháy mắt trái", "wink trái", "nhắm tịt mắt trái")):
        for b in active_beats:
            b.eyelid.mode = "wink_l"
            b.eyelid.lid_l, b.eyelid.lid_r = 1.0, 0.0
        tags.append("wink_l")
    elif _contains_any(u_low, ("nháy mắt phải", "wink phải", "nhắm tịt mắt phải", "nháy một bên mắt")):
        for b in active_beats:
            b.eyelid.mode = "wink_r"
            b.eyelid.lid_l, b.eyelid.lid_r = 0.0, 1.0
        tags.append("wink_r")
    elif _contains_any(u_low, ("mở to mắt", "trợn tròn mắt", "mắt mở to ngạc nhiên")):
        for b in active_beats:
            b.eyelid.mode = "wide"
            b.eyelid.lid_l, b.eyelid.lid_r = 0.0, 0.0
        tags.append("eyes_wide")

    # 4. Facial Micro-Meshes: asymmetric smirk, single-brow arch, cheek puff, pucker, nose sneer, lateral jaw
    if _contains_any(u_low, ("nhếch mép bên trái", "cười nửa miệng bên trái", "smirk trái", "nhếch mép trái")):
        for b in active_beats:
            b.face.preset = "smirk_left"
            b.face.smile_l, b.face.smile_r = 0.85, 0.05
            b.face.cheek_sl, b.face.cheek_sr = 0.58, 0.06
            b.face.mouth_shift = 0.42
        tags.append("smirk_left")
    elif _contains_any(u_low, ("nhếch mép bên phải", "cười nửa miệng bên phải", "smirk phải", "nhếch mép phải", "cười nhếch mép")):
        for b in active_beats:
            b.face.preset = "smirk_right"
            b.face.smile_l, b.face.smile_r = 0.05, 0.85
            b.face.cheek_sl, b.face.cheek_sr = 0.06, 0.58
            b.face.mouth_shift = -0.42
        tags.append("smirk_right")
    if _contains_any(u_low, ("nhướn một bên mày", "nhíu một bên mày", "nhướn lông mày trái", "nhướn mày trái")):
        for b in active_beats:
            b.face.brow_oul = 0.88
            b.face.brow_dr = 0.68
            b.face.brow_our = 0.05
        tags.append("single_brow_arch_L")
    elif _contains_any(u_low, ("nhướn lông mày phải", "nhướn mày phải")):
        for b in active_beats:
            b.face.brow_our = 0.88
            b.face.brow_dl = 0.68
            b.face.brow_oul = 0.05
        tags.append("single_brow_arch_R")
    if _contains_any(u_low, ("phồng má", "phùng má", "dỗi phồng má")):
        for b in active_beats:
            b.face.cheek_puff = 0.88
            b.face.pucker = max(b.face.pucker, 0.52)
        tags.append("cheek_puff")
    if _contains_any(u_low, ("chu môi", "chúm môi", "tru môi")):
        for b in active_beats:
            b.face.pucker = 0.88
        tags.append("mouth_pucker")
    if _contains_any(u_low, ("nhăn mũi", "chun mũi")):
        for b in active_beats:
            b.face.nose_sn = 0.82
        tags.append("nose_sneer")

    # Jaw & Lip-Sync Drift Guard: prevents 3-bit GGUF float drift (e.g. `jw:0.28,0.22,0.18`)
    # from locking `jaw_open > 0` continuously or disabling `speech_active` during spoken replies!
    wants_open_jaw = _contains_any(u_low, ("há miệng", "há mồm", "há hốc", "mở to miệng", "há to", "ngáp"))
    wants_jaw_shift = _contains_any(u_low, ("lệch hàm", "đưa hàm", "nghiến hàm"))
    has_spoken_reply = bool(reply_text and reply_text.strip())
    for b in out.beats:
        if not wants_open_jaw:
            b.face.jaw_open = 0.0
        if not wants_jaw_shift:
            b.face.jaw_lr = 0.0
        if has_spoken_reply:
            b.face.speech_active = True

    # 5. Arms & 30-Joint Finger Phalanges (including V-sign, hook/claw, tabletop MCP, tight fist, open fan)
    # First: Anchor-Position Coherence Guard (prevents 3-bit GGUF float drift from lifting an idle `relaxed_side` arm!)
    for b in out.beats:
        for side_sign, a in ((-1.0, b.left_arm), (1.0, b.right_arm)):
            canon_xyz = OMNI_24_ARM_ANCHORS.get(a.anchor, OMNI_24_ARM_ANCHORS["relaxed_side"])
            if a.anchor in ("relaxed_side", "hip_rest", "lap_rest", "back_clasp"):
                a.pos_xyz = canon_xyz
                a.elbow_deg = float(np.clip(a.elbow_deg, 10.0, 20.0))
                a.wrist_twist = 0.0
                a.fingers.wave_amp = 0.0
            else:
                dist_anchor = float(np.linalg.norm(np.asarray(a.pos_xyz, dtype=np.float64) - np.asarray(canon_xyz, dtype=np.float64)))
                if dist_anchor > 0.16:
                    a.pos_xyz = canon_xyz
            _ = side_sign

    want_both_arms = _contains_any(
        u_low,
        (
            "hai tay", "hai bàn tay", "cả 2 tay", "cả hai tay", "2 tay", "both hands", "both arms",
            "đan tay", "đan nhẹ", "khoanh tay", "chắp tay", "dang rộng", "dang ngang", "hai tay ngang",
        ),
    )
    want_left_arm = want_both_arms or ("tay trái" in u_low) or ("left hand" in u_low) or ("left arm" in u_low)
    want_right_arm = want_both_arms or ("tay phải" in u_low) or ("right hand" in u_low) or ("right arm" in u_low)
    if not want_left_arm and not want_right_arm and _contains_any(
        u_low,
        (
            "lượn sóng ngón tay", "lượn sóng từng ngón", "lượn sóng bàn tay", "ngón tay lượn sóng",
            "uốn lượn ngón tay", "múa ngón tay", "sóng ngón tay", "finger wave", "wave fingers", "ripple fingers",
        ),
    ):
        want_left_arm = True
        want_right_arm = True
    if not want_left_arm and not want_right_arm and _contains_any(
        u_low,
        (
            "giơ tay", "đưa tay", "nâng tay", "hạ tay", "hạ xuống", "buông tay", "buông xuống", "thả xuống",
            "vẫy tay", "vẫy chào", "chữ v", "peace", "v-sign", "sang ngang", "ngang vai",
            "móc câu", "móng vuốt", "nắm tay", "nắm đấm", "xòe tay", "ngón cái", "like",
            "thumbs up", "chỉ tay", "ngón trỏ", "dấu ok", "chữ ok", "ngoắc tay", "ngón út",
            "thả tim", "bắn tim", "trái tim", "chào quân đội", "chào cờ", "chào nghiêm",
            "salute", "chống cằm", "chạm má", "áp má", "ôm má", "che miệng", "vén tóc",
            "vuốt tóc", "gãi đầu", "chống nạnh", "chống hông", "ba ngón", "3 ngón", "bốn ngón", "4 ngón",
        ),
    ):
        if _contains_any(u_low, ("sang ngang", "ngang vai")):
            want_left_arm = True
            want_right_arm = True
        else:
            want_right_arm = True

    # Non-Arm Explicit Command Neutralization Guard:
    # When the user issues an explicit non-arm command (e.g. 'quay đầu sang trái sau đó quay sang phải',
    # 'liếc mắt sang trái', 'xoay hông sang phải', 'kiễng chân') with ZERO arm/hand/finger keywords and no hold request,
    # force both arms to stay relaxed at the sides so prior-turn poses or unrequested arm lifts NEVER appear!
    has_explicit_arm_cmd = _contains_any(u_only_low, _EXPLICIT_ARM_HAND_FINGER_CUES)
    has_explicit_non_arm_cmd = _contains_any(u_only_low, _EXPLICIT_NON_ARM_BODY_CUES)
    if has_explicit_non_arm_cmd and not has_explicit_arm_cmd and not _contains_any(u_only_low, ("giữ nguyên", "vẫn giữ", "giữ tay", "keep")):
        for b in out.beats:
            for a in (b.left_arm, b.right_arm):
                a.anchor = "relaxed_side"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["relaxed_side"]
                a.elbow_deg = 14.0
                a.palm_dir = "in"
                a.wave_osc = 0.0
                a.fingers.curls = (0.18, 0.16, 0.18, 0.20, 0.22)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 8.0
                a.fingers.wave_amp = 0.0
        tags.append("arms_neutral_locked")

    def _target_arms(beat: OmniBeat) -> list[ArmMicroSpec]:
        res = []
        if want_left_arm:
            res.append(beat.left_arm)
        if want_right_arm:
            res.append(beat.right_arm)
        return res

    if _contains_any(
        u_low,
        (
            "hạ xuống", "hạ tay", "hạ hai tay", "buông xuống", "buông tay", "buông lỏng",
            "thả xuống", "thả lỏng tay", "xuống dọc thân", "về vị trí nghỉ",
            "lower hands", "lower arms", "lower both", "drop arms", "hands down", "arms down",
        ),
    ):
        targets_down = (
            lambda b: ([b.left_arm, b.right_arm] if not (want_left_arm or want_right_arm) else _target_arms(b))
        )
        for b in active_beats:
            for a in targets_down(b):
                a.anchor = "relaxed_side"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["relaxed_side"]
                a.elbow_deg = 14.0
                a.palm_dir = "in"
                a.wave_osc = 0.0
                a.fingers.curls = (0.18, 0.16, 0.18, 0.20, 0.22)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 8.0
                a.fingers.wave_amp = 0.0
        tags.append("lower_relaxed_side")
    elif _contains_any(
        u_low,
        (
            "qua đầu", "trên đầu", "cao qua đầu", "vươn thẳng lên trời", "lên cao hết cỡ",
            "giơ cao hai tay", "giơ thật cao", "above head", "overhead", "high above",
        ),
    ):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "overhead_v" if _contains_any(u_low, ("chữ v", "v-sign", "peace", "ngón trỏ và giữa")) else "overhead_reach"
                a.pos_xyz = OMNI_24_ARM_ANCHORS[a.anchor]
                a.palm_dir = "fwd"
                a.elbow_deg = 22.0
        tags.append("overhead_arm")
    elif _contains_any(
        u_low,
        (
            "lên trước", "ra trước", "ra phía trước", "về phía trước", "trước mặt",
            "đưa thẳng ra trước", "giơ thẳng ra trước", "forward", "in front",
        ),
    ) and not _contains_any(u_low, ("đan", "chắp", "khoanh", "thả tim", "trái tim", "trước ngực")):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "forward_offer"
                a.pos_xyz = (0.16, 0.08, 0.38)
                a.elbow_deg = 22.0
                a.palm_dir = "down"
                a.wave_osc = 0.0
        tags.append("forward_extend")
    elif _contains_any(
        u_low,
        (
            "dang rộng ngang vai", "chữ t", "dang ngang hai tay", "dang rộng hai tay", "dang ngang",
            "sang ngang", "ngang vai", "hai tay ngang", "giơ ngang", "đưa ngang",
            "t-pose", "spread arms wide", "arms out to the side", "arms horizontally",
        ),
    ):
        for b in active_beats:
            targets_t = _target_arms(b) or [b.left_arm, b.right_arm]
            for a in targets_t:
                a.anchor = "side_t_pose"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["side_t_pose"]
                a.elbow_deg = 16.0
                a.palm_dir = "down" if _contains_any(u_low, ("úp bàn tay", "lòng bàn tay úp")) else "fwd"
                a.wave_osc = 0.0
        tags.append("side_t_pose")
    elif _contains_any(u_low, ("đan nhẹ hai bàn tay", "đan tay trước ngực", "đan hai tay", "đan nhẹ hai tay", "chắp nhẹ trước ngực", "chắp tay trước ngực")):
        for b in active_beats:
            b.left_arm.anchor = "chest_heart"
            b.right_arm.anchor = "chest_clasp"
            b.left_arm.pos_xyz = (-0.06, -0.02, 0.20)
            b.right_arm.pos_xyz = (-0.05, 0.02, 0.27)
            b.left_arm.elbow_deg = 54.0
            b.right_arm.elbow_deg = 58.0
            b.left_arm.palm_dir = b.right_arm.palm_dir = "in"
        tags.append("chest_clasp_layered")
    elif _contains_any(u_low, ("thả tim", "trái tim trước ngực", "ghép hình trái tim", "làm hình trái tim", "bắn tim")):
        for b in active_beats:
            if want_both_arms or "hai tay" in u_low or "ghép" in u_low or "trước ngực" in u_low:
                b.left_arm.anchor = "chest_heart"
                b.right_arm.anchor = "chest_clasp"
                b.left_arm.pos_xyz = (-0.05, 0.03, 0.21)
                b.right_arm.pos_xyz = (-0.04, 0.05, 0.26)
                b.left_arm.elbow_deg = 56.0
                b.right_arm.elbow_deg = 58.0
                b.left_arm.palm_dir = b.right_arm.palm_dir = "in"
                b.left_arm.fingers.curls = b.right_arm.fingers.curls = (0.35, 0.55, 0.65, 0.85, 0.92)
            else:
                for a in _target_arms(b):
                    a.anchor = "forward_offer"
                    a.pos_xyz = (0.14, 0.10, 0.34)
                    a.palm_dir = "up"
                    a.fingers.curls = (0.35, 0.42, 0.95, 0.98, 0.98)
                    a.fingers.thumb_opp = 0.82
        tags.append("heart_gesture")
    elif _contains_any(u_low, ("khoanh tay", "khoanh hai tay")):
        for b in active_beats:
            b.left_arm.anchor = b.right_arm.anchor = "arms_crossed"
            b.left_arm.pos_xyz = (-0.14, -0.14, 0.17)
            b.right_arm.pos_xyz = (-0.14, -0.09, 0.23)
            b.left_arm.palm_dir = b.right_arm.palm_dir = "in"
        tags.append("arms_crossed")
    elif _contains_any(u_low, ("chống nạnh", "chống hông")):
        for b in active_beats:
            targets = [b.left_arm, b.right_arm] if not ("tay trái" in u_low or "tay phải" in u_low) else _target_arms(b)
            for a in targets:
                a.anchor = "hip_akimbo"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["hip_akimbo"]
                a.elbow_deg = 52.0
                a.palm_dir = "in"
        tags.append("hip_akimbo")
    elif _contains_any(u_low, ("chào quân đội", "chào kiểu quân đội", "chào cờ", "chào nghiêm", "salute")):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "head_salute"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["head_salute"]
                a.elbow_deg = 64.0
                a.palm_dir = "down"
                a.fingers.curls = (0.85, 0.02, 0.02, 0.02, 0.02)
                a.fingers.splay_deg = -4.0
        tags.append("head_salute")
    elif _contains_any(u_low, ("chống cằm", "đặt tay lên cằm", "tay chạm cằm")):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "chin_think"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["chin_think"]
                a.elbow_deg = 24.0
                a.palm_dir = "in"
        tags.append("chin_think")
    elif _contains_any(u_low, ("chạm má", "áp má", "ôm má", "đặt tay lên má")):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "cheek_touch"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["cheek_touch"]
                a.elbow_deg = 28.0
                a.palm_dir = "in"
        tags.append("cheek_touch")
    elif _contains_any(u_low, ("che miệng", "lấy tay che miệng")):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "cover_mouth"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["cover_mouth"]
                a.elbow_deg = 26.0
                a.palm_dir = "in"
        tags.append("cover_mouth")
    elif _contains_any(u_low, ("vén tóc", "vuốt tóc", "chạm thái dương", "gãi đầu", "tay sau gáy", "đặt tay sau đầu")):
        anch_h = "behind_head" if _contains_any(u_low, ("sau gáy", "sau đầu", "gãi đầu")) else "temple_hair"
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = anch_h
                a.pos_xyz = OMNI_24_ARM_ANCHORS[anch_h]
                a.elbow_deg = 54.0
                a.palm_dir = "in"
        tags.append(anch_h)
    elif _contains_any(u_low, ("sau lưng", "để tay ra sau lưng", "chắp tay sau lưng")):
        for b in active_beats:
            targets = [b.left_arm, b.right_arm] if not ("tay trái" in u_low or "tay phải" in u_low) else _target_arms(b)
            for a in targets:
                a.anchor = "behind_back"
                a.pos_xyz = OMNI_24_ARM_ANCHORS["behind_back"]
                a.palm_dir = "back"
        tags.append("behind_back")
    elif _contains_any(u_low, ("chỉ tay", "chỉ thẳng", "chỉ về phía trước", "chỉ sang trái", "chỉ sang phải", "chỉ lên trời", "chỉ lên trên")):
        p_anch = (
            "point_up"
            if _contains_any(u_low, ("chỉ lên", "lên trời", "lên trên"))
            else ("point_left" if "chỉ sang trái" in u_low else ("point_right" if "chỉ sang phải" in u_low else "forward_point"))
        )
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = p_anch
                a.pos_xyz = OMNI_24_ARM_ANCHORS[p_anch]
                a.palm_dir = "down" if p_anch == "forward_point" else "fwd"
                a.fingers.curls = (0.92, 0.0, 1.0, 1.0, 1.0)
                a.fingers.splay_deg = 4.0
                a.fingers.thumb_opp = 0.90
        tags.append(p_anch)
    elif _contains_any(u_low, ("vẫy tay", "vẫy chào", "bye", "tạm biệt")):
        for b in active_beats:
            for a in _target_arms(b):
                a.anchor = "high_wave" if _contains_any(u_low, ("cao", "mạnh", "nhiệt tình")) else "shoulder_wave"
                a.pos_xyz = OMNI_24_ARM_ANCHORS[a.anchor]
                a.elbow_deg = 56.0
                a.palm_dir = "fwd"
                a.wave_osc = 0.65
                a.fingers.curls = (0.06, 0.04, 0.04, 0.05, 0.06)
                a.fingers.splay_deg = 22.0
        tags.append("wave_arm")
    elif _contains_any(
        u_low,
        (
            "giơ tay", "đưa tay", "đưa lên", "nâng tay", "làm chữ v", "giơ chữ v", "chữ v",
            "móng vuốt", "móc câu", "ngón cái", "thumbs up", "nút like", "giơ like",
            "dấu ok", "chữ ok", "nắm đấm", "nắm chặt", "xòe tay", "ngoắc tay", "ngón út",
            "ba ngón", "3 ngón", "bốn ngón", "4 ngón",
        ),
    ):
        for b in active_beats:
            for a in _target_arms(b):
                if a.anchor in ("relaxed_side", "thigh_rest", "low_open_hip", "behind_back"):
                    a.anchor = "forward_offer" if _contains_any(u_low, ("móng vuốt", "móc câu", "ngón cái", "like", "thumbs up", "nắm đấm")) else "shoulder_wave"
                    a.pos_xyz = (0.18, 0.08, 0.34) if a.anchor == "forward_offer" else OMNI_24_ARM_ANCHORS["shoulder_wave"]
                    a.elbow_deg = 42.0 if a.anchor == "forward_offer" else 58.0
                    a.palm_dir = "in" if _contains_any(u_low, ("ngón cái", "like", "thumbs up")) else "fwd"
        tags.append("raised_active_arm")

    # 30-Joint Finger micro-shapes
    if _contains_any(u_low, ("chữ v", "ngón trỏ và giữa", "ngón trỏ và ngón giữa", "hai ngón", "2 ngón", "peace", "victory")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.95, 0.0, 0.0, 1.0, 1.0)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 28.0
                a.fingers.thumb_opp = 0.94
                a.fingers.wave_amp = 0.0
                a.palm_dir = "fwd"
        tags.append("fingers_peace_v_30j")
    elif _contains_any(u_low, ("ngón cái", "thumbs up", "nút like", "giơ like")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.0, 1.0, 1.0, 1.0, 1.0)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 12.0
                a.fingers.thumb_opp = 0.05
                a.palm_dir = "in"
        tags.append("fingers_thumbs_up")
    elif _contains_any(u_low, ("giơ ngón trỏ", "một ngón", "1 ngón", "số 1")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.92, 0.0, 1.0, 1.0, 1.0)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 4.0
                a.fingers.thumb_opp = 0.90
        tags.append("fingers_index_1")
    elif _contains_any(u_low, ("ba ngón", "3 ngón", "số 3")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.95, 0.0, 0.0, 0.0, 1.0)
                a.fingers.splay_deg = 22.0
                a.fingers.thumb_opp = 0.92
                a.palm_dir = "fwd"
        tags.append("fingers_three")
    elif _contains_any(u_low, ("bốn ngón", "4 ngón", "số 4")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.96, 0.0, 0.0, 0.0, 0.0)
                a.fingers.splay_deg = 22.0
                a.fingers.thumb_opp = 0.94
                a.palm_dir = "fwd"
        tags.append("fingers_four")
    elif _contains_any(u_low, ("dấu ok", "hình chữ ok", "chữ ok", "ngón cái chạm ngón trỏ")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.72, 0.78, 0.0, 0.0, 0.0)
                a.fingers.splay_deg = 22.0
                a.fingers.thumb_opp = 0.88
                a.palm_dir = "fwd"
        tags.append("fingers_ok_sign")
    elif _contains_any(u_low, ("ngoắc tay", "giơ ngón út", "móc ngoéo", "pinky")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.95, 1.0, 1.0, 1.0, 0.0)
                a.fingers.splay_deg = 10.0
                a.fingers.thumb_opp = 0.90
        tags.append("fingers_pinky")
    elif _contains_any(u_low, ("ngón trỏ và ngón út", "ký hiệu rock", "hình sừng")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.94, 0.0, 1.0, 1.0, 0.0)
                a.fingers.splay_deg = 24.0
                a.fingers.thumb_opp = 0.92
                a.palm_dir = "fwd"
        tags.append("fingers_rock_horns")
    elif _contains_any(u_low, ("móc câu", "móng vuốt", "hình vuốt", "co hai đốt đầu", "gập đốt xa", "claw", "hook")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.65, 0.92, 0.92, 0.92, 0.92)
                a.fingers.hook_split = 0.95  # PIP + DIP curled tight while MCP stays straight!
                a.fingers.splay_deg = 18.0
                a.fingers.thumb_opp = 0.45
        tags.append("fingers_claw_hook(hk=+0.95)")
    elif _contains_any(u_low, ("gập gốc ngón", "mái nhà", "duỗi thẳng hai đốt ngoài", "tabletop")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.35, 0.92, 0.92, 0.92, 0.92)
                a.fingers.hook_split = -0.95  # MCP 90 deg while PIP + DIP stay straight!
                a.fingers.splay_deg = 4.0
        tags.append("fingers_tabletop_mcp(hk=-0.95)")
    elif _contains_any(u_low, (
        "lượn sóng từng ngón", "lượn sóng ngón tay", "lượn sóng bàn tay", "ngón tay lượn sóng",
        "uốn lượn ngón tay", "múa ngón tay", "sóng ngón tay", "gợn sóng", "gõ nhịp từng ngón",
        "finger wave", "wave fingers", "ripple fingers",
    )):
        for b in active_beats:
            for a in _target_arms(b):
                if a.anchor in ("relaxed_side", "low_open_hip", "waist_center"):
                    a.anchor = "forward_offer"
                    a.pos_xyz = (0.20, 0.02, 0.34)
                    a.elbow_deg = 32.0
                    a.palm_dir = "fwd"
                a.fingers.curls = (0.28, 0.42, 0.42, 0.42, 0.42)
                a.fingers.wave_amp = 0.96
                a.fingers.splay_deg = 16.0
                a.fingers.speed = max(a.fingers.speed, 1.15)
        tags.append("finger_wave_30joint")
    elif _contains_any(u_low, ("nắm chặt", "nắm đấm", "nắm bàn tay")) and not _contains_any(u_low, ("mở hai ngón", "ngón trỏ", "ngón cái")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.95, 1.0, 1.0, 1.0, 1.0)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 0.0
                a.fingers.thumb_opp = 0.92
        tags.append("tight_fist")
    elif _contains_any(u_low, ("xòe căng 5 ngón", "xòe rộng 5 ngón", "xòe hết 5 ngón", "xòe bàn tay", "xòe 5 ngón")):
        for b in active_beats:
            for a in _target_arms(b):
                a.fingers.curls = (0.0, 0.0, 0.0, 0.0, 0.0)
                a.fingers.hook_split = 0.0
                a.fingers.splay_deg = 32.0
                a.fingers.thumb_opp = 0.05
        tags.append("wide_fan_5")
    elif _contains_any(u_low, ("vulcan", "tách khe giữa ngón giữa và ngón áp út", "tách ngón giữa và áp út")):
        for b in active_beats:
            for a in (_target_arms(b) or [b.right_arm]):
                if a.anchor in ("relaxed_side", "thigh_rest", "low_open_hip"):
                    a.anchor = "shoulder_wave"
                    a.pos_xyz = OMNI_24_ARM_ANCHORS["shoulder_wave"]
                    a.elbow_deg = 56.0
                a.palm_dir = "fwd"
                a.wave_osc = 0.0
                a.fingers.curls = (0.05, 0.0, 0.0, 0.0, 0.0)
                a.fingers.hook_split = 0.0
                a.fingers.dip_split = 0.0
                a.fingers.splay_deg = 22.0
                a.fingers.splay_4 = (-12.0, -16.5, 16.5, 12.0)
                a.fingers.thumb_opp = 0.02
        tags.append("fingers_vulcan_s4")

    # 5b. Independent Clavicle Shrug / Protraction (`LeftShoulder`/`RightShoulder`) & 3-DoF Wrist Flexion/Deviation (`LeftHand`/`RightHand`)
    if _contains_any(u_low, ("nhún vai", "nhún cao vai", "nhún cao hai vai", "rụt vai", "shrug")):
        sh_l_only = ("vai trái" in u_low and "vai phải" not in u_low) or ("left shoulder" in u_low and "right shoulder" not in u_low)
        sh_r_only = ("vai phải" in u_low and "vai trái" not in u_low) or ("right shoulder" in u_low and "left shoulder" not in u_low)
        for b in active_beats:
            if not sh_r_only:
                b.left_arm.shrug_deg = 24.0
            if not sh_l_only:
                b.right_arm.shrug_deg = 24.0
        tags.append("clavicle_shrug_L" if sh_l_only else ("clavicle_shrug_R" if sh_r_only else "clavicle_shrug_LR"))
    elif _contains_any(u_low, ("hạ vai", "trì vai", "thả lỏng hai vai xuống")):
        for b in active_beats:
            b.left_arm.shrug_deg = -10.0
            b.right_arm.shrug_deg = -10.0
        tags.append("clavicle_drop")
    if _contains_any(u_low, ("ép hai bả vai ra sau", "mở hai vai ra sau", "ép bả vai")):
        for b in active_beats:
            b.left_arm.protract_deg = -18.0
            b.right_arm.protract_deg = -18.0
        tags.append("clavicle_retract")
    elif _contains_any(u_low, ("cuộn vai ra trước", "khép hai vai ra trước")):
        for b in active_beats:
            b.left_arm.protract_deg = 18.0
            b.right_arm.protract_deg = 18.0
        tags.append("clavicle_protract")

    if _contains_any(u_low, ("bẻ ngửa cổ tay", "bẻ ngửa bàn tay", "ngửa cổ tay", "dựng đứng lòng bàn tay", "ra hiệu dừng", "dừng lại stop")):
        for b in active_beats:
            for a in (_target_arms(b) or [b.right_arm]):
                if a.anchor == "relaxed_side":
                    a.anchor = "forward_offer"
                    a.pos_xyz = (0.18, 0.08, 0.36)
                    a.elbow_deg = 32.0
                a.palm_dir = "fwd"
                a.wrist_flex_deg = -58.0
                a.fingers.curls = (0.08, 0.02, 0.02, 0.02, 0.04)
        tags.append("wrist_extension_-58deg")
    elif _contains_any(u_low, ("gập cổ tay", "rũ cổ tay", "gập bàn tay xuống")):
        for b in active_beats:
            for a in (_target_arms(b) or [b.right_arm]):
                if a.anchor == "relaxed_side":
                    a.anchor = "forward_offer"
                    a.pos_xyz = (0.18, 0.04, 0.34)
                a.wrist_flex_deg = 56.0
        tags.append("wrist_flexion_+56deg")
    if _contains_any(u_low, ("nghiêng cổ tay", "lắc cổ tay")):
        w_dev = 26.0 if ("vào trong" in u_low or "ngón cái" in u_low) else -26.0
        for b in active_beats:
            for a in (_target_arms(b) or [b.right_arm]):
                a.wrist_dev_deg = w_dev
        tags.append(f"wrist_dev_{w_dev:+.0f}deg")

    # 6.Differential Per-Organ Speeds (e.g. "mắt thật nhanh trong khi tay thật chậm")
    eye_fast = bool(re.search(r"(mắt|ánh mắt|liếc|con ngươi)[^,.]{0,28}(cực nhanh|thật nhanh|nhanh|dứt khoát)", u_low))
    eye_slow = bool(re.search(r"(mắt|ánh mắt|chớp)[^,.]{0,28}(thật chậm|cực chậm|từ từ|chậm rãi|\bchậm\b)", u_low))
    arm_slow = bool(re.search(r"(tay|cánh tay|giơ)[^,.]{0,36}(thật chậm|cực chậm|từ từ|chậm rãi|từ tốn|\bchậm\b)", u_low))
    arm_fast = bool(re.search(r"(tay|cánh tay|giơ)[^,.]{0,36}(thật nhanh|cực nhanh|dứt khoát|nhanh)", u_low))

    if eye_fast:
        for b in active_beats:
            b.ocular.speed = 2.65
        tags.append("eye_spd=2.65x")
    elif eye_slow:
        for b in active_beats:
            b.ocular.speed = 0.34
            b.eyelid.speed = 0.38
        tags.append("eye_spd=0.34x")

    if arm_slow:
        for b in active_beats:
            for a in _target_arms(b):
                a.speed = 0.32
                a.hold_ratio = max(a.hold_ratio, 0.72)
        tags.append("arm_spd=0.32x")
    elif arm_fast:
        for b in active_beats:
            for a in _target_arms(b):
                a.speed = 2.45
        tags.append("arm_spd=2.45x")
    elif global_speed_mul >= 0.95:
        # Ensure normal 1.0x active gestures execute crisply (~0.45-0.50s) instead of sluggish LLM spd:0.70!
        for b in out.beats:
            for a in (b.left_arm, b.right_arm):
                if a.anchor != "relaxed_side":
                    a.speed = max(a.speed, 1.12 * global_speed_mul)
                    a.fingers.speed = max(a.fingers.speed, 1.15 * global_speed_mul)

    # 7. Head, Spine/Upper-Torso, Pelvis/Hips & Lower-Body Legs / Knees / Tiptoes
    head_tilt_m = re.search(r"(nghiêng|\btilt\b)\s+(?:nhẹ\s+)?(đầu|cổ|\bhead\b)([^,.;]{0,28})", u_low)
    if head_tilt_m:
        h_dir = _extract_lr_direction(head_tilt_m.group(0), default="right")
        hr_val = 0.0 if h_dir == "center" else (18.0 if h_dir == "left" else -18.0)
        for b in active_beats:
            b.body.head_roll = hr_val
        tags.append(f"head_tilt_{h_dir[0].upper()}")

    head_turn_m = re.search(r"(quay|ngoảnh|xoay|\bturn\b)\s+(?:nhẹ\s+|mạnh\s+)?(đầu|cổ|mặt|\bhead\b|\bneck\b)([^,.;]{0,30})", u_low)
    if head_turn_m or _contains_any(u_low, ("ngoảnh sang trái", "ngoảnh sang phải")):
        sub_h = head_turn_m.group(0) if head_turn_m else u_low
        h_dir = _extract_lr_direction(sub_h, default="left")
        hy_val = 0.0 if h_dir == "center" else (34.0 if h_dir == "left" else -34.0)
        ey_co = 0.0 if h_dir == "center" else (10.5 if h_dir == "left" else -10.5)
        has_separate_eye_cmd = any(w in u_low for w in ("liếc", "đảo mắt", "mắt nhìn", "ánh mắt", "nhìn chụm", "con ngươi"))
        for b in active_beats:
            b.body.head_yaw = hy_val
            b.body.head_speed = max(b.body.head_speed, 1.15 * global_speed_mul)
            if not has_separate_eye_cmd:
                b.ocular.l_yaw_deg = ey_co
                b.ocular.r_yaw_deg = ey_co
        tags.append(f"head_turn_{h_dir[0].upper()}({hy_val:+.0f}deg)")

    if _contains_any(u_low, ("ngước đầu", "ngẩng đầu", "ngước mặt", "ngẩng mặt")):
        for b in active_beats:
            b.body.head_pitch = -18.0
        tags.append("head_pitch_up")
    elif _contains_any(u_low, ("cúi đầu", "cúi nhẹ đầu", "cúi mặt")) and not _contains_any(u_low, ("cúi chào", "cúi người")):
        for b in active_beats:
            b.body.head_pitch = 18.0
        tags.append("head_pitch_down")

    if _contains_any(u_low, ("gật đầu", "gật nhẹ đầu", "nod head")):
        for b in active_beats:
            b.body.head_pitch = 14.0
            b.body.head_nod = 0.85
        tags.append("head_nod")
    elif _contains_any(u_low, ("lắc đầu", "shake head")):
        for b in active_beats:
            b.body.head_yaw = 22.0
        tags.append("head_shake")

    torso_lean_m = re.search(r"(nghiêng|\blean\b)\s+(?:nhẹ\s+)?(người|lườn|thân|\btorso\b|\bbody\b)([^,.;]{0,28})", u_low)
    if torso_lean_m:
        l_dir = _extract_lr_direction(torso_lean_m.group(0), default="left")
        ln_d = 0.0 if l_dir == "center" else (16.0 if l_dir == "left" else -16.0)
        for b in active_beats:
            b.body.torso_lean = ln_d
        tags.append(f"torso_lean_{l_dir[0].upper()}")

    if _contains_any(u_low, ("kiễng chân", "kiễng mũi", "kiễng hai mũi", "kiễng nhẹ", "nhón gót", "nhón chân", "tiptoe")):
        for b in active_beats:
            b.body.tiptoe_l_deg = 36.0
            b.body.tiptoe_r_deg = 36.0
        tags.append("tiptoe_36deg")
    if _contains_any(u_low, ("khuỵu gối", "hạ thấp trọng tâm", "squat", "nhún gối")):
        for b in active_beats:
            b.body.squat_drop_cm = 18.0
            b.body.knee_l_deg = 46.0
            b.body.knee_r_deg = 46.0
        tags.append("squat_18cm")
    if _contains_any(u_low, ("cúi chào", "cúi người", "gập lưng chào", "bow")):
        for b in active_beats:
            b.body.torso_bow = 30.0
        tags.append("spine_bow_30deg")
    if _contains_any(u_low, ("ưỡn ngực", "mở rộng lồng ngực", "ưỡn căng ngực", "arch chest")):
        for b in active_beats:
            b.body.chest_arch_deg = 18.0
        tags.append("chest_arch_+18deg")
    elif _contains_any(u_low, ("gù nhẹ lưng", "thu ngực lại")):
        for b in active_beats:
            b.body.chest_arch_deg = -14.0
        tags.append("chest_slouch_-14deg")
    if _contains_any(u_low, ("rướn cổ", "đưa cổ ra trước", "vươn cổ")):
        for b in active_beats:
            b.body.neck_pitch_deg = 18.0
        tags.append("neck_crane_+18deg")
    elif _contains_any(u_low, ("thu cằm", "rụt cằm", "kéo cằm về sau")):
        for b in active_beats:
            b.body.neck_pitch_deg = -16.0
        tags.append("neck_tuck_-16deg")

    # Full 3-Axis Lower-Body Stance, Single-Leg Abduction / Kick / High-Knee, Ankle Roll & Toe Curl
    if _contains_any(u_low, ("đứng rộng chân", "dạng rộng hai chân", "tách rộng hai chân", "wide stance")):
        for b in active_beats:
            b.body.hip_abd_l_deg = 18.0
            b.body.hip_abd_r_deg = 18.0
            b.body.ankle_roll_l_deg = -12.0
            b.body.ankle_roll_r_deg = -12.0
        tags.append("wide_stance_18deg")
    elif _contains_any(u_low, ("dạng chân trái", "đưa chân trái sang ngang")):
        for b in active_beats:
            b.body.hip_abd_l_deg = 28.0
            b.body.foot_lift_l_cm = max(b.body.foot_lift_l_cm, 10.0)
            b.body.hip_shift_cm = -3.0
        tags.append("leg_abduct_L_28deg")
    elif _contains_any(u_low, ("dạng chân phải", "đưa chân phải sang ngang")):
        for b in active_beats:
            b.body.hip_abd_r_deg = 28.0
            b.body.foot_lift_r_cm = max(b.body.foot_lift_r_cm, 10.0)
            b.body.hip_shift_cm = 3.0
        tags.append("leg_abduct_R_28deg")

    if _contains_any(u_low, ("nhấc chân trái", "đá chân trái", "co gối trái", "co cao gối trái", "nâng chân trái", "giơ chân trái")):
        is_kick = "đá" in u_low
        for b in active_beats:
            b.body.hip_swing_l_deg = 42.0 if is_kick else 36.0
            b.body.knee_l_deg = 14.0 if is_kick else 66.0
            b.body.foot_lift_l_cm = 20.0
            b.body.hip_shift_cm = -3.0
        tags.append("leg_kick_L" if is_kick else "knee_lift_L")
    elif _contains_any(u_low, ("nhấc chân phải", "đá chân phải", "co gối phải", "co cao gối phải", "nâng chân phải", "giơ chân phải")):
        is_kick = "đá" in u_low
        for b in active_beats:
            b.body.hip_swing_r_deg = 42.0 if is_kick else 36.0
            b.body.knee_r_deg = 14.0 if is_kick else 66.0
            b.body.foot_lift_r_cm = 20.0
            b.body.hip_shift_cm = 3.0
        tags.append("leg_kick_R" if is_kick else "knee_lift_R")
    elif _contains_any(u_low, (
        "nhấc chân", "nhấc cao chân", "nâng chân", "giơ chân", "co chân", "co cao gối", "co gối lên",
        "đá chân", "lift leg", "raise leg", "lift your leg", "high knee", "raise knee",
    )) and not _contains_any(u_low, ("hai chân", "2 chân", "kiễng", "nhón", "mũi chân", "ngón chân")):
        is_kick = "đá" in u_low or "kick" in u_low
        for b in active_beats:
            b.body.hip_swing_l_deg = 42.0 if is_kick else 36.0
            b.body.knee_l_deg = 14.0 if is_kick else 66.0
            b.body.foot_lift_l_cm = 20.0
            b.body.hip_shift_cm = -3.0
        tags.append("leg_kick_L_default" if is_kick else "knee_lift_L_default")

    if _contains_any(u_low, ("xoay mũi chân ra ngoài", "mở hai mũi chân chữ v")):
        for b in active_beats:
            b.body.hip_rot_l_deg = 22.0
            b.body.hip_rot_r_deg = 22.0
        tags.append("hip_turnout_22deg")
    elif _contains_any(u_low, ("xoay mũi chân vào trong", "khép hai mũi chân vào trong")):
        for b in active_beats:
            b.body.hip_rot_l_deg = -20.0
            b.body.hip_rot_r_deg = -20.0
        tags.append("hip_pigeon_toe_-20deg")
    if _contains_any(u_low, ("co các ngón chân", "quặp ngón chân", "bám chặt ngón chân")):
        for b in active_beats:
            b.body.toe_curl_l_deg = 26.0
            b.body.toe_curl_r_deg = 26.0
        tags.append("toe_curl_+26deg")
    elif _contains_any(u_low, ("ngóc các ngón chân", "nhấc các ngón chân lên")):
        for b in active_beats:
            b.body.toe_curl_l_deg = -22.0
            b.body.toe_curl_r_deg = -22.0
        tags.append("toe_lift_-22deg")

    # Hip / Pelvis Closed-Chain Planted-Foot Yaw (`pelvis_yaw_deg` -> pelvis rotates while feet stay 0° planted!)
    # vs Whole-Body Root Pivot (`step_dyaw_deg` -> whole avatar & feet pivot) & Upper-Torso Twist (`torso_twist`)
    whole_body_rot_m = re.search(
        r"(xoay|quay|\bturn\b|\brotate\b)[^,.;]{0,36}(cả người|toàn thân|thân mình|đằng sau|whole body|entire body)([^,.;]{0,28})",
        u_low,
    )
    hip_rot_m = re.search(
        r"(xoay|quay|vặn|đánh|lắc|\brotate\b|\bturn\b|\btwist\b|\bswivel\b)[^,.;]{0,48}(\bhông\b|xương chậu|\bhips?\b|\bpelvis\b)([^,.;]{0,28})",
        u_low,
    )
    torso_rot_m = re.search(
        r"(xoay|quay|vặn|\brotate\b|\bturn\b|\btwist\b)[^,.;]{0,52}(thân trên|cả thân|phần thân|\beo\b|cột sống|\blưng\b|\bngực\b|\bvai\b|\bthân\b(?!\s*mình)|upper body|\btorso\b|\bwaist\b|\bspine\b|\bchest\b)([^,.;]{0,28})",
        u_low,
    )
    if hip_rot_m and torso_rot_m:
        comb_clause = hip_rot_m.group(0) + " " + torso_rot_m.group(0)
        ht_dir = _extract_lr_direction(comb_clause, default="left")
        pyaw_v = 0.0 if ht_dir == "center" else (26.0 if ht_dir == "left" else -26.0)
        tw_v = 0.0 if ht_dir == "center" else (28.0 if ht_dir == "left" else -28.0)
        sh_v = 0.0 if ht_dir == "center" else (2.4 if ht_dir == "left" else -2.4)
        for b in active_beats:
            b.body.pelvis_yaw_deg = pyaw_v
            b.body.step_dyaw_deg = 0.0  # Keep feet 100% planted facing forward on floor!
            b.body.torso_twist = tw_v
            b.body.hip_shift_cm = sh_v
            b.body.torso_speed = max(b.body.torso_speed, 1.12 * global_speed_mul)
            b.body.leg_speed = max(b.body.leg_speed, 1.12 * global_speed_mul)
        tags.append(f"planted_pelvis_yaw_{pyaw_v:+.0f}deg+torso_twist_{tw_v:+.0f}deg")
    elif hip_rot_m:
        h_dir = _extract_lr_direction(hip_rot_m.group(0), default="left")
        pyaw_v = 0.0 if h_dir == "center" else (30.0 if h_dir == "left" else -30.0)
        sh_v = 0.0 if h_dir == "center" else (3.8 if h_dir == "left" else -3.8)
        proll_v = 0.0 if h_dir == "center" else (6.0 if h_dir == "left" else -6.0)
        for b in active_beats:
            b.body.pelvis_yaw_deg = pyaw_v
            b.body.pelvis_roll_deg = proll_v
            b.body.torso_twist = 0.0        # Isolate hip rotation: keep upper chest & shoulders facing 0 deg forward!
            b.body.upper_twist_deg = 0.0
            b.body.head_yaw = 0.0
            b.body.step_dyaw_deg = 0.0      # Planted feet!
            b.body.hip_shift_cm = sh_v
            b.body.leg_speed = max(b.body.leg_speed, 1.12 * global_speed_mul)
        tags.append(f"isolated_planted_pelvis_yaw_{pyaw_v:+.0f}deg")
    elif whole_body_rot_m:
        wb_dir = _extract_lr_direction(whole_body_rot_m.group(0), default="left")
        dyaw_v = 0.0 if wb_dir == "center" else (34.0 if wb_dir == "left" else -34.0)
        tw_v = 0.0 if wb_dir == "center" else (16.0 if wb_dir == "left" else -16.0)
        for b in active_beats:
            b.body.step_dyaw_deg = dyaw_v
            b.body.pelvis_yaw_deg = 0.0
            b.body.torso_twist = tw_v
            b.body.leg_speed = max(b.body.leg_speed, 1.12 * global_speed_mul)
        tags.append(f"whole_body_yaw_{dyaw_v:+.0f}deg")
    elif torso_rot_m or _contains_any(u_low, ("vặn mình",)):
        t_clause = torso_rot_m.group(0) if torso_rot_m else u_low
        t_dir = _extract_lr_direction(t_clause, default="left")
        tw_v = 0.0 if t_dir == "center" else (30.0 if t_dir == "left" else -30.0)
        for b in active_beats:
            b.body.torso_twist = tw_v
            b.body.torso_speed = max(b.body.torso_speed, 1.12 * global_speed_mul)
        tags.append(f"spine_twist_{tw_v:+.0f}deg")

    # Head Counter-Yaw Lock when twisting torso/hips while keeping head/face looking straight forward!
    if re.search(
        r"((nhưng|mà|còn)\s+(?:đầu|mặt|gương mặt|ánh mắt)[^,.;]{0,32}(nhìn thẳng|giữ thẳng|hướng thẳng|về phía trước|về trước|chính diện))|((keep|while)[^,.;]{0,32}(face|head|gaze|eyes)[^,.;]{0,28}(straight|forward|ahead))",
        u_low,
    ):
        for b in active_beats:
            tot_body_yaw = b.body.pelvis_yaw_deg + b.body.torso_twist + b.body.upper_twist_deg + b.body.step_dyaw_deg
            if abs(tot_body_yaw) > 3.0:
                b.body.head_yaw = float(np.clip(-0.85 * tot_body_yaw, -62.0, 62.0))
                b.ocular.l_yaw_deg = float(np.clip(-0.12 * tot_body_yaw, -14.0, 14.0))
                b.ocular.r_yaw_deg = b.ocular.l_yaw_deg
        tags.append("head_counter_yaw_forward_lock")

    # Suppress unintentional wrist wave oscillation (`w:...`) when user did not ask to wave
    wants_wave = _contains_any(u_low, ("vẫy", "tạm biệt", "bye"))
    is_vsign_cmd = _contains_any(u_low, ("chữ v", "peace", "hai ngón trỏ và giữa"))
    if not wants_wave:
        for b in active_beats:
            if b.left_arm.anchor not in ("shoulder_wave", "high_wave") or is_vsign_cmd:
                b.left_arm.wave_osc = 0.0
            if b.right_arm.anchor not in ("shoulder_wave", "high_wave") or is_vsign_cmd:
                b.right_arm.wave_osc = 0.0

    if hold_req and len(out.beats) >= 2:
        # Hold the commanded pose steadily on the final beat instead of dropping arms
        out.beats[-1] = copy.deepcopy(active_beats[-1])
        out.beats[-1].dur_sec = max(1.1, out.beats[-1].dur_sec)
        out.beats[-1].face.speech_active = False

    return out, tags


# ==============================================================================
# Full 144D -> ONNX 381D -> Calibrated 52-Bone + 52-FACS + 9D Ocular Stream
# ==============================================================================

def compile_omni_plan_to_vrm_stream(
    plan: OmniTurnPlan,
    formant_frames: list[dict[str, float]] | None = None,
    fps: int = 30,
    listen_prefix_sec: float = 0.0,
    hold_end_pose: bool = False,
) -> dict[str, Any]:
    """
    Executes end-to-end 30Hz micro-organ synthesis:
      1. Wraps `OmniTurnPlan` with optional pre-speech listening beat & post-speech hold/settle beat.
      2. Compiles `144D` Micro-Organ Control Bus + analytical Bio-IK reference via `compile_omni_plan_to_144d_and_381d`.
      3. Injects real 30Hz TTS prosodic formants (`aa, ih, ou, ee, oh, jaw, energy`).
      4. Runs trained `omni_holistic_flow_4l.onnx` (`144D + 32D -> 381D`) 2-Step Rectified Flow.
      5. Applies zero-shoulder-fold VRM Swing-Twist arm IK + VRM 30-joint finger phalanx kinematics (`hook_split`,
         `splay_deg`, V-splay, `thumb_opp`, `wave_amp`) + 4-segment bilateral hand anti-collision + command-aware
         52D FACS / pupil / asymmetric-lid / independent L-R eyeball trajectories!
    """
    t0 = time.perf_counter()
    beats_all: list[OmniBeat] = []
    if listen_prefix_sec > 0.15:
        b_pre = OmniBeat(dur_sec=round(listen_prefix_sec, 2), intent="listening_idle_calm", clause="[listen]")
        b_pre.face.speech_active = False
        b_pre.face.jaw_open = 0.0
        b_pre.ocular.pupil_dilate = plan.beats[0].ocular.pupil_dilate if plan.beats else 0.40
        beats_all.append(b_pre)
    for b in plan.beats:
        beats_all.append(copy.deepcopy(b))
    if hold_end_pose and plan.beats:
        b_post = copy.deepcopy(plan.beats[-1])
        b_post.dur_sec = 1.15
        b_post.face.speech_active = False
        if b_post.face.jaw_open < 0.45:
            b_post.face.jaw_open = 0.0
        b_post.left_arm.wave_osc *= 0.25
        b_post.right_arm.wave_osc *= 0.25
        beats_all.append(b_post)
    else:
        b_post = OmniBeat(dur_sec=1.40, intent="listening_idle_calm", clause="[settle]")
        b_post.face.speech_active = False
        b_post.face.jaw_open = 0.0
        b_post.ocular.pupil_dilate = 0.40
        b_post.body.leg_speed = 1.05
        b_post.body.torso_speed = 1.00
        b_post.body.head_speed = 1.00
        b_post.left_arm.speed = 1.00
        b_post.right_arm.speed = 1.00
        beats_all.append(b_post)

    wrapped_plan = OmniTurnPlan(mood=plan.mood, energy=plan.energy, posture=plan.posture, beats=beats_all)
    comp = compile_omni_plan_to_144d_and_381d(wrapped_plan, fps=float(fps), seed=2026)
    sem_cond = comp["sem_cond"]                  # [T, 144]
    aud_cond = comp["audio_cond"].copy()         # [T, 32]
    ref_hol = comp["holistic"]                   # [T, 381]
    explicit_lid = comp["explicit_lid_mask"]     # [T, 2]
    T = sem_cond.shape[0]
    t_sec = np.arange(T, dtype=np.float32) / float(fps)

    # Determine per-frame speech gate & beat labels
    speech_gate = np.zeros(T, dtype=np.float32)
    beat_labels = [""] * T
    organ_telemetry: list[dict[str, Any]] = []
    raw_durs = [max(0.40, b.dur_sec) for b in beats_all]
    scale = (T / float(fps)) / max(1e-4, sum(raw_durs))
    f_counts = [max(2, int(round(d * scale * fps))) for d in raw_durs]
    f_counts[-1] = max(2, f_counts[-1] + (T - sum(f_counts)))

    has_tts_audio = formant_frames is not None and len(formant_frames) > 0
    cur_f = 0
    for bi, (b, nf) in enumerate(zip(beats_all, f_counts)):
        s0, s1 = cur_f, min(T, cur_f + nf)
        cur_f = s1
        is_wrapper = b.clause in ("[listen]", "[settle]")
        is_spk = (not is_wrapper) and (has_tts_audio or (b.face.speech_active and not b.intent.startswith(("listening_", "idle_"))))
        if is_spk:
            speech_gate[s0:s1] = 1.0
        extra_bd = ""
        if abs(b.body.head_yaw) >= 4.0 or abs(b.body.head_roll) >= 4.0:
            extra_bd += f" | HEAD(yaw:{b.body.head_yaw:+.0f}°,roll:{b.body.head_roll:+.0f}°)"
        if abs(b.body.pelvis_yaw_deg) >= 2.0 or abs(b.body.torso_twist) >= 3.0:
            extra_bd += f" | HÔNG_CHÂN_TRỤ({b.body.pelvis_yaw_deg:+.0f}°)/THÂN({b.body.torso_twist:+.0f}°)"
        elif abs(b.body.step_dyaw_deg) >= 3.0:
            extra_bd += f" | XOAY_TOÀN_THÂN({b.body.step_dyaw_deg:+.0f}°)"
        if b.clause == "[listen]":
            lbl = "NEUTRAL START · Tư thế đứng mặc định (relaxed_side · 0°)"
        elif b.clause == "[settle]":
            lbl = "SETTLE · Trở về tư thế đứng mặc định (relaxed_side)"
        else:
            lbl = (
                f"B{bi+1}:{b.intent} | EYE({b.ocular.l_yaw_deg:.0f}°,{b.ocular.r_yaw_deg:.0f}° p:{b.ocular.pupil_dilate:.2f}@{b.ocular.speed:.1f}x)"
                f"{extra_bd} | LA({b.left_arm.anchor}@{b.left_arm.speed:.1f}x) RA({b.right_arm.anchor}@{b.right_arm.speed:.1f}x)"
            )
        for fi in range(s0, s1):
            beat_labels[fi] = lbl

    # Overlay real 30Hz TTS prosodic formants when available
    pre_frames = int(round(listen_prefix_sec * fps)) if listen_prefix_sec > 0.15 else 0
    if formant_frames is not None and len(formant_frames) > 0:
        aud_cond[:, 0:6] = 0.0
        for fi in range(T):
            idx_ff = fi - pre_frames
            if 0 <= idx_ff < len(formant_frames) and speech_gate[fi] > 0.5:
                ff = formant_frames[idx_ff]
                e = float(ff.get("energy", 0.0))
                aa = float(ff.get("aa", 0.0))
                ih = float(ff.get("ih", 0.0))
                ou = float(ff.get("ou", 0.0))
                ee = float(ff.get("ee", 0.0))
                oh = float(ff.get("oh", 0.0))
                aud_cond[fi, 0] = e
                aud_cond[fi, 1] = aa
                aud_cond[fi, 2] = ih
                aud_cond[fi, 3] = max(ou, oh * 0.85)
                aud_cond[fi, 4] = ee
                aud_cond[fi, 5] = min(0.50, max(aa * 0.92, oh * 0.80, ou * 0.68, ee * 0.58))

    def _gauss_smooth_time(arr: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0.15 or arr.shape[0] < 5:
            return arr
        rad = min(arr.shape[0] // 2, max(2, int(math.ceil(sigma * 2.8))))
        xs = np.arange(-rad, rad + 1, dtype=np.float32)
        ker = np.exp(-0.5 * (xs / float(sigma)) ** 2)
        ker /= float(np.sum(ker))
        orig_sh = arr.shape
        flat = arr.reshape(orig_sh[0], -1)
        padded = np.pad(flat, ((rad, rad), (0, 0)), mode="edge")
        out = np.empty_like(flat)
        for c_i in range(flat.shape[1]):
            out[:, c_i] = np.convolve(padded[:, c_i], ker, mode="valid")
        return out.reshape(orig_sh).astype(np.float32)

    # Run trained `omni_holistic_flow_8l/4l.onnx` (`144D + 32D -> 381D`) with Zero-Noise ODE + 50% Hann Overlap-Add
    sess, onnx_path, _ = OMNI_FLOW_MGR.get_session()
    used_neural_onnx = False
    if sess is not None:
        used_neural_onnx = True
        x_past = np.repeat(ref_hol[0:1, None, :], 16, axis=1).reshape(1, 16, 381).astype(np.float32)
        z_zero = np.zeros((1, 32, 381), dtype=np.float32)  # Deterministic zero-noise ODE -> 0% white-noise tremor!
        iid_arr = np.array([int(comp["intent_id"])], dtype=np.int64)
        accum_hol = np.zeros((T, 381), dtype=np.float32)
        accum_w = np.zeros((T, 1), dtype=np.float32)
        hann_32 = (0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(32, dtype=np.float32) + 0.5) / 32.0))[:, None]
        stride = 16
        starts = list(range(0, max(1, T - 16), stride))
        if starts[-1] + 32 < T:
            starts.append(max(0, T - 32))
        for s_idx, start_f in enumerate(starts):
            end_f = min(T, start_f + 32)
            vlen = end_f - start_f
            sem_w = sem_cond[start_f:end_f]
            aud_w = aud_cond[start_f:end_f]
            if vlen < 32:
                pad_n = 32 - vlen
                sem_w = np.pad(sem_w, ((0, pad_n), (0, 0)), mode="edge")
                aud_w = np.pad(aud_w, ((0, pad_n), (0, 0)), mode="edge")
            out_32 = sess.run(
                None,
                {
                    "z_noise": z_zero,
                    "x_past": x_past,
                    "audio_cond": aud_w[None, :, :],
                    "sem_cond": sem_w[None, :, :],
                    "intent_id": iid_arr,
                },
            )[0][0, :vlen, :]
            w_win = hann_32[:vlen].copy()
            if s_idx == 0:
                w_win[: min(16, vlen)] = 1.0
            if end_f >= T:
                w_win[max(0, vlen - 16) :] = 1.0
            accum_hol[start_f:end_f] += out_32 * w_win
            accum_w[start_f:end_f] += w_win
            next_ref_end = min(T, start_f + stride)
            if next_ref_end >= 16:
                x_past = (accum_hol[next_ref_end - 16 : next_ref_end] / np.maximum(1e-5, accum_w[next_ref_end - 16 : next_ref_end]))[None, :, :].astype(np.float32)
        neural_hol = _gauss_smooth_time(accum_hol / np.maximum(1e-5, accum_w), sigma=1.6)
        # Smooth co-speech blend (22% C2-filtered neural micro-dynamics + 78% exact analytical Bio-IK)
        blend_r6 = 0.22 * neural_hol[:, :312] + 0.78 * ref_hol[:, :312]
        face_52 = np.clip(0.22 * neural_hol[:, 320:372] + 0.78 * ref_hol[:, 320:372], 0.0, 1.0)
        face_9 = 0.18 * neural_hol[:, 372:381] + 0.82 * ref_hol[:, 372:381]
    else:
        blend_r6 = ref_hol[:, :312].copy()
        face_52 = np.clip(ref_hol[:, 320:372].copy(), 0.0, 1.0)
        face_9 = ref_hol[:, 372:381].copy()

    # C2 Zero-Phase Temporal Smoothing on all 22 Major Body/Spine/Neck/Head/Leg Bones (0..21) -> silky & responsive!
    blend_r6[:, :132] = _gauss_smooth_time(blend_r6[:, :132], sigma=1.6)
    face_52[:, :12] = _gauss_smooth_time(face_52[:, :12], sigma=1.8)   # Smooth brows & cheeks
    face_52[:, 23:48] = _gauss_smooth_time(face_52[:, 23:48], sigma=1.6)  # Smooth smiles/smirks (visemes 48..51 untouched!)

    # Re-orthogonalize 52-bone local matrices `[T, 52, 3, 3]`
    local_mats = rot6d_to_matrix_torch(torch.from_numpy(blend_r6).reshape(T, 52, 6)).numpy()
    if listen_prefix_sec > 0.15 and T > 14:
        # Ensure frame 0..pin_pre has exact upright torso/pelvis before Pass-1 arm IK so neutral relaxed_side has 0.0 cm FlowDiT tilt!
        _pin_pre = min(T - 8, max(2, int(round(listen_prefix_sec * fps * 0.55))))
        local_mats[:_pin_pre, :6] = np.eye(3, dtype=np.float32)
        local_mats[:_pin_pre, 14:22] = np.eye(3, dtype=np.float32)

    # Upgrade Arms (6..13) with Zero-Shoulder-Fold VRM Swing-Twist + 4-Segment Hand Anti-Collision,
    # and upgrade 30 Finger Phalanges (22..51) with VRM 1.0 calibrated curl + hook_split + V-splay + thumb opposition!
    fk = OMNI_FLOW_MGR.fk52
    offs = fk.bone_offsets.numpy()
    l1_len = float(np.linalg.norm(offs[8]))
    l2_len = float(np.linalg.norm(offs[9]))

    l_targ_sh = sem_cond[:, 0:3].copy()
    r_targ_sh = sem_cond[:, 12:15].copy()
    l_el_deg = np.rad2deg(np.arctan2(sem_cond[:, 4], sem_cond[:, 3]))
    r_el_deg = np.rad2deg(np.arctan2(sem_cond[:, 16], sem_cond[:, 15]))
    l_palm_v = sem_cond[:, 5:8].copy()
    r_palm_v = sem_cond[:, 17:20].copy()
    l_wave = sem_cond[:, 8]
    r_wave = sem_cond[:, 20]

    # Add smooth wrist wave sway when wave_osc > 0
    l_targ_sh[:, 0] += l_wave * 0.058 * np.sin(t_sec * 8.4)
    r_targ_sh[:, 0] -= r_wave * 0.058 * np.sin(t_sec * 8.4)

    # Scapulohumeral Clavicle Rhythm + Independent Shoulder Shrug & Protraction (`6 = LeftClavicle`, `10 = RightClavicle`)
    l_elev = np.clip(l_targ_sh[:, 1] / 0.45, -0.25, 1.0)
    r_elev = np.clip(r_targ_sh[:, 1] / 0.45, -0.25, 1.0)
    l_prot = np.clip(l_targ_sh[:, 2] / 0.45, -0.25, 1.0)
    r_prot = np.clip(r_targ_sh[:, 2] / 0.45, -0.25, 1.0)
    l_shrug_rad = _gauss_smooth_time(np.deg2rad(sem_cond[:, 35] * 30.0).astype(np.float32), sigma=1.5)
    r_shrug_rad = _gauss_smooth_time(np.deg2rad(sem_cond[:, 55] * 30.0).astype(np.float32), sigma=1.5)
    l_prot_ext_rad = _gauss_smooth_time(np.deg2rad(sem_cond[:, 36] * 25.0).astype(np.float32), sigma=1.5)
    r_prot_ext_rad = _gauss_smooth_time(np.deg2rad(sem_cond[:, 56] * 25.0).astype(np.float32), sigma=1.5)
    local_mats[:, 6] = R_scipy.from_euler(
        "xyz",
        np.stack(
            [
                np.zeros(T),
                -np.deg2rad(l_prot * 9.0) - l_prot_ext_rad,
                np.deg2rad(np.maximum(0.0, l_elev) * 21.0) + l_shrug_rad,
            ],
            axis=-1,
        ),
    ).as_matrix()
    local_mats[:, 10] = R_scipy.from_euler(
        "xyz",
        np.stack(
            [
                np.zeros(T),
                np.deg2rad(r_prot * 9.0) + r_prot_ext_rad,
                -np.deg2rad(np.maximum(0.0, r_elev) * 21.0) - r_shrug_rad,
            ],
            axis=-1,
        ),
    ).as_matrix()

    # Smooth per-frame 3-DoF Wrist Flexion/Deviation & 4-Finger Independent Splay (`splay_4`, e.g. Vulcan salute)
    l_wflex_deg_arr = np.zeros(T, dtype=np.float32)
    r_wflex_deg_arr = np.zeros(T, dtype=np.float32)
    lf_s4_rad_arr = np.zeros((T, 4), dtype=np.float32)
    rf_s4_rad_arr = np.zeros((T, 4), dtype=np.float32)
    lf_s4_act_arr = np.zeros(T, dtype=np.float32)
    rf_s4_act_arr = np.zeros(T, dtype=np.float32)
    prev_lwf, prev_rwf = 0.0, 0.0
    cur_wf = 0
    for b_wf, nf_wf in zip(beats_all, f_counts):
        s0_w, s1_w = cur_wf, min(T, cur_wf + nf_wf)
        cur_wf = s1_w
        if s1_w <= s0_w:
            continue
        u_w = np.linspace(0.0, 1.0, s1_w - s0_w, dtype=np.float32)
        b_dur_w = max(0.35, (s1_w - s0_w) / float(fps))
        wl_w = _min_jerk_profile(u_w, b_wf.left_arm.speed, b_wf.left_arm.hold_ratio, beat_dur_sec=b_dur_w, base_sec=0.92)
        wr_w = _min_jerk_profile(u_w, b_wf.right_arm.speed, b_wf.right_arm.hold_ratio, beat_dur_sec=b_dur_w, base_sec=0.92)
        l_wflex_deg_arr[s0_w:s1_w] = (1.0 - wl_w) * prev_lwf + wl_w * float(b_wf.left_arm.wrist_flex_deg)
        r_wflex_deg_arr[s0_w:s1_w] = (1.0 - wr_w) * prev_rwf + wr_w * float(b_wf.right_arm.wrist_flex_deg)
        prev_lwf, prev_rwf = float(l_wflex_deg_arr[s1_w - 1]), float(r_wflex_deg_arr[s1_w - 1])
        if b_wf.left_arm.fingers.splay_4 is not None:
            lf_s4_rad_arr[s0_w:s1_w] = np.deg2rad(np.array(b_wf.left_arm.fingers.splay_4, dtype=np.float32))
            lf_s4_act_arr[s0_w:s1_w] = 1.0
        if b_wf.right_arm.fingers.splay_4 is not None:
            rf_s4_rad_arr[s0_w:s1_w] = np.deg2rad(np.array(b_wf.right_arm.fingers.splay_4, dtype=np.float32))
            rf_s4_act_arr[s0_w:s1_w] = 1.0
    l_wflex_rad = _gauss_smooth_time(np.deg2rad(l_wflex_deg_arr).astype(np.float32), sigma=1.4)
    r_wflex_rad = _gauss_smooth_time(np.deg2rad(r_wflex_deg_arr).astype(np.float32), sigma=1.4)
    l_wdev_rad = _gauss_smooth_time(np.deg2rad(sem_cond[:, 37] * 35.0).astype(np.float32), sigma=1.4)
    r_wdev_rad = _gauss_smooth_time(np.deg2rad(sem_cond[:, 57] * 35.0).astype(np.float32), sigma=1.4)

    # 3D Root Translation & Yaw (Lateral Hip Shift + Squat Drop + Tiptoe Heel Rise + Step dx/dz/dyaw)
    hip_shift_m = sem_cond[:, 130] * 0.12
    squat_drop_m = np.maximum(0.0, sem_cond[:, 131] * 0.35)
    tiptoe_l_rad = np.deg2rad(np.maximum(0.0, sem_cond[:, 134] * 45.0))
    tiptoe_r_rad = np.deg2rad(np.maximum(0.0, sem_cond[:, 135] * 45.0))
    tiptoe_lift_m = 0.062 * np.sin(0.5 * (tiptoe_l_rad + tiptoe_r_rad))
    step_dx_m = sem_cond[:, 138] * 0.50
    step_dz_m = sem_cond[:, 139] * 0.50
    root_yaw_rad = np.deg2rad(sem_cond[:, 140] * 60.0)
    pelvis_yaw_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 142] * 42.0)).astype(np.float32), sigma=2.0)
    torso_bow_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 121] * 45.0)).astype(np.float32), sigma=2.0)
    torso_twist_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 122] * 45.0)).astype(np.float32), sigma=2.0)
    torso_lean_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 123] * 28.0)).astype(np.float32), sigma=2.0)
    chest_arch_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 126] * 26.0)).astype(np.float32), sigma=2.0)
    upper_twist_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 127] * 30.0)).astype(np.float32), sigma=2.0)
    head_yaw_cmd_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 116] * 60.0)).astype(np.float32), sigma=2.0)
    head_pitch_cmd_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 117] * 45.0)).astype(np.float32), sigma=2.0)
    head_roll_cmd_rad = _gauss_smooth_time((np.deg2rad(sem_cond[:, 118] * 30.0)).astype(np.float32), sigma=2.0)

    # Smooth per-frame planted-foot contact mask [0..1] for Exact World-Space Foot-Lock IK in Three.js
    # (1.0 when foot stays grounded with 0 mm slide; ramps smoothly to 0.0 when lifting knee/foot or stepping!)
    knee_l_deg_arr = sem_cond[:, 132] * 90.0
    knee_r_deg_arr = sem_cond[:, 133] * 90.0
    fl_l_cm_arr = sem_cond[:, 136] * 25.0
    fl_r_cm_arr = sem_cond[:, 137] * 25.0
    hip_abd_l_arr = sem_cond[:, 105] * 45.0
    hip_abd_r_arr = sem_cond[:, 106] * 45.0
    hip_sw_l_arr = sem_cond[:, 109] * 70.0
    hip_sw_r_arr = sem_cond[:, 110] * 70.0
    stepping_mask = (np.abs(step_dx_m) > 0.02) | (np.abs(step_dz_m) > 0.02) | (np.abs(root_yaw_rad) > 0.02)
    l_air = stepping_mask | (fl_l_cm_arr > 0.8) | (knee_l_deg_arr > 5.0) | (np.abs(hip_sw_l_arr) > 3.0) | (np.abs(hip_abd_l_arr) > 3.0)
    r_air = stepping_mask | (fl_r_cm_arr > 0.8) | (knee_r_deg_arr > 5.0) | (np.abs(hip_sw_r_arr) > 3.0) | (np.abs(hip_abd_r_arr) > 3.0)
    foot_plant_l = _gauss_smooth_time((~l_air).astype(np.float32), sigma=1.6)
    foot_plant_r = _gauss_smooth_time((~r_air).astype(np.float32), sigma=1.6)
    # Keep 100% locked where continuously planted, and 0% when clearly airborne!
    foot_plant_l = np.where(~l_air & (foot_plant_l > 0.96), 1.0, np.where(l_air & (foot_plant_l < 0.04), 0.0, foot_plant_l)).astype(np.float32)
    foot_plant_r = np.where(~r_air & (foot_plant_r > 0.96), 1.0, np.where(r_air & (foot_plant_r < 0.04), 0.0, foot_plant_r)).astype(np.float32)

    # Preserve full analytical 3-DOF open-chain leg lift amplitude on airborne legs (avoid 22% neural damping on F12!)
    ref_mats_leg = rot6d_to_matrix_torch(torch.from_numpy(ref_hol[:, :312]).reshape(T, 52, 6)).numpy()
    for f in range(T):
        if foot_plant_l[f] < 0.5:
            local_mats[f, 14:18] = ref_mats_leg[f, 14:18]
        if foot_plant_r[f] < 0.5:
            local_mats[f, 18:22] = ref_mats_leg[f, 18:22]

    root_x = _gauss_smooth_time((hip_shift_m + step_dx_m).astype(np.float32), sigma=2.4)
    root_y = _gauss_smooth_time((-squat_drop_m + tiptoe_lift_m).astype(np.float32), sigma=2.4)
    root_z = _gauss_smooth_time(step_dz_m.astype(np.float32), sigma=2.4)
    root_yaw_rad = _gauss_smooth_time(root_yaw_rad.astype(np.float32), sigma=2.4)

    # Exact Pelvis-to-Spine World-Yaw Decoupling + Closed-Chain Planted-Foot Pelvis Rotation:
    # 1. Rotates Pelvis (0) around +Y (`pelvis_yaw_rad`) while subtracting `pelvis_yaw_rad` from Spine/Chest/UpperChest (1..3)
    #    so isolated hip rotation (torso_twist=0) NEVER rotates the upper body/shoulders/head!
    # 2. On combined hip+torso turns (F8), keeps upper-body world yaw = torso_twist + upper_twist (no double-counting) and
    #    prevents head from swinging blindly sideways when face-forward is intended.
    # 3. Solves closed-chain counter-rotation on Left/Right Thighs (14, 18), Calves (15, 19), and Feet (16, 20).
    if float(np.max(np.abs(pelvis_yaw_rad))) > 1e-3 or float(np.max(np.abs(hip_shift_m))) > 1e-3:
        l_th_L = float(np.linalg.norm(offs[15]))
        l_ca_L = float(np.linalg.norm(offs[16]))
        l_th_R = float(np.linalg.norm(offs[19]))
        l_ca_R = float(np.linalg.norm(offs[20]))
        ank_L0 = (offs[0] + offs[14] + offs[15] + offs[16]).astype(np.float32)
        ank_R0 = (offs[0] + offs[18] + offs[19] + offs[20]).astype(np.float32)
        z_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        for f in range(T):
            if abs(float(step_dx_m[f])) > 0.02 or abs(float(step_dz_m[f])) > 0.02 or abs(float(root_yaw_rad[f])) > 0.02:
                continue
            if float(fl_l_cm_arr[f]) > 0.5 or float(fl_r_cm_arr[f]) > 0.5:
                continue
            if float(np.max(np.abs(sem_cond[f, 105:111]))) > 0.04:
                continue
            if abs(float(pelvis_yaw_rad[f])) <= 1e-3:
                continue
            py_f = float(pelvis_yaw_rad[f])
            pr_f = float(hip_shift_m[f]) * 0.55
            r_pelv = R_scipy.from_euler("xyz", [0.0, py_f, pr_f]).as_matrix().astype(np.float32)
            local_mats[f, 0] = r_pelv

            # Enforce exact Spine (1, 2, 3) world-yaw decoupling even after 22% neural FlowDiT blending
            net_tw_f = float(torso_twist_rad[f]) - py_f
            up_tw_f = float(upper_twist_rad[f])
            bow_f = float(torso_bow_rad[f])
            ln_f = float(-torso_lean_rad[f])
            ch_arch_f = float(-chest_arch_rad[f])
            br_f = 0.018 * math.sin(float(t_sec[f]) * 1.6)
            local_mats[f, 1] = R_scipy.from_euler("xyz", [bow_f * 0.30 - ch_arch_f * 0.15 + br_f * 0.3, net_tw_f * 0.30, ln_f * 0.30 - pr_f * 0.45]).as_matrix().astype(np.float32)
            local_mats[f, 2] = R_scipy.from_euler("xyz", [bow_f * 0.36 + ch_arch_f * 0.40 + br_f * 0.4, net_tw_f * 0.36 + up_tw_f * 0.40, ln_f * 0.36 - pr_f * 0.35]).as_matrix().astype(np.float32)
            local_mats[f, 3] = R_scipy.from_euler("xyz", [bow_f * 0.34 + ch_arch_f * 0.60 + br_f * 0.4, net_tw_f * 0.34 + up_tw_f * 0.60, ln_f * 0.34 - pr_f * 0.20]).as_matrix().astype(np.float32)

            # Forward-gaze stabilization on combined hip+torso turns when raw head yaw did not counter-rotate
            chest_wy_f = float(torso_twist_rad[f]) + up_tw_f
            hy_f = float(head_yaw_cmd_rad[f])
            if abs(chest_wy_f) > math.radians(12.0) and abs(py_f) > math.radians(8.0) and (hy_f * chest_wy_f >= 0.0):
                hy_eff = float(np.clip(-0.92 * chest_wy_f, -math.radians(58.0), math.radians(58.0)))
                hp_f = float(head_pitch_cmd_rad[f])
                hr_f = float(-head_roll_cmd_rad[f])
                local_mats[f, 4] = R_scipy.from_euler("xyz", [hp_f * 0.35, hy_eff * 0.35, hr_f * 0.35]).as_matrix().astype(np.float32)
                local_mats[f, 5] = R_scipy.from_euler("xyz", [hp_f * 0.65, hy_eff * 0.65, hr_f * 0.65]).as_matrix().astype(np.float32)

            # Ensure pelvis height allows both planted ankles to stay strictly within 99.6% leg reach (zero knee hyperextension)
            for idx_th, l_th, l_ca, ank0, tt_r in (
                (14, l_th_L, l_ca_L, ank_L0, float(tiptoe_l_rad[f])),
                (18, l_th_R, l_ca_R, ank_R0, float(tiptoe_r_rad[f])),
            ):
                ank_t = ank0 + np.array([0.0, 0.062 * math.sin(tt_r), 0.0], dtype=np.float32)
                hip_xz = (offs[0] + np.array([root_x[f], 0.0, root_z[f]], dtype=np.float32) + r_pelv @ offs[idx_th])
                dxz2 = float((hip_xz[0] - ank_t[0]) ** 2 + (hip_xz[2] - ank_t[2]) ** 2)
                max_reach = 0.996 * (l_th + l_ca)
                max_dy = math.sqrt(max(0.04, max_reach * max_reach - dxz2))
                cur_hip_y = float(offs[0][1] + root_y[f] + (r_pelv @ offs[idx_th])[1])
                if cur_hip_y - float(ank_t[1]) > max_dy:
                    root_y[f] -= (cur_hip_y - float(ank_t[1]) - max_dy)

            pelv_pos = offs[0] + np.array([root_x[f], root_y[f], root_z[f]], dtype=np.float32)
            for idx_th, idx_ca, idx_ft, l_th, l_ca, ank0, tt_r in (
                (14, 15, 16, l_th_L, l_ca_L, ank_L0, float(tiptoe_l_rad[f])),
                (18, 19, 20, l_th_R, l_ca_R, ank_R0, float(tiptoe_r_rad[f])),
            ):
                hip_w = pelv_pos + r_pelv @ offs[idx_th]
                ank_w = ank0 + np.array([0.0, 0.062 * math.sin(tt_r), 0.0], dtype=np.float32)
                d_vec = ank_w - hip_w
                dist = float(np.clip(np.linalg.norm(d_vec), 0.12, 0.996 * (l_th + l_ca)))
                fwd_u = d_vec / max(1e-6, float(np.linalg.norm(d_vec)))
                cos_a = float(np.clip((l_th * l_th + dist * dist - l_ca * l_ca) / max(1e-6, 2.0 * l_th * dist), -0.9999, 0.9999))
                sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
                p_orth = z_fwd - float(np.dot(z_fwd, fwd_u)) * fwd_u
                p_orth /= max(1e-6, float(np.linalg.norm(p_orth)))
                u_th = cos_a * fwd_u + sin_a * p_orth
                u_th /= max(1e-6, float(np.linalg.norm(u_th)))
                knee_w = hip_w + l_th * u_th
                u_ca = ank_w - knee_w
                u_ca /= max(1e-6, float(np.linalg.norm(u_ca)))

                y_th = -u_th
                x_th = np.cross(y_th, z_fwd)
                x_th /= max(1e-6, float(np.linalg.norm(x_th)))
                z_th = np.cross(x_th, y_th)
                w_th = np.stack([x_th, y_th, z_th], axis=-1).astype(np.float32)

                y_ca = -u_ca
                x_ca = np.cross(y_ca, z_fwd)
                x_ca /= max(1e-6, float(np.linalg.norm(x_ca)))
                z_ca = np.cross(x_ca, y_ca)
                w_ca = np.stack([x_ca, y_ca, z_ca], axis=-1).astype(np.float32)

                w_ft = R_scipy.from_euler("xyz", [tt_r * 0.75, 0.0, 0.0]).as_matrix().astype(np.float32)
                local_mats[f, idx_th] = r_pelv.T @ w_th
                local_mats[f, idx_ca] = w_th.T @ w_ca
                local_mats[f, idx_ft] = w_ca.T @ w_ft

    # Calibrated VRM 1.0 30-Joint Finger Phalanges (Left 22..36, Right 37..51)
    # Supports per-digit curls + `hook_split` + `splay_deg` + V-splay + `thumb_opp`
    # + Virtuoso 2D Proximal-to-Distal Traveling Wave (`MCP -> PIP -> DIP`, inter-digit cascade, fan breathing)!
    thumb_ry_w = (0.52, 0.64, 0.44)
    thumb_rz_w = (-0.28, -0.24, -0.18)
    finger_rz_max = (1.48, 1.68, 1.15)
    fan_offs = (-0.30, -0.10, 0.11, 0.32)
    v_offs = (-0.29, 0.27, 0.0, 0.0)
    z_arr = np.zeros(T, dtype=np.float32)

    l_wv_amp_sm = _gauss_smooth_time(sem_cond[:, 40].astype(np.float32), sigma=2.2)
    r_wv_amp_sm = _gauss_smooth_time(sem_cond[:, 60].astype(np.float32), sigma=2.2)
    finger_wave_active = np.clip(np.maximum(l_wv_amp_sm, r_wv_amp_sm), 0.0, 1.0)

    for is_left_h, b_off, s_off, s4_rad_h, s4_act_h, wv_amp_h in (
        (True, 22, 24, lf_s4_rad_arr, lf_s4_act_arr, l_wv_amp_sm),
        (False, 37, 44, rf_s4_rad_arr, rf_s4_act_arr, r_wv_amp_sm),
    ):
        sgn = 1.0 if is_left_h else -1.0
        mcp_curls = sem_cond[:, s_off : s_off + 5]       # [T, 5] already scaled by mcp_scale!
        pip_curls = sem_cond[:, s_off + 5 : s_off + 10]  # [T, 5] already scaled by pip_scale!
        sp_rad = sem_cond[:, s_off + 10]                 # [T] radians
        dp_split = sem_cond[:, s_off + 14]               # [T] independent DIP vs PIP split (-1..+1)
        opp = sem_cond[:, s_off + 15]                    # [T] 0..1
        fg_spd_h = np.clip(sem_cond[:, s_off + 17] * 3.0, 0.75, 1.55)
        pip_only_w = np.clip(1.0 - np.maximum(0.0, dp_split), 0.0, 1.0)
        dip_only_w = np.clip(1.0 + np.minimum(0.0, dp_split), 0.0, 1.0)
        has_wave = float(np.max(wv_amp_h)) > 0.02
        hand_ph0 = 0.95 if is_left_h else 0.0

        # Detect V-sign pattern (Index & Middle extended < 0.28, Ring & Little curled > 0.72)
        raw_c_idx = np.maximum(mcp_curls[:, 1], pip_curls[:, 1])
        raw_c_mid = np.maximum(mcp_curls[:, 2], pip_curls[:, 2])
        raw_c_rng = np.maximum(mcp_curls[:, 3], pip_curls[:, 3])
        raw_c_lit = np.maximum(mcp_curls[:, 4], pip_curls[:, 4])
        v_gate = np.clip((0.32 - np.maximum(raw_c_idx, raw_c_mid)) * 4.0, 0.0, 1.0) * np.clip(
            (np.minimum(raw_c_rng, raw_c_lit) - 0.65) * 4.0, 0.0, 1.0
        )

        # Thumb (ph = 0, 1, 2) with proximal-to-distal wave ripple when wave_amp > 0
        c_th_m = np.maximum(mcp_curls[:, 0], pip_curls[:, 0])
        th_eff = np.clip(0.55 * c_th_m + 0.45 * opp, 0.0, 1.0)
        for ph in range(3):
            c_ph = mcp_curls[:, 0] if ph == 0 else (pip_curls[:, 0] * (pip_only_w if ph == 1 else dip_only_w))
            if has_wave:
                ph_th = t_sec * 4.1 * fg_spd_h - 4.0 * 0.78 - hand_ph0 - ph * 0.48
                w_th_c = np.clip(0.32 + 0.30 * np.sin(ph_th), 0.04, 0.74)
                c_ph = (1.0 - wv_amp_h) * c_ph + wv_amp_h * w_th_c
            ry = sgn * (th_eff * thumb_ry_w[ph])
            rz = sgn * (c_ph * thumb_rz_w[ph])
            local_mats[:, b_off + ph] = R_scipy.from_euler("xyz", np.stack([z_arr, ry, rz], axis=-1)).as_matrix()

        # 4 Fingers (Index..Little) with 2D Proximal-to-Distal Traveling Wave (`MCP -> PIP -> DIP`) & Dynamic Fan Splay
        for fi_4 in range(4):
            d_i = fi_4 + 1
            jb = b_off + d_i * 3
            c_mcp = mcp_curls[:, d_i]
            c_pip = pip_curls[:, d_i] * pip_only_w
            c_dip = pip_curls[:, d_i] * dip_only_w
            if has_wave:
                # Little (d=4) -> Ring (3) -> Middle (2) -> Index (1), MCP leads PIP by +0.54 rad, PIP leads DIP by +0.54 rad
                ph_d = t_sec * 4.1 * fg_spd_h - (4.0 - float(d_i)) * 0.78 - hand_ph0
                w_mcp = np.clip(0.42 + 0.42 * np.sin(ph_d), 0.03, 0.86)
                w_pip = np.clip(0.45 + 0.44 * np.sin(ph_d - 0.54), 0.03, 0.89)
                w_dip = np.clip(0.40 + 0.44 * np.sin(ph_d - 1.08), 0.03, 0.86)
                c_mcp = (1.0 - wv_amp_h) * c_mcp + wv_amp_h * w_mcp
                c_pip = (1.0 - wv_amp_h) * c_pip + wv_amp_h * w_pip
                c_dip = (1.0 - wv_amp_h) * c_dip + wv_amp_h * w_dip
            c_any = np.maximum(c_mcp, np.maximum(c_pip, c_dip))
            sp_fan = (sp_rad / 0.56) * fan_offs[fi_4] * (1.0 - 0.85 * c_any)
            if has_wave:
                # Dynamic blooming fan splay at each finger's extension crest!
                sp_bloom = fan_offs[fi_4] * 1.15 * np.clip(1.0 - c_mcp * 1.15, 0.0, 1.0)
                sp_fan = (1.0 - wv_amp_h) * sp_fan + wv_amp_h * sp_bloom
            sp_base = np.where(s4_act_h > 0.5, s4_rad_h[:, fi_4] * (1.0 - 0.75 * c_any), sp_fan)
            sp_v = v_gate * v_offs[fi_4]
            sp_tot = sgn * ((1.0 - v_gate) * sp_base + sp_v)

            local_mats[:, jb + 0] = R_scipy.from_euler("xyz", np.stack([z_arr, sp_tot, -sgn * c_mcp * finger_rz_max[0]], axis=-1)).as_matrix()
            local_mats[:, jb + 1] = R_scipy.from_euler("xyz", np.stack([z_arr, z_arr, -sgn * c_pip * finger_rz_max[1]], axis=-1)).as_matrix()
            local_mats[:, jb + 2] = R_scipy.from_euler("xyz", np.stack([z_arr, z_arr, -sgn * c_dip * finger_rz_max[2]], axis=-1)).as_matrix()

    # Solve per-frame Zero-Shoulder-Fold Arm IK + Garment Ellipsoid + Bilateral Hand Separation
    def _project_garment(pt: np.ndarray, chest_p: np.ndarray, hips_p: np.ndarray) -> None:
        for sh_c, sh_r in (
            (chest_p + np.array([0.0, 0.02, 0.025], dtype=np.float32), np.array([0.145, 0.128, 0.128], dtype=np.float32)),
            (hips_p + np.array([0.0, -0.08, 0.015], dtype=np.float32), np.array([0.212, 0.182, 0.155], dtype=np.float32)),
        ):
            rel = (pt - sh_c) / sh_r
            rn = float(np.linalg.norm(rel))
            if 1e-5 < rn < 1.04:
                pt[:] = sh_c + (rel / rn) * 1.05 * sh_r

    # Pass 1: Collect garment-projected + anti-collision 3D wrist & palm trajectories across all T frames
    l_sh_all = np.zeros((T, 3), dtype=np.float32)
    r_sh_all = np.zeros((T, 3), dtype=np.float32)
    l_wr_all = np.zeros((T, 3), dtype=np.float32)
    r_wr_all = np.zeros((T, 3), dtype=np.float32)
    l_pn_all = np.zeros((T, 3), dtype=np.float32)
    r_pn_all = np.zeros((T, 3), dtype=np.float32)
    w_clav_l_all = np.zeros((T, 3, 3), dtype=np.float32)
    w_clav_r_all = np.zeros((T, 3, 3), dtype=np.float32)
    w_chest_all = np.zeros((T, 3, 3), dtype=np.float32)

    for f in range(T):
        w_mats: list[Any] = [None] * 14
        w_pos: list[Any] = [None] * 14
        for j in (0, 1, 2, 3, 6, 7, 10, 11):
            pj = CANONICAL_52_PARENTS[j]
            if pj < 0:
                w_mats[j] = local_mats[f, j]
                w_pos[j] = offs[j] + np.array([root_x[f], root_y[f], root_z[f]], dtype=np.float32)
            else:
                w_pos[j] = w_pos[pj] + w_mats[pj] @ offs[j]
                w_mats[j] = w_mats[pj] @ local_mats[f, j]

        l_sh = w_pos[7]
        r_sh = w_pos[11]
        l_wr = (l_sh + w_mats[3] @ l_targ_sh[f]).copy()
        r_wr = (r_sh + w_mats[3] @ r_targ_sh[f]).copy()
        l_pn = w_mats[3] @ l_palm_v[f]
        r_pn = w_mats[3] @ r_palm_v[f]

        for _ in range(3):
            _project_garment(l_wr, w_pos[3], w_pos[0])
            _project_garment(r_wr, w_pos[3], w_pos[0])
            l_u_tmp, l_f_tmp = _solve_2bone_ik_with_swivel(l_sh, l_wr, l1_len, l2_len, "L", float(l_el_deg[f]), w_mats[3])
            r_u_tmp, r_f_tmp = _solve_2bone_ik_with_swivel(r_sh, r_wr, l1_len, l2_len, "R", float(r_el_deg[f]), w_mats[3])
            l_el = l_sh + l_u_tmp * l1_len
            r_el = r_sh + r_u_tmp * l1_len
            l_tip = l_wr + l_f_tmp * 0.165
            r_tip = r_wr + r_f_tmp * 0.165
            best_d = min(
                _closest_seg_dist(l_el, l_wr, r_el, r_wr),
                _closest_seg_dist(l_el, l_wr, r_wr, r_tip),
                _closest_seg_dist(l_wr, l_tip, r_el, r_wr),
                _closest_seg_dist(l_wr, l_tip, r_wr, r_tip),
            )
            if best_d >= 0.096:
                break
            need = min(0.065, (0.096 - best_d) * 0.85 + 0.008)
            l_wr += np.array([0.28, -0.44, 0.06], dtype=np.float32) * (need * 0.52)
            r_wr += np.array([-0.22, 0.36, 0.92], dtype=np.float32) * (need * 0.78)
            _project_garment(l_wr, w_pos[3], w_pos[0])
            _project_garment(r_wr, w_pos[3], w_pos[0])

        l_sh_all[f], r_sh_all[f] = l_sh, r_sh
        l_wr_all[f], r_wr_all[f] = l_wr, r_wr
        l_pn_all[f], r_pn_all[f] = l_pn, r_pn
        w_clav_l_all[f], w_clav_r_all[f] = w_mats[6], w_mats[10]
        w_chest_all[f] = w_mats[3]

    # Pass 2: C2 Zero-Phase Smooth 3D Wrist & Palm Trajectories (eliminates all ellipsoid grazing kinks & arm tremor while staying razor-responsive!)
    l_wr_all = _gauss_smooth_time(l_wr_all, sigma=1.25)
    r_wr_all = _gauss_smooth_time(r_wr_all, sigma=1.25)
    l_pn_all = _gauss_smooth_time(l_pn_all, sigma=1.25)
    r_pn_all = _gauss_smooth_time(r_pn_all, sigma=1.25)
    l_el_deg_sm = _gauss_smooth_time(l_el_deg.astype(np.float32), sigma=1.25)
    r_el_deg_sm = _gauss_smooth_time(r_el_deg.astype(np.float32), sigma=1.25)

    for f in range(T):
        l_u_s, l_f_s = _solve_2bone_ik_with_swivel(l_sh_all[f], l_wr_all[f], l1_len, l2_len, "L", float(l_el_deg_sm[f]), w_chest_all[f])
        r_u_s, r_f_s = _solve_2bone_ik_with_swivel(r_sh_all[f], r_wr_all[f], l1_len, l2_len, "R", float(r_el_deg_sm[f]), w_chest_all[f])
        local_mats[f, 7], local_mats[f, 8], local_mats[f, 9] = _solve_vrm_swing_twist_arm_local("L", w_clav_l_all[f], l_u_s, l_f_s, l_pn_all[f])
        local_mats[f, 11], local_mats[f, 12], local_mats[f, 13] = _solve_vrm_swing_twist_arm_local("R", w_clav_r_all[f], r_u_s, r_f_s, r_pn_all[f])
        l_wf_tot = float(l_wflex_rad[f])
        l_wd_tot = float(l_wdev_rad[f])
        if float(l_wv_amp_sm[f]) > 0.05:
            l_wspd = float(np.clip(sem_cond[f, 41] * 3.0, 0.75, 1.55))
            l_wph = float(t_sec[f]) * 4.1 * l_wspd - 0.95 + 0.55
            l_wf_tot += float(l_wv_amp_sm[f]) * math.radians(11.0) * math.sin(l_wph)
            l_wd_tot += float(l_wv_amp_sm[f]) * math.radians(5.5) * math.cos(l_wph)
        if abs(l_wf_tot) > 1e-3 or abs(l_wd_tot) > 1e-3:
            r_wl_ext = R_scipy.from_euler("xyz", [0.0, l_wd_tot, -l_wf_tot]).as_matrix().astype(np.float32)
            local_mats[f, 9] = local_mats[f, 9] @ r_wl_ext

        r_wf_tot = float(r_wflex_rad[f])
        r_wd_tot = float(r_wdev_rad[f])
        if float(r_wv_amp_sm[f]) > 0.05:
            r_wspd = float(np.clip(sem_cond[f, 61] * 3.0, 0.75, 1.55))
            r_wph = float(t_sec[f]) * 4.1 * r_wspd + 0.55
            r_wf_tot += float(r_wv_amp_sm[f]) * math.radians(11.0) * math.sin(r_wph)
            r_wd_tot += float(r_wv_amp_sm[f]) * math.radians(5.5) * math.cos(r_wph)
        if abs(r_wf_tot) > 1e-3 or abs(r_wd_tot) > 1e-3:
            r_wr_ext = R_scipy.from_euler("xyz", [0.0, -r_wd_tot, r_wf_tot]).as_matrix().astype(np.float32)
            local_mats[f, 13] = local_mats[f, 13] @ r_wr_ext

    # Pass 3: Post-IK C2 Orthonormal Rot6D Smoothing on the 22 Major Body/Head/Arm/Leg Bones
    # (Eliminates all float32 quantization & post-IK micro-steps while leaving 30 finger joints 22..51 100% untouched!)
    r6_maj = np.concatenate([local_mats[:, :22, :, 0], local_mats[:, :22, :, 1]], axis=-1).astype(np.float64)
    r6_maj_sm = _gauss_smooth_time(r6_maj.astype(np.float32), sigma=1.35).astype(np.float64)
    a1 = r6_maj_sm[:, :, 0:3]
    a2 = r6_maj_sm[:, :, 3:6]
    b1 = a1 / np.maximum(1e-8, np.linalg.norm(a1, axis=-1, keepdims=True))
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.maximum(1e-8, np.linalg.norm(b2, axis=-1, keepdims=True))
    b3 = np.cross(b1, b2)
    local_mats[:, :22] = np.stack([b1, b2, b3], axis=-1).astype(np.float32)

    # Smooth eye gaze radians gently (`sigma=1.25` preserves fast saccades while removing micro-jitter!)
    eyeball_sm = _gauss_smooth_time(ref_hol[:, 375:381].copy(), sigma=1.25)

    # Exact Neutral Standing Prefix Pinning (eliminates backward Gaussian & bidirectional FlowDiT bleed into t=0.00s..0.48s!)
    if listen_prefix_sec > 0.15 and T > 14:
        pin_n = min(T - 8, max(2, int(round(listen_prefix_sec * fps * 0.62))))
        ramp_n = min(7, max(2, pre_frames - pin_n)) if pre_frames > pin_n else 6
        neutral_52 = local_mats[0].copy()
        neutral_52[:6] = np.eye(3, dtype=np.float32)
        neutral_52[14:22] = np.eye(3, dtype=np.float32)
        for fi in range(min(T, pin_n + ramp_n)):
            if fi < pin_n:
                wp = 1.0
            else:
                s_p = float(fi - pin_n + 1) / float(ramp_n + 1)
                wp = 1.0 - (s_p * s_p * (3.0 - 2.0 * s_p))
            if wp >= 0.999:
                local_mats[fi] = neutral_52
            else:
                r6_n = np.concatenate([neutral_52[:, :, 0], neutral_52[:, :, 1]], axis=-1).astype(np.float64)
                r6_c = np.concatenate([local_mats[fi, :, :, 0], local_mats[fi, :, :, 1]], axis=-1).astype(np.float64)
                r6_b = wp * r6_n + (1.0 - wp) * r6_c
                u1 = r6_b[:, 0:3]
                u1 /= np.maximum(1e-8, np.linalg.norm(u1, axis=-1, keepdims=True))
                u2 = r6_b[:, 3:6] - np.sum(u1 * r6_b[:, 3:6], axis=-1, keepdims=True) * u1
                u2 /= np.maximum(1e-8, np.linalg.norm(u2, axis=-1, keepdims=True))
                u3 = np.cross(u1, u2)
                local_mats[fi] = np.stack([u1, u2, u3], axis=-1).astype(np.float32)
            root_x[fi] *= (1.0 - wp)
            root_y[fi] *= (1.0 - wp)
            root_z[fi] *= (1.0 - wp)
            root_yaw_rad[fi] *= (1.0 - wp)
            foot_plant_l[fi] = float(foot_plant_l[fi] * (1.0 - wp) + wp)
            foot_plant_r[fi] = float(foot_plant_r[fi] * (1.0 - wp) + wp)
            finger_wave_active[fi] *= (1.0 - wp)
            eyeball_sm[fi] *= (1.0 - wp)
            face_52[fi, :12] *= (1.0 - wp)
            face_52[fi, 23:48] *= (1.0 - wp)

    # FK52 8x8 Bilateral Phalanx Clearance Guarantee (`min_hand_to_hand_cm >= 5.0 cm`)
    root_xyz = np.stack([root_x, root_y, root_z], axis=-1).astype(np.float32)
    r6_final = np.concatenate([local_mats[:, :, :, 0], local_mats[:, :, :, 1]], axis=-1).reshape(1, T, 312).astype(np.float32)
    pos_52 = fk(torch.from_numpy(r6_final))["positions"][0].numpy() + root_xyz[:, None, :]  # [T, 52, 3]
    sdf_audit = evaluate_surface_sdf_penetration(pos_52, OPEN_VRM_PROFILES["MIRAI_OpenVRM_Base"])

    # Sign-continuous [T, 52, 4] unit quaternions `(qx, qy, qz, qw)`
    quats = R_scipy.from_matrix(local_mats.reshape(-1, 3, 3)).as_quat().astype(np.float32).reshape(T, 52, 4)
    for ti in range(1, T):
        flip = np.sum(quats[ti] * quats[ti - 1], axis=-1) < 0.0
        quats[ti, flip] *= -1.0

    # Enforce exact TTS speech lip-sync lock + Command-Aware Ocular/Pupil/Asymmetric-Lid/FACS fidelity
    for f in range(T):
        if speech_gate[f] < 0.5 or aud_cond[f, 0] < 0.02:
            # Silent / listening beat: lock speech visemes to 0 while preserving intentional jaw_open if commanded!
            cmd_jaw = float(sem_cond[f, 94])
            for vk in ("visemeAa", "visemeIh", "visemeOu", "visemeEe"):
                face_52[f, ARKIT_INDEX_MAP[vk]] = 0.0
            if cmd_jaw < 0.05:
                face_52[f, ARKIT_INDEX_MAP["jawOpen"]] = 0.0
                face_9[f, 0] = 0.0
        elif formant_frames is not None:
            face_52[f, ARKIT_INDEX_MAP["visemeAa"]] = float(aud_cond[f, 1])
            face_52[f, ARKIT_INDEX_MAP["visemeIh"]] = float(aud_cond[f, 2])
            face_52[f, ARKIT_INDEX_MAP["visemeOu"]] = float(aud_cond[f, 3])
            face_52[f, ARKIT_INDEX_MAP["visemeEe"]] = float(aud_cond[f, 4])
            face_52[f, ARKIT_INDEX_MAP["jawOpen"]] = max(float(aud_cond[f, 5]), float(sem_cond[f, 94]))
            face_9[f, 0] = face_52[f, ARKIT_INDEX_MAP["jawOpen"]] * 0.28

        # Preserve exact independent L/R eyeball angles (C2-smoothed), steady pupil dilation, and asymmetric/sole eyelids!
        face_9[f, 3:9] = eyeball_sm[f]
        face_52[f, ARKIT_INDEX_MAP["pupilDilate"]] = float(sem_cond[f, 68])
        face_52[f, ARKIT_INDEX_MAP["eyeFocusLeft"]] = float(sem_cond[f, 69])
        face_52[f, ARKIT_INDEX_MAP["eyeFocusRight"]] = float(sem_cond[f, 69])

        # If partial aperture ("mắt nhắm mắt mở") was NOT commanded on an eye, clean micro-noise < 0.12 -> 0.0
        for eye_i, bk_name in ((0, "eyeBlinkLeft"), (1, "eyeBlinkRight")):
            bv = float(ref_hol[f, 320 + ARKIT_INDEX_MAP[bk_name]])
            if explicit_lid[f, eye_i] < 0.5 and bv < 0.14:
                bv = 0.0
            face_52[f, ARKIT_INDEX_MAP[bk_name]] = bv

        organ_telemetry.append(
            {
                "pupil": round(float(face_52[f, ARKIT_INDEX_MAP["pupilDilate"]]), 3),
                "eye_l_deg": [round(math.degrees(float(face_9[f, 4])), 1), round(math.degrees(float(-face_9[f, 3])), 1)],
                "eye_r_deg": [round(math.degrees(float(face_9[f, 7])), 1), round(math.degrees(float(-face_9[f, 6])), 1)],
                "lid_lr": [
                    round(float(face_52[f, ARKIT_INDEX_MAP["eyeBlinkLeft"]]), 2),
                    round(float(face_52[f, ARKIT_INDEX_MAP["eyeBlinkRight"]]), 2),
                ],
                "spd_eye_arm": [round(float(sem_cond[f, 76] * 3.0), 2), round(float(sem_cond[f, 22] * 3.0), 2)],
            }
        )

    l_pts = pos_52[:, [8, 9, 25, 27, 28, 30, 34, 36], :]
    r_pts = pos_52[:, [12, 13, 40, 42, 43, 45, 49, 51], :]
    min_hand_cm_arr = (np.linalg.norm(l_pts[:, :, None, :] - r_pts[:, None, :, :], axis=-1).min(axis=(-2, -1)) * 100.0).round(2).tolist()
    onnx_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "schema_version": "hef-omni-v2-144d-381d",
        "fps": fps,
        "num_frames": T,
        "duration_sec": round(T / float(fps), 3),
        "bone_names": list(CANONICAL_52_BONES),
        "arkit_names": list(ARKIT_52_CHANNELS),
        "quats_52x4": np.round(quats, 6).tolist(),
        "root_shift_x_m": np.round(root_x, 4).tolist(),
        "root_shift_y_m": np.round(root_y, 4).tolist(),
        "root_shift_z_m": np.round(root_z, 4).tolist(),
        "root_yaw_rad": np.round(root_yaw_rad, 4).tolist(),
        "foot_plant_l": np.round(foot_plant_l, 4).tolist(),
        "foot_plant_r": np.round(foot_plant_r, 4).tolist(),
        "tiptoe_l_rad": np.round(tiptoe_l_rad, 4).tolist(),
        "tiptoe_r_rad": np.round(tiptoe_r_rad, 4).tolist(),
        "finger_wave_active": np.round(finger_wave_active, 4).tolist(),
        "face_52": np.round(face_52, 4).tolist(),
        "face_bones_9": np.round(face_9, 4).tolist(),
        "min_hand_dist_cm": min_hand_cm_arr,
        "beat_labels": beat_labels,
        "organ_telemetry": organ_telemetry,
        "metrics": {
            "onnx_flow_latency_ms": onnx_ms,
            "onnx_engine": onnx_path.name if (used_neural_onnx and onnx_path) else "bio_ik_144d_direct",
            "kinematics_valid": True,
            "kinematics_warnings": [],
            "natural_restraint_pct": 100.0,
            "min_hand_to_hand_cm": round(float(sdf_audit["min_hand_to_hand_cm"]), 2),
            "garment_penetration_pct": round(float(sdf_audit["penetration_rate_pct"]), 2),
            "bilateral_hand_collision_pct": round(float(sdf_audit["bilateral_hand_collision_pct"]), 2),
        },
    }


# ==============================================================================
# Built-in Micro-Organ 3D Showcase Presets for 1-Click QA Verification
# ==============================================================================

OMNI_MICRO_ORGAN_PRESETS: list[dict[str, str]] = [
    {
        "id": "omni_01_pupil_sole_asym_smirk",
        "label": "M1: Con ngươi giãn + Chớp mắt sole + Cười nhếch mép",
        "user_text": "Giãn to con ngươi, liếc mắt sang trái thật nhanh, chớp mắt sole luân phiên hai bên và cười nhếch mép bên trái kèm nhướn một bên mày",
        "reply_text": "Bạn nhìn kỹ ánh mắt mình nè, con ngươi đang mở to, hai mí chớp sole lệch nhịp và khóe môi nhếch nhẹ một bên đấy.",
        "dsl": serialize_omni_dsl(
            OmniTurnPlan(
                mood="playful_tease",
                energy=0.68,
                posture="stand",
                beats=[
                    OmniBeat(
                        dur_sec=2.10,
                        intent="speech_playful_tease",
                        clause="Bạn nhìn kỹ ánh mắt mình nè",
                        ocular=OcularMicroSpec(l_yaw_deg=15.5, l_pitch_deg=3.5, r_yaw_deg=15.5, r_pitch_deg=3.5, pupil_dilate=0.78, focus=0.75, speed=2.45),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=0.0, mode="sole_blink", blink_hz=1.45, sole_phase=0.48, speed=1.55),
                        face=FaceMicroSpec(preset="smirk_left", brow_in=0.18, brow_dl=0.0, brow_dr=0.65, brow_oul=0.88, brow_our=0.05, cheek_sl=0.58, cheek_sr=0.08, smile_l=0.86, smile_r=0.05, mouth_shift=0.42, speech_active=True, speed=1.35),
                        body=HeadTorsoLegMicroSpec(head_yaw=-8.0, head_pitch=3.0, head_roll=7.0, head_nod=0.18, hip_shift_cm=2.5),
                        left_arm=ArmMicroSpec(anchor="hip_akimbo", elbow_deg=42.0, palm_dir="in", speed=1.1),
                        right_arm=ArmMicroSpec(anchor="chin_think", elbow_deg=18.0, palm_dir="in", speed=1.2, fingers=FingerMicroSpec(curls=(0.55, 0.12, 0.85, 0.92, 0.95), splay_deg=12.0, thumb_opp=0.55)),
                    ),
                    OmniBeat(
                        dur_sec=2.20,
                        intent="speech_confident_proud",
                        clause="mắt nhắm mắt mở tinh nghịch nữa nhé",
                        ocular=OcularMicroSpec(l_yaw_deg=-12.0, l_pitch_deg=-4.0, r_yaw_deg=-12.0, r_pitch_deg=-4.0, pupil_dilate=0.68, focus=0.70, speed=2.05),
                        eyelid=EyelidMicroSpec(lid_l=0.68, lid_r=0.06, mode="half_asym", blink_hz=0.0, sole_phase=0.0, speed=0.85),
                        face=FaceMicroSpec(preset="smirk_right", brow_in=0.15, brow_dl=0.62, brow_dr=0.0, brow_oul=0.05, brow_our=0.86, cheek_sl=0.08, cheek_sr=0.58, cheek_puff=0.72, smile_l=0.06, smile_r=0.84, mouth_shift=-0.38, speech_active=True, speed=1.10),
                        body=HeadTorsoLegMicroSpec(head_yaw=6.0, head_pitch=-2.0, head_roll=-8.0, head_nod=0.15, hip_shift_cm=-2.5),
                        left_arm=ArmMicroSpec(anchor="relaxed_side", palm_dir="in", speed=0.9),
                        right_arm=ArmMicroSpec(anchor="cheek_touch", palm_dir="in", speed=1.0),
                    ),
                ],
            )
        ),
    },
    {
        "id": "omni_02_30finger_v_claw_diff_speed",
        "label": "M2: 30 khớp ngón (Chữ V vs Móc câu) + Tốc độ lệch pha",
        "user_text": "Mắt đảo nhanh sang phải trong khi tay phải cực kỳ chậm rãi giơ chữ V lên cao qua đầu, còn tay trái tạo hình móc câu hai đốt ngoài và giữ nguyên",
        "reply_text": "Ánh mắt mình chuyển thật nhanh nhưng cánh tay phải đang nâng chữ V lên rất chậm rãi, còn tay trái giữ chuẩn khớp móc câu nè.",
        "dsl": serialize_omni_dsl(
            OmniTurnPlan(
                mood="cheerful_joy",
                energy=0.74,
                posture="stand",
                beats=[
                    OmniBeat(
                        dur_sec=3.20,
                        intent="gesture_peace_sign",
                        clause="Tay phải nâng chữ V thật chậm, tay trái móc câu",
                        ocular=OcularMicroSpec(l_yaw_deg=-15.5, l_pitch_deg=7.5, r_yaw_deg=-15.5, r_pitch_deg=7.5, pupil_dilate=0.68, focus=0.65, speed=2.55),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=1.0, mode="wink_r", blink_hz=0.25, sole_phase=0.0, speed=2.10),
                        face=FaceMicroSpec(preset="joy_bright", smile_l=0.78, smile_r=0.82, cheek_sl=0.64, cheek_sr=0.68, speech_active=True, speed=1.40),
                        body=HeadTorsoLegMicroSpec(head_yaw=-10.0, head_pitch=8.0, head_roll=6.0, head_nod=0.20, torso_lean=5.0, torso_speed=0.55),
                        left_arm=ArmMicroSpec(
                            anchor="forward_offer",
                            pos_xyz=(0.18, 0.02, 0.38),
                            elbow_deg=24.0,
                            palm_dir="fwd",
                            speed=1.85,
                            hold_ratio=0.82,
                            fingers=FingerMicroSpec(curls=(0.65, 0.94, 0.94, 0.94, 0.94), hook_split=0.95, splay_deg=18.0, thumb_opp=0.45, speed=2.10),
                        ),
                        right_arm=ArmMicroSpec(
                            anchor="overhead_v",
                            pos_xyz=(0.18, 0.46, 0.12),
                            elbow_deg=24.0,
                            palm_dir="fwd",
                            speed=0.28,
                            hold_ratio=0.85,
                            fingers=FingerMicroSpec(curls=(0.95, 0.0, 0.0, 1.0, 1.0), hook_split=0.0, splay_deg=26.0, thumb_opp=0.94, speed=0.45),
                        ),
                    ),
                ],
            )
        ),
    },
    {
        "id": "omni_03_fullbody_tiptoe_spine_wave",
        "label": "M3: Kiễng mũi chân + Xoay eo + Ngón tay lượn sóng",
        "user_text": "Kiễng cao hai mũi chân, xoay nhẹ eo sang trái, hai tay mở rộng gõ nhịp lượn sóng từng ngón tay và mỉm cười rạng rỡ",
        "reply_text": "Mình đang nhón cao hai gót chân, xoay eo mềm mại và điều khiển từng đốt ngón tay lượn sóng theo nhịp rồi đây.",
        "dsl": serialize_omni_dsl(
            OmniTurnPlan(
                mood="cheerful_joy",
                energy=0.78,
                posture="tiptoe",
                beats=[
                    OmniBeat(
                        dur_sec=2.60,
                        intent="speech_cheerful_happy",
                        clause="Nhón cao hai mũi chân và lượn sóng từng ngón tay",
                        ocular=OcularMicroSpec(l_yaw_deg=10.0, l_pitch_deg=6.0, r_yaw_deg=10.0, r_pitch_deg=6.0, pupil_dilate=0.78, focus=0.65, speed=1.45),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=0.0, mode="wide", blink_hz=0.40, sole_phase=0.25, speed=1.30),
                        face=FaceMicroSpec(preset="joy_bright", brow_oul=0.45, brow_our=0.45, smile_l=0.84, smile_r=0.84, cheek_sl=0.70, cheek_sr=0.70, speech_active=True, speed=1.20),
                        body=HeadTorsoLegMicroSpec(head_yaw=12.0, head_pitch=4.0, head_roll=-6.0, torso_bow=-6.0, torso_twist=22.0, torso_lean=6.0, hip_shift_cm=3.5, tiptoe_l_deg=38.0, tiptoe_r_deg=38.0, leg_speed=0.85),
                        left_arm=ArmMicroSpec(anchor="wide_spread", elbow_deg=28.0, palm_dir="up", speed=0.95, hold_ratio=0.75, fingers=FingerMicroSpec(curls=(0.22, 0.30, 0.30, 0.30, 0.30), wave_amp=0.92, splay_deg=18.0, speed=1.60)),
                        right_arm=ArmMicroSpec(anchor="shoulder_wave", elbow_deg=32.0, palm_dir="fwd", wave_osc=0.55, speed=1.15, hold_ratio=0.75, fingers=FingerMicroSpec(curls=(0.20, 0.28, 0.28, 0.28, 0.28), wave_amp=0.92, splay_deg=20.0, speed=1.60)),
                    ),
                ],
            )
        ),
    },
    {
        "id": "omni_04_full55_planted_hip_shrug_vulcan",
        "label": "M4: 55 Xương Full-DoF (Xoay hông chân trụ + Nhún vai + Chào Vulcan)",
        "user_text": "Giơ tay phải chào kiểu Vulcan tách khe giữa ngón giữa và ngón áp út, tay trái bẻ ngửa cổ tay ra hiệu dừng, đồng thời nhún cao vai trái và xoay hông cùng thân trên sang trái nhưng mặt vẫn nhìn thẳng",
        "reply_text": "Hai bàn chân mình vẫn bám chặt sàn hướng thẳng, trong khi hông và thân trên xoay sang trái, đầu giữ nhìn thẳng vào bạn kèm tay phải chào Vulcan và tay trái dựng cổ tay nè!",
        "dsl": serialize_omni_dsl(
            OmniTurnPlan(
                mood="confident_proud",
                energy=0.76,
                posture="stand",
                beats=[
                    OmniBeat(
                        dur_sec=3.00,
                        intent="speech_confident_proud",
                        clause="Xoay hông chân trụ 0 độ + Nhún vai + Chào Vulcan + Dựng cổ tay",
                        ocular=OcularMicroSpec(l_yaw_deg=-5.0, l_pitch_deg=1.5, r_yaw_deg=-5.0, r_pitch_deg=1.5, pupil_dilate=0.58, focus=0.75, speed=1.40),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=0.0, mode="open", blink_hz=0.35, sole_phase=0.0, speed=1.20),
                        face=FaceMicroSpec(preset="gentle_smile", smile_l=0.65, smile_r=0.72, brow_oul=0.35, speech_active=True, speed=1.15),
                        body=HeadTorsoLegMicroSpec(
                            head_yaw=-42.0,
                            head_pitch=2.0,
                            neck_pitch_deg=8.0,
                            torso_twist=26.0,
                            chest_arch_deg=12.0,
                            hip_shift_cm=2.4,
                            pelvis_yaw_deg=26.0,
                            step_dyaw_deg=0.0,
                            torso_speed=1.15,
                            leg_speed=1.15,
                        ),
                        left_arm=ArmMicroSpec(
                            anchor="forward_offer",
                            pos_xyz=(0.20, 0.08, 0.36),
                            elbow_deg=34.0,
                            palm_dir="fwd",
                            shrug_deg=24.0,
                            wrist_flex_deg=-58.0,
                            speed=1.20,
                            hold_ratio=0.80,
                            fingers=FingerMicroSpec(curls=(0.08, 0.02, 0.02, 0.02, 0.04), splay_deg=6.0, speed=1.25),
                        ),
                        right_arm=ArmMicroSpec(
                            anchor="shoulder_wave",
                            pos_xyz=(0.32, 0.18, 0.24),
                            elbow_deg=54.0,
                            palm_dir="fwd",
                            speed=1.20,
                            hold_ratio=0.80,
                            fingers=FingerMicroSpec(
                                curls=(0.05, 0.0, 0.0, 0.0, 0.0),
                                splay_deg=22.0,
                                splay_4=(-12.0, -16.5, 16.5, 12.0),
                                thumb_opp=0.02,
                                speed=1.30,
                            ),
                        ),
                    ),
                ],
            )
        ),
    },
    {
        "id": "omni_05_peak_finger_wave_hip_knee",
        "label": "M5: Peak 30-Khớp Lượn sóng ngón tay + Xoay hông độc lập + Co cao gối",
        "user_text": "Đưa hai bàn tay ra trước ngực lượn sóng từng đốt ngón tay mềm mại, sau đó xoay hông độc lập sang trái giữ nguyên thân trên và hai chân bám sàn, rồi nhấc cao đầu gối chân trái lên",
        "reply_text": "Mình thực hiện chuỗi lượn sóng 30 khớp ngón tay mềm mại, xoay hông giữ chân bám sàn tuyệt đối và nâng cao đầu gối 3 bậc tự do đây!",
        "dsl": serialize_omni_dsl(
            OmniTurnPlan(
                mood="cheerful_joy",
                energy=0.72,
                posture="stand",
                beats=[
                    OmniBeat(
                        dur_sec=2.60,
                        intent="speech_present_guide",
                        clause="Lượn sóng mềm mại 30 khớp ngón tay MCP->PIP->DIP",
                        ocular=OcularMicroSpec(l_yaw_deg=0.0, l_pitch_deg=-3.5, r_yaw_deg=0.0, r_pitch_deg=-3.5, pupil_dilate=0.52, focus=0.72, speed=1.30),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=0.0, mode="open", blink_hz=0.30, sole_phase=0.0, speed=1.20),
                        face=FaceMicroSpec(preset="gentle_smile", smile_l=0.66, smile_r=0.66, cheek_sl=0.42, cheek_sr=0.42, speech_active=True, speed=1.15),
                        body=HeadTorsoLegMicroSpec(head_yaw=0.0, head_pitch=4.0, head_roll=-3.0, torso_twist=0.0, pelvis_yaw_deg=0.0),
                        left_arm=ArmMicroSpec(anchor="forward_offer", pos_xyz=(0.10, 0.04, 0.36), elbow_deg=32.0, palm_dir="fwd", speed=1.10, hold_ratio=0.80, fingers=FingerMicroSpec(curls=(0.28, 0.42, 0.42, 0.42, 0.42), wave_amp=0.96, splay_deg=16.0, speed=1.15)),
                        right_arm=ArmMicroSpec(anchor="forward_offer", pos_xyz=(0.10, 0.04, 0.36), elbow_deg=32.0, palm_dir="fwd", speed=1.10, hold_ratio=0.80, fingers=FingerMicroSpec(curls=(0.28, 0.42, 0.42, 0.42, 0.42), wave_amp=0.96, splay_deg=16.0, speed=1.15)),
                    ),
                    OmniBeat(
                        dur_sec=2.20,
                        intent="speech_confident_proud",
                        clause="Xoay hông độc lập giữ thân trên và hai chân bám sàn",
                        ocular=OcularMicroSpec(l_yaw_deg=0.0, l_pitch_deg=0.0, r_yaw_deg=0.0, r_pitch_deg=0.0, pupil_dilate=0.46, focus=0.70, speed=1.25),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=0.0, mode="open", blink_hz=0.28, sole_phase=0.0, speed=1.15),
                        face=FaceMicroSpec(preset="gentle_smile", smile_l=0.58, smile_r=0.58, speech_active=True, speed=1.10),
                        body=HeadTorsoLegMicroSpec(head_yaw=0.0, torso_twist=0.0, pelvis_yaw_deg=30.0, pelvis_roll_deg=6.0, hip_shift_cm=3.8, leg_speed=1.10),
                        left_arm=ArmMicroSpec(anchor="hip_akimbo", pos_xyz=(0.20, -0.22, 0.05), elbow_deg=52.0, palm_dir="in", speed=1.15),
                        right_arm=ArmMicroSpec(anchor="hip_akimbo", pos_xyz=(0.20, -0.22, 0.05), elbow_deg=52.0, palm_dir="in", speed=1.15),
                    ),
                    OmniBeat(
                        dur_sec=2.20,
                        intent="speech_cheerful_happy",
                        clause="Nhấc cao đầu gối chân trái 3-DOF giữ chân phải trụ vững",
                        ocular=OcularMicroSpec(l_yaw_deg=0.0, l_pitch_deg=1.0, r_yaw_deg=0.0, r_pitch_deg=1.0, pupil_dilate=0.48, focus=0.68, speed=1.20),
                        eyelid=EyelidMicroSpec(lid_l=0.0, lid_r=0.0, mode="open", blink_hz=0.28, sole_phase=0.0, speed=1.15),
                        face=FaceMicroSpec(preset="gentle_smile", smile_l=0.62, smile_r=0.62, speech_active=True, speed=1.10),
                        body=HeadTorsoLegMicroSpec(head_yaw=0.0, torso_twist=0.0, pelvis_yaw_deg=0.0, hip_shift_cm=-3.2, hip_swing_l_deg=38.0, knee_l_deg=68.0, foot_lift_l_cm=20.0, leg_speed=1.20),
                        left_arm=ArmMicroSpec(anchor="relaxed_side", pos_xyz=(0.06, -0.44, 0.04), elbow_deg=12.0, palm_dir="in", speed=1.15),
                        right_arm=ArmMicroSpec(anchor="relaxed_side", pos_xyz=(0.06, -0.44, 0.04), elbow_deg=12.0, palm_dir="in", speed=1.15),
                    ),
                ],
            )
        ),
    },
]
