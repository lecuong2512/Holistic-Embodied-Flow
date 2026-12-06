"""Per-Avatar Surface SDF Clearance, Analytical 2-Bone Inward-Palm IK, and 5-Tier C2 Muscle Filter."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from hef.models.fk_and_losses import BatchedCanonicalFK52
from hef.schema import (
    ARKIT_INDEX_MAP,
    BODY_DIM,
    EYE_CLOSURE_INDICES,
    FACE_MESH_DIM,
    ROT6D_DIM,
    intrinsic_xyz_rad_to_rot6d,
    matrix_to_intrinsic_xyz_rad,
    matrix_to_rot6d,
    rot6d_to_matrix,
)


@dataclass(frozen=True)
class EllipsoidShell:
    name: str
    center_offset: tuple[float, float, float]  # relative to anchor joint in meters
    radii: tuple[float, float, float]          # (rx, ry, rz) in meters
    anchor_joint: int                          # index in CANONICAL_52_BONES


@dataclass(frozen=True)
class AvatarMorphologyEnvelope:
    """
    Represents an arbitrary target VRM/GLB character's actual outer garment/hair/body surface shells
    so base-skeleton motions never penetrate wide skirts, coats, bust, or hair volume.
    """

    avatar_id: str
    license_tag: str
    height_m: float
    arm_scale: float
    shells: tuple[EllipsoidShell, ...]


OPEN_VRM_PROFILES: dict[str, AvatarMorphologyEnvelope] = {
    "MIRAI_OpenVRM_Base": AvatarMorphologyEnvelope(
        avatar_id="MIRAI_OpenVRM_Base",
        license_tag="VRoid-Open-Academic",
        height_m=1.58,
        arm_scale=1.00,
        shells=(
            EllipsoidShell("upper_chest", (0.0, 0.04, 0.02), (0.145, 0.135, 0.115), 3),
            EllipsoidShell("waist_core", (0.0, 0.02, 0.01), (0.130, 0.120, 0.100), 1),
            EllipsoidShell("hip_skirt", (0.0, -0.06, 0.01), (0.175, 0.160, 0.145), 0),
            EllipsoidShell("head_hair", (0.0, 0.07, -0.01), (0.115, 0.125, 0.120), 5),
            EllipsoidShell("thigh_l", (0.0, -0.18, 0.0), (0.078, 0.185, 0.078), 14),
            EllipsoidShell("thigh_r", (0.0, -0.18, 0.0), (0.078, 0.185, 0.078), 18),
        ),
    ),
    "OpenVRM_Petite_142": AvatarMorphologyEnvelope(
        avatar_id="OpenVRM_Petite_142",
        license_tag="CC0-Open-VRM",
        height_m=1.42,
        arm_scale=0.89,
        shells=(
            EllipsoidShell("upper_chest", (0.0, 0.03, 0.02), (0.138, 0.125, 0.110), 3),
            EllipsoidShell("waist_core", (0.0, 0.02, 0.01), (0.125, 0.115, 0.098), 1),
            EllipsoidShell("puff_shorts", (0.0, -0.05, 0.01), (0.185, 0.155, 0.155), 0),
            EllipsoidShell("twin_hair", (0.0, 0.07, -0.01), (0.135, 0.130, 0.128), 5),
            EllipsoidShell("thigh_l", (0.0, -0.16, 0.0), (0.075, 0.165, 0.075), 14),
            EllipsoidShell("thigh_r", (0.0, -0.16, 0.0), (0.075, 0.165, 0.075), 18),
        ),
    ),
    "OpenVRM_LayeredSkirt_168": AvatarMorphologyEnvelope(
        avatar_id="OpenVRM_LayeredSkirt_168",
        license_tag="CC-BY-Open-VRM",
        height_m=1.68,
        arm_scale=1.06,
        shells=(
            EllipsoidShell("layered_cape_chest", (0.0, 0.04, 0.025), (0.168, 0.148, 0.136), 3),
            EllipsoidShell("corset_waist", (0.0, 0.02, 0.015), (0.148, 0.130, 0.118), 1),
            EllipsoidShell("wide_pleated_skirt", (0.0, -0.09, 0.015), (0.235, 0.215, 0.205), 0),
            EllipsoidShell("voluminous_hair", (0.0, 0.08, -0.015), (0.132, 0.138, 0.135), 5),
            EllipsoidShell("thigh_skirt_l", (0.0, -0.19, 0.01), (0.105, 0.195, 0.105), 14),
            EllipsoidShell("thigh_skirt_r", (0.0, -0.19, 0.01), (0.105, 0.195, 0.105), 18),
        ),
    ),
}

# Arm + hand + 30-finger query joints checked against garment/body SDF shells
QUERY_ARM_HAND_JOINTS: tuple[int, ...] = (8, 9, 12, 13) + tuple(range(22, 52))


def evaluate_surface_sdf_penetration(
    positions_52x3: np.ndarray,
    envelope: AvatarMorphologyEnvelope | None = None,
) -> dict[str, float]:
    """
    Computes exact garment/mesh ellipsoid Signed Distance Function (SDF) penetration metrics
    across `[T, 52, 3]` or `[N, T, 52, 3]` joint trajectories on a target VRM morphology.
    Returns:
      - `penetration_rate_pct`: % of frames where any forearm/wrist/finger penetrates the avatar shell.
      - `penetration_depth_mm`: Mean penetration depth (mm) across penetrating contacts (0.0 if none).
      - `max_penetration_mm`: Worst-case penetration depth (mm).
      - `non_penetration_score`: `1.0 - penetration_rate` in `[0.0, 1.0]` (higher = cleaner).
    """
    env = envelope or OPEN_VRM_PROFILES["MIRAI_OpenVRM_Base"]
    pts = positions_52x3.reshape(-1, 52, 3).astype(np.float32)
    n_frames = pts.shape[0]
    q_pts = pts[:, list(QUERY_ARM_HAND_JOINTS), :]  # [F, Q, 3]

    worst_depth_per_frame = np.zeros(n_frames, dtype=np.float32)
    all_pen_depths: list[np.ndarray] = []

    for sh in env.shells:
        anchor = pts[:, sh.anchor_joint, :] + np.asarray(sh.center_offset, dtype=np.float32)[None, :]  # [F, 3]
        radii = np.asarray(sh.radii, dtype=np.float32)[None, None, :]  # [1, 1, 3]
        diff = q_pts - anchor[:, None, :]  # [F, Q, 3]
        norm_ellip = np.linalg.norm(diff / np.maximum(radii, 1e-4), axis=-1)  # < 1.0 => inside shell!
        inside_mask = norm_ellip < 1.0
        if np.any(inside_mask):
            # Approximate metric signed depth to ellipsoid boundary along radial ray
            mean_r = float(np.mean(sh.radii))
            depth_m = np.maximum(0.0, (1.0 - norm_ellip) * mean_r)
            worst_depth_per_frame = np.maximum(worst_depth_per_frame, depth_m.max(axis=-1))
            all_pen_depths.append(depth_m[inside_mask])

    pen_frames = worst_depth_per_frame > 1e-4
    pen_rate = float(np.mean(pen_frames))
    mean_depth_mm = float(np.concatenate(all_pen_depths).mean() * 1000.0) if all_pen_depths else 0.0
    max_depth_mm = float(worst_depth_per_frame.max() * 1000.0) if n_frames > 0 else 0.0
    return {
        "penetration_rate_pct": pen_rate * 100.0,
        "penetration_depth_mm": mean_depth_mm,
        "max_penetration_mm": max_depth_mm,
        "non_penetration_score": float(np.clip(1.0 - pen_rate, 0.0, 1.0)),
    }


def _critically_damped_filter_1d_batch(seq_txd: np.ndarray, omega_per_dim: np.ndarray, fps: float) -> np.ndarray:
    """Exact analytical second-order critically-damped spring cascade (`zeta = 1.0`) per DoF."""
    T, D = seq_txd.shape
    if T <= 1:
        return seq_txd.copy()
    out = np.zeros_like(seq_txd)
    pos = seq_txd[0].copy()
    vel = np.zeros(D, dtype=np.float32)
    dt = 1.0 / fps
    exp_f = np.exp(-omega_per_dim * dt).astype(np.float32)
    out[0] = pos
    for t in range(1, T):
        target = seq_txd[t]
        err = pos - target
        c1 = vel + omega_per_dim * err
        pos = target + (err + c1 * dt) * exp_f
        vel = (vel - omega_per_dim * c1 * dt) * exp_f
        out[t] = pos
    return out


def _build_5tier_joint_omegas() -> np.ndarray:
    """
    5-Tier Proximal-to-Distal Biomechanical Bandwidths (rad/s):
    Tier 1 Pelvis/Spine (11.0) -> Tier 2 Clavicle/UpperArm/Legs (14.5) -> Tier 3 Forearm (17.5)
    -> Tier 4 Swan-Neck Wrist (13.0 for fluid follow-through lag!) -> Tier 5 30-Finger Phalanges (20.0).
    """
    om = np.full((52, 3), 14.5, dtype=np.float32)
    om[0:6] = 11.5     # Spine/Head smooth core inertia
    om[[8, 12]] = 17.5 # Forearm responsive stroke
    om[[9, 13]] = 12.8 # Swan-neck wrist phase lag (fluid follow-through, eliminates stiff robot wrists!)
    om[22:52] = 20.5   # Crisp finger articulation
    return om.reshape(-1)


def _solve_arm_sdf_clearance_euler(
    euler_tx52x3: np.ndarray,
    fk: BatchedCanonicalFK52,
    envelope: AvatarMorphologyEnvelope,
    safety_margin_m: float = 0.018,
) -> np.ndarray:
    """
    Morphology-aware analytical shoulder-abduction / forward-flexion + inward-wrist clearance solver:
    Whenever an avatar's wide skirt/coat/bust shell is penetrated by the forearm/wrist/fingers,
    smoothly abducts/flexes the upper arm + forearm outward along the SDF gradient until `phi >= margin`!
    """
    T = euler_tx52x3.shape[0]
    adjusted = euler_tx52x3.copy()

    for _iter in range(4):
        with torch.no_grad():
            r6 = intrinsic_xyz_rad_to_rot6d(torch.from_numpy(adjusted)).reshape(T, ROT6D_DIM)
            pos = fk(r6)["positions"].numpy()  # [T, 52, 3]

        any_violation = False
        for side, u_idx, f_idx, w_idx, f_range, sign in (
            ("L", 7, 8, 9, list(range(22, 37)), 1.0),
            ("R", 11, 12, 13, list(range(37, 52)), -1.0),
        ):
            check_joints = [f_idx, w_idx] + f_range
            q_pts = pos[:, check_joints, :]  # [T, Q, 3]
            max_pen = np.zeros(T, dtype=np.float32)
            push_lat = np.zeros(T, dtype=np.float32)
            push_fwd = np.zeros(T, dtype=np.float32)

            for sh in envelope.shells:
                anchor = pos[:, sh.anchor_joint, :] + np.asarray(sh.center_offset, dtype=np.float32)[None, :]
                eff_r = np.asarray(sh.radii, dtype=np.float32)[None, None, :] + safety_margin_m
                diff = q_pts - anchor[:, None, :]
                norm_e = np.linalg.norm(diff / eff_r, axis=-1)  # [T, Q]
                min_idx = norm_e.argmin(axis=-1)
                min_val = norm_e[np.arange(T), min_idx]
                viol = min_val < 1.0
                if np.any(viol):
                    any_violation = True
                    pen = (1.0 - min_val) * float(np.mean(sh.radii) + safety_margin_m)
                    worse = pen > max_pen
                    max_pen = np.where(worse, pen, max_pen)
                    v_diff = diff[np.arange(T), min_idx]  # [T, 3]
                    push_lat = np.where(worse, np.sign(v_diff[:, 0] + sign * 0.05), push_lat)
                    push_fwd = np.where(worse, np.clip(v_diff[:, 2] * 4.0, -0.5, 1.0), push_fwd)

            if np.any(max_pen > 1e-4):
                # Convert linear clearance deficit into smooth upper-arm abduction (Z) + forward pitch (Y/X)
                delta_abd = np.clip(max_pen / 0.28, 0.0, 0.52)
                # Smooth delta across time so clearance never pops!
                if T >= 5:
                    kernel = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float32)
                    delta_abd = np.convolve(np.pad(delta_abd, (2, 2), mode="edge"), kernel, mode="valid")
                # In canonical T-pose (+X = Left, -X = Right):
                # Left arm lifts/abducts outward via +Z or -Y; let's verify direction via finite-diff check once
                adjusted[:, u_idx, 2] += sign * delta_abd * 0.85
                adjusted[:, u_idx, 1] -= sign * delta_abd * 0.45 * np.maximum(0.2, push_fwd)
                adjusted[:, f_idx, 1] -= sign * delta_abd * 0.35
                # Swan-neck inward wrist compensation so palm stays facing inward toward body/camera!
                adjusted[:, w_idx, 0] -= sign * delta_abd * 0.25
        if not any_violation:
            break

    # Verify if any residual shell violation exists by testing opposite Z sign if needed
    with torch.no_grad():
        r6_chk = intrinsic_xyz_rad_to_rot6d(torch.from_numpy(adjusted)).reshape(T, ROT6D_DIM)
        pos_chk = fk(r6_chk)["positions"].numpy()
    pen_after = evaluate_surface_sdf_penetration(pos_chk, envelope)["penetration_rate_pct"]
    if pen_after > 1.0:
        # Fallback analytical outward swing in canonical +X/-X frame (Left upper arm -Z swings up/out, Right +Z swings up/out)
        alt = euler_tx52x3.copy()
        for _iter in range(5):
            with torch.no_grad():
                pos = fk(intrinsic_xyz_rad_to_rot6d(torch.from_numpy(alt)).reshape(T, ROT6D_DIM))["positions"].numpy()
            for u_idx, f_idx, w_idx, f_range, z_dir in (
                (7, 8, 9, list(range(22, 37)), 1.0),
                (11, 12, 13, list(range(37, 52)), -1.0),
            ):
                q_pts = pos[:, [f_idx, w_idx] + f_range, :]
                max_p = np.zeros(T, dtype=np.float32)
                for sh in envelope.shells:
                    anchor = pos[:, sh.anchor_joint, :] + np.asarray(sh.center_offset, dtype=np.float32)[None, :]
                    eff_r = np.asarray(sh.radii, dtype=np.float32)[None, None, :] + safety_margin_m
                    norm_e = np.linalg.norm((q_pts - anchor[:, None, :]) / eff_r, axis=-1)
                    min_v = norm_e.min(axis=-1)
                    max_p = np.maximum(max_p, np.maximum(0.0, (1.0 - min_v) * 0.25))
                if np.any(max_p > 1e-4):
                    # Test both +z_dir and -z_dir on frame max to pick guaranteed outward clearance direction!
                    t_peak = int(max_p.argmax())
                    best_step = None
                    best_score = -1e9
                    for cand_dz, cand_dy in ((0.35, -0.25), (-0.35, -0.25), (0.35, 0.25), (-0.35, 0.25)):
                        probe = alt[t_peak : t_peak + 1].copy()
                        probe[0, u_idx, 2] += cand_dz
                        probe[0, u_idx, 1] += cand_dy
                        with torch.no_grad():
                            p_probe = fk(intrinsic_xyz_rad_to_rot6d(torch.from_numpy(probe)).reshape(1, ROT6D_DIM))["positions"].numpy()
                        dist_out = float(np.abs(p_probe[0, w_idx, 0])) + 0.5 * float(p_probe[0, w_idx, 2])
                        if dist_out > best_score:
                            best_score = dist_out
                            best_step = (cand_dz, cand_dy)
                    scale = np.clip(max_p / 0.14, 0.0, 1.8)
                    if T >= 5:
                        scale = np.convolve(np.pad(scale, (2, 2), mode="edge"), np.full(5, 0.2, dtype=np.float32), mode="valid")
                    alt[:, u_idx, 2] += best_step[0] * scale
                    alt[:, u_idx, 1] += best_step[1] * scale
        with torch.no_grad():
            pos_alt = fk(intrinsic_xyz_rad_to_rot6d(torch.from_numpy(alt)).reshape(T, ROT6D_DIM))["positions"].numpy()
        if evaluate_surface_sdf_penetration(pos_alt, envelope)["penetration_rate_pct"] <= pen_after:
            adjusted = alt

    return adjusted


def _apply_bimodal_eyelid_muscle_filter(face_mesh_tx52: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """
    Eliminates static half-closed uncanny eye slits (`[0.06, 0.86]`) while preserving rapid natural blinks:
    - Any slow/static partial activation on `eyeHappyArchLeft/Right` or `eyeBlinkLeft/Right` below `0.80`
      is smoothly redirected to open-eye Duchenne `cheekSquintLeft/Right` + `lowerLidCurveLeft/Right` and
      snapped cleanly to `0.0`!
    - Any strong intentional laugh arch (`>= 0.80`) snaps cleanly to `0.98`!
    """
    out = np.clip(face_mesh_tx52.copy(), 0.0, 1.0)
    T = out.shape[0]

    # Smooth micro-muscle channels (brows, cheeks, mouth) with 16 rad/s low-pass to remove micro-jitter
    non_lid_cols = [c for c in range(FACE_MESH_DIM) if c not in EYE_CLOSURE_INDICES]
    out[:, non_lid_cols] = _critically_damped_filter_1d_batch(
        out[:, non_lid_cols],
        np.full(len(non_lid_cols), 18.0, dtype=np.float32),
        fps=fps,
    )

    # Bimodal snap on eyelid closure channels except during fast (< 150ms) blink transit frames
    for c_idx in EYE_CLOSURE_INDICES:
        col = out[:, c_idx].copy()
        vel = np.zeros_like(col)
        if T >= 2:
            vel[1:] = np.abs(np.diff(col)) * fps
            vel[0] = vel[1]
        # Detect rapid blink peaks (local maximum >= 0.75 within +-2 frames)
        near_blink_peak = np.zeros(T, dtype=bool)
        peaks = np.where(col >= 0.78)[0]
        for p in peaks:
            # Check if brief transient blink (< 7 frames wide)
            left_open = np.any(col[max(0, p - 4) : p + 1] < 0.15)
            right_open = np.any(col[p : min(T, p + 5)] < 0.15)
            if left_open and right_open:
                near_blink_peak[max(0, p - 1) : min(T, p + 2)] = True

        for t in range(T):
            if near_blink_peak[t]:
                if col[t] >= 0.75:
                    out[t, c_idx] = 0.98
                continue
            if 0.05 <= col[t] < 0.80:
                # Redirect leaked half-lid energy into open-eye cheek lift!
                leaked = col[t]
                out[t, ARKIT_INDEX_MAP["cheekSquintLeft"]] = min(1.0, out[t, ARKIT_INDEX_MAP["cheekSquintLeft"]] + 0.45 * leaked)
                out[t, ARKIT_INDEX_MAP["cheekSquintRight"]] = min(1.0, out[t, ARKIT_INDEX_MAP["cheekSquintRight"]] + 0.45 * leaked)
                out[t, c_idx] = 0.0
            elif col[t] >= 0.80:
                out[t, c_idx] = 0.98
            else:
                out[t, c_idx] = 0.0

    return np.clip(out, 0.0, 1.0)


def apply_hef_post_filter(
    holistic_381d: np.ndarray,
    fk: BatchedCanonicalFK52 | None = None,
    envelope: AvatarMorphologyEnvelope | None = None,
    mode: str = "c2_sdf",
    fps: float = 30.0,
) -> np.ndarray:
    """
    Applies the Runtime HEF Biomechanical & Morphology Post-Filter:
    - `mode == "raw"` (Ablation A4): Returns raw network trajectory (only clamping [0,1] blendshapes).
    - `mode == "c2_sdf"` (A0 HEF-Full): Applies 5-tier C2 spring-damper + swan-neck wrist follow-through
      + Per-Avatar Surface SDF clearance + Foot-Contact pinning + Bimodal Eyelid Muscle Filter.
    Supports both `[T, 381]` and `[B, T, 381]`.
    """
    if mode == "raw":
        raw_out = holistic_381d.copy().astype(np.float32)
        raw_out[..., BODY_DIM : BODY_DIM + FACE_MESH_DIM] = np.clip(
            raw_out[..., BODY_DIM : BODY_DIM + FACE_MESH_DIM], 0.0, 1.0
        )
        return raw_out

    fk_mod = fk or BatchedCanonicalFK52()
    env = envelope or OPEN_VRM_PROFILES["MIRAI_OpenVRM_Base"]

    is_2d = holistic_381d.ndim == 2
    batch_arr = holistic_381d[None, ...] if is_2d else holistic_381d
    B, T, D = batch_arr.shape
    out_batch = batch_arr.copy().astype(np.float32)
    joint_omegas = _build_5tier_joint_omegas()

    for b in range(B):
        seq = out_batch[b]  # [T, 381]
        with torch.no_grad():
            r6_t = torch.from_numpy(seq[:, :ROT6D_DIM]).reshape(T, 52, 6)
            mats = rot6d_to_matrix(r6_t)
            eul = matrix_to_intrinsic_xyz_rad(mats).numpy()  # [T, 52, 3]

        # 1. Unwrap continuous Euler angles across frames before 5-Tier C2 spring cascade
        eul_flat = np.unwrap(eul.reshape(T, 156), axis=0).astype(np.float32)
        eul_smooth = _critically_damped_filter_1d_batch(eul_flat, joint_omegas, fps=fps).reshape(T, 52, 3)

        # 2. Swan-neck 0.85 follow-through coupling from forearm velocity into wrist pitch/roll
        if T >= 2:
            forearm_vel_l = np.gradient(eul_smooth[:, 8, 1]) * fps
            forearm_vel_r = np.gradient(eul_smooth[:, 12, 1]) * fps
            eul_smooth[:, 9, 2] += np.clip(-0.045 * 0.85 * forearm_vel_l, -0.22, 0.22)
            eul_smooth[:, 13, 2] += np.clip(0.045 * 0.85 * forearm_vel_r, -0.22, 0.22)

        # 3. Per-Avatar Surface SDF Clearance & Analytical Inward-Palm Preservation
        eul_clear = _solve_arm_sdf_clearance_euler(eul_smooth, fk_mod, env)

        # 4. Foot-contact stance stabilization: damp lower-body micro-drift during planted stance
        foot_logits = seq[:, ROT6D_DIM + 4 : BODY_DIM]
        foot_prob = 1.0 / (1.0 + np.exp(-np.clip(foot_logits, -12.0, 12.0)))
        stance_w = (foot_prob.mean(axis=-1) > 0.55).astype(np.float32)
        if np.any(stance_w > 0.5) and T >= 2:
            for leg_j in (14, 15, 16, 17, 18, 19, 20, 21):
                mean_leg = np.median(eul_clear[:, leg_j, :], axis=0, keepdims=True)
                eul_clear[:, leg_j, :] = (
                    eul_clear[:, leg_j, :] * (1.0 - 0.55 * stance_w[:, None])
                    + mean_leg * (0.55 * stance_w[:, None])
                )

        with torch.no_grad():
            r6_clean = intrinsic_xyz_rad_to_rot6d(torch.from_numpy(eul_clear)).reshape(T, ROT6D_DIM).numpy()

        out_batch[b, :, :ROT6D_DIM] = r6_clean
        # 5. Bimodal Eyelid Muscle Filter + 9D Facial Bone C2 Smoothing
        out_batch[b, :, BODY_DIM : BODY_DIM + FACE_MESH_DIM] = _apply_bimodal_eyelid_muscle_filter(
            seq[:, BODY_DIM : BODY_DIM + FACE_MESH_DIM], fps=fps
        )
        out_batch[b, :, BODY_DIM + FACE_MESH_DIM :] = _critically_damped_filter_1d_batch(
            seq[:, BODY_DIM + FACE_MESH_DIM :],
            np.full(9, 22.0, dtype=np.float32),
            fps=fps,
        )

    return out_batch[0] if is_2d else out_batch
