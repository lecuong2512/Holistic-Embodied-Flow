"""Differentiable 52-Bone Forward Kinematics, Inward Palm Loss, and Bimodal Eyelid Barrier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hef.schema import (
    BODY_DIM,
    CANONICAL_52_PARENTS,
    EYE_CLOSURE_INDICES,
    FACE_MESH_DIM,
    ROT6D_DIM,
    rot6d_to_matrix,
)


def _build_default_canonical_offsets() -> torch.Tensor:
    """Metric 1.58m canonical neutral humanoid T/A-pose bone offsets in meters [52, 3] (+X=Left, +Y=Up, +Z=Fwd)."""
    offs = torch.zeros(52, 3, dtype=torch.float32)
    offs[0] = torch.tensor([0.0, 0.86, 0.0])       # Pelvis height
    offs[1] = torch.tensor([0.0, 0.09, 0.0])       # Spine
    offs[2] = torch.tensor([0.0, 0.11, 0.0])       # Spine1
    offs[3] = torch.tensor([0.0, 0.11, 0.0])       # Spine2
    offs[4] = torch.tensor([0.0, 0.09, 0.0])       # Neck
    offs[5] = torch.tensor([0.0, 0.08, 0.01])      # Head
    offs[6] = torch.tensor([0.055, 0.07, 0.0])     # LClavicle
    offs[7] = torch.tensor([0.105, 0.0, 0.0])      # LUpperArm
    offs[8] = torch.tensor([0.235, 0.0, 0.0])      # LForearm
    offs[9] = torch.tensor([0.215, 0.0, 0.0])      # LHand
    offs[10] = torch.tensor([-0.055, 0.07, 0.0])   # RClavicle
    offs[11] = torch.tensor([-0.105, 0.0, 0.0])    # RUpperArm
    offs[12] = torch.tensor([-0.235, 0.0, 0.0])    # RForearm
    offs[13] = torch.tensor([-0.215, 0.0, 0.0])    # RHand
    offs[14] = torch.tensor([0.088, -0.04, 0.0])   # LThigh
    offs[15] = torch.tensor([0.0, -0.39, 0.0])     # LCalf
    offs[16] = torch.tensor([0.0, -0.37, 0.0])     # LFoot
    offs[17] = torch.tensor([0.0, -0.05, 0.11])    # LToe0
    offs[18] = torch.tensor([-0.088, -0.04, 0.0])  # RThigh
    offs[19] = torch.tensor([0.0, -0.39, 0.0])     # RCalf
    offs[20] = torch.tensor([0.0, -0.37, 0.0])     # RFoot
    offs[21] = torch.tensor([0.0, -0.05, 0.11])    # RToe0

    # Left fingers (indices 22..36)
    offs[22] = torch.tensor([0.028, -0.008, 0.026])
    offs[23] = torch.tensor([0.026, 0.0, 0.014])
    offs[24] = torch.tensor([0.022, 0.0, 0.010])
    for d_idx, z_off in enumerate((0.024, 0.008, -0.008, -0.024), start=1):
        base = 22 + d_idx * 3
        offs[base] = torch.tensor([0.068, 0.0, z_off])
        offs[base + 1] = torch.tensor([0.032, 0.0, 0.0])
        offs[base + 2] = torch.tensor([0.022, 0.0, 0.0])

    # Right fingers (indices 37..51)
    offs[37] = torch.tensor([-0.028, -0.008, 0.026])
    offs[38] = torch.tensor([-0.026, 0.0, 0.014])
    offs[39] = torch.tensor([-0.022, 0.0, 0.010])
    for d_idx, z_off in enumerate((0.024, 0.008, -0.008, -0.024), start=1):
        base = 37 + d_idx * 3
        offs[base] = torch.tensor([-0.068, 0.0, z_off])
        offs[base + 1] = torch.tensor([-0.032, 0.0, 0.0])
        offs[base + 2] = torch.tensor([-0.022, 0.0, 0.0])
    return offs


class BatchedCanonicalFK52(nn.Module):
    """Differentiable batched 52-bone Forward Kinematics + analytical inner palm-normal extractor."""

    def __init__(self, bone_offsets: torch.Tensor | None = None) -> None:
        super().__init__()
        offs = bone_offsets if bone_offsets is not None else _build_default_canonical_offsets()
        self.register_buffer("bone_offsets", offs.clone().float())

    def forward(
        self,
        rot6d_flat: torch.Tensor,
        root_delta_xz_y: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        orig_shape = rot6d_flat.shape[:-1]
        r6 = rot6d_flat.reshape(-1, 52, 6)
        n_batch = r6.shape[0]
        local_mats = rot6d_to_matrix(r6)  # [N, 52, 3, 3]

        world_mats: list[torch.Tensor] = []
        world_pos: list[torch.Tensor] = []

        root_shift = (
            root_delta_xz_y.reshape(n_batch, 3)
            if root_delta_xz_y is not None
            else torch.zeros(n_batch, 3, device=r6.device, dtype=r6.dtype)
        )

        for j, p_idx in enumerate(CANONICAL_52_PARENTS):
            off_j = self.bone_offsets[j].to(dtype=r6.dtype).unsqueeze(0).expand(n_batch, 3)
            if p_idx < 0:
                wj_mat = local_mats[:, j]
                wj_pos = off_j + root_shift
            else:
                wp_mat = world_mats[p_idx]
                wp_pos = world_pos[p_idx]
                wj_pos = wp_pos + torch.bmm(wp_mat, off_j.unsqueeze(-1)).squeeze(-1)
                wj_mat = torch.bmm(wp_mat, local_mats[:, j])
            world_mats.append(wj_mat)
            world_pos.append(wj_pos)

        pos_all = torch.stack(world_pos, dim=1)  # [N, 52, 3]
        # Analytical inner palm normals from Hand(9/13), Index11(25/40), Middle21(28/43), Little41(34/49)
        l_wrist, l_idx, l_mid, l_pnk = pos_all[:, 9], pos_all[:, 25], pos_all[:, 28], pos_all[:, 34]
        l_fwd = F.normalize(l_mid - l_wrist, dim=-1, eps=1e-6)
        l_lat = F.normalize(l_idx - l_pnk, dim=-1, eps=1e-6)
        l_palm_n = F.normalize(torch.cross(l_fwd, l_lat, dim=-1), dim=-1, eps=1e-6)

        r_wrist, r_idx, r_mid, r_pnk = pos_all[:, 13], pos_all[:, 40], pos_all[:, 43], pos_all[:, 49]
        r_fwd = F.normalize(r_mid - r_wrist, dim=-1, eps=1e-6)
        r_lat = F.normalize(r_idx - r_pnk, dim=-1, eps=1e-6)
        r_palm_n = F.normalize(torch.cross(r_lat, r_fwd, dim=-1), dim=-1, eps=1e-6)

        return {
            "positions": pos_all.reshape(*orig_shape, 52, 3),
            "left_palm_normal": l_palm_n.reshape(*orig_shape, 3),
            "right_palm_normal": r_palm_n.reshape(*orig_shape, 3),
        }


def bimodal_eyelid_barrier_loss(
    face_mesh_52: torch.Tensor,
    fps: float = 30.0,
    transit_vel_threshold: float = 4.5,
) -> torch.Tensor:
    """
    Penalizes lingering in the uncanny half-closed [0.08, 0.88] eyelid zone (`a * (1 - a)`),
    gated smoothly off when eyelid closure velocity `|da/dt|` exceeds `transit_vel_threshold`
    so crisp < 90ms natural blinks incur near-zero penalty!
    """
    lids = torch.clamp(face_mesh_52[..., list(EYE_CLOSURE_INDICES)], 0.0, 1.0)  # [B, T, 4]
    if lids.shape[-2] >= 2:
        vel = torch.zeros_like(lids)
        vel[..., 1:, :] = (lids[..., 1:, :] - lids[..., :-1, :]).abs() * fps
        vel[..., 0, :] = vel[..., 1, :]
        # Smooth sigmoid gate: 1.0 when static/slow, ~0.0 during rapid blink transit
        static_gate = torch.sigmoid((transit_vel_threshold - vel) * 1.8)
    else:
        static_gate = torch.ones_like(lids)
    # Peak barrier at a = 0.5 -> 4 * 0.25 = 1.0, ~0 at a = 0.0 or a = 1.0
    barrier = 4.0 * lids * (1.0 - lids)
    # Extra focus inside [0.08, 0.88] uncanny slit band
    in_uncanny_band = torch.sigmoid((lids - 0.08) * 28.0) * torch.sigmoid((0.88 - lids) * 28.0)
    return (barrier * in_uncanny_band * static_gate).mean()


L_ARM_HAND_COLL_JOINTS: tuple[int, ...] = (8, 9, 25, 27, 28, 30, 34, 36)
R_ARM_HAND_COLL_JOINTS: tuple[int, ...] = (12, 13, 40, 42, 43, 45, 49, 51)


def bilateral_arm_hand_collision_loss(
    positions_52x3: torch.Tensor,
    min_dist_m: float = 0.062,
) -> torch.Tensor:
    """
    Differentiable pairwise 3D self-collision barrier between Left forearm/wrist/fingers
    and Right forearm/wrist/fingers (`[*, 8, 3]` vs `[*, 8, 3]`), penalizing any cross-hand
    approach closer than `min_dist_m` (6.2 cm) so crossed-chest or clasped gestures never interpenetrate.
    """
    p_l = positions_52x3[..., list(L_ARM_HAND_COLL_JOINTS), :].reshape(-1, len(L_ARM_HAND_COLL_JOINTS), 3)
    p_r = positions_52x3[..., list(R_ARM_HAND_COLL_JOINTS), :].reshape(-1, len(R_ARM_HAND_COLL_JOINTS), 3)
    dists = torch.cdist(p_l, p_r, p=2.0)
    pen = F.relu(min_dist_m - dists)
    worst_per_frame = pen.amax(dim=(-2, -1))
    return (worst_per_frame.pow(2).mean() + 2.0 * pen.pow(2).mean()) * 25.0


def compute_holistic_geometric_losses(
    pred_381d: torch.Tensor,
    target_381d: torch.Tensor,
    palm_contact_mask: torch.Tensor | None,
    fk: BatchedCanonicalFK52,
    enable_geom: bool = True,
    fps: float = 30.0,
    precomputed_fk_targ: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Computes coupled Body+Face reconstruction + geometric FK, velocity/acceleration smoothness,
    inward palm-normal alignment, foot-skating penalty, and bimodal eyelid barrier losses.
    When `enable_geom=False` (Ablation A2), geometric/palm/eyelid terms are zeroed out cleanly.
    """
    pred_r6 = pred_381d[..., :ROT6D_DIM]
    targ_r6 = target_381d[..., :ROT6D_DIM]
    pred_root = pred_381d[..., ROT6D_DIM : ROT6D_DIM + 4]
    targ_root = target_381d[..., ROT6D_DIM : ROT6D_DIM + 4]
    pred_foot_prob = pred_381d[..., ROT6D_DIM + 4 : BODY_DIM]
    targ_foot = torch.clamp(target_381d[..., ROT6D_DIM + 4 : BODY_DIM], 0.0, 1.0)

    pred_face_mesh = pred_381d[..., BODY_DIM : BODY_DIM + FACE_MESH_DIM]
    targ_face_mesh = target_381d[..., BODY_DIM : BODY_DIM + FACE_MESH_DIM]
    pred_face_bones = pred_381d[..., BODY_DIM + FACE_MESH_DIM :]
    targ_face_bones = target_381d[..., BODY_DIM + FACE_MESH_DIM :]

    loss_rot6d = F.smooth_l1_loss(pred_r6, targ_r6, beta=0.04)
    pred_rpos = torch.cumsum(pred_root[..., :3], dim=-2)
    targ_rpos = torch.cumsum(targ_root[..., :3], dim=-2)
    loss_root = F.smooth_l1_loss(pred_root, targ_root, beta=0.02) + 2.5 * F.smooth_l1_loss(pred_rpos, targ_rpos, beta=0.02)
    loss_contact = F.smooth_l1_loss(pred_foot_prob, targ_foot, beta=0.04)
    # Up-weight sparse spontaneous blinks (12, 13) & lip visemes (28, 46..50) so blinks never regress to 0!
    face_w = pred_face_mesh.new_ones(FACE_MESH_DIM)
    face_w[[12, 13]] = 4.5
    face_w[[28, 46, 47, 48, 49, 50]] = 1.8
    loss_face_mesh = (F.smooth_l1_loss(pred_face_mesh, targ_face_mesh, beta=0.025, reduction="none") * face_w).mean()
    loss_face_bones = F.smooth_l1_loss(pred_face_bones, targ_face_bones, beta=0.02)

    zero = pred_381d.new_zeros(())
    if not enable_geom:
        total = loss_rot6d + 0.5 * loss_root + 0.25 * loss_contact + 1.2 * loss_face_mesh + 0.8 * loss_face_bones
        return {
            "rot6d": loss_rot6d,
            "face_mesh": loss_face_mesh,
            "face_bones": loss_face_bones,
            "fk_pos": zero,
            "vel_acc": zero,
            "palm_normal": zero,
            "foot_skate": zero,
            "eyelid_bimodal": zero,
            "hand_collision": zero,
            "total_geom": total,
        }

    fk_pred = fk(pred_r6)
    fk_targ = precomputed_fk_targ if precomputed_fk_targ is not None else fk(targ_r6)
    p_pos = fk_pred["positions"]
    t_pos = fk_targ["positions"]
    # Up-weight wrists (9,13), elbows (8,12), head (5), and 30 fingers (22..51)
    joint_weights = p_pos.new_ones(52)
    joint_weights[[5, 8, 9, 12, 13]] = 2.4
    joint_weights[22:] = 1.5
    loss_fk_rel = (((p_pos - t_pos).abs().mean(dim=-1)) * joint_weights).mean()
    loss_fk_glb = ((p_pos + pred_rpos.unsqueeze(-2)) - (t_pos + targ_rpos.unsqueeze(-2))).abs().mean()
    loss_fk = loss_fk_rel + 0.85 * loss_fk_glb

    if p_pos.shape[-3] >= 3:
        p_vel = (p_pos[..., 1:, :, :] - p_pos[..., :-1, :, :]) * fps
        t_vel = (t_pos[..., 1:, :, :] - t_pos[..., :-1, :, :]) * fps
        p_acc = (p_vel[..., 1:, :, :] - p_vel[..., :-1, :, :]) * fps
        t_acc = (t_vel[..., 1:, :, :] - t_vel[..., :-1, :, :]) * fps
        f_vel_p = (pred_face_mesh[..., 1:, :] - pred_face_mesh[..., :-1, :]) * fps
        f_vel_t = (targ_face_mesh[..., 1:, :] - targ_face_mesh[..., :-1, :]) * fps
        if p_pos.shape[-3] >= 4:
            p_jrk = (p_acc[..., 1:, [5, 7, 8, 9, 11, 12, 13], :] - p_acc[..., :-1, [5, 7, 8, 9, 11, 12, 13], :]) * fps
            t_jrk = (t_acc[..., 1:, [5, 7, 8, 9, 11, 12, 13], :] - t_acc[..., :-1, [5, 7, 8, 9, 11, 12, 13], :]) * fps
            loss_jrk = F.smooth_l1_loss(p_jrk * 0.02, t_jrk * 0.02, beta=0.15)
        else:
            loss_jrk = zero
        loss_vel_acc = (
            F.smooth_l1_loss(p_vel, t_vel, beta=0.08)
            + 0.20 * F.smooth_l1_loss(p_acc, t_acc, beta=0.25)
            + 0.35 * loss_jrk
            + 0.30 * F.smooth_l1_loss(f_vel_p, f_vel_t, beta=0.06)
        )
        # World-space foot skating penalty on Feet (16, 20) & Toes (17, 21) when ground-truth contact > 0.5
        world_foot_vel = ((p_pos[..., 1:, [16, 17, 20, 21], :] - p_pos[..., :-1, [16, 17, 20, 21], :]) + pred_root[..., 1:, None, :3]) * fps
        foot_vel_xz = world_foot_vel[..., [0, 2]].norm(dim=-1)
        contact_gt = (targ_foot[..., 1:, :] > 0.5).float()
        loss_skate = (foot_vel_xz * contact_gt).mean()
    else:
        loss_vel_acc = zero
        loss_skate = zero

    cos_l = 1.0 - (fk_pred["left_palm_normal"] * fk_targ["left_palm_normal"]).sum(dim=-1)
    cos_r = 1.0 - (fk_pred["right_palm_normal"] * fk_targ["right_palm_normal"]).sum(dim=-1)
    if palm_contact_mask is not None:
        w_l = 1.0 + 2.5 * palm_contact_mask[..., 0]
        w_r = 1.0 + 2.5 * palm_contact_mask[..., 1]
        loss_palm = 0.5 * ((cos_l * w_l).mean() + (cos_r * w_r).mean())
    else:
        loss_palm = 0.5 * (cos_l.mean() + cos_r.mean())

    loss_lid = bimodal_eyelid_barrier_loss(torch.sigmoid(pred_face_mesh * 4.0 - 2.0) if pred_face_mesh.min() < -0.2 else pred_face_mesh, fps=fps)
    loss_hand_coll = bilateral_arm_hand_collision_loss(p_pos, min_dist_m=0.062)

    total = (
        loss_rot6d
        + 0.5 * loss_root
        + 0.25 * loss_contact
        + 1.35 * loss_face_mesh
        + 0.95 * loss_face_bones
        + 2.2 * loss_fk
        + 0.45 * loss_vel_acc
        + 0.85 * loss_palm
        + 0.40 * loss_skate
        + 0.65 * loss_lid
        + 1.50 * loss_hand_coll
    )
    return {
        "rot6d": loss_rot6d,
        "face_mesh": loss_face_mesh,
        "face_bones": loss_face_bones,
        "fk_pos": loss_fk,
        "vel_acc": loss_vel_acc,
        "palm_normal": loss_palm,
        "foot_skate": loss_skate,
        "eyelid_bimodal": loss_lid,
        "hand_collision": loss_hand_coll,
        "total_geom": total,
    }
