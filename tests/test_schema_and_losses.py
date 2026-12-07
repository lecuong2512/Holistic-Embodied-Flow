import torch
from hef.schema import (
    ARKIT_52_CHANNELS,
    BODY_DIM,
    CANONICAL_52_BONES,
    EYE_CLOSURE_INDICES,
    FACE_BONE_DIM,
    FACE_MESH_DIM,
    FACIAL_9D_BONE_CHANNELS,
    HOLISTIC_DIM,
    intrinsic_xyz_rad_to_matrix,
    matrix_to_intrinsic_xyz_rad,
    matrix_to_rot6d,
    rot6d_to_matrix,
)
from hef.models.fk_and_losses import (
    BatchedCanonicalFK52,
    bilateral_arm_hand_collision_loss,
    bimodal_eyelid_barrier_loss,
    compute_holistic_geometric_losses,
)


def test_holistic_381d_dimensions_and_channel_disjointness():
    assert BODY_DIM == 320
    assert FACE_MESH_DIM == 52
    assert FACE_BONE_DIM == 9
    assert HOLISTIC_DIM == 381
    assert len(CANONICAL_52_BONES) == 52
    assert len(ARKIT_52_CHANNELS) == 52
    assert len(FACIAL_9D_BONE_CHANNELS) == 9
    assert len(set(CANONICAL_52_BONES)) == 52
    assert len(set(ARKIT_52_CHANNELS)) == 52


def test_so3_rot6d_and_euler_roundtrip():
    angles = torch.tensor([[0.25, -0.4, 0.3], [-0.15, 0.35, -0.5]], dtype=torch.float32)
    mat = intrinsic_xyz_rad_to_matrix(angles)
    r6 = matrix_to_rot6d(mat)
    mat_rec = rot6d_to_matrix(r6)
    ang_rec = matrix_to_intrinsic_xyz_rad(mat_rec)
    assert torch.allclose(mat, mat_rec, atol=1e-5)
    assert torch.allclose(angles, ang_rec, atol=1e-4)


def test_bimodal_eyelid_loss_penalizes_static_half_closed_eyes_not_fast_blinks():
    static_half = torch.zeros(2, 16, 52)
    for idx in EYE_CLOSURE_INDICES:
        static_half[:, :, idx] = 0.55

    clean_open = torch.full((2, 16, 52), 0.02)
    clean_closed = torch.zeros(2, 16, 52)
    for idx in EYE_CLOSURE_INDICES:
        clean_closed[:, :, idx] = 0.98

    fast_blink = torch.zeros(2, 16, 52)
    blink_curve = torch.tensor([0.0, 0.0, 0.48, 0.98, 0.48, 0.0] + [0.0] * 10)
    for idx in EYE_CLOSURE_INDICES:
        fast_blink[:, :, idx] = blink_curve

    loss_half = bimodal_eyelid_barrier_loss(static_half, fps=30.0)
    loss_open = bimodal_eyelid_barrier_loss(clean_open, fps=30.0)
    loss_closed = bimodal_eyelid_barrier_loss(clean_closed, fps=30.0)
    loss_blink = bimodal_eyelid_barrier_loss(fast_blink, fps=30.0)

    assert loss_half.item() > 0.50
    assert loss_open.item() < 0.02
    assert loss_closed.item() < 0.02
    assert loss_blink.item() < loss_half.item() * 0.15


def test_fk52_and_holistic_losses_differentiable_and_ablation_toggle():
    fk = BatchedCanonicalFK52()
    pred = torch.randn(2, 12, HOLISTIC_DIM, requires_grad=True)
    targ = torch.randn(2, 12, HOLISTIC_DIM)
    mask = torch.ones(2, 12, 2)
    losses_full = compute_holistic_geometric_losses(pred, targ, mask, fk, enable_geom=True)
    losses_full["total_geom"].backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert losses_full["fk_pos"].item() > 0.0

    losses_ablation = compute_holistic_geometric_losses(pred.detach(), targ, mask, fk, enable_geom=False)
    assert losses_ablation["fk_pos"].item() == 0.0
    assert losses_ablation["palm_normal"].item() == 0.0
    assert losses_ablation["eyelid_bimodal"].item() == 0.0
    assert losses_ablation["hand_collision"].item() == 0.0


def test_bilateral_arm_hand_collision_loss_repels_intersecting_palms():
    pts_sep = torch.zeros(1, 4, 52, 3)
    pts_sep[:, :, [8, 9, 25, 27, 28, 30, 34, 36], 0] = 0.18
    pts_sep[:, :, [12, 13, 40, 42, 43, 45, 49, 51], 0] = -0.18
    loss_sep = bilateral_arm_hand_collision_loss(pts_sep, min_dist_m=0.062)
    assert loss_sep.item() == 0.0

    pts_coll = pts_sep.clone().requires_grad_(True)
    with torch.no_grad():
        pts_coll[:, :, 28, :] = torch.tensor([0.002, 1.15, 0.22])
        pts_coll[:, :, 43, :] = torch.tensor([-0.002, 1.15, 0.22])
    loss_coll = bilateral_arm_hand_collision_loss(pts_coll, min_dist_m=0.062)
    loss_coll.backward()
    assert loss_coll.item() > 0.05
    assert pts_coll.grad is not None and torch.isfinite(pts_coll.grad).all()
