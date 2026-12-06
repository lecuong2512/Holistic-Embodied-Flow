"""Tests for Per-Avatar Surface SDF, C2 + Bimodal Eyelid Post-Filter, AUROC Metrics, and Flow Trainer."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from hef.eval.metrics_suite import compute_full_hef_evaluation_metrics
from hef.models.fk_and_losses import BatchedCanonicalFK52
from hef.models.train_flow import export_holistic_flow_2step_onnx, train_hef_variant
from hef.retarget.avatar_sdf_and_ik import (
    OPEN_VRM_PROFILES,
    apply_hef_post_filter,
    evaluate_surface_sdf_penetration,
)
from hef.schema import (
    ARKIT_INDEX_MAP,
    BODY_DIM,
    EYE_CLOSURE_INDICES,
    HOLISTIC_DIM,
    ROT6D_DIM,
    intrinsic_xyz_rad_to_rot6d,
)


def test_c2_sdf_post_filter_eliminates_half_closed_eyes_and_reduces_skirt_penetration():
    fk = BatchedCanonicalFK52()
    T = 40
    eul = torch.zeros(T, 52, 3)
    # Bend arms sharply inward so hands penetrate the wide skirt / hip shell!
    eul[:, 7, 2] = -1.32
    eul[:, 8, 1] = 0.35
    eul[:, 11, 2] = 1.32
    eul[:, 12, 1] = -0.35
    # Add high-frequency jitter
    eul[:, 8, 2] += torch.tensor([0.12 if t % 2 == 0 else -0.12 for t in range(T)])

    r6 = intrinsic_xyz_rad_to_rot6d(eul).reshape(T, ROT6D_DIM).numpy()
    seq = np.zeros((T, HOLISTIC_DIM), dtype=np.float32)
    seq[:, :ROT6D_DIM] = r6
    seq[:, ROT6D_DIM + 4 : BODY_DIM] = 2.0  # planted stance

    # Inject uncanny static half-closed smile eyes (`0.48`) + one crisp 3-frame natural blink at t=20!
    seq[:, BODY_DIM + ARKIT_INDEX_MAP["mouthSmileLeft"]] = 0.72
    seq[:, BODY_DIM + ARKIT_INDEX_MAP["mouthSmileRight"]] = 0.72
    seq[:, BODY_DIM + ARKIT_INDEX_MAP["eyeHappyArchLeft"]] = 0.48
    seq[:, BODY_DIM + ARKIT_INDEX_MAP["eyeHappyArchRight"]] = 0.48
    seq[19:22, BODY_DIM + ARKIT_INDEX_MAP["eyeBlinkLeft"]] = [0.40, 0.96, 0.40]
    seq[19:22, BODY_DIM + ARKIT_INDEX_MAP["eyeBlinkRight"]] = [0.40, 0.96, 0.40]

    env = OPEN_VRM_PROFILES["OpenVRM_LayeredSkirt_168"]
    raw_seq = apply_hef_post_filter(seq, fk=fk, envelope=env, mode="raw")
    clean_seq = apply_hef_post_filter(seq, fk=fk, envelope=env, mode="c2_sdf")

    with torch.no_grad():
        raw_pos = fk(torch.from_numpy(raw_seq[:, :ROT6D_DIM]))["positions"].numpy()
        clean_pos = fk(torch.from_numpy(clean_seq[:, :ROT6D_DIM]))["positions"].numpy()

    raw_sdf = evaluate_surface_sdf_penetration(raw_pos, env)
    clean_sdf = evaluate_surface_sdf_penetration(clean_pos, env)
    assert clean_sdf["penetration_rate_pct"] <= raw_sdf["penetration_rate_pct"]

    # Static half-closed `eyeHappyArch` (`0.48`) MUST be snapped cleanly to `0.0`!
    assert np.allclose(clean_seq[:, BODY_DIM + ARKIT_INDEX_MAP["eyeHappyArchLeft"]], 0.0)
    assert np.allclose(clean_seq[:, BODY_DIM + ARKIT_INDEX_MAP["eyeHappyArchRight"]], 0.0)
    # While fast natural blink apex at t=20 MUST be preserved (`>= 0.90`)!
    assert clean_seq[20, BODY_DIM + ARKIT_INDEX_MAP["eyeBlinkLeft"]] >= 0.90
    # And Duchenne open-eye cheekSquint received redirected warmth!
    assert clean_seq[10, BODY_DIM + ARKIT_INDEX_MAP["cheekSquintLeft"]] > 0.15


def test_auroc_and_physical_metrics_suite_and_mini_flow_onnx_export(tmp_path: Path):
    rng = np.random.default_rng(2026)
    N = 8
    eul = torch.from_numpy(rng.normal(0.0, 0.08, size=(N, 48, 52, 3)).astype(np.float32))
    r6 = intrinsic_xyz_rad_to_rot6d(eul).reshape(N, 48, ROT6D_DIM)
    hol = torch.zeros(N, 48, HOLISTIC_DIM, dtype=torch.float32)
    hol[:, :, :ROT6D_DIM] = r6
    hol[:, :, ROT6D_DIM + 4 : BODY_DIM] = 1.0
    hol[:, :, BODY_DIM + ARKIT_INDEX_MAP["jawOpen"]] = 0.35
    hol[:4, :, BODY_DIM + ARKIT_INDEX_MAP["jawOpen"]] = 0.0  # half listening silent

    aud = torch.zeros(N, 32, 32, dtype=torch.float32)
    aud[4:, :, 0] = 0.65
    aud[:4, :, 7] = 1.0  # silent flag
    sem = torch.zeros(N, 32, 32, dtype=torch.float32)
    pmask = torch.ones(N, 32, 2, dtype=torch.float32)
    iid = torch.randint(0, 10, (N,), dtype=torch.long)

    tensors = {"holistic": hol, "audio_cond": aud, "sem_cond": sem, "palm_mask": pmask, "intent_id": iid}

    res = train_hef_variant(
        variant_name="smoke_a0",
        train_tensors=tensors,
        val_tensors=tensors,
        save_dir=tmp_path / "ckpts",
        arch="holistic_flow_dit",
        coupled=True,
        geom_loss=True,
        d_model=64,
        depth=2,
        n_heads=4,
        epochs=2,
        distill_epochs=1,
        batch_size=4,
        eval_every=2,
    )
    val_m = res["history"][-1]["val_metrics"]
    for auroc_key in (
        "Composite_HEF_AUROC",
        "PoseFidelity_PCK5cm",
        "PalmInward_AUROC",
        "FootContact_AUROC",
        "CleanEye_AUROC",
        "LipSync_AUROC",
        "NonPenetration_Score",
    ):
        assert 0.0 <= val_m[auroc_key] <= 1.0

    import importlib.util
    from hef.models.holistic_flow_dit import HolisticFlowTwoStepOnnxWrapper

    wrapper = HolisticFlowTwoStepOnnxWrapper(res["model"].cpu().eval())
    with torch.no_grad():
        out_2s = wrapper(
            torch.randn(2, 32, HOLISTIC_DIM),
            hol[:2, :16, :],
            aud[:2],
            sem[:2],
            iid[:2],
        )
    assert out_2s.shape == (2, 32, HOLISTIC_DIM)

    if importlib.util.find_spec("onnx") is not None:
        onnx_info = export_holistic_flow_2step_onnx(res["model"], tmp_path / "hef_smoke.onnx")
        assert Path(onnx_info["onnx_path"]).exists()
        assert onnx_info["size_mb"] > 0.05
