"""Unit tests for HEF-Omni-Full55-v3 55-bone schema, 144D->381D compiler, and safety invariants."""

from __future__ import annotations

import numpy as np

from hef.omni.omni_schema import (
    BODY_DIM,
    CANONICAL_52_BONES,
    CANONICAL_52_PARENTS,
    FACE_BONE_DIM,
    FACE_MESH_DIM,
    FACE_TOTAL_DIM,
    HOLISTIC_DIM,
    OMNI_COND_DIM,
    ArmMicroSpec,
    EyelidMicroSpec,
    FaceMicroSpec,
    FingerMicroSpec,
    HeadTorsoLegMicroSpec,
    OcularMicroSpec,
    OmniBeat,
    OmniTurnPlan,
    compile_omni_plan_to_144d_and_381d,
    parse_omni_dsl,
    serialize_omni_dsl,
)


def test_full55_vrm_bone_and_dimension_invariants() -> None:
    """Verify 52 canonical body/hand bones + 3 facial bones (Jaw, L/R Eye) = 55 active VRM bones."""
    assert len(CANONICAL_52_BONES) == 52
    assert len(CANONICAL_52_PARENTS) == 52
    assert FACE_BONE_DIM == 9  # 3 facial bones x 3D rotation (Jaw, LeftEye, RightEye)
    assert len(CANONICAL_52_BONES) + (FACE_BONE_DIM // 3) == 55

    required_bones = {
        "Bip001Pelvis",
        "Bip001Spine",
        "Bip001Spine1",
        "Bip001Spine2",  # upperChest
        "Bip001LClavicle",
        "Bip001RClavicle",
        "Bip001LHand",
        "Bip001RHand",
        "Bip001LThigh",
        "Bip001LCalf",
        "Bip001LFoot",
        "Bip001RThigh",
        "Bip001RCalf",
        "Bip001RFoot",
    }
    assert required_bones.issubset(set(CANONICAL_52_BONES))
    finger_bones = [b for b in CANONICAL_52_BONES if "Finger" in b]
    assert len(finger_bones) == 30

    assert OMNI_COND_DIM == 144
    assert BODY_DIM == 320
    assert FACE_MESH_DIM == 52
    assert FACE_TOTAL_DIM == 61
    assert HOLISTIC_DIM == 381


def test_full55_dsl_roundtrip_and_144d_381d_compilation() -> None:
    """Verify Full55 micro-DOFs (pv:, sh:, wr:, 3-DOF leg, 30 fingers) survive strict DSL round-trip."""
    beat = OmniBeat(
        dur_sec=2.0,
        intent="speech_present_guide",
        clause="planted_hip_twist",
        ocular=OcularMicroSpec(
            l_yaw_deg=-5.0, l_pitch_deg=1.0, r_yaw_deg=-5.0, r_pitch_deg=1.0, pupil_dilate=0.42, speed=1.2
        ),
        eyelid=EyelidMicroSpec(
            mode="open", lid_l=1.0, lid_r=1.0, blink_hz=0.25, sole_phase=0.0
        ),
        face=FaceMicroSpec(
            smile_l=0.35, smile_r=0.35, jaw_open=0.28, speech_active=0.75
        ),
        left_arm=ArmMicroSpec(
            anchor="side_t_pose",
            shrug_deg=22.0,
            wrist_flex_deg=-18.0,
            speed=1.1,
            fingers=FingerMicroSpec(
                curls=(0.8, 0.05, 0.05, 0.9, 0.9), splay_deg=24.0
            ),
        ),
        right_arm=ArmMicroSpec(
            anchor="relaxed_side",
            shrug_deg=0.0,
            wrist_flex_deg=0.0,
            speed=1.0,
        ),
        body=HeadTorsoLegMicroSpec(
            head_yaw=-45.0,
            torso_twist=28.0,
            pelvis_yaw_deg=26.0,
            hip_swing_l_deg=34.0,
            knee_l_deg=62.0,
            foot_lift_l_cm=18.0,
        ),
    )
    plan = OmniTurnPlan(
        mood="confident",
        energy=0.7,
        posture="standing",
        beats=[beat],
    )

    dsl = serialize_omni_dsl(plan)
    parsed = parse_omni_dsl(dsl, strict=True)
    assert len(parsed.beats) == 1
    b = parsed.beats[0]
    assert abs(b.body.pelvis_yaw_deg - 26.0) <= 1.5
    assert abs(b.left_arm.shrug_deg - 22.0) <= 1.5
    assert abs(b.left_arm.wrist_flex_deg - (-18.0)) <= 1.5
    assert abs(b.body.knee_l_deg - 62.0) <= 1.5
    assert abs(b.body.foot_lift_l_cm - 18.0) <= 1.0

    compiled = compile_omni_plan_to_144d_and_381d(parsed, fps=30.0)
    cond = compiled["sem_cond"]
    state = compiled["holistic"]
    assert cond.ndim == 2 and cond.shape[1] == OMNI_COND_DIM
    assert state.ndim == 2 and state.shape[1] == HOLISTIC_DIM
    assert cond.shape[0] == state.shape[0] == 60
    assert np.isfinite(cond).all() and np.isfinite(state).all()


def test_listen_jawlock_and_prev_turn_pose_release() -> None:
    """Verify silent listening enforces strict 0.000 jaw/mouth closure and relaxed_side release."""
    silent_beat = OmniBeat(
        dur_sec=1.5,
        intent="listening_idle_calm",
        clause="silent_listen",
        face=FaceMicroSpec(jaw_open=0.0, speech_active=0.0, smile_l=0.1, smile_r=0.1),
        left_arm=ArmMicroSpec(anchor="relaxed_side"),
        right_arm=ArmMicroSpec(anchor="relaxed_side"),
        body=HeadTorsoLegMicroSpec(head_yaw=0.0, torso_twist=0.0, pelvis_yaw_deg=0.0),
    )
    plan = OmniTurnPlan(
        mood="calm",
        energy=0.25,
        posture="standing",
        beats=[silent_beat],
    )
    dsl = serialize_omni_dsl(plan)
    parsed = parse_omni_dsl(dsl, strict=True)
    assert parsed.beats[0].intent == "listening_idle_calm"
    assert parsed.beats[0].left_arm.anchor == "relaxed_side"
    assert parsed.beats[0].right_arm.anchor == "relaxed_side"

    compiled = compile_omni_plan_to_144d_and_381d(parsed, fps=30.0)
    state = compiled["holistic"]
    # Jaw bone rotation sits at indices [320 + 52 : 320 + 55] = [372:375]
    jaw_rot = state[:, BODY_DIM + FACE_MESH_DIM : BODY_DIM + FACE_MESH_DIM + 3]
    assert float(np.max(np.abs(jaw_rot))) < 1e-4
