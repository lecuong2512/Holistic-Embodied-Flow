import numpy as np
import torch
import torch.nn as nn

from hef.director_slm.dsl_grammar import (
    HefBeatDirective,
    HefTurnPlan,
    compile_hef_plan_to_sem_cond_30hz,
    parse_hef_dsl,
    serialize_hef_dsl,
    validate_hef_plan_kinematics,
)
from hef.director_slm.sft_dpo_dataset import (
    build_kinematic_dpo_pair,
    build_split_aligned_director_corpus,
)
from hef.director_slm.train_director_lora import (
    compute_kinematic_dpo_loss,
    inject_lora_adapters,
)


def test_hef_dsl_roundtrip_and_30hz_sem_conditioning():
    plan = HefTurnPlan(
        mood="shy_affectionate",
        energy=0.74,
        beats=[
            HefBeatDirective(
                speaker="ai",
                dur_sec=2.2,
                l_zone="temple_hair_tuck",
                l_palm="inward_body",
                r_zone="hip_akimbo",
                r_palm="inward_body",
                valence=0.62,
                arousal=0.58,
                lid_mode="open_sparkle",
                gaze_yaw_deg=-4.0,
                gaze_pitch_deg=2.0,
                intent="gesture_tuck_hair",
            )
        ],
    )
    dsl = serialize_hef_dsl(plan)
    parsed = parse_hef_dsl(dsl)
    ok, errs = validate_hef_plan_kinematics(parsed)
    assert ok and not errs
    assert parsed.beats[0].l_palm == "inward_body"
    assert parsed.beats[0].lid_mode == "open_sparkle"

    sem_30hz = compile_hef_plan_to_sem_cond_30hz(parsed, fps=30)
    assert sem_30hz.shape == (66, 32)
    assert np.isfinite(sem_30hz).all()

    colliding_plan = HefTurnPlan(
        mood="cheerful_joy",
        energy=0.80,
        beats=[
            HefBeatDirective(
                speaker="ai",
                dur_sec=2.0,
                l_zone="chest_heart",
                l_palm="inward_body",
                r_zone="chest_heart",
                r_palm="inward_body",
                lid_mode="open_sparkle",
            )
        ],
    )
    ok_coll, errs_coll = validate_hef_plan_kinematics(colliding_plan, check_restraint=False)
    assert ok_coll is False
    assert "beat_0_bilateral_centerline_hand_collision" in errs_coll


def test_kinematic_dpo_pair_and_zero_prompt_overlap_across_splits():
    chosen, rejected = build_kinematic_dpo_pair(
        user_text="Hôm nay trông cậu dễ thương lắm luôn đó!",
        reply_text="Ơ kìa... làm tớ ngại chết đi được!",
    )
    ok_c, _ = validate_hef_plan_kinematics(parse_hef_dsl(chosen))
    ok_r, errs_r = validate_hef_plan_kinematics(parse_hef_dsl(rejected))
    assert ok_c is True
    assert ok_r is False and len(errs_r) >= 1

    splits = build_split_aligned_director_corpus(
        seed=2026,
        samples_per_split={"Train": 40, "Val": 12, "InDomain_Test": 12, "OOD_Test": 12},
    )
    train_prompts = {x["prompt"] for x in splits["Train"]}
    val_prompts = {x["prompt"] for x in splits["Val"]}
    test_prompts = {x["prompt"] for x in splits["InDomain_Test"]}
    ood_cats = {x["category"] for x in splits["OOD_Test"]}
    train_cats = {x["category"] for x in splits["Train"]}

    assert train_prompts.isdisjoint(val_prompts)
    assert train_prompts.isdisjoint(test_prompts)
    assert ood_cats.isdisjoint(train_cats)


def test_lora_injection_and_dpo_loss_gradients():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 32)
            self.v_proj = nn.Linear(32, 32)

        def forward(self, x):
            return self.q_proj(x) + self.v_proj(x)

    m = TinyBlock()
    params = inject_lora_adapters(m, r=4, lora_alpha=8)
    assert len(params) == 4
    x = torch.randn(2, 5, 32)
    out = m(x)
    loss, acc = compute_kinematic_dpo_loss(
        out.mean(dim=(1, 2)),
        out.mean(dim=(1, 2)) - 0.5,
        torch.zeros(2),
        torch.zeros(2),
    )
    loss.backward()
    assert acc.item() == 1.0
    assert any(p.grad is not None for p in params)
