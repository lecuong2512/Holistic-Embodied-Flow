"""True Simultaneous End-to-End Co-Trainer: Teacher LLM (`Qwen/Qwen3.8-27B`) + `LatentBioIKBridge` + `HolisticFlowDiT 381D`."""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hef.director_slm.closed_loop_teacher_trainer import (
    _encode_supervised_batch,
    evaluate_ce_loss_and_ppl,
    evaluate_closed_loop_teacher_with_flow,
    evaluate_dpo_preference_stats,
)
from hef.director_slm.dsl_grammar import compile_hef_plan_to_sem_cond_30hz, parse_hef_dsl
from hef.director_slm.teacher_distill import load_hf_causal_lm_4bit_or_bf16
from hef.director_slm.train_director_lora import (
    compute_kinematic_dpo_loss,
    compute_masked_sequence_logprobs,
    inject_lora_adapters,
)
from hef.eval.metrics_suite import (
    evaluate_motion_face_realism_gates,
    format_standard_telemetry_line,
)
from hef.models.fk_and_losses import BatchedCanonicalFK52, compute_holistic_geometric_losses
from hef.models.holistic_flow_dit import (
    HolisticFlowDiT,
    HolisticFlowTwoStepOnnxWrapper,
    sample_rectified_flow_ode,
    smooth_temporal_prior_noise,
)
from hef.models.train_flow import evaluate_variant_on_split, query_live_hardware_telemetry
from hef.schema import HEF_32_INTENTS, HOLISTIC_DIM, SEM_COND_DIM


class LatentBioIKBridge(nn.Module):
    """
    Differentiable Temporal Cross-Modal Bridge `B_phi`:
    Projects pooled Teacher LLM hidden states `H_llm [B, D_llm]` into continuous `30 Hz`
    Bio-IK conditioning trajectories `S_hat [B, 32, 32]`, allowing 52-bone FK & 61D facial
    gradients from `HolisticFlowDiT` to backpropagate directly into the Teacher LLM LoRA weights!
    """

    def __init__(self, llm_hidden_dim: int, future_len: int = 32, sem_dim: int = SEM_COND_DIM, d_mid: int = 512) -> None:
        super().__init__()
        self.future_len = future_len
        self.sem_dim = sem_dim
        self.in_norm = nn.LayerNorm(llm_hidden_dim)
        self.proj_in = nn.Linear(llm_hidden_dim, d_mid)
        self.time_queries = nn.Parameter(torch.randn(1, future_len, d_mid) * 0.02)
        self.temp_conv = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(d_mid, d_mid, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(d_mid, sem_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def forward(self, pooled_llm_h: torch.Tensor) -> torch.Tensor:
        # pooled_llm_h: [B, D_llm] -> [B, 32, 32]
        h = self.proj_in(self.in_norm(pooled_llm_h.float()))  # [B, d_mid]
        ht = h.unsqueeze(1) + self.time_queries               # [B, 32, d_mid]
        out = self.temp_conv(ht.transpose(1, 2)).transpose(1, 2)
        return torch.tanh(out) * 1.15


def build_paired_dialogue_mocap_indices(
    director_records: list[dict[str, Any]],
    shard_tensors: dict[str, torch.Tensor],
) -> np.ndarray:
    """Pairs each conversational turn with an intent/mood-compatible real 381D mocap window on the SAME split."""
    intent_ids = shard_tensors["intent_id"].cpu().numpy()
    by_intent: dict[int, list[int]] = {}
    for idx, iid in enumerate(intent_ids):
        by_intent.setdefault(int(iid), []).append(idx)
    all_idx = list(range(len(intent_ids)))

    mood_to_pref = {
        "calm_attentive": ["speech_calm_reassure", "listening_backchannel_nod", "listening_idle_calm"],
        "anxious_overwhelmed": ["speech_warm_empathetic", "speech_calm_reassure", "speech_natural_explain"],
        "thoughtful_explain": ["speech_natural_explain", "speech_pensive_thinking", "speech_present_guide"],
        "shy_affectionate": ["gesture_tuck_hair", "speech_shy_bashful", "speech_warm_empathetic"],
        "warm_empathetic": ["gesture_heart_pose", "speech_warm_empathetic", "gesture_clasp_chest"],
        "playful_tease": ["speech_playful_tease", "speech_cheerful_happy", "gesture_peace_sign"],
        "cheerful_joy": ["gesture_wave_hello", "speech_cheerful_happy", "gesture_heart_pose"],
        "confident_proud": ["speech_confident_proud", "speech_present_guide", "speech_cheerful_happy"],
    }

    paired: list[int] = []
    for r_i, rec in enumerate(director_records):
        prefs = mood_to_pref.get(rec.get("expected_mood", ""), ["speech_natural_explain"])
        chosen_pool: list[int] = []
        for p_name in prefs:
            if p_name in HEF_32_INTENTS:
                cand = by_intent.get(HEF_32_INTENTS.index(p_name), [])
                if cand:
                    chosen_pool = cand
                    break
        if not chosen_pool:
            chosen_pool = all_idx
        paired.append(chosen_pool[r_i % len(chosen_pool)])
    return np.asarray(paired, dtype=np.int64)


def extract_masked_plan_hidden(last_hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Pools final-layer LLM hidden states strictly over the generated plan tokens (`labels != -100`)."""
    mask = (labels != -100).unsqueeze(-1).to(last_hidden.dtype)  # [B, L, 1]
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (last_hidden * mask).sum(dim=1) / denom


def run_fast_flow_foundation_epochs(
    flow_model: HolisticFlowDiT,
    train_ds: dict[str, torch.Tensor],
    val_ds: dict[str, torch.Tensor],
    fk: BatchedCanonicalFK52,
    device: torch.device,
    epochs: int = 90,
    distill_epochs: int = 16,
    batch_size: int = 512,
    lr: float = 4.5e-4,
) -> dict[str, float]:
    """
    Fast GPU-resident `batch_size=512` foundation pass (~55s on A100!) so `HolisticFlowDiT` has
    sharp 52-bone FK + 61D facial dynamics before coupling end-to-end with `Qwen/Qwen3.8-27B`.
    """
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    flow_model.fit_normalizer(train_ds["holistic"])
    ds_hol = train_ds["holistic"].to(device)
    ds_aud = train_ds["audio_cond"].to(device)
    ds_sem = train_ds["sem_cond"].to(device)
    ds_pm = train_ds["palm_mask"].to(device)
    ds_id = train_ds["intent_id"].to(device)
    n_tr = ds_hol.shape[0]

    with torch.no_grad():
        gt_fk = fk(ds_hol[:, 16:, :312].float())

    opt = torch.optim.AdamW(flow_model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

    for ep in range(1, epochs + 1):
        flow_model.train()
        perm = torch.randperm(n_tr, device=device)
        tot_l = 0.0
        steps = 0
        for s in range(0, n_tr, batch_size):
            b = perm[s : s + batch_size]
            xp, xg = ds_hol[b, :16, :], ds_hol[b, 16:, :]
            aud, sem, pm, iid = ds_aud[b], ds_sem[b], ds_pm[b], ds_id[b]
            fkt = {k: v[b] for k, v in gt_fk.items()}

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                B = xg.shape[0]
                past_n = flow_model.normalize_state(xp[:, -1:, :]).expand(B, 32, HOLISTIC_DIM)
                xg_n = flow_model.normalize_state(xg)
                z0 = 0.72 * past_n + 0.28 * smooth_temporal_prior_noise(torch.randn_like(xg_n))
                tau = torch.rand(B, device=device, dtype=torch.float32)
                tau_e = tau.view(B, 1, 1)
                x_tau = (1.0 - tau_e) * z0 + tau_e * xg_n
                vp = flow_model(x_tau, tau, xp, aud, sem, iid)
                l_flow = F.mse_loss(vp.float(), (xg_n - z0).float())
                x1_hat = flow_model.denormalize_state(x_tau.float() + (1.0 - tau_e) * vp.float())
                gd = compute_holistic_geometric_losses(x1_hat, xg.float(), pm.float(), fk, precomputed_fk_targ=fkt)
                loss = l_flow + (0.35 + 0.65 * tau).mean() * gd["total_geom"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow_model.parameters(), 1.0)
            opt.step()
            tot_l += float(loss.item())
            steps += 1
        sched.step()
        if ep in (1, epochs // 2, epochs):
            vm = evaluate_variant_on_split(flow_model, "holistic_flow_dit", val_ds, fk, device, ode_steps=4, post_filter="c2_sdf", batch_size=128)
            hw = query_live_hardware_telemetry()
            print(f"[FLOW WARMUP Ep {ep:03d}/{epochs}] Loss={tot_l/max(1,steps):.4f} | {format_standard_telemetry_line(vm)} | VRAM={hw['vram_smi_used_mib']:.0f}MiB ({hw['gpu_temp_c']}C)", flush=True)

    # 2-Step Consistency Distillation (`batch_size=512` -> ~18s on A100!)
    teacher_f = copy.deepcopy(flow_model).eval()
    for p in teacher_f.parameters():
        p.requires_grad_(False)
    d_opt = torch.optim.AdamW(flow_model.parameters(), lr=lr * 0.35, weight_decay=1e-5)
    for dep in range(1, distill_epochs + 1):
        flow_model.train()
        perm = torch.randperm(n_tr, device=device)
        dl_sum, d_st = 0.0, 0
        for s in range(0, n_tr, batch_size):
            b = perm[s : s + batch_size]
            xp, xg = ds_hol[b, :16, :], ds_hol[b, 16:, :]
            aud, sem, pm, iid = ds_aud[b], ds_sem[b], ds_pm[b], ds_id[b]
            fkt = {k: v[b] for k, v in gt_fk.items()}
            z0 = torch.randn_like(xg)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                xt8 = sample_rectified_flow_ode(teacher_f, xp, aud, sem, iid, steps=8, z_init=z0)
            d_opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                xs2 = sample_rectified_flow_ode(flow_model, xp, aud, sem, iid, steps=2, z_init=z0)
                ld = F.smooth_l1_loss(xs2.float(), xt8.float(), beta=0.03)
                gd = compute_holistic_geometric_losses(xs2.float(), xg.float(), pm.float(), fk, precomputed_fk_targ=fkt)
                lt = ld + 0.55 * gd["total_geom"]
            lt.backward()
            torch.nn.utils.clip_grad_norm_(flow_model.parameters(), 1.0)
            d_opt.step()
            dl_sum += float(lt.item())
            d_st += 1
        if dep in (distill_epochs // 2, distill_epochs):
            vm = evaluate_variant_on_split(flow_model, "holistic_flow_dit", val_ds, fk, device, ode_steps=2, post_filter="c2_sdf", batch_size=128)
            print(f"[FLOW 2-STEP DISTILL Ep {dep:02d}/{distill_epochs}] Loss={dl_sum/max(1,d_st):.4f} | {format_standard_telemetry_line(vm)}", flush=True)
    del teacher_f
    gc.collect()
    torch.cuda.empty_cache()
    return evaluate_variant_on_split(flow_model, "holistic_flow_dit", val_ds, fk, device, ode_steps=2, post_filter="c2_sdf", batch_size=128)


def run_simultaneous_joint_epoch(
    llm: nn.Module,
    tok: Any,
    bridge: LatentBioIKBridge,
    flow_model: HolisticFlowDiT,
    fk: BatchedCanonicalFK52,
    train_recs: list[dict[str, Any]],
    paired_mocap_idx: np.ndarray,
    train_ds: dict[str, torch.Tensor],
    opt_joint: torch.optim.Optimizer,
    device: torch.device,
    epoch_idx: int,
    batch_size: int = 8,
    grad_accum: int = 2,
) -> dict[str, float]:
    """
    Runs ONE SIMULTANEOUS END-TO-END CO-TRAINING EPOCH:
    Forward & backward through `Qwen/Qwen3.8-27B` QLoRA + `LatentBioIKBridge` + `HolisticFlowDiT 381D`
    + `52-Bone Differentiable FK` + `61D Face Kinematics` in a SINGLE unified `.backward()` step!
    """
    llm.train()
    bridge.train()
    flow_model.train()

    rng = np.random.default_rng(2026 + epoch_idx)
    perm = rng.permutation(len(train_recs))

    ce_list, br_list, fl_list, fk_list = [], [], [], []
    opt_joint.zero_grad(set_to_none=True)
    step_cnt = 0

    # Attach single-tensor final-norm hook to avoid allocating all 64 layers of hidden_states in VRAM!
    norm_mod = None
    for cand_path in ("model.language_model.norm", "language_model.norm", "model.norm"):
        cur_m: Any = llm
        for part in cand_path.split("."):
            cur_m = getattr(cur_m, part, None)
            if cur_m is None:
                break
        if cur_m is not None:
            norm_mod = cur_m
            break

    captured_h: dict[str, torch.Tensor] = {}
    hook_handle = None
    if norm_mod is not None:
        def _capture_final_norm(_m: Any, _inp: Any, out_t: Any) -> None:
            captured_h["last"] = out_t[0] if isinstance(out_t, tuple) else out_t
        hook_handle = norm_mod.register_forward_hook(_capture_final_norm)

    try:
        for s in range(0, len(perm), batch_size):
            idxs = perm[s : s + batch_size]
            batch_recs = [train_recs[int(i)] for i in idxs]
            m_idxs = torch.from_numpy(paired_mocap_idx[idxs]).long()

            inp, attn, lbl = _encode_supervised_batch(
                tok, [r["prompt"] for r in batch_recs], [r["chosen_dsl"] for r in batch_recs], device
            )
            hol = train_ds["holistic"][m_idxs].to(device)
            aud = train_ds["audio_cond"][m_idxs].to(device)
            sem_mocap = train_ds["sem_cond"][m_idxs].to(device)
            dsl_sems = []
            for r in batch_recs:
                sc = compile_hef_plan_to_sem_cond_30hz(parse_hef_dsl(r["chosen_dsl"]), fps=30)
                sc32 = np.pad(sc, ((0, max(0, 32 - sc.shape[0])), (0, 0)), mode="edge")[:32]
                dsl_sems.append(sc32)
            sem_dsl = torch.from_numpy(np.stack(dsl_sems, axis=0)).to(device=device, dtype=sem_mocap.dtype)
            sem_gt = 0.50 * sem_mocap + 0.50 * sem_dsl
            pmask = train_ds["palm_mask"][m_idxs].to(device)
            iid = train_ds["intent_id"][m_idxs].to(device)
            xp, xg = hol[:, :16, :], hol[:, 16:, :]

            captured_h.clear()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if hook_handle is not None:
                    out = llm(input_ids=inp, attention_mask=attn, use_cache=False)
                    last_h = captured_h["last"]
                else:
                    out = llm(input_ids=inp, attention_mask=attn, output_hidden_states=True, use_cache=False)
                    last_h = out.hidden_states[-1]
                logits = out.logits

                shift_logits = logits[:, :-1, :].contiguous()
                shift_lbl = lbl[:, 1:].contiguous()
                loss_ce = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_lbl.view(-1),
                    ignore_index=-100,
                )

                # Differentiable Latent Bio-IK Conditioning from LLM hidden states!
                pooled_h = extract_masked_plan_hidden(last_h, lbl)
                sem_hat = bridge(pooled_h)  # [B, 32, 32]
                loss_bridge = F.smooth_l1_loss(sem_hat.float(), sem_gt.float(), beta=0.04)

                # Simultaneous 2-Step Coupled HolisticFlowDiT + 52-Bone FK + 61D Face Kinematics!
                sem_joint = 0.50 * sem_gt + 0.50 * sem_hat.to(sem_gt.dtype)
                z0 = torch.randn_like(xg) * 0.25
                x_pred_381 = sample_rectified_flow_ode(flow_model, xp, aud, sem_joint, iid, steps=2, z_init=z0)
                g_dict = compute_holistic_geometric_losses(x_pred_381.float(), xg.float(), pmask.float(), fk, enable_geom=True)
                loss_motion_face = g_dict["total_geom"]

                loss_total = loss_ce + 1.5 * loss_bridge + 0.35 * loss_motion_face

            (loss_total / grad_accum).backward()
            ce_list.append(float(loss_ce.item()))
            br_list.append(float(loss_bridge.item()))
            fl_list.append(float(loss_motion_face.item()))
            fk_list.append(float(g_dict["fk_pos"].item()))
            step_cnt += 1

            if step_cnt % grad_accum == 0 or (s + batch_size) >= len(perm):
                all_trainable = [p for g in opt_joint.param_groups for p in g["params"] if p.grad is not None]
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt_joint.step()
                opt_joint.zero_grad(set_to_none=True)
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        captured_h.clear()

    return {
        "train_llm_ce": round(float(np.mean(ce_list)), 4),
        "train_bridge_l1": round(float(np.mean(br_list)), 4),
        "train_holistic_geom": round(float(np.mean(fl_list)), 4),
        "train_fk_m": round(float(np.mean(fk_list)), 4),
    }
