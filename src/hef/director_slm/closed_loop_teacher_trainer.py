"""Closed-Loop Teacher LLM (`Qwen/Qwen3.8-27B`) + `HolisticFlowDiT` Co-Training & Attribution Engine."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn

from hef.director_slm.dsl_grammar import (
    HEF_32_INTENTS,
    VALID_ELBOWS,
    VALID_FACES,
    VALID_FINGERS,
    VALID_PALMS,
    VALID_ZONES,
    compile_hef_plan_to_sem_cond_30hz,
    compute_plan_restraint_ratio,
    parse_hef_dsl,
    plan_to_mirai_web_json,
    validate_hef_plan_kinematics,
)
from hef.director_slm.teacher_distill import (
    _batched_text_generate,
    extract_clean_hef_dsl,
    load_hf_causal_lm_4bit_or_bf16,
    set_lora_enabled,
)
from hef.director_slm.train_director_lora import (
    compute_kinematic_dpo_loss,
    compute_masked_sequence_logprobs,
    inject_lora_adapters,
)
from hef.eval.metrics_suite import (
    compute_full_hef_evaluation_metrics,
    evaluate_motion_face_realism_gates,
)
from hef.models.fk_and_losses import BatchedCanonicalFK52
from hef.models.train_flow import query_live_hardware_telemetry
from hef.retarget.avatar_sdf_and_ik import apply_hef_post_filter


CLOSED_LOOP_SYSTEM_PROMPT = (
    "You are an Embodied Human Behavior Controller for a 3D companion. "
    "Read the dialogue context and output compact Bio-IK clause directives with authentic human fluidity & gravity grounding "
    "(default non-gesturing arms to relaxed_side:natural_drape:inward_body hanging naturally down by the sides; "
    "use varied asymmetric single-hand gestures on focal clauses and settle back toward relaxed_side; "
    "NEVER hold both palms up_supinated like begging, NEVER repeat identical (L,R) zones on consecutive beats, "
    "NEVER collide both hands on chest_heart or chin_think simultaneously (use chest_clasp:each_other or asymmetric single-hand heart), "
    "strictly inward_body palms on self-contact, open_sparkle eyelids on smiles).\n"
    "Format:\n"
    "MOOD=<mood> ENERGY=<0.25..0.90>\n"
    "B1 SPK=ai DUR=<sec> INTENT=<intent> L=<zone>:<elbow>:<palm>:<finger>:<pulse> "
    "R=<zone>:<elbow>:<palm>:<finger>:<pulse> SHIFT=<cm> FACE=<expr>:<val>:<aro>:<brow>:<lid> "
    "GAZE=<yaw>,<pitch>,<tilt>,<nod>\n"
    f"Zones: {', '.join(VALID_ZONES)}\n"
    f"Elbows: {', '.join(VALID_ELBOWS)} | Palms: {', '.join(p for p in VALID_PALMS if p != 'outward_flipped')} | "
    f"Fingers: {', '.join(VALID_FINGERS)} | Faces: {', '.join(VALID_FACES)}"
)


def _format_chat_pair(tok: Any, user_prompt: str, target_dsl: str | None = None) -> str:
    msgs = [
        {"role": "system", "content": CLOSED_LOOP_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tok, "apply_chat_template"):
        try:
            prefix = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prefix = f"SYSTEM: {CLOSED_LOOP_SYSTEM_PROMPT}\n{user_prompt}"
    if target_dsl is None:
        return prefix
    eos = tok.eos_token or ""
    return f"{prefix}{target_dsl}{eos}"


def _encode_supervised_batch(
    tok: Any,
    prompts: list[str],
    targets: list[str],
    device: torch.device,
    max_len: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prefixes = [_format_chat_pair(tok, p, None) for p in prompts]
    fulls = [_format_chat_pair(tok, p, t) for p, t in zip(prompts, targets)]
    enc_full = tok(fulls, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    enc_pref = tok(prefixes, padding=False, truncation=True, max_length=max_len)

    input_ids = enc_full["input_ids"].to(device)
    attn_mask = enc_full["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[attn_mask == 0] = -100
    for i, pref_ids in enumerate(enc_pref["input_ids"]):
        plen = min(len(pref_ids), labels.shape[1])
        labels[i, :plen] = -100
    return input_ids, attn_mask, labels


@torch.no_grad()
def evaluate_ce_loss_and_ppl(
    model: nn.Module,
    tok: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 2,
) -> tuple[float, float]:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for s in range(0, len(records), batch_size):
        batch = records[s : s + batch_size]
        inp, attn, lbl = _encode_supervised_batch(
            tok,
            [r["prompt"] for r in batch],
            [r["chosen_dsl"] for r in batch],
            device,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(input_ids=inp, attention_mask=attn).logits
            for i in range(logits.size(0)):
                shift_lbl = lbl[i, 1:]
                n_tok = int((shift_lbl != -100).sum().item())
                if n_tok > 0:
                    loss_sum = torch.nn.functional.cross_entropy(
                        logits[i, :-1].float(),
                        shift_lbl,
                        ignore_index=-100,
                        reduction="sum",
                    )
                    total_nll += float(loss_sum.item())
                    total_toks += n_tok
            del logits
    mean_ce = total_nll / max(1, total_toks)
    ppl = math.exp(min(15.0, mean_ce))
    return mean_ce, ppl


def _rowwise_sum_logprobs(model: nn.Module, ids: torch.Tensor, attn: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=ids, attention_mask=attn).logits
    out_lps: list[torch.Tensor] = []
    for i in range(logits.size(0)):
        mask = (lbl[i, 1:] != -100).float()
        tok_nll = torch.nn.functional.cross_entropy(logits[i, :-1].float(), ids[i, 1:], reduction="none")
        out_lps.append(-(tok_nll * mask).sum())
    del logits
    return torch.stack(out_lps)


@torch.no_grad()
def evaluate_dpo_preference_stats(
    model: nn.Module,
    tok: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    beta: float = 0.12,
    batch_size: int = 2,
    ref_snapshot: dict[str, torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Computes DPO Preference Accuracy (%) & Mean Sum-LogProb Margin."""
    model.eval()
    wins = 0
    margins: list[float] = []
    for s in range(0, len(records), batch_size):
        batch = records[s : s + batch_size]
        c_ids, c_attn, c_lbl = _encode_supervised_batch(
            tok, [r["prompt"] for r in batch], [r["chosen_dsl"] for r in batch], device
        )
        r_ids, r_attn, r_lbl = _encode_supervised_batch(
            tok, [r["prompt"] for r in batch], [r["rejected_dsl"] for r in batch], device
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            set_lora_enabled(model, True)
            pi_c = _rowwise_sum_logprobs(model, c_ids, c_attn, c_lbl)
            pi_r = _rowwise_sum_logprobs(model, r_ids, r_attn, r_lbl)
            if ref_snapshot is not None:
                cur_state = {k: v.detach().clone() for k, v in model.named_parameters() if k in ref_snapshot}
                for k, v in model.named_parameters():
                    if k in ref_snapshot:
                        v.data.copy_(ref_snapshot[k])
                ref_c = _rowwise_sum_logprobs(model, c_ids, c_attn, c_lbl)
                ref_r = _rowwise_sum_logprobs(model, r_ids, r_attn, r_lbl)
                for k, v in model.named_parameters():
                    if k in cur_state:
                        v.data.copy_(cur_state[k])
                rew_diff = beta * ((pi_c - ref_c) - (pi_r - ref_r))
            else:
                rew_diff = beta * (pi_c - pi_r)
        direct_diff = pi_c - pi_r
        for d, dd in zip(rew_diff.detach().float().cpu().tolist(), direct_diff.detach().float().cpu().tolist()):
            margins.append(float(d))
            if dd > 0.0:
                wins += 1
    total = max(1, len(margins))
    return (wins * 100.0 / total), float(np.mean(margins)) if margins else 0.0


@torch.no_grad()
def evaluate_closed_loop_teacher_with_flow(
    model: nn.Module,
    tok: Any,
    flow_wrapper: nn.Module,
    eval_shard_npz: dict[str, np.ndarray],
    records: list[dict[str, Any]],
    device: torch.device,
    gen_batch_size: int = 16,
) -> dict[str, Any]:
    """
    Runs FULL CLOSED-LOOP evaluation:
    1. Generates `HefTurnPlan` strings directly from `model` on unseen prompts.
    2. Audits `SchemaPass_pct`, `AnatomyPass_pct`, `MoodMacroF1`, `SubtextTrapAcc_pct`, `NaturalRestraint_pct`.
    3. Compiles generated plans -> `sem_cond [B, 32, 32]`, feeds them into the live 2-Step `HolisticFlowDiT`
       alongside `eval_shard_npz` past motion & audio, and compares `Teacher -> Flow` vs `Oracle -> Flow`
       across all authentic CVPR/SIGGRAPH Body & Face metrics (`FGD`, `BC`, `MPJPE`, `Jerk`, `LVE`, `FDD`, `Blink/min`)!
    """
    model.eval()
    flow_wrapper.eval()
    fk = BatchedCanonicalFK52()

    t0 = time.perf_counter()
    chat_prompts = [_format_chat_pair(tok, r["prompt"], None) for r in records]
    raw_outs = _batched_text_generate(
        model,
        tok,
        chat_prompts,
        max_new_tokens=560,
        do_sample=False,
        gen_batch_size=gen_batch_size,
    )
    lat_ms_per_turn = (time.perf_counter() - t0) * 1000.0 / max(1, len(records))

    schema_ok = 0
    anatomy_ok = 0
    subtext_total = 0
    subtext_ok = 0
    y_true_mood: list[str] = []
    y_pred_mood: list[str] = []
    restraints: list[float] = []
    sem_batch_list: list[np.ndarray] = []
    intent_ids: list[int] = []
    parsed_plans: list[dict[str, Any]] = []

    for rec, raw in zip(records, raw_outs):
        clean_dsl = extract_clean_hef_dsl(raw)
        y_true_mood.append(rec["expected_mood"])
        if rec.get("subtext_trap"):
            subtext_total += 1
        try:
            plan = parse_hef_dsl(clean_dsl)
            schema_ok += 1
            y_pred_mood.append(plan.mood)
            ok_kin, errs = validate_hef_plan_kinematics(plan, check_restraint=True)
            rest = compute_plan_restraint_ratio(plan)
            restraints.append(rest)
            if ok_kin:
                anatomy_ok += 1
            if rec.get("subtext_trap") and ok_kin and plan.mood == rec["expected_mood"]:
                subtext_ok += 1

            sem_full = compile_hef_plan_to_sem_cond_30hz(plan, fps=30)
            if sem_full.shape[0] < 32:
                sem_32 = np.pad(sem_full, ((0, 32 - sem_full.shape[0]), (0, 0)), mode="edge")
            else:
                sem_32 = sem_full[:32]
            sem_batch_list.append(sem_32)
            b0_intent = plan.beats[0].intent if plan.beats else "speech_natural_explain"
            intent_ids.append(HEF_32_INTENTS.index(b0_intent) if b0_intent in HEF_32_INTENTS else 5)
            parsed_plans.append(
                {
                    "id": rec["id"],
                    "clean_dsl": clean_dsl,
                    "ok_kin": ok_kin,
                    "errors": errs,
                    "restraint": round(rest, 4),
                    "web_json": plan_to_mirai_web_json(plan),
                }
            )
        except Exception as exc:
            y_pred_mood.append("PARSE_FAIL")
            restraints.append(0.0)
            sem_batch_list.append(np.zeros((32, 32), dtype=np.float32))
            intent_ids.append(5)
            parsed_plans.append({"id": rec["id"], "clean_dsl": clean_dsl, "ok_kin": False, "errors": [str(exc)]})

    n_rec = max(1, len(records))
    labels_all = sorted(set(y_true_mood))
    macro_f1 = float(f1_score(y_true_mood, y_pred_mood, labels=labels_all, average="macro", zero_division=0))

    # Closed-Loop 3D Skeleton + 61D Face Evaluation through live 2-Step `HolisticFlowDiT`
    # Pair each generated turn plan with an intent-matched (or closest conversational) mocap window in `eval_shard_npz`
    hol_gt_all = eval_shard_npz["holistic"]
    aud_gt_all = eval_shard_npz["audio_cond"]
    sem_ora_all = eval_shard_npz["sem_cond"]
    int_ora_all = eval_shard_npz["intent_id"]
    n_eval = len(sem_batch_list)

    matched_m_idx: list[int] = []
    for k_i, want_iid in enumerate(intent_ids):
        exact = np.where(int_ora_all == want_iid)[0]
        if len(exact) > 0:
            matched_m_idx.append(int(exact[k_i % len(exact)]))
        else:
            # Prefer standing conversational speech intents (5..20) over locomotion/sit (25..28)
            conv = np.where((int_ora_all >= 5) & (int_ora_all <= 20))[0]
            pool_idx = conv if len(conv) > 0 else np.arange(len(int_ora_all))
            matched_m_idx.append(int(pool_idx[k_i % len(pool_idx)]))
    m_sel = np.asarray(matched_m_idx, dtype=np.int64)

    x_past_t = torch.from_numpy(hol_gt_all[m_sel, :16, :]).to(device)
    gt_fut = hol_gt_all[m_sel, 16:48, :]
    aud_sub = aud_gt_all[m_sel]
    aud_t = torch.from_numpy(aud_sub).to(device)
    sem_ora_t = torch.from_numpy(sem_ora_all[m_sel]).to(device)
    int_ora_t = torch.from_numpy(int_ora_all[m_sel]).to(device)
    sem_llm_t = torch.from_numpy(np.stack(sem_batch_list, axis=0)).to(device)
    int_llm_t = torch.tensor(intent_ids, dtype=torch.long, device=device)

    torch.manual_seed(2026)
    z_noise = torch.randn(n_eval, 32, 381, device=device) * 0.18

    pred_oracle_raw = flow_wrapper(z_noise, x_past_t, aud_t, sem_ora_t, int_ora_t).detach().float().cpu().numpy()
    pred_teacher_raw = flow_wrapper(z_noise, x_past_t, aud_t, sem_llm_t, int_llm_t).detach().float().cpu().numpy()
    pred_oracle = apply_hef_post_filter(pred_oracle_raw, fk=fk, mode="c2_sdf", fps=30.0)
    pred_teacher = apply_hef_post_filter(pred_teacher_raw, fk=fk, mode="c2_sdf", fps=30.0)

    m_oracle = compute_full_hef_evaluation_metrics(pred_oracle, gt_fut, audio_cond=aud_sub, fk=fk)
    m_teacher = compute_full_hef_evaluation_metrics(pred_teacher, gt_fut, audio_cond=aud_sub, fk=fk)
    gate_ora_ok, gate_ora_fail = evaluate_motion_face_realism_gates(m_oracle)
    gate_llm_ok, gate_llm_fail = evaluate_motion_face_realism_gates(m_teacher)

    ce_loss, val_ppl = evaluate_ce_loss_and_ppl(model, tok, records, device)
    dpo_acc, dpo_margin = evaluate_dpo_preference_stats(model, tok, records, device)
    mean_restraint_pct = float(np.mean(restraints) * 100.0) if restraints else 0.0

    # Strict LLM + Closed-Loop Gate Check
    llm_gate_failures: list[str] = []
    if val_ppl > 1.45:
        llm_gate_failures.append(f"Val_PPL={val_ppl:.3f} > 1.45")
    if (schema_ok * 100.0 / n_rec) < 98.0:
        llm_gate_failures.append(f"SchemaPass={schema_ok * 100.0 / n_rec:.1f}% < 98%")
    if (anatomy_ok * 100.0 / n_rec) < 96.0:
        llm_gate_failures.append(f"AnatomyRestraintPass={anatomy_ok * 100.0 / n_rec:.1f}% < 96%")
    if macro_f1 < 0.86:
        llm_gate_failures.append(f"IntentSubtext_MacroF1={macro_f1:.3f} < 0.86")
    if dpo_acc < 88.0:
        llm_gate_failures.append(f"DPO_PrefAcc={dpo_acc:.1f}% < 88%")
    if not (42.0 <= mean_restraint_pct <= 78.0):
        llm_gate_failures.append(f"NaturalRestraint={mean_restraint_pct:.1f}% outside [42%, 78%]")

    return {
        "CE_Loss": round(ce_loss, 4),
        "Perplexity": round(val_ppl, 4),
        "SchemaPass_pct": round(schema_ok * 100.0 / n_rec, 2),
        "AnatomyRestraintPass_pct": round(anatomy_ok * 100.0 / n_rec, 2),
        "IntentSubtext_MacroF1": round(macro_f1, 4),
        "SubtextTrapAcc_pct": round(subtext_ok * 100.0 / max(1, subtext_total), 2),
        "DPO_PrefAcc_pct": round(dpo_acc, 2),
        "DPO_RewardMargin": round(dpo_margin, 4),
        "NaturalRestraint_pct": round(mean_restraint_pct, 2),
        "Latency_ms_turn": round(lat_ms_per_turn, 1),
        "Oracle_Flow_Metrics": m_oracle,
        "ClosedLoop_Teacher_Flow_Metrics": m_teacher,
        "Attribution_Delta": {
            "dFGD": round(m_teacher["FGD"] - m_oracle["FGD"], 4),
            "dBC": round(m_teacher["BeatAlign_BC"] - m_oracle["BeatAlign_BC"], 4),
            "dJerk_ms3": round(m_teacher["Jerk_ms3"] - m_oracle["Jerk_ms3"], 3),
            "dLVE_mm": round(m_teacher["LVE_mm"] - m_oracle["LVE_mm"], 3),
            "dFDD_1e4": round(m_teacher["FDD_1e4"] - m_oracle["FDD_1e4"], 4),
        },
        "Oracle_Gate_Pass": gate_ora_ok,
        "Oracle_Gate_Failures": gate_ora_fail,
        "ClosedLoop_Flow_Gate_Pass": gate_llm_ok,
        "ClosedLoop_Flow_Gate_Failures": gate_llm_fail,
        "LLM_Gate_Pass": len(llm_gate_failures) == 0,
        "LLM_Gate_Failures": llm_gate_failures,
        "Sample_Plans": parsed_plans[:8],
        "All_Parsed_Plans": parsed_plans,
    }


def train_closed_loop_teacher_on_a100(
    teacher_model_id: str,
    corpus: dict[str, list[dict[str, Any]]],
    flow_wrapper: nn.Module,
    val_shard_npz: dict[str, np.ndarray],
    indomain_shard_npz: dict[str, np.ndarray],
    ood_shard_npz: dict[str, np.ndarray],
    save_dir: str | Path,
    lora_r: int = 32,
    lora_alpha: int = 64,
    sft_epochs: int = 4,
    dpo_epochs: int = 2,
    lr_sft: float = 1.8e-4,
    lr_dpo: float = 3.5e-5,
    sft_batch_size: int = 8,
    dpo_batch_size: int = 4,
    grad_accum: int = 2,
) -> tuple[Any, Any, dict[str, Any]]:
    """
    Fine-tunes the large Frontier Teacher (`Qwen/Qwen3.8-27B`) via QLoRA SFT + Closed-Loop RPO-DPO
    coupled directly to `flow_wrapper`, reporting every epoch's real CE/PPL/DPO/Skeleton metrics + A100 VRAM!
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(save_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    print(f"\n[TEACHER INIT] Loading {teacher_model_id} (4-bit NF4 + bf16 QLoRA r={lora_r}) on {device}...", flush=True)
    model, tok = load_hf_causal_lm_4bit_or_bf16(teacher_model_id, load_in_4bit=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_params = inject_lora_adapters(model, r=lora_r, lora_alpha=lora_alpha)
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"[TEACHER INIT] Injected {len(lora_params)} LoRA tensors ({n_trainable / 1e6:.2f}M trainable params) | {query_live_hardware_telemetry()}", flush=True)

    train_recs = list(corpus["Train"])
    val_recs = list(corpus["Val"])
    rng = np.random.default_rng(2026)

    # 0. Pre-training Zero-Shot Baseline Audit (proves why fine-tuning Teacher is mandatory!)
    pre_ce, pre_ppl = evaluate_ce_loss_and_ppl(model, tok, val_recs[:32], device)
    print(f"[TEACHER PRE-SFT BASELINE] Val_CE_Loss={pre_ce:.4f} | Val_PPL={pre_ppl:.2f} | {query_live_hardware_telemetry()}", flush=True)

    # 1. Stage 1: QLoRA SFT
    opt_sft = torch.optim.AdamW(lora_params, lr=lr_sft, weight_decay=0.01)
    history_sft: list[dict[str, Any]] = []
    for ep in range(1, sft_epochs + 1):
        model.train()
        perm = rng.permutation(len(train_recs))
        ep_losses: list[float] = []
        opt_sft.zero_grad(set_to_none=True)
        step_cnt = 0
        for s in range(0, len(perm), sft_batch_size):
            batch = [train_recs[int(i)] for i in perm[s : s + sft_batch_size]]
            inp, attn, lbl = _encode_supervised_batch(
                tok, [r["prompt"] for r in batch], [r["chosen_dsl"] for r in batch], device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=inp, attention_mask=attn).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_lbl = lbl[:, 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_lbl.view(-1),
                    ignore_index=-100,
                )
            (loss / grad_accum).backward()
            ep_losses.append(float(loss.item()))
            step_cnt += 1
            if step_cnt % grad_accum == 0 or (s + sft_batch_size) >= len(perm):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt_sft.step()
                opt_sft.zero_grad(set_to_none=True)

        tr_ce = float(np.mean(ep_losses))
        val_ce, val_ppl = evaluate_ce_loss_and_ppl(model, tok, val_recs, device)
        hw = query_live_hardware_telemetry()
        history_sft.append({"epoch": ep, "train_ce": round(tr_ce, 4), "val_ce": round(val_ce, 4), "val_ppl": round(val_ppl, 4)})
        print(
            f"[TEACHER SFT Ep {ep}/{sft_epochs}] Train_CE={tr_ce:.4f} | Val_CE={val_ce:.4f} | Val_PPL={val_ppl:.4f} | {hw}",
            flush=True,
        )

    # Save frozen SFT LoRA state so RPO-DPO measures exact preference delta relative to SFT Teacher!
    sft_lora_snapshot = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def _sft_ref_logprobs(ids: torch.Tensor, attn: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
        cur_state = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
        for k, v in model.named_parameters():
            if k in sft_lora_snapshot:
                v.data.copy_(sft_lora_snapshot[k])
        lp = compute_masked_sequence_logprobs(model, ids, attn, lbl)
        for k, v in model.named_parameters():
            if k in cur_state:
                v.data.copy_(cur_state[k])
        return lp

    # 2. Stage 2: Closed-Loop Kinematic & Anti-Overacting RPO-DPO
    opt_dpo = torch.optim.AdamW(lora_params, lr=lr_dpo, weight_decay=0.01)
    history_dpo: list[dict[str, Any]] = []
    for ep in range(1, dpo_epochs + 1):
        model.train()
        perm = rng.permutation(len(train_recs))
        dpo_losses: list[float] = []
        opt_dpo.zero_grad(set_to_none=True)
        step_cnt = 0
        for s in range(0, len(perm), dpo_batch_size):
            batch = [train_recs[int(i)] for i in perm[s : s + dpo_batch_size]]
            c_ids, c_attn, c_lbl = _encode_supervised_batch(
                tok, [r["prompt"] for r in batch], [r["chosen_dsl"] for r in batch], device
            )
            r_ids, r_attn, r_lbl = _encode_supervised_batch(
                tok, [r["prompt"] for r in batch], [r["rejected_dsl"] for r in batch], device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ref_c = _sft_ref_logprobs(c_ids, c_attn, c_lbl)
                ref_r = _sft_ref_logprobs(r_ids, r_attn, r_lbl)
                pi_c = compute_masked_sequence_logprobs(model, c_ids, c_attn, c_lbl)
                pi_r = compute_masked_sequence_logprobs(model, r_ids, r_attn, r_lbl)
                # RPO-anchored Kinematic DPO: maximizes preference margin while preserving SFT token fluency!
                loss_dpo = compute_kinematic_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.15) - 0.45 * pi_c.mean()
            (loss_dpo / grad_accum).backward()
            dpo_losses.append(float(loss_dpo.item()))
            step_cnt += 1
            if step_cnt % grad_accum == 0 or (s + dpo_batch_size) >= len(perm):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt_dpo.step()
                opt_dpo.zero_grad(set_to_none=True)

        val_ce, val_ppl = evaluate_ce_loss_and_ppl(model, tok, val_recs, device)
        dpo_acc, dpo_mrg = evaluate_dpo_preference_stats(model, tok, val_recs, device, ref_snapshot=sft_lora_snapshot)
        hw = query_live_hardware_telemetry()
        history_dpo.append(
            {
                "epoch": ep,
                "dpo_loss": round(float(np.mean(dpo_losses)), 4),
                "val_ce": round(val_ce, 4),
                "val_ppl": round(val_ppl, 4),
                "val_pref_acc": round(dpo_acc, 2),
                "val_margin": round(dpo_mrg, 4),
            }
        )
        print(
            f"[TEACHER RPO-DPO Ep {ep}/{dpo_epochs}] Loss={np.mean(dpo_losses):.4f} | Val_PPL={val_ppl:.4f} | "
            f"PrefAcc={dpo_acc:.1f}% | Margin={dpo_mrg:+.3f} | {hw}",
            flush=True,
        )

    # 3. Full Closed-Loop Evaluation on Val, InDomain_Test, and Unseen OOD_Test
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    print("\n[CLOSED-LOOP AUDIT] Evaluating Fine-Tuned Teacher + 2-Step HolisticFlowDiT on 3D Skeleton & Face...", flush=True)
    val_eval = evaluate_closed_loop_teacher_with_flow(model, tok, flow_wrapper, val_shard_npz, corpus["Val"], device)
    ind_eval = evaluate_closed_loop_teacher_with_flow(model, tok, flow_wrapper, indomain_shard_npz, corpus["InDomain_Test"], device)
    ood_eval = evaluate_closed_loop_teacher_with_flow(model, tok, flow_wrapper, ood_shard_npz, corpus["OOD_Test"], device)

    # Save LoRA weights & complete audit report
    adapter_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(adapter_state, out_p / "teacher_qwen38_27b_closed_loop_lora.pt")

    summary = {
        "teacher_model_id": teacher_model_id,
        "pre_sft_val_ce": round(pre_ce, 4),
        "pre_sft_val_ppl": round(pre_ppl, 4),
        "sft_history": history_sft,
        "dpo_history": history_dpo,
        "Val": val_eval,
        "InDomain_Test": ind_eval,
        "OOD_Test": ood_eval,
        "hardware": query_live_hardware_telemetry(),
    }
    (out_p / "teacher_closed_loop_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    gc.collect()
    return model, tok, summary
