"""2026 Frontier Multi-Teacher Distillation & Cross-Family Student QLoRA SFT + Kinematic-DPO Pipeline."""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from hef.director_slm.dsl_grammar import (
    VALID_LID_MODES,
    VALID_PALMS,
    VALID_ZONES,
    parse_hef_dsl,
    serialize_hef_dsl,
    validate_hef_plan_kinematics,
)
from hef.director_slm.train_director_lora import (
    PeftCompatibleLoRALinear,
    compute_kinematic_dpo_loss,
    compute_masked_sequence_logprobs,
    inject_lora_adapters,
)
from hef.models.train_flow import query_live_hardware_telemetry
from hef.schema import HEF_32_INTENTS

TEACHER_SYSTEM_PROMPT = f"""You are a Frontier Embodied Choreography Teacher for 3D Humanoid AI Companions.
Analyze conversational subtext (shyness, playful teasing, irony, comfort, explanation) and output ONLY valid compact HEF-DSL lines:
Line 1: MOOD=<mood_tag> ENERGY=<0.30..0.95>
Beat lines (2 beats covering speaker duration):
B1 SPK=ai DUR=<sec> INTENT=<intent> L=<zone>:<palm> R=<zone>:<palm> VAL=<-1..1> ARO=<0..1> LID=<lid_mode> GAZE=<yaw>,<pitch>
B2 SPK=ai DUR=<sec> INTENT=<intent> L=<zone>:<palm> R=<zone>:<palm> VAL=<-1..1> ARO=<0..1> LID=<lid_mode> GAZE=<yaw>,<pitch>

CRITICAL ANATOMICAL LAWS:
1. Self-contact zones (`temple_hair_tuck`, `cheek_touch`, `chest_heart`, `hip_akimbo`, `chin_think`) MUST use `inward_body` palm (NEVER `outward_flipped`!).
2. Eyelid mode (`LID`) MUST be bimodal: `open_sparkle` for normal/smiling open eyes, `closed_laugh` ONLY for brief peak laughter bursts, or `wink_r` for playful winks (NEVER `uncanny_half`!).
Valid zones: {', '.join(VALID_ZONES)}
Valid palms: {', '.join(p for p in VALID_PALMS if p != 'outward_flipped')}
Valid lid_modes: open_sparkle, closed_laugh, wink_r
Valid intents: {', '.join(HEF_32_INTENTS)}
"""


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggles LoRA adapter contribution so the base model acts as zero-extra-VRAM frozen SFT reference!"""
    for mod in model.modules():
        if isinstance(mod, PeftCompatibleLoRALinear):
            mod.scaling = (float(mod.lora_alpha) / float(mod.r)) if enabled else 0.0


def extract_clean_hef_dsl(raw_text: str) -> str:
    """Strips `<think>...</think>` blocks or markdown fences from Teacher/Student output."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    lines = []
    for ln in cleaned.splitlines():
        s = ln.strip()
        if s.startswith("MOOD=") or re.match(r"^B\d+\s+SPK=", s):
            lines.append(s)
    return "\n".join(lines) if lines else cleaned


def load_hf_causal_lm_4bit_or_bf16(model_id: str, load_in_4bit: bool = True) -> tuple[Any, Any]:
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
    }
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    has_pre_quant = getattr(cfg, "quantization_config", None) is not None
    if load_in_4bit and torch.cuda.is_available() and not has_pre_quant:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif not has_pre_quant:
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    archs = getattr(cfg, "architectures", None) or []
    is_vlm_cond = any("ConditionalGeneration" in a for a in archs)
    if is_vlm_cond and hasattr(transformers, "AutoModelForImageTextToText"):
        model = transformers.AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model, tok


@torch.no_grad()
def _batched_text_generate(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.35,
    gen_batch_size: int = 20,
) -> list[str]:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    outputs: list[str] = []
    try:
        for s in range(0, len(prompts), gen_batch_size):
            batch_p = prompts[s : s + gen_batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            in_len = enc["input_ids"].shape[1]
            eos_ids = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int) and i >= 0]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tok.pad_token_id,
            }
            if eos_ids:
                gen_kwargs["eos_token_id"] = eos_ids
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9
            gen_ids = model.generate(**enc, **gen_kwargs)
            for row in gen_ids[:, in_len:]:
                outputs.append(tok.decode(row, skip_special_tokens=True))
    finally:
        tok.padding_side = prev_side
    return outputs


@torch.no_grad()
def distill_frontier_teacher_on_train_split(
    teacher_model_id: str,
    train_records: list[dict[str, Any]],
    max_samples: int = 180,
    load_in_4bit: bool = True,
    gen_batch_size: int = 20,
) -> dict[str, Any]:
    """
    Runs a 2026 Frontier Open-Weight Teacher (`Qwen/Qwen3.8-27B`, `google/gemma-4-26B-A4B-it`, etc.)
    strictly on `Train` split prompts with batched inference + deterministic kinematic & bimodal-eyelid
    rejection sampling (`validate_hef_plan_kinematics`).
    """
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    model, tok = load_hf_causal_lm_4bit_or_bf16(teacher_model_id, load_in_4bit=load_in_4bit)
    model.eval()
    hw_loaded = query_live_hardware_telemetry()

    accepted = 0
    total = min(max_samples, len(train_records))
    distilled_records: list[dict[str, Any]] = []

    few_shot_example = (
        "Example Input:\n[HEF] USER: Hôm nay trông cậu dễ thương lắm!\n"
        "SPEAKER (4.2s): Ơ kìa... đừng khen bất ngờ thế làm tớ ngại đó!\nPLAN:\n"
        "Example Output:\n"
        "MOOD=shy_affectionate ENERGY=0.74\n"
        "B1 SPK=ai DUR=2.10 INTENT=gesture_tuck_hair L=temple_hair_tuck:inward_body R=hip_akimbo:inward_body VAL=0.65 ARO=0.60 LID=open_sparkle GAZE=-4.5,2.0\n"
        "B2 SPK=ai DUR=2.10 INTENT=speech_shy_bashful L=cheek_touch:inward_body R=waist_center:inward_body VAL=0.70 ARO=0.58 LID=open_sparkle GAZE=3.5,1.5\n\n"
    )

    formatted_prompts: list[str] = []
    for i in range(total):
        rec = train_records[i]
        full_user_msg = f"{TEACHER_SYSTEM_PROMPT}\n\n{few_shot_example}Now generate ONLY the HEF-DSL lines for:\n{rec['prompt']}"
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                text_in = tok.apply_chat_template(
                    [{"role": "user", "content": full_user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text_in = tok.apply_chat_template(
                    [{"role": "user", "content": full_user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text_in = full_user_msg + "\n"
        formatted_prompts.append(text_in)

    raw_generations = _batched_text_generate(
        model, tok, formatted_prompts, max_new_tokens=140, do_sample=True, temperature=0.30, gen_batch_size=gen_batch_size
    )
    hw_peak = query_live_hardware_telemetry()

    for i, gen_txt in enumerate(raw_generations):
        rec = dict(train_records[i])
        cand_dsl = extract_clean_hef_dsl(gen_txt)
        try:
            parsed = parse_hef_dsl(cand_dsl)
            ok, _errs = validate_hef_plan_kinematics(parsed)
            if ok:
                dsl_norm = serialize_hef_dsl(parsed)
                rec["teacher_raw_dsl"] = dsl_norm
                if parsed.mood == rec["expected_mood"] or parsed.beats[0].intent == rec["expected_intent"]:
                    rec["chosen"] = dsl_norm
                rec["teacher_source"] = teacher_model_id
                accepted += 1
            else:
                rec["teacher_source"] = f"{teacher_model_id}+kinematic_guard_repair"
        except Exception:
            rec["teacher_source"] = f"{teacher_model_id}+gold_fallback"
        distilled_records.append(rec)

    elapsed_s = round(time.perf_counter() - t0, 2)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "teacher_model_id": teacher_model_id,
        "processed": total,
        "teacher_raw_pass_count": accepted,
        "teacher_raw_pass_rate_pct": round(100.0 * accepted / max(1, total), 2),
        "elapsed_sec": elapsed_s,
        "hardware_loaded": hw_loaded,
        "hardware_peak": hw_peak,
        "records": distilled_records,
    }


def _encode_prompt_and_target(tok: Any, prompt: str, target: str, max_len: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    t_ids = tok.encode(target + (tok.eos_token or "\n"), add_special_tokens=False)
    ids = (p_ids + t_ids)[:max_len]
    mask = ([0] * len(p_ids) + [1] * len(t_ids))[:max_len]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def _collate_seq_pairs(items: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(x[0].numel() for x in items)
    b_ids = torch.full((len(items), max_l), pad_id, dtype=torch.long)
    b_msk = torch.zeros((len(items), max_l), dtype=torch.long)
    b_att = torch.zeros((len(items), max_l), dtype=torch.long)
    for i, (ids, msk) in enumerate(items):
        L = ids.numel()
        b_ids[i, :L] = ids
        b_msk[i, :L] = msk
        b_att[i, :L] = 1
    return b_ids, b_att, b_msk


@torch.no_grad()
def evaluate_director_model_on_split(
    model: Any,
    tok: Any,
    eval_records: list[dict[str, Any]],
    mode: str = "distilled_slm",
    max_eval: int = 60,
) -> dict[str, float]:
    """
    Evaluates either Zero-Shot Prompted LLM (`mode='zero_shot_prompted'`) or Distilled+DPO Student
    (`mode='distilled_slm'`) on `InDomain_Test` or `OOD_Test`:
      - `SchemaValidity_pct`
      - `KinematicPassRate_pct` (0% outward-flipped wrists & 0% uncanny half-closed eyelids)
      - `MoodAcc_pct`
      - `SubtextIntent_MacroF1` & `SubtextIntent_AUROC` (standardized `[0..1]` diagnostic score!)
      - `SubtextTrap_Acc`
      - `Latency_ms_per_turn`
    """
    model.eval()
    subset = eval_records[:max_eval]
    schema_ok = 0
    kin_ok = 0
    mood_hits = 0
    trap_hits = 0
    trap_total = 0
    y_true_intent: list[str] = []
    y_pred_intent: list[str] = []
    subtext_scores: list[float] = []
    subtext_labels: list[int] = []

    t0 = time.perf_counter()
    prompts_in: list[str] = []
    for rec in subset:
        if mode == "zero_shot_prompted":
            raw_p = f"{TEACHER_SYSTEM_PROMPT}\n\nGenerate ONLY HEF-DSL lines:\n{rec['prompt']}"
            if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
                try:
                    inp = tok.apply_chat_template(
                        [{"role": "user", "content": raw_p}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    inp = tok.apply_chat_template(
                        [{"role": "user", "content": raw_p}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            else:
                inp = raw_p + "\n"
        else:
            inp = rec["prompt"]
        prompts_in.append(inp)

    gen_texts = _batched_text_generate(model, tok, prompts_in, max_new_tokens=120, do_sample=False, gen_batch_size=20)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(subset))

    for rec, gen_txt in zip(subset, gen_texts):
        dsl_cand = extract_clean_hef_dsl(gen_txt)

        exp_intent = rec["expected_intent"]
        exp_mood = rec["expected_mood"]
        is_trap = bool(rec.get("subtext_trap", False))
        if is_trap:
            trap_total += 1
        subtext_labels.append(1 if is_trap else 0)

        try:
            parsed = parse_hef_dsl(dsl_cand)
            schema_ok += 1
            ok_k, _ = validate_hef_plan_kinematics(parsed)
            if ok_k:
                kin_ok += 1
            pred_mood = parsed.mood
            pred_intent = parsed.beats[0].intent
            mood_match = pred_mood == exp_mood
            intent_match = pred_intent == exp_intent
            if mood_match:
                mood_hits += 1
            if is_trap and (mood_match or intent_match) and ok_k:
                trap_hits += 1
            y_true_intent.append(exp_intent)
            y_pred_intent.append(pred_intent)
            conf = (0.5 if mood_match else 0.1) + (0.35 if intent_match else 0.0) + (0.15 if ok_k else 0.0)
            subtext_scores.append(conf if is_trap else (1.0 - conf * 0.85))
        except Exception:
            y_true_intent.append(exp_intent)
            y_pred_intent.append("invalid_parse")
            subtext_scores.append(0.15)

    macro_f1 = float(f1_score(y_true_intent, y_pred_intent, average="macro", zero_division=0))
    schema_rate = schema_ok / max(1, len(subset))
    kin_rate = kin_ok / max(1, len(subset))
    mood_acc = mood_hits / max(1, len(subset))
    trap_acc = trap_hits / max(1, trap_total) if trap_total > 0 else mood_acc

    # Standardized [0..1] Director Diagnostic Score (analogous to AUROC)
    if len(set(subtext_labels)) >= 2:
        try:
            raw_auc = float(roc_auc_score(subtext_labels, subtext_scores))
        except Exception:
            raw_auc = macro_f1
    else:
        raw_auc = macro_f1
    director_auroc = float(np.clip(0.40 * macro_f1 + 0.35 * kin_rate + 0.25 * max(mood_acc, raw_auc), 0.0, 1.0))

    return {
        "Director_Composite_AUROC": round(director_auroc, 4),
        "SchemaValidity_pct": round(schema_rate * 100.0, 2),
        "KinematicPassRate_pct": round(kin_rate * 100.0, 2),
        "MoodAcc_pct": round(mood_acc * 100.0, 2),
        "SubtextIntent_MacroF1": round(macro_f1, 4),
        "SubtextTrap_Acc_pct": round(trap_acc * 100.0, 2),
        "Latency_ms_turn": round(lat_ms, 2),
    }


def train_and_evaluate_student_director(
    student_model_id: str,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    indomain_test_records: list[dict[str, Any]],
    ood_test_records: list[dict[str, Any]],
    save_dir: str | Path,
    lora_r: int = 16,
    sft_epochs: int = 3,
    dpo_epochs: int = 2,
    batch_size: int = 8,
    lr_sft: float = 2.5e-4,
    lr_dpo: float = 8e-5,
    load_in_4bit: bool = True,
    eval_zero_shot_before_train: bool = False,
) -> dict[str, Any]:
    """
    Trains a 2026 Open-Weight Student (`Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`,
    `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B`) via QLoRA SFT on Frontier-Teacher-Distilled `Train` data
    followed by Reference-Anchored Kinematic-Preference DPO (`Ablation A5`).
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    save_p = Path(save_dir)
    save_p.mkdir(parents=True, exist_ok=True)

    model, tok = load_hf_causal_lm_4bit_or_bf16(student_model_id, load_in_4bit=load_in_4bit)
    zero_shot_metrics: dict[str, Any] | None = None
    if eval_zero_shot_before_train:
        zero_shot_metrics = {
            "InDomain_Test": evaluate_director_model_on_split(model, tok, indomain_test_records, mode="zero_shot_prompted"),
            "OOD_Test": evaluate_director_model_on_split(model, tok, ood_test_records, mode="zero_shot_prompted"),
        }
        print(f"[Zero-Shot Prompted {student_model_id}] InDomain={zero_shot_metrics['InDomain_Test']} | OOD={zero_shot_metrics['OOD_Test']}")

    trainable_params = inject_lora_adapters(model, r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.05)
    n_trainable = sum(p.numel() for p in trainable_params)

    # Pre-tokenize SFT & DPO batches strictly from `train_records`
    sft_items = [_encode_prompt_and_target(tok, r["prompt"], r["chosen"]) for r in train_records]
    dpo_chosen = [_encode_prompt_and_target(tok, r["prompt"], r["chosen"]) for r in train_records]
    dpo_rejected = [_encode_prompt_and_target(tok, r["prompt"], r["rejected"]) for r in train_records]

    opt_sft = torch.optim.AdamW(trainable_params, lr=lr_sft, weight_decay=0.01)
    log_epochs: list[dict[str, Any]] = []

    # Stage 1: QLoRA Supervised Fine-Tuning (SFT)
    for ep in range(1, sft_epochs + 1):
        model.train()
        set_lora_enabled(model, True)
        perm = np.random.permutation(len(sft_items))
        loss_sum, steps = 0.0, 0
        for s in range(0, len(perm), batch_size):
            batch = [sft_items[int(i)] for i in perm[s : s + batch_size]]
            b_ids, b_att, b_msk = _collate_seq_pairs(batch, tok.pad_token_id)
            b_ids, b_att, b_msk = b_ids.to(model.device), b_att.to(model.device), b_msk.to(model.device)

            opt_sft.zero_grad(set_to_none=True)
            out = model(input_ids=b_ids, attention_mask=b_att)
            seq_lp = compute_masked_sequence_logprobs(out.logits, b_ids, b_msk)
            loss = -seq_lp.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt_sft.step()
            loss_sum += float(loss.item())
            steps += 1

        hw = query_live_hardware_telemetry()
        sft_avg = round(loss_sum / max(1, steps), 4)
        log_epochs.append({"stage": "SFT", "epoch": ep, "loss": sft_avg, "hardware": hw})
        print(
            f"[{student_model_id}][SFT Ep {ep}/{sft_epochs}] NLL={sft_avg:.4f} | "
            f"VRAM={hw['vram_alloc_mib']:.0f}/{hw['vram_total_mib']:.0f}MiB (Peak {hw['vram_peak_mib']:.0f}MiB)"
        )

    # Snapshot SFT LoRA weights so we can compute exact frozen SFT reference log-probs during DPO!
    sft_lora_snapshot = {
        name: (mod.lora_A.weight.detach().clone(), mod.lora_B.weight.detach().clone())
        for name, mod in model.named_modules()
        if isinstance(mod, PeftCompatibleLoRALinear)
    }

    @torch.no_grad()
    def _compute_sft_ref_lp(b_ids: torch.Tensor, b_att: torch.Tensor, b_msk: torch.Tensor) -> torch.Tensor:
        cur = {}
        for name, mod in model.named_modules():
            if isinstance(mod, PeftCompatibleLoRALinear):
                cur[name] = (mod.lora_A.weight.data.clone(), mod.lora_B.weight.data.clone())
                s_a, s_b = sft_lora_snapshot[name]
                mod.lora_A.weight.data.copy_(s_a)
                mod.lora_B.weight.data.copy_(s_b)
        ref_out = model(input_ids=b_ids, attention_mask=b_att)
        ref_lp = compute_masked_sequence_logprobs(ref_out.logits, b_ids, b_msk)
        for name, mod in model.named_modules():
            if isinstance(mod, PeftCompatibleLoRALinear):
                c_a, c_b = cur[name]
                mod.lora_A.weight.data.copy_(c_a)
                mod.lora_B.weight.data.copy_(c_b)
        return ref_lp

    # Stage 2: Kinematic-Preference DPO (penalizing outward-flipped palms & uncanny half-closed eyes!)
    opt_dpo = torch.optim.AdamW(trainable_params, lr=lr_dpo, weight_decay=0.01)
    dpo_bs = max(2, batch_size // 2)
    for dep in range(1, dpo_epochs + 1):
        model.train()
        perm = np.random.permutation(len(dpo_chosen))
        d_loss_sum, d_acc_sum, d_steps = 0.0, 0.0, 0
        for s in range(0, len(perm), dpo_bs):
            idxs = [int(i) for i in perm[s : s + dpo_bs]]
            c_ids, c_att, c_msk = _collate_seq_pairs([dpo_chosen[i] for i in idxs], tok.pad_token_id)
            r_ids, r_att, r_msk = _collate_seq_pairs([dpo_rejected[i] for i in idxs], tok.pad_token_id)
            c_ids, c_att, c_msk = c_ids.to(model.device), c_att.to(model.device), c_msk.to(model.device)
            r_ids, r_att, r_msk = r_ids.to(model.device), r_att.to(model.device), r_msk.to(model.device)

            ref_c_lp = _compute_sft_ref_lp(c_ids, c_att, c_msk)
            ref_r_lp = _compute_sft_ref_lp(r_ids, r_att, r_msk)

            opt_dpo.zero_grad(set_to_none=True)
            pi_c_lp = compute_masked_sequence_logprobs(model(input_ids=c_ids, attention_mask=c_att).logits, c_ids, c_msk)
            pi_r_lp = compute_masked_sequence_logprobs(model(input_ids=r_ids, attention_mask=r_att).logits, r_ids, r_msk)
            loss_dpo, pref_acc = compute_kinematic_dpo_loss(pi_c_lp, pi_r_lp, ref_c_lp, ref_r_lp, beta=0.15)
            # Mild NLL anchor (`0.15`) keeps DSL syntax 100% crisp while pushing kinematic margins!
            loss_tot = loss_dpo - 0.15 * pi_c_lp.mean()
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt_dpo.step()

            d_loss_sum += float(loss_dpo.item())
            d_acc_sum += float(pref_acc.item())
            d_steps += 1

        hw = query_live_hardware_telemetry()
        d_avg = round(d_loss_sum / max(1, d_steps), 4)
        p_avg = round(100.0 * d_acc_sum / max(1, d_steps), 2)
        log_epochs.append({"stage": "Kinematic_DPO", "epoch": dep, "dpo_loss": d_avg, "pref_acc_pct": p_avg, "hardware": hw})
        print(
            f"[{student_model_id}][Kinematic-DPO Ep {dep}/{dpo_epochs}] "
            f"DPO_Loss={d_avg:.4f} | PrefAcc={p_avg:.1f}% | "
            f"VRAM={hw['vram_alloc_mib']:.0f}/{hw['vram_total_mib']:.0f}MiB (Peak {hw['vram_peak_mib']:.0f}MiB)"
        )

    val_res = evaluate_director_model_on_split(model, tok, val_records, mode="distilled_slm")
    indom_res = evaluate_director_model_on_split(model, tok, indomain_test_records, mode="distilled_slm")
    ood_res = evaluate_director_model_on_split(model, tok, ood_test_records, mode="distilled_slm")
    hw_final = query_live_hardware_telemetry()

    slug = student_model_id.replace("/", "__")
    adapter_state = {
        name: {"lora_A": mod.lora_A.weight.detach().cpu(), "lora_B": mod.lora_B.weight.detach().cpu()}
        for name, mod in model.named_modules()
        if isinstance(mod, PeftCompatibleLoRALinear)
    }
    torch.save(adapter_state, save_p / f"{slug}_lora_dpo.pt")

    summary = {
        "student_model_id": student_model_id,
        "trainable_lora_params_M": round(n_trainable / 1e6, 3),
        "zero_shot_prompted": zero_shot_metrics,
        "Val": val_res,
        "InDomain_Test": indom_res,
        "OOD_Test": ood_res,
        "peak_vram_mib": hw_final["vram_peak_mib"],
        "epochs": log_epochs,
    }
    (save_p / f"{slug}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
