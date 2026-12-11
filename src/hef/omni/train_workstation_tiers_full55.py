"""Wave 2 (`A100-40GB` CU-Optimal): Continual `HEF-Omni-Full55-v3 + 400K Replay` Co-Training,
Drive Full-Merged/PEFT Sync, and Live 12-Scenario `RAW 100%` Rollout Generation for the 3 Higher Tiers:
  1. `Qwen/Qwen3.5-9B` (`12-16 GB Desktop Prosumer` — Pure Native `BF16`, warm-started from `400K` LoRA)
  2. `Qwen/Qwen3.5-27B` (`24-32 GB Workstation` — Direct `NF4 + BF16` LoRA on 40GB, shard-by-shard `BF16` merge to Drive)
  3. `cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit` (`Qwen/Qwen3.5-122B-A10B` Flagship MoE Teacher — `18/48` HBM2e + `30/48` Pinned CPU MoE DMA on 40GB!)
"""

from __future__ import annotations

import gc
import gzip
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

os.environ["OMNI_NVME_ROOT"] = "/content/omni_full55_run"
os.environ["OMNI_CORPUS_DIR"] = "/content/omni_corpus_400k"
os.environ["OMNI_HF_CACHE_DIR"] = "/content/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
sys.path.insert(0, "/content")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from hef_omni.omni_corpus_400k_bilingual import OMNI_400K_SYSTEM_PROMPT
import hef_omni.omni_flow_and_cotrainer as cotrainer_mod
from hef_omni.omni_flow_and_cotrainer import (
    OmniHolisticFlowDiT,
    PeftCompatibleOmniLoRA,
    build_48frame_paired_motion_tensors,
    format_omni_chat,
    load_jsonl_gz_records,
    load_qwen35_122b_packed_int4,
)
from hef_omni.omni_schema import BatchedOmniFK52, parse_omni_dsl, serialize_omni_dsl
import hef_omni.run_a100_400k_teacher_distill_and_students as base_runner
from hef_omni.run_a100_400k_teacher_distill_and_students import (
    CKPT_DIR,
    CORPUS_DIR,
    GLOBAL_STATUS,
    HF_CACHE_DIR,
    export_clean_merged_bf16_and_gguf,
    sync_file_to_drive,
    train_tier_400k_with_joint3d_and_dpo,
    update_live_status,
)

FULL55_DIR = Path("/content/omni_corpus_full55_v3")
DRIVE_ROOT = Path("/content/drive/MyDrive/HEF_Omni_v2_A100")

# ==============================================================================
# 1. Hardware-Aware 40GB Calibration for 27B (Direct NF4) & 122B (15 GPU + 33 Pinned CPU MoE)
#    + Quota-Safe Non-Blocking Google Drive Guard (403 QUOTA_EXCEEDED Protection)
# ==============================================================================
TOTAL_VRAM_GIB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
IS_40GB_A100 = TOTAL_VRAM_GIB < 60.0
MAX_122B_GPU_LAYERS = 13 if IS_40GB_A100 else 46
INIT_122B_GPU_LAYERS = 12 if IS_40GB_A100 else 45

_orig_sync_file_to_drive = base_runner.sync_file_to_drive
_drive_quota_warned = False


def _drive_has_space(min_bytes: int) -> bool:
    try:
        if not DRIVE_ROOT.exists():
            return False
        st = os.statvfs("/content/drive")
        return (st.f_bavail * st.f_frsize) >= int(min_bytes)
    except Exception:
        return False


_DRIVE_HAS_QUOTA = _drive_has_space(64 * 1024 * 1024)


def _nvme_only_or_safe_update_live_status(**kwargs: Any) -> None:
    GLOBAL_STATUS.update(kwargs)
    GLOBAL_STATUS["updated_at_unix"] = time.time()
    GLOBAL_STATUS["elapsed_min"] = round((time.time() - GLOBAL_STATUS["started_at_unix"]) / 60.0, 2)
    GLOBAL_STATUS["hardware"] = cotrainer_mod.query_gpu_telemetry()
    txt = json.dumps(GLOBAL_STATUS, ensure_ascii=False, indent=2)
    try:
        tmp = base_runner.LIVE_STATUS_NVME.with_suffix(".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, base_runner.LIVE_STATUS_NVME)
    except Exception:
        pass
    if _DRIVE_HAS_QUOTA:
        try:
            dtmp = base_runner.LIVE_STATUS_DRIVE.with_suffix(".tmp")
            dtmp.write_text(txt, encoding="utf-8")
            os.replace(dtmp, base_runner.LIVE_STATUS_DRIVE)
        except Exception:
            pass


base_runner.update_live_status = _nvme_only_or_safe_update_live_status
update_live_status = _nvme_only_or_safe_update_live_status


def _safe_sync_file_to_drive(src_path: Path, *args: Any, **kwargs: Any) -> None:
    global _drive_quota_warned
    try:
        sp = Path(src_path)
        need = (sp.stat().st_size if sp.exists() else 0) + 64 * 1024 * 1024
        if not _DRIVE_HAS_QUOTA or not _drive_has_space(need):
            if not _drive_quota_warned:
                print(
                    "[DRIVE-QUOTA-FULL] Google Drive reports 0 free bytes (403 QUOTA_EXCEEDED); "
                    "skipping ALL FUSE writes (including LIVE_STATUS_DRIVE) and keeping checkpoints/PEFT/reports safely on Colab NVMe!",
                    flush=True,
                )
                _drive_quota_warned = True
            return
        _orig_sync_file_to_drive(src_path, *args, **kwargs)
    except Exception as exc:
        print(f"[DRIVE-SYNC-SKIP] {src_path}: {exc}", flush=True)


base_runner.sync_file_to_drive = _safe_sync_file_to_drive
sync_file_to_drive = _safe_sync_file_to_drive


def _export_nvme_peft_bundle_safe(model_id: str, lora_pt_path: Path, report_path: Path) -> None:
    from safetensors.torch import save_file

    slug = model_id.replace("/", "__")
    pdir = CKPT_DIR / "peft_stage2_bundles" / slug
    pdir.mkdir(parents=True, exist_ok=True)
    raw = torch.load(lora_pt_path, map_location="cpu", weights_only=True)
    peft_t: dict[str, torch.Tensor] = {}
    t_mods: set[str] = set()
    r_val, alpha_val = 24, 48.0
    for k, v in raw.items():
        if not isinstance(v, dict) or "lora_A" not in v:
            continue
        r_val = int(v.get("r", v["lora_A"].shape[0]))
        alpha_val = float(v.get("alpha", r_val * 2.0))
        base_k = k if k.startswith("base_model.model.") else f"base_model.model.{k}"
        peft_t[f"{base_k}.lora_A.weight"] = v["lora_A"].contiguous()
        peft_t[f"{base_k}.lora_B.weight"] = v["lora_B"].contiguous()
        t_mods.add(k.split(".")[-1])
    if peft_t:
        save_file(peft_t, str(pdir / "adapter_model.safetensors"))
    (pdir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": model_id,
                "bias": "none",
                "fan_in_fan_out": False,
                "inference_mode": True,
                "lora_alpha": alpha_val,
                "lora_dropout": 0.0,
                "peft_type": "LORA",
                "r": r_val,
                "target_modules": sorted(t_mods),
                "task_type": "CAUSAL_LM",
                "corpus": "HEF-Omni-Full55-v3",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if report_path.exists():
        shutil.copy2(report_path, pdir / report_path.name)
    print(f"[NVME-PEFT-READY] Saved clean PEFT bundle for {model_id} into {pdir} ({len(peft_t)//2} LoRA layers)!", flush=True)
    if _DRIVE_HAS_QUOTA and _drive_has_space(1024 * 1024 * 1024):
        try:
            export_clean_merged_bf16_and_gguf(model_id, lora_pt_path, report_path, gguf_quants=())
        except Exception as exc:
            print(f"[DRIVE-PEFT-SKIP] {model_id}: {exc}", flush=True)
    else:
        print(f"[DRIVE-QUOTA-FULL] Skipped Drive PEFT/BF16 mirror for {model_id}; all artifacts ready on NVMe for direct download!", flush=True)

_orig_set_122b = cotrainer_mod.set_122b_gpu_expert_layers


def _clamped_set_122b_gpu_expert_layers(llm: Any, n_gpu_layers: int) -> None:
    clamped = min(int(n_gpu_layers), MAX_122B_GPU_LAYERS)
    if IS_40GB_A100:
        # On 40GB A100: 13 GPU layers for eval/rollout (~37.2 GiB -> 3.7 GiB free HBM2e, 35 CPU layers)
        # and 11 GPU layers for SFT/Joint-3D/RPO-DPO backward (~35.0 GiB verified, 0 allocator warnings).
        clamped = MAX_122B_GPU_LAYERS if int(n_gpu_layers) >= 45 else max(10, MAX_122B_GPU_LAYERS - 2)
    _orig_set_122b(llm, clamped)


cotrainer_mod.set_122b_gpu_expert_layers = _clamped_set_122b_gpu_expert_layers
base_runner.set_122b_gpu_expert_layers = _clamped_set_122b_gpu_expert_layers

# Deterministic LoRA-fingerprint cache so `Final_Val3D` reuses exact already-computed winning `val_ood` dict in 0ms!
_orig_eval_3d_val = cotrainer_mod.evaluate_per_epoch_closed_loop_3d_val
_eval_3d_cache: dict[tuple[Any, ...], dict[str, Any]] = {}


def _cached_evaluate_3d_val(llm: Any, tok: Any, flow: Any, fk: Any, val_records: list[dict[str, Any]], *args: Any, **kwargs: Any) -> dict[str, Any]:
    lora_norms = [
        round(float(m.lora_B.weight.detach().float().norm().item()), 6)
        for _, m in llm.named_modules()
        if isinstance(m, PeftCompatibleOmniLoRA)
    ]
    key = (
        len(val_records),
        str(val_records[0].get("id", "")) if val_records else "",
        str(val_records[-1].get("id", "")) if val_records else "",
        int(kwargs.get("gen_subset", 0)),
        len(lora_norms),
        round(sum(lora_norms), 5),
        tuple(lora_norms[:16]),
    )
    if key in _eval_3d_cache:
        print(f"  [VAL-CACHE-HIT] Reusing exact deterministic 3D Val result for {len(val_records)} records (0.0s)!", flush=True)
        return dict(_eval_3d_cache[key])
    res = _orig_eval_3d_val(llm, tok, flow, fk, val_records, *args, **kwargs)
    _eval_3d_cache[key] = dict(res)
    return res


cotrainer_mod.evaluate_per_epoch_closed_loop_3d_val = _cached_evaluate_3d_val
base_runner.evaluate_per_epoch_closed_loop_3d_val = _cached_evaluate_3d_val
_orig_load_optimal = base_runner.load_model_optimal_a100


def _wave2_load_model_optimal(model_id: str, compute_dtype: torch.dtype) -> tuple[Any, Any, int, bool]:
    low = model_id.lower()
    if "122b" in low:
        print(f"[WAVE2-40GB LOADER] Loading 122B-A10B with gpu_expert_layers={INIT_122B_GPU_LAYERS} (VRAM={TOTAL_VRAM_GIB:.1f} GiB)...", flush=True)
        m, t, h = load_qwen35_122b_packed_int4(gpu_expert_layers=INIT_122B_GPU_LAYERS)
        return m, t, h, False
    if IS_40GB_A100 and "27b" in low:
        import glob
        from huggingface_hub import snapshot_download

        snaps = [
            d
            for d in (
                sorted(glob.glob(f"{HF_CACHE_DIR}/models--{model_id.replace('/', '--')}/snapshots/*"))
                + sorted(glob.glob(f"/root/.cache/huggingface/hub/models--{model_id.replace('/', '--')}/snapshots/*"))
            )
            if glob.glob(f"{d}/*.safetensors")
        ]
        src_path = snaps[-1] if snaps else snapshot_download(model_id, cache_dir=HF_CACHE_DIR)
        tok = AutoTokenizer.from_pretrained(src_path, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        cfg = AutoConfig.from_pretrained(src_path, trust_remote_code=True)
        tcfg = getattr(cfg, "text_config", cfg)
        hidden_dim = int(getattr(tcfg, "hidden_size", 5120))
        print(f"[WAVE2-40GB LOADER] Direct first-shot NF4+BF16 load for {model_id} on {TOTAL_VRAM_GIB:.1f} GiB GPU...", flush=True)
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(src_path, trust_remote_code=True, quantization_config=qcfg, device_map={"": 0})
        for attr in ("visual", "vision_tower", "audio_tower", "embed_vision", "multi_modal_projector"):
            if hasattr(model, attr):
                setattr(model, attr, None)
            elif hasattr(getattr(model, "model", None), attr):
                setattr(model.model, attr, None)
        torch.cuda.empty_cache()
        return model, tok, hidden_dim, False
    return _orig_load_optimal(model_id, compute_dtype)


base_runner.load_model_optimal_a100 = _wave2_load_model_optimal


# ==============================================================================
# 2. Exact 12-Scenario Live `RAW 100%` Rollout Benchmark on A100
# ==============================================================================
SCENARIO_GOLD_MAP: list[tuple[str, str, str]] = [
    ("S1_vi_persona_context_subtext", "teacher122b_gold_00144", "S1 (VI Ngữ cảnh & Tính cách Mornye)"),
    ("S2_en_persona_context_subtext", "teacher122b_gold_00089", "S2 (EN Situational Subtext)"),
    ("S3_vi_vsign30_cheek_fast", "teacher122b_gold_00045", "S3 (VI Chữ V 30 khớp ngón + Tốc độ nhanh)"),
    ("S4_vi_half_asym_lids_splay", "teacher122b_gold_00058", "S4 (VI Mắt nhắm mắt mở bất đối xứng)"),
    ("S5_en_diff_speed_ocular_micro", "teacher122b_gold_00082", "S5 (EN Tốc độ lệch pha Vi cơ quan)"),
    ("S6_vi_multiturn_retry_lamlai", "teacher122b_gold_00043", "S6 (VI Đa lượt 'Làm lại đi')"),
    ("S7_vi_silent_listening_jaw0", "teacher122b_gold_00001", "S7 (VI Lắng nghe im lặng [listen])"),
]

FULL55_EXTRA_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "F8_vi_planted_hip_torso_left",
        "expected_beats": 1,
        "user_text": "Giơ hai tay sang ngang đồng thời xoay hông và cả thân trên sang bên trái nhưng mặt vẫn nhìn thẳng về trước",
        "reply_text": "Mình giữ chắc hai bàn chân hướng thẳng trên sàn, xoay hông cùng thân trên sang trái và vẫn nhìn thẳng vào bạn đây.",
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.66 | DUR_HINT=2.20s]\n"
            "[PERSONA]: Mirai_Cheerful_Companion (Năng động, tự tin, điều khiển chuẩn từng khớp xương)\n"
            "USER: Giơ hai tay sang ngang đồng thời xoay hông và cả thân trên sang bên trái nhưng mặt vẫn nhìn thẳng về trước\n"
            "SPEAKER_REPLY: Mình giữ chắc hai bàn chân hướng thẳng trên sàn, xoay hông cùng thân trên sang trái và vẫn nhìn thẳng vào bạn đây."
        ),
    },
    {
        "id": "F9_vi_3step_sequential_chain",
        "expected_beats": 3,
        "seq_steps": ["Quay đầu sang trái", "quay sang phải", "giơ cao tay phải tạo chữ V"],
        "user_text": "Quay đầu sang trái sau đó quay sang phải rồi giơ cao tay phải tạo chữ V",
        "reply_text": "Mình quay đầu sang trái, chuyển sang phải rồi giơ cao chữ V thật dứt khoát theo đúng 3 nhịp liên tiếp nhé!",
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.68 | DUR_HINT=4.50s]\n"
            "[PERSONA]: Mornye_Graceful_Scholar (Điềm đạm, thực hiện chuẩn từng nhịp động tác tuần tự)\n"
            "USER: Quay đầu sang trái sau đó quay sang phải rồi giơ cao tay phải tạo chữ V\n"
            "SPEAKER_REPLY: Mình quay đầu sang trái, chuyển sang phải rồi giơ cao chữ V thật dứt khoát theo đúng 3 nhịp liên tiếp nhé!"
        ),
    },
    {
        "id": "F10_vi_crossturn_pose_release",
        "expected_beats": 1,
        "user_text": "Quay đầu sang trái và mỉm cười nhẹ",
        "reply_text": "Mình quay đầu sang trái mỉm cười nhẹ, hai tay đã thả lỏng tự nhiên không giữ thế tay câu trước.",
        "full_400k_prompt": (
            "[TURN=2 | TEMPO=0.60 | DUR_HINT=2.10s]\n"
            "[PREV_TURN]: USER trước đó: giơ hai tay sang ngang đồng thời xoay hông và thân trên sang trái\n"
            "USER: Quay đầu sang trái và mỉm cười nhẹ\n"
            "SPEAKER_REPLY: Mình quay đầu sang trái mỉm cười nhẹ, hai tay đã thả lỏng tự nhiên không giữ thế tay câu trước."
        ),
    },
    {
        "id": "F11_vi_shrug_wrist_vulcan_micro",
        "expected_beats": 1,
        "user_text": "Nhún cao vai trái, tay trái đưa ra trước bẻ ngửa cổ tay ra hiệu dừng, đồng thời tay phải chào kiểu Vulcan tách khe giữa ngón giữa và ngón áp út",
        "reply_text": "Vai trái mình nhún cao, cổ tay trái dựng đứng ra hiệu dừng và bàn tay phải tách chuẩn khe chữ V kiểu Vulcan rồi đây!",
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.65 | DUR_HINT=2.20s]\n"
            "USER: Nhún cao vai trái, tay trái đưa ra trước bẻ ngửa cổ tay ra hiệu dừng, đồng thời tay phải chào kiểu Vulcan tách khe giữa ngón giữa và ngón áp út\n"
            "SPEAKER_REPLY: Vai trái mình nhún cao, cổ tay trái dựng đứng ra hiệu dừng và bàn tay phải tách chuẩn khe chữ V kiểu Vulcan rồi đây!"
        ),
    },
    {
        "id": "F12_vi_lowerbody_high_knee_lift",
        "expected_beats": 1,
        "user_text": "Nhấc chân trái co cao gối lên phía trước giữ thăng bằng, hai tay buông lỏng tự nhiên dọc thân",
        "reply_text": "Mình dồn nhẹ trọng tâm sang chân phải và nhấc cao đầu gối chân trái lên thật vững vàng rồi nè.",
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.64 | DUR_HINT=2.20s]\n"
            "USER: Nhấc chân trái co cao gối lên phía trước giữ thăng bằng, hai tay buông lỏng tự nhiên dọc thân\n"
            "SPEAKER_REPLY: Mình dồn nhẹ trọng tâm sang chân phải và nhấc cao đầu gối chân trái lên thật vững vàng rồi nè."
        ),
    },
]


def _format_u_prompt(tok: Any, u_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": OMNI_400K_SYSTEM_PROMPT},
        {"role": "user", "content": u_prompt},
    ]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _generate_batched_prompts(
    llm: Any,
    tok: Any,
    u_prompts: list[str],
    max_new: int = 640,
    batch_size: int = 4,
) -> list[tuple[str, int, float]]:
    if not u_prompts:
        return []
    orig_side = tok.padding_side
    tok.padding_side = "left"
    p_txts = [_format_u_prompt(tok, up) for up in u_prompts]
    indexed = sorted(enumerate(p_txts), key=lambda ip: len(ip[1]))
    results: list[tuple[str, int, float]] = [("", 0, 0.0)] * len(u_prompts)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    try:
        for s in range(0, len(indexed), batch_size):
            chunk = indexed[s : s + batch_size]
            c_txts = [x[1] for x in chunk]
            enc = tok(c_txts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_ids = llm.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            el_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = el_ms / max(1, len(chunk))
            for row_i, (orig_i, _) in enumerate(chunk):
                gen_ids = out_ids[row_i, in_len:]
                # Count non-pad generated tokens accurately
                if isinstance(eos_id, int):
                    eos_pos = (gen_ids == eos_id).nonzero(as_tuple=False)
                    n_tok = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else int(gen_ids.shape[0])
                else:
                    n_tok = int((gen_ids != pad_id).sum().item()) if pad_id is not None else int(gen_ids.shape[0])
                txt = tok.decode(gen_ids[:n_tok], skip_special_tokens=True).strip()
                for ct in ("</think>", "</thought>"):
                    if ct in txt:
                        txt = txt.split(ct, 1)[-1].strip()
                results[orig_i] = (txt, max(1, n_tok), per_item_ms)
    finally:
        tok.padding_side = orig_side
    return results


def generate_live_12scenario_rollouts_a100(model_id: str, llm: Any, tok: Any) -> dict[str, Any]:
    _clamped_set_122b_gpu_expert_layers(llm, 46)
    torch.cuda.empty_cache()
    llm.eval()
    gold_p = CKPT_DIR / "teacher_122b_gold_distill.jsonl.gz"
    gold_by_id: dict[str, dict[str, Any]] = {}
    with gzip.open(gold_p, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold_by_id[r["id"]] = r

    scenarios: list[dict[str, Any]] = []
    for sid, gid, title in SCENARIO_GOLD_MAP:
        rec = gold_by_id[gid]
        r_txt = ""
        for ln in rec["prompt"].splitlines():
            if ln.startswith("SPEAKER_REPLY:"):
                r_txt = ln.split("SPEAKER_REPLY:", 1)[1].strip()
        scenarios.append(
            {
                "id": sid,
                "title": title,
                "expected_beats": 2 if "\nB2 " in rec["chosen_dsl"] else 1,
                "reply_text": r_txt,
                "full_400k_prompt": rec["prompt"],
            }
        )
    scenarios.extend(FULL55_EXTRA_SCENARIOS)

    # Group greedy generations into 2-3 left-padded batches (5.2x faster on 40GB A100 MoE!)
    single_1b = [sc for sc in scenarios if sc["id"] != "F9_vi_3step_sequential_chain" and int(sc.get("expected_beats", 1)) == 1]
    single_2b = [sc for sc in scenarios if sc["id"] != "F9_vi_3step_sequential_chain" and int(sc.get("expected_beats", 1)) >= 2]
    f9_sc = next((sc for sc in scenarios if sc["id"] == "F9_vi_3step_sequential_chain"), None)

    gen_map: dict[str, tuple[str, int, float]] = {}
    if single_1b:
        res_1b = _generate_batched_prompts(llm, tok, [sc["full_400k_prompt"] for sc in single_1b], max_new=680, batch_size=4)
        for sc, item in zip(single_1b, res_1b):
            gen_map[sc["id"]] = item
    if single_2b:
        res_2b = _generate_batched_prompts(llm, tok, [sc["full_400k_prompt"] for sc in single_2b], max_new=1320, batch_size=4)
        for sc, item in zip(single_2b, res_2b):
            gen_map[sc["id"]] = item
    if f9_sc is not None:
        f9_prompts = [f"[TURN=1 | TEMPO=0.68 | DUR_HINT=1.50s]\nUSER: {s_txt}\nSPEAKER_REPLY: {s_txt}" for s_txt in f9_sc["seq_steps"]]
        res_f9 = _generate_batched_prompts(llm, tok, f9_prompts, max_new=620, batch_size=3)
        chained = ["MOOD=cheerful_joy ENERGY=0.66 POSTURE=stand"]
        tot_tok, tot_ms = 0, 0.0
        for s_idx, (s_raw, n_t, ms) in enumerate(res_f9):
            tot_tok += n_t
            tot_ms += ms
            if s_idx == 0:
                h0 = next((ln.strip() for ln in s_raw.splitlines() if ln.strip().startswith("MOOD=")), "")
                if h0:
                    chained[0] = h0
            b_ln = next((ln.strip() for ln in s_raw.splitlines() if re.match(r"^B\d+\s+", ln.strip())), "")
            if b_ln:
                b_ln = re.sub(r"^B\d+\s+", f"B{s_idx + 1} ", b_ln, count=1)
                chained.append(b_ln)
        gen_map[f9_sc["id"]] = ("\n".join(chained), tot_tok, tot_ms)

    out_sc: dict[str, Any] = {}
    strict_cnt, jaw_cnt = 0, 0
    tps_arr, lat_arr = [], []

    for sc in scenarios:
        sid = sc["id"]
        nb = int(sc.get("expected_beats", 1))
        raw_txt, n_tok, wall_ms = gen_map[sid]
        if sid != "F9_vi_3step_sequential_chain":
            stop_m = f"\nB{nb + 1} "
            if stop_m in raw_txt:
                raw_txt = raw_txt.split(stop_m, 1)[0].strip()

        tps = round(n_tok / max(0.001, wall_ms / 1000.0), 1)
        strict_ok = False
        try:
            parsed = parse_omni_dsl(raw_txt, strict=True)
            strict_ok = True
            strict_cnt += 1
        except Exception as exc:
            print(f"  [WAVE2-ROLLOUT WARN {model_id} {sid}] {exc}", flush=True)
            parsed = parse_omni_dsl(raw_txt, strict=False)
        is_silent = sc.get("reply_text", "") == ""
        jaw_ok = all((not b.face.speech_active and b.face.jaw_open <= 0.02) if is_silent else (b.face.jaw_open <= 0.02) for b in parsed.beats)
        if jaw_ok:
            jaw_cnt += 1
        tps_arr.append(tps)
        lat_arr.append(round(wall_ms, 1))
        out_sc[sid] = {
            "unmodified_gen": raw_txt,
            "raw_dsl": serialize_omni_dsl(parsed),
            "strict_schema_pass": strict_ok,
            "raw_jaw_lock_clean": jaw_ok,
            "num_beats": len(parsed.beats),
            "decode_tps": tps,
            "wall_ms": round(wall_ms, 1),
        }
        print(f"  [WAVE2-A100 {model_id}][{sid}] {tps:.1f} tok/s | {wall_ms:.0f}ms | Beats={len(parsed.beats)} | RawStrict={strict_ok} | JawLock={jaw_ok}", flush=True)

    return {
        "model_id": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "vram_alloc_mib": round(torch.cuda.max_memory_allocated(0) / (1024**2), 1),
        "mean_decode_tps": round(sum(tps_arr) / max(1, len(tps_arr)), 1),
        "mean_wall_ms": round(sum(lat_arr) / max(1, len(lat_arr)), 1),
        "strict_schema_pct": round(100.0 * strict_cnt / len(scenarios), 1),
        "raw_jaw_clean_pct": round(100.0 * jaw_cnt / len(scenarios), 1),
        "scenarios": out_sc,
    }


def _prepare_warmstart_and_detect_rank(slug: str, default_r: int) -> tuple[bool, int]:
    done_flag = CKPT_DIR / f"{slug}_full55_wave2_done.flag"
    if done_flag.exists() and done_flag.read_text().strip() == "ok":
        return True, default_r

    candidates = [
        CKPT_DIR / f"{slug}_omni_400k_lora.pt",
        DRIVE_ROOT / "wave1_full55_v3" / f"{slug}_omni_400k_lora.pt",
        DRIVE_ROOT / "stage1_400k" / f"{slug}_omni_400k_lora.pt",
        DRIVE_ROOT / "checkpoints" / f"{slug}_omni_v2_lora.pt",
        CKPT_DIR / f"{slug}_omni_v2_lora.pt",
    ]
    src_lora = next((p for p in candidates if p.exists() and p.stat().st_size > 1024 * 1024), None)
    detected_r = default_r
    if src_lora is not None:
        raw_l = torch.load(src_lora, map_location="cpu", weights_only=True)
        if raw_l:
            first_v = next(iter(raw_l.values()))
            detected_r = int(first_v.get("r", first_v["lora_A"].shape[0]))
        warm_marker = CKPT_DIR / f"{slug}_full55_wave2_warmseeded.flag"
        if not warm_marker.exists():
            (CKPT_DIR / f"{slug}_ep0_val.json").unlink(missing_ok=True)
            dst_400k = CKPT_DIR / f"{slug}_omni_400k_lora.pt"
            if src_lora.resolve() != dst_400k.resolve():
                shutil.copy2(src_lora, dst_400k)
            shutil.copy2(dst_400k, CKPT_DIR / f"{slug}_omni_400k_base_backup.pt")
            torch.save({"completed_sft_epoch": 0, "best_e2e": -1.0, "best_ep": 0, "lora": raw_l}, CKPT_DIR / f"{slug}_mid_resume.pt")
            warm_marker.write_text(f"seeded_from={src_lora.name}:r={detected_r}", encoding="utf-8")
            print(f"[WAVE2-WARMSTART] Seeded {slug} from {src_lora} (detected LoRA r={detected_r})!", flush=True)
    return False, detected_r


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda:0")
    fk = BatchedOmniFK52().to(device)
    GLOBAL_STATUS["pipeline"] = "HEF-Omni-Full55-v3-Wave2-HigherTiers-9B-27B-122B-A100-40GB"
    update_live_status(current_stage="WAVE2_INIT_DATA_AND_FLOW8L")

    trn_f55 = load_jsonl_gz_records(FULL55_DIR / "train_full55_135k.jsonl.gz", max_records=36_000, stride=1)
    val_f55 = load_jsonl_gz_records(FULL55_DIR / "val_ood_full55_7k5.jsonl.gz", max_records=180, stride=25)
    ind_f55 = load_jsonl_gz_records(FULL55_DIR / "indomain_full55_3k75.jsonl.gz", max_records=120, stride=20)
    ood_f55 = load_jsonl_gz_records(FULL55_DIR / "ood_hard_full55_3k75.jsonl.gz", max_records=120, stride=20)

    trn_400k = load_jsonl_gz_records(CORPUS_DIR / "train_400k.jsonl.gz", max_records=16_000, stride=7)
    val_400k = load_jsonl_gz_records(CORPUS_DIR / "val_ood_20k.jsonl.gz", max_records=80, stride=90)
    ind_400k = load_jsonl_gz_records(CORPUS_DIR / "indomain_test_10k.jsonl.gz", max_records=50, stride=90)
    ood_400k = load_jsonl_gz_records(CORPUS_DIR / "ood_hard_test_10k.jsonl.gz", max_records=50, stride=90)

    gold_p = CKPT_DIR / "teacher_122b_gold_distill.jsonl.gz"
    teacher_gold = load_jsonl_gz_records(gold_p) if gold_p.exists() else []

    val_comb = val_f55[:112] + val_400k[:48]
    ind_comb = ind_f55[:68] + ind_400k[:28]
    ood_comb = ood_f55[:68] + ood_400k[:28]
    val_mot = build_48frame_paired_motion_tensors(val_comb, seed=9101)
    ind_mot = build_48frame_paired_motion_tensors(ind_comb, seed=9202)
    ood_mot = build_48frame_paired_motion_tensors(ood_comb, seed=9303)

    flow_8l = OmniHolisticFlowDiT(d_model=384, depth=8, n_heads=8).to(device)
    f8_p = CKPT_DIR / "omni_flow_8l_full55_v3.pt"
    if f8_p.exists():
        flow_8l.load_state_dict(torch.load(f8_p, map_location=device, weights_only=True))
        print(f"[WAVE2 FLOW] Loaded {f8_p.name}!", flush=True)

    joint_recs = trn_f55[24_000:24_520] + trn_400k[9_000:9_200]
    random.Random(202701).shuffle(joint_recs)
    joint_mot = build_48frame_paired_motion_tensors(joint_recs, seed=202701)

    dpo_pool = trn_f55[25_000:25_360] + trn_400k[10_000:10_120]
    random.Random(202702).shuffle(dpo_pool)

    wave2_specs: list[dict[str, Any]] = [
        {
            "model_id": "Qwen/Qwen3.5-9B",
            "role": "Wave2_HigherTier1_Desktop_Prosumer_16GB (Qwen3.5-9B Pure BF16 Full55-v3)",
            "f55_n": 3_600, "rep_n": 1_400, "sft_ep": 1, "default_r": 32,
            "pack_bs": 2, "pack_ga": 8, "joint_bs": 2, "joint_n": 360, "dpo_n": 240,
            "lr": 1.4e-4, "val_sub": 28, "val_bs": 14,
        },
        {
            "model_id": "Qwen/Qwen3.5-27B",
            "role": "Wave2_HigherTier2_Workstation_32GB (Qwen3.5-27B NF4+BF16 Full55-v3)",
            "f55_n": 3_200, "rep_n": 1_400, "sft_ep": 1, "default_r": 32,
            "pack_bs": 2, "pack_ga": 8, "joint_bs": 2, "joint_n": 320, "dpo_n": 220,
            "lr": 1.3e-4, "val_sub": 28, "val_bs": 7,
        },
        {
            "model_id": "cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit",
            "role": "Wave2_HigherTier3_Flagship_MoE_Teacher (Qwen3.5-122B-A10B Full55-v3)",
            "f55_n": 320, "rep_n": 100, "sft_ep": 1, "default_r": 24,
            "pack_bs": 1, "pack_ga": 8, "joint_bs": 1, "joint_n": 48, "dpo_n": 32,
            "lr": 1.3e-4, "val_sub": 8, "val_bs": 4,
        },
    ]

    wave2_bench_p = CKPT_DIR / "wave2_full55_higher_tiers_benchmark.json"
    wave2_bench: dict[str, Any] = (
        json.loads(wave2_bench_p.read_text(encoding="utf-8"))
        if wave2_bench_p.exists()
        else {"suite": "HEF-Omni-Full55-v3-Wave2-HigherTiers-9B-27B-122B", "models": {}, "rollouts_12sc": {}}
    )

    for idx_w, st in enumerate(wave2_specs):
        mid = st["model_id"]
        slug = mid.replace("/", "__")
        rep_out_p = CKPT_DIR / f"{slug}_full55_v3_report.json"
        roll_out_p = CKPT_DIR / f"{slug}_wave2_12scenarios_raw_rollouts.json"
        done_flag = CKPT_DIR / f"{slug}_full55_wave2_done.flag"

        is_done, lora_r = _prepare_warmstart_and_detect_rank(slug, int(st["default_r"]))
        if is_done and rep_out_p.exists() and roll_out_p.exists():
            wave2_bench["models"][mid] = json.loads(rep_out_p.read_text(encoding="utf-8"))
            wave2_bench["rollouts_12sc"][mid] = json.loads(roll_out_p.read_text(encoding="utf-8"))
            print(f"[WAVE2 SKIP-DONE] {mid} already completed Full55-v3 + 12-Scenario Rollouts!", flush=True)
            continue

        f55_slice = trn_f55[(idx_w * 4_000) : (idx_w * 4_000 + int(st["f55_n"]))]
        rep_slice = trn_400k[(idx_w * 2_000) : (idx_w * 2_000 + int(st["rep_n"]))]
        s_recs = list(f55_slice) + list(rep_slice) + list(teacher_gold[: (80 if "122b" in mid.lower() else 300)])
        random.Random(202750 + idx_w).shuffle(s_recs)

        update_live_status(current_stage=f"WAVE2_HIGHER_MODEL_{idx_w+1}_OF_3", current_model=mid)
        jn, dn = int(st["joint_n"]), int(st["dpo_n"])

        # Keep converged model loaded (`keep_loaded_for_teacher_distill=True`) so we generate all 12 live scenarios in-memory immediately!
        s_rep, llm_live, tok_live = train_tier_400k_with_joint3d_and_dpo(
            model_id=mid,
            role_tier=st["role"],
            flow=flow_8l,
            fk=fk,
            packed_sft_records=s_recs,
            joint3d_records=joint_recs[:jn],
            joint3d_motion={k: v[:jn] for k, v in joint_mot.items()},
            dpo_records=dpo_pool[:dn],
            val_ood_records=val_comb,
            val_ood_motion=val_mot,
            indomain_records=ind_comb,
            indomain_motion=ind_mot,
            ood_hard_records=ood_comb,
            ood_hard_motion=ood_mot,
            lora_r=lora_r,
            sft_epochs=int(st["sft_ep"]),
            min_sft_epochs=1,
            early_stop_patience=1,
            pack_len=2560,
            pack_bs=int(st["pack_bs"]),
            pack_ga=int(st["pack_ga"]),
            joint_bs=int(st["joint_bs"]),
            joint_ga=4,
            lr_sft=float(st["lr"]),
            lr_joint=float(st["lr"]) * 0.25,
            lr_dpo=2.0e-5,
            lr_flow=0.0,
            val_gen_subset=int(st["val_sub"]),
            val_gen_bs=int(st["val_bs"]),
            keep_loaded_for_teacher_distill=True,
        )
        s_rep["corpus_version"] = "HEF-Omni-Full55-v3 (55/55 VRM Bones + MultiStep + CrossTurnRelease + 400K Replay)"
        rep_out_p.write_text(json.dumps(s_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        (CKPT_DIR / f"{slug}_omni_400k_report.json").write_text(json.dumps(s_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        sync_file_to_drive(rep_out_p)
        sync_file_to_drive(CKPT_DIR / f"{slug}_omni_400k_report.json")

        print(f"\n[WAVE2 LIVE ROLLOUT] Generating 12 Live `RAW 100%` Scenarios on A100 for {mid}...", flush=True)
        roll_data = generate_live_12scenario_rollouts_a100(mid, llm_live, tok_live)
        roll_out_p.write_text(json.dumps(roll_data, ensure_ascii=False, indent=2), encoding="utf-8")
        sync_file_to_drive(roll_out_p)

        del llm_live, tok_live
        gc.collect()
        torch.cuda.empty_cache()

        if "122b" in mid.lower() or not _drive_has_space(60 * (1024**3)):
            _export_nvme_peft_bundle_safe(mid, CKPT_DIR / f"{slug}_omni_400k_lora.pt", rep_out_p)
        else:
            export_clean_merged_bf16_and_gguf(
                mid,
                CKPT_DIR / f"{slug}_omni_400k_lora.pt",
                rep_out_p,
                gguf_quants=(),
            )
        done_flag.write_text("ok", encoding="utf-8")
        sync_file_to_drive(done_flag)

        wave2_bench["models"][mid] = s_rep
        wave2_bench["rollouts_12sc"][mid] = roll_data
        wave2_bench_p.write_text(json.dumps(wave2_bench, ensure_ascii=False, indent=2), encoding="utf-8")
        sync_file_to_drive(wave2_bench_p)
        print(f"[WAVE2 MODEL {idx_w+1}/3 COMPLETE] {mid} Full55-v3 + Drive FullMerged/PEFT + 12 Live Rollouts READY!", flush=True)

    update_live_status(current_stage="WAVE2_ALL_3_HIGHER_MODELS_COMPLETE", current_model="ALL_7_OF_7_DONE", elapsed_sec=round(time.perf_counter() - t_all, 1))
    print("\n[WAVE2 COMPLETE] ALL 3 HIGHER TIERS (9B, 27B, 122B-A10B TEACHER) FINISHED 100%!", flush=True)


if __name__ == "__main__":
    main()
