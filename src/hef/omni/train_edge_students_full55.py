"""Priority Wave 1 (`A100-40GB` CU-Optimal): Full-55-Bone / Full-DoF / Multi-Step Chain / Cross-Turn Isolation
Continual Co-Training & 1-Pass BF16->GGUF Export for ALL 4 Local `RTX 3050` Models + Both `FlowDiT 8L/4L` ONNX!

Execution Order (100% Focused on Perfecting the User's Local Machine Models FIRST):
  1. Synthesize & 10-Gate QA `150,000` `HEF-Omni-Full55-v3` samples (verifying `55/55` VRM bones active & `0` leakage).
  2. Warm-start `OmniHolisticFlowDiT-8L` & `4L-WebLite` from `omni_flow_*_400k.pt` and co-train on `16,000`
     48-frame Full-55-Bone + 400K-Replay windows -> export `omni_holistic_flow_8l.onnx` & `4l.onnx` immediately!
  3. Warm-start & Continual Fine-Tune (`Pure BF16` + `Joint-3D` + `RPO-DPO` with Cross-Turn Pose-Bleed & Turntable Hard Negatives
     + Raw-OOD Early Stopping on Combined `Val_OOD_Full55 + Val_OOD_400K` + 1-Pass `BF16 -> GGUF`):
       - Local Model 1/4: `Qwen/Qwen3.5-4B` -> `qwen35_4b_omni_v2_q3_k_m.gguf` (Slim `q4_K` emb `2.04 GiB`) & `q4_k_m.gguf`
       - Local Model 2/4: `Qwen/Qwen3.5-2B` -> `qwen35_2b_omni_v2_q4_k_m.gguf` (`1.23 GiB`)
       - Local Model 3/4: `Qwen/Qwen3.5-0.8B` -> `qwen35_08b_omni_v2_q5_k_m.gguf` (`568 MB`)
       - Local Model 4/4: `google/gemma-4-E2B-it` -> `gemma4_e2b_omni_v2_q3_k_s.gguf` (`~1.88 GiB`)
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import random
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

from hef_omni.omni_corpus_full55_v3 import build_and_qa_full55_v3_corpus
from hef_omni.omni_flow_and_cotrainer import (
    OmniHolisticFlowDiT,
    build_48frame_paired_motion_tensors,
    load_jsonl_gz_records,
    pretrain_omni_flow_foundation,
)
from hef_omni.omni_schema import BatchedOmniFK52
import hef_omni.run_a100_400k_teacher_distill_and_students as base_runner
from hef_omni.run_a100_400k_teacher_distill_and_students import (
    CKPT_DIR,
    CORPUS_DIR,
    GLOBAL_STATUS,
    export_clean_merged_bf16_and_gguf,
    export_onnx_verified,
    prewarm_fla_triton_autotune_cache,
    sync_file_to_drive,
    train_tier_400k_with_joint3d_and_dpo,
    update_live_status,
)

FULL55_DIR = Path("/content/omni_corpus_full55_v3")


def _seed_warmstart_from_400k_lora(slug: str) -> bool:
    """Seeds `{slug}_Full55_mid_resume.pt` from `{slug}_omni_400k_lora.pt` if Full55 hasn't started yet."""
    done_flag = CKPT_DIR / f"{slug}_full55_wave1_done.flag"
    if done_flag.exists():
        return True
    mid_p = CKPT_DIR / f"{slug}_mid_resume.pt"
    warm_marker = CKPT_DIR / f"{slug}_full55_warmseeded.flag"
    src_400k = CKPT_DIR / f"{slug}_omni_400k_lora.pt"
    # Remove old 400K ep0 cache so Ep0 measures honest pre-Full55 score on the new Full55+400K OOD set!
    (CKPT_DIR / f"{slug}_ep0_val.json").unlink(missing_ok=True)
    if not warm_marker.exists() and src_400k.exists():
        shutil.copy2(src_400k, CKPT_DIR / f"{slug}_omni_400k_base_backup.pt")
        raw_l = torch.load(src_400k, map_location="cpu", weights_only=True)
        torch.save({"completed_sft_epoch": 0, "best_e2e": -1.0, "best_ep": 0, "lora": raw_l}, mid_p)
        warm_marker.write_text("seeded", encoding="utf-8")
        print(f"[FULL55-WARMSTART] Seeded {slug} directly from converged 400K LoRA ({src_400k.name})!", flush=True)
    return False


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda:0")
    fk = BatchedOmniFK52().to(device)
    GLOBAL_STATUS["pipeline"] = "HEF-Omni-Full55-v3-Wave1-Local-RTX3050-Priority-A100-40GB"
    update_live_status(current_stage="WAVE1_STEP1_BUILD_AND_10GATE_QA_150K_FULL55_CORPUS")

    # 1. Build & 10-Gate QA the 150,000 Full-55-Bone Mastery Corpus
    qa_rep_p = FULL55_DIR / "corpus_full55_v3_qa_report.json"
    if not (FULL55_DIR / "train_full55_135k.jsonl.gz").exists() or not qa_rep_p.exists():
        corpus_qa = build_and_qa_full55_v3_corpus(FULL55_DIR, total_samples=150_000)
    else:
        corpus_qa = json.loads(qa_rep_p.read_text(encoding="utf-8"))
        print("[FULL55-QA CACHED] Loaded verified 150,000 Full-55-Bone corpus!", flush=True)
    sync_file_to_drive(qa_rep_p)

    prewarm_fla_triton_autotune_cache()

    # Load Full55-v3 + 400K Replay + 122B Teacher Gold
    trn_f55 = load_jsonl_gz_records(FULL55_DIR / "train_full55_135k.jsonl.gz", max_records=45_000, stride=1)
    val_f55 = load_jsonl_gz_records(FULL55_DIR / "val_ood_full55_7k5.jsonl.gz", max_records=180, stride=25)
    ind_f55 = load_jsonl_gz_records(FULL55_DIR / "indomain_full55_3k75.jsonl.gz", max_records=120, stride=20)
    ood_f55 = load_jsonl_gz_records(FULL55_DIR / "ood_hard_full55_3k75.jsonl.gz", max_records=120, stride=20)

    trn_400k = load_jsonl_gz_records(CORPUS_DIR / "train_400k.jsonl.gz", max_records=18_000, stride=7)
    val_400k = load_jsonl_gz_records(CORPUS_DIR / "val_ood_20k.jsonl.gz", max_records=80, stride=90)
    ind_400k = load_jsonl_gz_records(CORPUS_DIR / "indomain_test_10k.jsonl.gz", max_records=50, stride=90)
    ood_400k = load_jsonl_gz_records(CORPUS_DIR / "ood_hard_test_10k.jsonl.gz", max_records=50, stride=90)

    gold_p = CKPT_DIR / "teacher_122b_gold_distill.jsonl.gz"
    teacher_gold = load_jsonl_gz_records(gold_p) if gold_p.exists() else []
    print(
        f"[WAVE1 DATA READY] Full55_Train={len(trn_f55):,d} + Replay_400K={len(trn_400k):,d} + Teacher122B_Gold={len(teacher_gold):,d}",
        flush=True,
    )

    # Combined Evaluation Sets (70% Full-55-Bone New DoFs/Chains/Pose-Release + 30% 400K Persona/Subtext Regression Guard!)
    val_comb = val_f55[:112] + val_400k[:48]
    ind_comb = ind_f55[:68] + ind_400k[:28]
    ood_comb = ood_f55[:68] + ood_400k[:28]
    val_mot = build_48frame_paired_motion_tensors(val_comb, seed=9101)
    ind_mot = build_48frame_paired_motion_tensors(ind_comb, seed=9202)
    ood_mot = build_48frame_paired_motion_tensors(ood_comb, seed=9303)

    # 2. Continual Co-Training of `OmniHolisticFlowDiT-8L` & `4L-WebLite` on ALL 55 VRM Bones!
    update_live_status(current_stage="WAVE1_STEP2_FLOWDIT_FULL55_COTRAIN_AND_ONNX")
    flow_8l = OmniHolisticFlowDiT(d_model=384, depth=8, n_heads=8).to(device)
    flow_4l = OmniHolisticFlowDiT(d_model=256, depth=4, n_heads=8).to(device)

    for fl_obj, cand_names in (
        (flow_8l, ("omni_flow_8l_full55_v3.pt", "omni_flow_8l_400k_cotrained.pt", "omni_flow_8l_400k.pt")),
        (flow_4l, ("omni_flow_4l_full55_v3.pt", "omni_flow_4l_400k_cotrained.pt", "omni_flow_4l_400k.pt")),
    ):
        for cn in cand_names:
            cp = CKPT_DIR / cn
            if cp.exists():
                fl_obj.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
                print(f"[FLOW WARMSTART] Loaded {cp.name}!", flush=True)
                break

    f8_v3_p = CKPT_DIR / "omni_flow_8l_full55_v3.pt"
    f4_v3_p = CKPT_DIR / "omni_flow_4l_full55_v3.pt"
    if not (f8_v3_p.exists() and f4_v3_p.exists()):
        flow_mix_recs = trn_f55[:11_200] + trn_400k[:4_800]
        random.Random(202655).shuffle(flow_mix_recs)
        print("[FLOW-FULL55] Compiling 16,000 48-frame 55-bone trajectories (70% Full55 + 30% 400K Replay)...", flush=True)
        flow_mot_16k = build_48frame_paired_motion_tensors(flow_mix_recs, seed=202655)
        f8_m = pretrain_omni_flow_foundation(flow_8l, fk, flow_mot_16k, val_mot, device, epochs=12, distill_2step_epochs=5, batch_size=512, lr=1.8e-4)
        f4_m = pretrain_omni_flow_foundation(flow_4l, fk, flow_mot_16k, val_mot, device, epochs=14, distill_2step_epochs=5, batch_size=512, lr=2.2e-4)
        torch.save(flow_8l.state_dict(), f8_v3_p)
        torch.save(flow_4l.state_dict(), f4_v3_p)
        sync_file_to_drive(f8_v3_p)
        sync_file_to_drive(f4_v3_p)
        del flow_mot_16k
        gc.collect()
        torch.cuda.empty_cache()
    else:
        f8_m = {"status": "resumed_full55_v3"}
        f4_m = {"status": "resumed_full55_v3"}

    onnx_4l_info = export_onnx_verified(flow_4l, CKPT_DIR / "omni_holistic_flow_4l.onnx")
    onnx_8l_info = export_onnx_verified(flow_8l, CKPT_DIR / "omni_holistic_flow_8l.onnx")
    print(f"[ONNX-FULL55-READY] 4L={onnx_4l_info} | 8L={onnx_8l_info}", flush=True)

    # Build Joint-3D (720 windows) & RPO-DPO (480 pairs: 75% Full55 Cross-Turn/Turntable/MultiBeat + 25% 400K Jaw/Finger!)
    joint_recs = trn_f55[12_000:12_520] + trn_400k[5_000:5_200]
    random.Random(202666).shuffle(joint_recs)
    joint_mot = build_48frame_paired_motion_tensors(joint_recs, seed=202666)

    dpo_pool = trn_f55[13_000:13_360] + trn_400k[6_000:6_120]
    random.Random(202677).shuffle(dpo_pool)

    # 3. Priority Wave 1 Ladder: ONLY the 4 Local `RTX 3050` Models FIRST!
    local_wave1_specs: list[dict[str, Any]] = [
        {
            "model_id": "Qwen/Qwen3.5-4B",
            "role": "Wave1_Local_Priority1_RTX3050_Flagship (Qwen3.5-4B Full55-v3 -> Slim Q3_K_M 2.04GiB & Q4_K_M)",
            "use_8l": True, "f55_n": 4_800, "rep_n": 1_800, "sft_ep": 2, "lora_r": 32,
            "pack_bs": 3, "pack_ga": 5, "joint_bs": 4, "joint_n": 560, "dpo_n": 360, "lr": 1.6e-4, "val_sub": 28, "val_bs": 14,
            "gguf": (("qwen35_4b_omni_v2_q3_k_m.gguf", "Q3_K_M"), ("qwen35_4b_omni_v2_q4_k_m.gguf", "Q4_K_M")),
        },
        {
            "model_id": "Qwen/Qwen3.5-2B",
            "role": "Wave1_Local_Priority2_RTX3050_SweetSpot_90tps (Qwen3.5-2B Full55-v3 -> Q4_K_M)",
            "use_8l": True, "f55_n": 5_200, "rep_n": 2_000, "sft_ep": 2, "lora_r": 32,
            "pack_bs": 4, "pack_ga": 4, "joint_bs": 6, "joint_n": 560, "dpo_n": 360, "lr": 1.8e-4, "val_sub": 28, "val_bs": 14,
            "gguf": (("qwen35_2b_omni_v2_q4_k_m.gguf", "Q4_K_M"),),
        },
        {
            "model_id": "Qwen/Qwen3.5-0.8B",
            "role": "Wave1_Local_Priority3_RTX3050_UltraFast_133tps (Qwen3.5-0.8B Full55-v3 -> Q5_K_M)",
            "use_8l": False, "f55_n": 5_600, "rep_n": 2_200, "sft_ep": 2, "lora_r": 32,
            "pack_bs": 6, "pack_ga": 3, "joint_bs": 8, "joint_n": 560, "dpo_n": 360, "lr": 2.0e-4, "val_sub": 28, "val_bs": 14,
            "gguf": (("qwen35_08b_omni_v2_q5_k_m.gguf", "Q5_K_M"),),
        },
        {
            "model_id": "google/gemma-4-E2B-it",
            "role": "Wave1_Local_Priority4_RTX3050_CrossFamily_Edge (Gemma-4-E2B Full55-v3 -> Q3_K_S)",
            "use_8l": False, "f55_n": 5_200, "rep_n": 2_200, "sft_ep": 2, "lora_r": 24,
            "pack_bs": 2, "pack_ga": 8, "joint_bs": 2, "joint_n": 480, "dpo_n": 320, "lr": 1.7e-4, "val_sub": 28, "val_bs": 7,
            "gguf": (("gemma4_e2b_omni_v2_q3_k_s.gguf", "Q3_K_S"),),
        },
    ]

    wave1_bench_p = CKPT_DIR / "wave1_full55_local_benchmark.json"
    wave1_bench: dict[str, Any] = (
        json.loads(wave1_bench_p.read_text(encoding="utf-8"))
        if wave1_bench_p.exists()
        else {
            "suite": "HEF-Omni-Full55-v3-Wave1-Local-RTX3050",
            "corpus_qa": corpus_qa.get("gate9_55_bone_variance_audit", {}),
            "flow_full55": {"8L": f8_m, "4L": f4_m, "onnx_8l": onnx_8l_info, "onnx_4l": onnx_4l_info},
            "models": {},
        }
    )

    for idx_m, st in enumerate(local_wave1_specs):
        mid = st["model_id"]
        slug = mid.replace("/", "__")
        rep_out_p = CKPT_DIR / f"{slug}_full55_v3_report.json"
        done_flag = CKPT_DIR / f"{slug}_full55_wave1_done.flag"
        if _seed_warmstart_from_400k_lora(slug) and rep_out_p.exists():
            wave1_bench["models"][mid] = json.loads(rep_out_p.read_text(encoding="utf-8"))
            print(f"[WAVE1 SKIP-DONE] {mid} already finished Full55-v3 + GGUF!", flush=True)
            continue

        f55_slice = trn_f55[(idx_m * 3_000) : (idx_m * 3_000 + st["f55_n"])]
        rep_slice = trn_400k[(idx_m * 1_500) : (idx_m * 1_500 + st["rep_n"])]
        s_recs = list(f55_slice) + list(rep_slice) + (list(teacher_gold) * 2)
        random.Random(202690 + idx_m).shuffle(s_recs)

        update_live_status(current_stage=f"WAVE1_LOCAL_MODEL_{idx_m+1}_OF_4", current_model=mid)
        jn = int(st["joint_n"])
        dn = int(st["dpo_n"])
        s_rep, _, _ = train_tier_400k_with_joint3d_and_dpo(
            model_id=mid,
            role_tier=st["role"],
            flow=flow_8l if st["use_8l"] else flow_4l,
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
            lora_r=st["lora_r"],
            sft_epochs=st["sft_ep"],
            min_sft_epochs=1,
            early_stop_patience=1,
            pack_len=2560,
            pack_bs=st["pack_bs"],
            pack_ga=st["pack_ga"],
            joint_bs=st["joint_bs"],
            joint_ga=4,
            lr_sft=st["lr"],
            lr_joint=st["lr"] * 0.25,
            lr_dpo=2.4e-5,
            lr_flow=8.0e-6,
            val_gen_subset=st["val_sub"],
            val_gen_bs=st["val_bs"],
            keep_loaded_for_teacher_distill=False,
        )
        s_rep["corpus_version"] = "HEF-Omni-Full55-v3 (55/55 VRM Bones + MultiStep + CrossTurnRelease + 400K Replay)"
        rep_out_p.write_text(json.dumps(s_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        # Also update `{slug}_omni_400k_report.json` so local studio recognizes the upgraded 400K+Full55 checkpoint seamlessly
        (CKPT_DIR / f"{slug}_omni_400k_report.json").write_text(json.dumps(s_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        sync_file_to_drive(rep_out_p)
        sync_file_to_drive(CKPT_DIR / f"{slug}_omni_400k_report.json")

        export_clean_merged_bf16_and_gguf(
            mid,
            CKPT_DIR / f"{slug}_omni_400k_lora.pt",
            rep_out_p,
            gguf_quants=st["gguf"],
        )
        done_flag.write_text("ok", encoding="utf-8")
        sync_file_to_drive(done_flag)

        wave1_bench["models"][mid] = s_rep
        wave1_bench["onnx_exports"] = {
            "WebLite_4L": export_onnx_verified(flow_4l, CKPT_DIR / "omni_holistic_flow_4l.onnx"),
            "Server_8L": export_onnx_verified(flow_8l, CKPT_DIR / "omni_holistic_flow_8l.onnx"),
        }
        wave1_bench_p.write_text(json.dumps(wave1_bench, ensure_ascii=False, indent=2), encoding="utf-8")
        sync_file_to_drive(wave1_bench_p)
        print(f"[WAVE1 MODEL {idx_m+1}/4 COMPLETE] {mid} Full-55-Bone GGUF & ONNX READY!", flush=True)

    update_live_status(current_stage="WAVE1_ALL_4_LOCAL_MODELS_COMPLETE", current_model="DONE", elapsed_sec=round(time.perf_counter() - t_all, 1))
    print("\n[WAVE1 COMPLETE] ALL 4 LOCAL RTX-3050 MODELS + FULL-55-BONE FLOWDIT 8L/4L ONNX FINISHED 100%!", flush=True)


if __name__ == "__main__":
    main()
