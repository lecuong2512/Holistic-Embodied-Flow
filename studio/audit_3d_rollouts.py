"""Audits downloaded Colab A100 Wave 2 `RAW 100%` 12-Scenario Rollouts (`9B`, `27B`, `122B Teacher`)
through the exact same local `omni_holistic_flow_8l.onnx` + 55-Bone FK52 validator (`_compute_stream_metrics`
& `_audit_full55_specific_checks`) and merges them into `wave1_full55_live_rtx3050_qa.json` for 4-view `.mp4` capture!
"""

from __future__ import annotations

import datetime
import gzip
import json
import shutil
import sys
from pathlib import Path
from typing import Any

QA_ROOT = Path(r"D:\Projects\DATN\HEF_Standalone_QA")
HEF_REPO = Path(r"D:\Projects\DATN\Holistic-Embodied-Flow")
for _p in (str(QA_ROOT), str(HEF_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omni_vrm_engine import OMNI_FLOW_MGR, compile_omni_plan_to_vrm_stream, parse_omni_dsl, serialize_omni_dsl
from run_completed_400k_live_qa import SCENARIO_GOLD_MAP, _compute_stream_metrics, _extract_user_and_reply
from run_wave1_full55_live_qa import FULL55_EXTRA_SCENARIOS, _audit_full55_specific_checks

WAVE2_SPECS = [
    ("9b_a100", "Qwen/Qwen3.5-9B", "Qwen__Qwen3.5-9B", "9B Pure-BF16 (Full55-v3 · A100)"),
    ("27b_a100", "Qwen/Qwen3.5-27B", "Qwen__Qwen3.5-27B", "27B NF4+BF16 (Full55-v3 · A100)"),
    ("122b_a100", "Qwen/Qwen3.5-122B-A10B", "cyankiwi__Qwen3.5-122B-A10B-AWQ-4bit", "122B-A10B Teacher (Full55-v3 · A100)"),
]

SHORT_LABEL_MAP = {
    "122b_a100": "122B-A10B Teacher (Full55-v3 · A100)",
    "27b_a100": "27B NF4+BF16 (Full55-v3 · A100)",
    "9b_a100": "9B Pure-BF16 (Full55-v3 · A100)",
    "4b_q4": "4B Q4_K_M MaxPrec (Full55-v3)",
    "4b": "4B Slim Q3_K_M (Full55-v3)",
    "gemma4_e2b": "Gemma-4-E2B Q4_K_M+F16-PLE (Full55-v3)",
    "2b": "2B Q4_K_M (Full55-v3)",
    "0.8b": "0.8B Q5_K_M (Full55-v3)",
    "2b_400k_baseline": "2B Q4_K_M (400K Đối chứng trước Full55)",
}


def sync_live_studio_comparison_catalogs(bench: dict[str, Any]) -> None:
    """Rebuilds `all_7_models_live_comparison.json` (12 scenarios: S1..S7 + F8..F12)
    and refreshes `master_omni_400k_benchmark.json` from all completed `*_full55_v3_report.json` files.
    """
    ck = QA_ROOT / "checkpoints"
    live_p = ck / "all_7_models_live_comparison.json"
    archive_p = ck / "all_7_models_400k_archive.json"
    if live_p.exists() and not archive_p.exists():
        shutil.copy2(live_p, archive_p)

    # 1. Build 12-scenario metadata catalog (S1..S7 from teacher gold + F8..F12 from FULL55_EXTRA_SCENARIOS)
    gold_by_id: dict[str, dict[str, Any]] = {}
    gold_p = ck / "teacher_122b_gold_distill.jsonl.gz"
    if gold_p.exists():
        with gzip.open(gold_p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                gold_by_id[r["id"]] = r

    scenario_catalog: list[dict[str, Any]] = []
    sc_meta_by_id: dict[str, dict[str, Any]] = {}
    for ex in FULL55_EXTRA_SCENARIOS:
        meta = {
            "id": ex["id"],
            "title": ex["title"],
            "lang": ex.get("lang", "vi"),
            "domain": ex.get("domain", "full55"),
            "user_text": ex["user_text"],
            "reply_text": ex["reply_text"],
            "dur_sec": float(ex.get("dur_sec", 2.2)),
        }
        scenario_catalog.append({"id": meta["id"], "title": meta["title"], "lang": meta["lang"], "domain": meta["domain"]})
        sc_meta_by_id[meta["id"]] = meta

    for sid, gid, title in SCENARIO_GOLD_MAP:
        rec = gold_by_id.get(gid, {})
        u_txt, r_txt, dur_s = _extract_user_and_reply(rec.get("prompt", "")) if rec else (title, "", 2.5)
        meta = {
            "id": sid,
            "title": title,
            "lang": "en" if "_en_" in sid else "vi",
            "domain": "400k_bilingual",
            "user_text": u_txt,
            "reply_text": r_txt,
            "dur_sec": float(dur_s),
        }
        scenario_catalog.append({"id": meta["id"], "title": meta["title"], "lang": meta["lang"], "domain": meta["domain"]})
        sc_meta_by_id[meta["id"]] = meta

    # 2. Convert every Full55-v3 / wave benchmark entry into Studio 7-tier format
    out_models: list[dict[str, Any]] = []
    present_keys: set[str] = set()
    for m in bench.get("models", []):
        k = str(m["key"])
        present_keys.add(k)
        is_a100 = k.endswith("_a100")
        vram_mib = float(m.get("vram_mib", 0.0))
        vram_gb = round(vram_mib / 1024.0, 2) if vram_mib > 0 else 0.0
        jerks: list[float] = []
        eyes: list[float] = []
        sc_out: dict[str, Any] = {}
        for sid, sd in (m.get("scenarios") or {}).items():
            sm = sc_meta_by_id.get(sid, {"user_text": sid, "reply_text": "", "dur_sec": 2.5})
            qm = sd.get("qa_3d_raw") or sd.get("qa_3d_raw_ungrounded") or {}
            if "rms_major_jerk_deg_s3" in qm:
                jerks.append(float(qm["rms_major_jerk_deg_s3"]))
            if "max_vrm1_eye_deg" in qm:
                eyes.append(float(qm["max_vrm1_eye_deg"]))
            sc_out[sid] = {
                "user_text": sm["user_text"],
                "reply_text": sm["reply_text"],
                "dur_sec": sm["dur_sec"],
                "raw_dsl": sd["raw_dsl"],
                "strict_schema_pass": bool(sd.get("strict_schema_pass", True)),
                "raw_jaw_lock_clean": bool(sd.get("raw_jaw_lock_clean", True)),
                "num_beats": int(sd.get("num_beats", 1)),
                "decode_tps": float(sd.get("decode_tps", m.get("mean_decode_tps", 0.0))),
                "wall_ms": float(sd.get("wall_ms", m.get("mean_wall_ms", 0.0))),
                "qa_3d_raw": qm,
                "full55_checks": sd.get("full55_checks") or {},
            }
        short_lbl = SHORT_LABEL_MAP.get(k, str(m.get("label", k)))
        out_models.append(
            {
                "model_id": k,
                "short_key": k,
                "base_hf_id": str(m.get("hf_id", k)),
                "short_label": short_lbl,
                "display_name": f"{m.get('hf_id', k)} — {short_lbl}",
                "run_host": "Colab A100 40GB" if is_a100 else "Local RTX 3050",
                "hw_short": "Colab A100" if is_a100 else "Local RTX 3050",
                "is_local_runnable": not is_a100,
                "is_full55": bool(m.get("is_full55", True)),
                "vram_mib": vram_mib,
                "vram_gb": vram_gb,
                "mean_decode_tps": float(m.get("mean_decode_tps", 0.0)),
                "mean_wall_ms": float(m.get("mean_wall_ms", 0.0)),
                "schema_pass_pct": float(m.get("strict_schema_pct", 100.0)),
                "raw_jaw_clean_pct": float(m.get("raw_jaw_clean_pct", 100.0)),
                "mean_3d_jerk": round(sum(jerks) / max(1, len(jerks)), 1),
                "max_vrm_eye_deg": round(max(eyes) if eyes else 0.0, 2),
                "scenarios": sc_out,
            }
        )

    # 3. Preserve archived 400K fallback rows for 122B / 27B until their Full55-v3 rollouts arrive
    if archive_p.exists():
        arch = json.loads(archive_p.read_text(encoding="utf-8"))
        arch_by_key: dict[str, dict[str, Any]] = {}
        for am in arch.get("models", []):
            for ak in (am.get("short_key"), am.get("model_id"), am.get("base_hf_id")):
                if ak:
                    arch_by_key[str(ak)] = am
        pending_fallbacks = [
            ("122b_a100", "Qwen/Qwen3.5-122B-A10B", "122B-A10B Teacher (400K — Đang train Full55-v3)"),
            ("27b_a100", "Qwen/Qwen3.5-27B", "27B (400K — Đang train Full55-v3)"),
        ]
        for pkey, phf, plbl in pending_fallbacks:
            matched = arch_by_key.get(pkey) or arch_by_key.get(phf)
            if pkey not in present_keys and matched is not None:
                am = dict(matched)
                am["model_id"] = pkey
                am["short_key"] = pkey
                am["short_label"] = plbl
                am["display_name"] = f"{phf} — {plbl}"
                am["is_full55"] = False
                out_models.append(am)

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus": "HEF-Omni-Full55-v3 (55/55 VRM Bones + MultiStep + CrossTurnRelease + 400K Bilingual)",
        "local_gpu": "NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB GDDR6 · Vulkan0 NV_coopmat2v)",
        "cloud_gpu": "Google Colab Pro+ NVIDIA A100-SXM4-40GB (Wave 2 Higher Tiers)",
        "scenarios": scenario_catalog,
        "scenario_catalog": scenario_catalog,
        "models": out_models,
    }
    live_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STUDIO-SYNC] Rebuilt {live_p.name} ({len(out_models)} models x {len(scenario_catalog)} scenarios)!", flush=True)

    # 4. Sync master_omni_400k_benchmark.json with latest *_full55_v3_report.json metrics
    master_p = ck / "master_omni_400k_benchmark.json"
    master_d = json.loads(master_p.read_text(encoding="utf-8")) if master_p.exists() else {"models": {}}
    master_d.setdefault("models", {})
    updated_reps = 0
    for rp in sorted(ck.glob("*_full55_v3_report.json")):
        try:
            rd = json.loads(rp.read_text(encoding="utf-8"))
            mid = rd.get("model_id")
            if mid:
                master_d["models"][mid] = rd
                updated_reps += 1
        except Exception:
            pass
    if updated_reps:
        master_p.write_text(json.dumps(master_d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[MASTER-SYNC] Updated {master_p.name} with {updated_reps} Full55-v3 reports!", flush=True)


def main() -> None:
    OMNI_FLOW_MGR.set_variant("8l")
    bench_p = QA_ROOT / "checkpoints" / "wave1_full55_live_rtx3050_qa.json"
    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    by_key: dict[str, dict[str, Any]] = {m["key"]: m for m in bench.get("models", [])}

    for key, hf_id, slug, label in WAVE2_SPECS:
        roll_p = QA_ROOT / "checkpoints" / f"{slug}_wave2_12scenarios_raw_rollouts.json"
        if not roll_p.exists():
            continue
        roll = json.loads(roll_p.read_text(encoding="utf-8"))
        sc_out: dict[str, Any] = {}
        print(f"\n=== [WAVE2 3D AUDIT] {label} ({roll['mean_decode_tps']} tok/s on {roll.get('gpu', 'A100')}) ===", flush=True)
        for sid, sdata in roll["scenarios"].items():
            is_silent = sid == "S7_vi_silent_listening_jaw0"
            parsed = parse_omni_dsl(sdata["raw_dsl"], strict=False)
            stream_raw = compile_omni_plan_to_vrm_stream(parsed, None, 30, 0.14, True)
            qm_raw = _compute_stream_metrics(stream_raw, is_silent=is_silent)
            f55_chk = _audit_full55_specific_checks(sid, parsed, stream_raw)
            sc_out[sid] = {
                "raw_dsl": serialize_omni_dsl(parsed),
                "strict_schema_pass": bool(sdata["strict_schema_pass"]),
                "raw_jaw_lock_clean": bool(sdata["raw_jaw_lock_clean"]),
                "num_beats": int(sdata["num_beats"]),
                "decode_tps": float(sdata["decode_tps"]),
                "wall_ms": float(sdata["wall_ms"]),
                "qa_3d_raw": qm_raw,
                "full55_checks": f55_chk,
            }
            print(
                f"  [{sid}] {sdata['decode_tps']:.1f} tok/s | Beats={sdata['num_beats']} | "
                f"RawStrict={sdata['strict_schema_pass']} | JawLock={sdata['raw_jaw_lock_clean']} | "
                f"Jerk={qm_raw['rms_major_jerk_deg_s3']} | {f55_chk}",
                flush=True,
            )

        by_key[key] = {
            "key": key,
            "hf_id": hf_id,
            "label": label,
            "is_full55": True,
            "vram_mib": float(roll.get("vram_alloc_mib", 0.0)),
            "mean_decode_tps": float(roll["mean_decode_tps"]),
            "mean_wall_ms": float(roll["mean_wall_ms"]),
            "strict_schema_pct": float(roll["strict_schema_pct"]),
            "raw_jaw_clean_pct": float(roll["raw_jaw_clean_pct"]),
            "scenarios": sc_out,
        }

    ordered_keys = ["122b_a100", "27b_a100", "9b_a100", "4b_q4", "4b", "gemma4_e2b", "2b", "0.8b", "2b_400k_baseline"]
    bench["models"] = [by_key[k] for k in ordered_keys if k in by_key]
    bench_p.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[WAVE2 AUDIT SAVED] {bench_p} ({len(bench['models'])} total entries)", flush=True)
    sync_live_studio_comparison_catalogs(bench)


if __name__ == "__main__":
    main()
