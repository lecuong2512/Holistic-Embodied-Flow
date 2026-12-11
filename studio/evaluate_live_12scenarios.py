"""Wave 1 Local RTX 3050 Full-55-Bone + Multi-Step Chain + Cross-Turn Pose-Release Live QA Runner (`Grounder = OFF` Raw 100% + Grounded).

Evaluates all completed Wave 1 `HEF-Omni-Full55-v3` Local RTX 3050 GGUF models (`0.8B Q5_K_M`, `2B Q4_K_M`,
`Gemma-4-E2B Q3_K_S`, `4B Q3_K_M`, `4B Q4_K_M`) across 12 rigorous bilingual scenarios:
  - `S1..S7`: 400K Bilingual Persona, Subtext, 30-Finger V-Sign, Half-Asym Eyelid, Differential Speed, `"Làm lại đi"` Retry, and Silent Listening Jaw-Lock (`0.000`).
  - `F8`: Planted-Foot Hip & Upper-Torso Left Rotation (`pelvis_yaw_deg != 0`, `step_dyaw_deg == 0`, `LeftFoot/RightFoot = 0.0°` on floor!) + Head Forward Counter-Yaw.
  - `F9`: 3-Step Sequential Multi-Organ Chain (`"Quay đầu sang trái sau đó quay sang phải rồi giơ tay phải chữ V"` -> native `B1 -> B2 -> B3`!).
  - `F10`: Cross-Turn `[PREV_TURN]` Pose-Release (`[PREV_TURN]` had both arms horizontal `side_t_pose`; new turn `"Quay đầu sang trái"` MUST release `LA=relaxed_side, RA=relaxed_side`!).
  - `F11`: Full-55-Bone Micro-Joints (`LeftShoulder shrug`, `LeftWrist Stop extension`, `RightHand Vulcan splay_4`).
  - `F12`: Lower-Body 3-Axis Single-Leg High-Knee Lift / Abduction (`LeftUpperLeg` & `LeftLowerLeg` active while arms stay relaxed).
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R_scipy

QA_ROOT = Path(r"D:\Projects\DATN\HEF_Standalone_QA")
HEF_REPO = Path(r"D:\Projects\DATN\Holistic-Embodied-Flow")
for _p in (str(QA_ROOT), str(HEF_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from director_loader import (
    LOCAL_OMNI_GGUF_MODELS,
    StandaloneTrainedDirectorManager,
    is_400k_checkpoint_file,
    is_full55_checkpoint_file,
)
from hef_omni.omni_corpus_400k_bilingual import OMNI_400K_SYSTEM_PROMPT
from hef_omni.omni_schema import CANONICAL_52_PARENTS
from omni_vrm_engine import (
    OMNI_FLOW_MGR,
    OMNI_MICRO_ORGAN_PRESETS,
    compile_omni_plan_to_vrm_stream,
    parse_omni_dsl,
    serialize_omni_dsl,
    validate_and_ground_omni_plan,
)
from run_completed_400k_live_qa import SCENARIO_GOLD_MAP, _compute_stream_metrics, _extract_user_and_reply


FULL55_EXTRA_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "F8_vi_planted_hip_torso_left",
        "title": "F8 (55 Xương — Xoay hông & thân trên chân trụ 0°): Bàn chân bám sàn 0°, hông+thân xoay trái, mặt nhìn thẳng",
        "lang": "vi",
        "domain": "F1_planted_pelvis_closed_chain",
        "expected_beats": 1,
        "user_text": "Giơ hai tay sang ngang đồng thời xoay hông và cả thân trên sang bên trái nhưng mặt vẫn nhìn thẳng về trước",
        "reply_text": "Mình giữ chắc hai bàn chân hướng thẳng trên sàn, xoay hông cùng thân trên sang trái và vẫn nhìn thẳng vào bạn đây.",
        "dur_sec": 2.2,
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.66 | DUR_HINT=2.20s]\n"
            "[PERSONA]: Mirai_Cheerful_Companion (Năng động, tự tin, điều khiển chuẩn từng khớp xương)\n"
            "USER: Giơ hai tay sang ngang đồng thời xoay hông và cả thân trên sang bên trái nhưng mặt vẫn nhìn thẳng về trước\n"
            "SPEAKER_REPLY: Mình giữ chắc hai bàn chân hướng thẳng trên sàn, xoay hông cùng thân trên sang trái và vẫn nhìn thẳng vào bạn đây."
        ),
        "teacher_122b_dsl": OMNI_MICRO_ORGAN_PRESETS[3]["dsl"],
    },
    {
        "id": "F9_vi_3step_sequential_chain",
        "title": "F9 (Chuỗi 3 nhịp tuần tự B1->B2->B3): Quay đầu sang trái -> quay sang phải -> giơ cao tay phải chữ V",
        "lang": "vi",
        "domain": "F3_multistep_sequential_chain",
        "expected_beats": 3,
        "user_text": "Quay đầu sang trái sau đó quay sang phải rồi giơ cao tay phải tạo chữ V",
        "reply_text": "Mình quay đầu sang trái, chuyển sang phải rồi giơ cao chữ V thật dứt khoát theo đúng 3 nhịp liên tiếp nhé!",
        "dur_sec": 4.5,
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.68 | DUR_HINT=4.50s]\n"
            "[PERSONA]: Mornye_Graceful_Scholar (Điềm đạm, thực hiện chuẩn từng nhịp động tác tuần tự)\n"
            "USER: Quay đầu sang trái sau đó quay sang phải rồi giơ cao tay phải tạo chữ V\n"
            "SPEAKER_REPLY: Mình quay đầu sang trái, chuyển sang phải rồi giơ cao chữ V thật dứt khoát theo đúng 3 nhịp liên tiếp nhé!"
        ),
        "teacher_122b_dsl": OMNI_MICRO_ORGAN_PRESETS[1]["dsl"],
    },
    {
        "id": "F10_vi_crossturn_pose_release",
        "title": "F10 (Cách ly liên lượt [PREV_TURN]): Lượt trước giơ 2 tay ngang -> Lượt mới chỉ quay đầu trái (0% dính tay cũ)",
        "lang": "vi",
        "domain": "F4_crossturn_pose_release",
        "expected_beats": 1,
        "user_text": "Quay đầu sang trái và mỉm cười nhẹ",
        "reply_text": "Mình quay đầu sang trái mỉm cười nhẹ, hai tay đã thả lỏng tự nhiên không giữ thế tay câu trước.",
        "dur_sec": 2.1,
        "full_400k_prompt": (
            "[TURN=2 | TEMPO=0.60 | DUR_HINT=2.10s]\n"
            "[PREV_TURN]: USER trước đó: giơ hai tay sang ngang đồng thời xoay hông và thân trên sang trái\n"
            "USER: Quay đầu sang trái và mỉm cười nhẹ\n"
            "SPEAKER_REPLY: Mình quay đầu sang trái mỉm cười nhẹ, hai tay đã thả lỏng tự nhiên không giữ thế tay câu trước."
        ),
        "teacher_122b_dsl": OMNI_MICRO_ORGAN_PRESETS[0]["dsl"],
    },
    {
        "id": "F11_vi_shrug_wrist_vulcan_micro",
        "title": "F11 (Vi khớp Xương đòn + Cổ tay + Vulcan splay_4): Nhún vai trái + Bẻ ngửa cổ tay trái + Tay phải chào Vulcan",
        "lang": "vi",
        "domain": "F2_clavicle_wrist_vulcan",
        "expected_beats": 1,
        "user_text": "Nhún cao vai trái, tay trái đưa ra trước bẻ ngửa cổ tay ra hiệu dừng, đồng thời tay phải chào kiểu Vulcan tách khe giữa ngón giữa và ngón áp út",
        "reply_text": "Vai trái mình nhún cao, cổ tay trái dựng đứng ra hiệu dừng và bàn tay phải tách chuẩn khe chữ V kiểu Vulcan rồi đây!",
        "dur_sec": 2.2,
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.65 | DUR_HINT=2.20s]\n"
            "USER: Nhún cao vai trái, tay trái đưa ra trước bẻ ngửa cổ tay ra hiệu dừng, đồng thời tay phải chào kiểu Vulcan tách khe giữa ngón giữa và ngón áp út\n"
            "SPEAKER_REPLY: Vai trái mình nhún cao, cổ tay trái dựng đứng ra hiệu dừng và bàn tay phải tách chuẩn khe chữ V kiểu Vulcan rồi đây!"
        ),
        "teacher_122b_dsl": OMNI_MICRO_ORGAN_PRESETS[3]["dsl"],
    },
    {
        "id": "F12_vi_lowerbody_high_knee_lift",
        "title": "F12 (Thân dưới 3 trục — Co cao gối trái): Nhấc chân trái co cao gối giữ thăng bằng, hai tay thả lỏng tự nhiên",
        "lang": "vi",
        "domain": "F2_lowerbody_3axis_leg",
        "expected_beats": 1,
        "user_text": "Nhấc chân trái co cao gối lên phía trước giữ thăng bằng, hai tay buông lỏng tự nhiên dọc thân",
        "reply_text": "Mình dồn nhẹ trọng tâm sang chân phải và nhấc cao đầu gối chân trái lên thật vững vàng rồi nè.",
        "dur_sec": 2.2,
        "full_400k_prompt": (
            "[TURN=1 | TEMPO=0.64 | DUR_HINT=2.20s]\n"
            "USER: Nhấc chân trái co cao gối lên phía trước giữ thăng bằng, hai tay buông lỏng tự nhiên dọc thân\n"
            "SPEAKER_REPLY: Mình dồn nhẹ trọng tâm sang chân phải và nhấc cao đầu gối chân trái lên thật vững vàng rồi nè."
        ),
        "teacher_122b_dsl": OMNI_MICRO_ORGAN_PRESETS[2]["dsl"],
    },
]


def _audit_full55_specific_checks(sid: str, parsed_raw: Any, stream_raw: dict[str, Any]) -> dict[str, Any]:
    quats = np.asarray(stream_raw["quats_52x4"], dtype=np.float32)
    f_mid = min(quats.shape[0] - 1, max(15, quats.shape[0] // 3))
    mats = R_scipy.from_quat(quats[f_mid]).as_matrix()
    w = [None] * 52
    for i in range(52):
        p = CANONICAL_52_PARENTS[i]
        w[i] = mats[i] if p < 0 else (w[p] @ mats[i])
    lfoot_yaw = round(float(R_scipy.from_matrix(w[16]).as_euler("xyz", degrees=True)[1]), 2)
    rfoot_yaw = round(float(R_scipy.from_matrix(w[20]).as_euler("xyz", degrees=True)[1]), 2)
    chest_yaw = round(float(R_scipy.from_matrix(w[3]).as_euler("xyz", degrees=True)[1]), 2)
    b0 = parsed_raw.beats[0]

    out: dict[str, Any] = {
        "lfoot_world_yaw_deg": lfoot_yaw,
        "rfoot_world_yaw_deg": rfoot_yaw,
        "chest_world_yaw_deg": chest_yaw,
    }
    if sid == "F8_vi_planted_hip_torso_left":
        out["planted_feet_ok"] = abs(lfoot_yaw) <= 1.5 and abs(rfoot_yaw) <= 1.5 and abs(b0.body.step_dyaw_deg) <= 1.5
        out["hip_torso_rotated_ok"] = (abs(b0.body.pelvis_yaw_deg) + abs(b0.body.torso_twist)) >= 18.0
    elif sid == "F9_vi_3step_sequential_chain":
        out["multibeat_count"] = len(parsed_raw.beats)
        out["multibeat_chain_ok"] = len(parsed_raw.beats) >= 3
    elif sid == "F10_vi_crossturn_pose_release":
        out["left_arm_anchor"] = b0.left_arm.anchor
        out["right_arm_anchor"] = b0.right_arm.anchor
        out["crossturn_arms_released_ok"] = b0.left_arm.anchor in ("relaxed_side", "thigh_rest", "low_open_hip") and b0.right_arm.anchor in ("relaxed_side", "thigh_rest", "low_open_hip")
    elif sid == "F11_vi_shrug_wrist_vulcan_micro":
        out["shrug_deg"] = b0.left_arm.shrug_deg
        out["wrist_flex_deg"] = b0.left_arm.wrist_flex_deg
        out["has_vulcan_splay4"] = b0.right_arm.fingers.splay_4 is not None
    elif sid == "F12_vi_lowerbody_high_knee_lift":
        out["hip_swing_l_deg"] = b0.body.hip_swing_l_deg
        out["knee_l_deg"] = b0.body.knee_l_deg
        out["foot_lift_l_cm"] = b0.body.foot_lift_l_cm
    return out


def main() -> None:
    gold_p = QA_ROOT / "checkpoints" / "teacher_122b_gold_distill.jsonl.gz"
    gold_by_id: dict[str, dict[str, Any]] = {}
    with gzip.open(gold_p, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold_by_id[r["id"]] = r

    scenarios: list[dict[str, Any]] = []
    for sid, gid, title in SCENARIO_GOLD_MAP:
        rec = gold_by_id[gid]
        u_txt, r_txt, dur = _extract_user_and_reply(rec["prompt"])
        scenarios.append(
            {
                "id": sid,
                "title": title,
                "lang": rec["lang"],
                "domain": rec["domain"],
                "expected_beats": 2 if "\nB2 " in rec["chosen_dsl"] else 1,
                "full_400k_prompt": rec["prompt"],
                "user_text": u_txt,
                "reply_text": r_txt,
                "dur_sec": dur,
                "teacher_122b_dsl": rec["chosen_dsl"],
            }
        )
    scenarios.extend(FULL55_EXTRA_SCENARIOS)

    candidate_local = [
        ("0.8b", "Qwen/Qwen3.5-0.8B", "0.8B Q5_K_M (Full55-v3)", "Tier E4 (<=1 GB Mobile/Edge)"),
        ("2b", "Qwen/Qwen3.5-2B", "2B Q4_K_M (Full55-v3)", "Tier E3 (2–3 GB Thin Laptop)"),
        ("gemma4_e2b", "google/gemma-4-E2B-it", "Gemma-4-E2B Q3_K_S (Full55-v3)", "Tier E2 (4 GB Cross-Family)"),
        ("4b", "Qwen/Qwen3.5-4B", "4B Q3_K_M (Full55-v3)", "Tier E1-Balanced (4 GB RTX 3050 + WebGL)"),
        ("4b_q4", "Qwen/Qwen3.5-4B", "4B Q4_K_M (Full55-v3)", "Tier E1-MaxPrec (4–6 GB RTX 3050/4050)"),
    ]
    out_p = QA_ROOT / "checkpoints" / "wave1_full55_live_rtx3050_qa.json"
    prev_by_key: dict[str, dict[str, Any]] = {}
    baseline_2b_400k: dict[str, Any] | None = None
    if out_p.exists() and "--all" not in sys.argv:
        try:
            prev_data = json.loads(out_p.read_text(encoding="utf-8"))
            for pm in prev_data.get("models", []):
                pk = pm.get("key")
                if pk == "2b" and not pm.get("is_full55", False):
                    b_copy = dict(pm)
                    b_copy["key"] = "2b_400k_baseline"
                    baseline_2b_400k = b_copy
                elif pk == "2b_400k_baseline":
                    baseline_2b_400k = pm
                elif pk and pm.get("is_full55", False):
                    prev_by_key[pk] = pm
        except Exception:
            pass

    ready_local = []
    cached_results: dict[str, dict[str, Any]] = {}
    prev_gen_ts = out_p.stat().st_mtime if out_p.exists() else 0.0
    for key, hf_id, short_lbl, tier_lbl in candidate_local:
        p = Path(LOCAL_OMNI_GGUF_MODELS[key]["path"])
        if is_400k_checkpoint_file(hf_id, p):
            is_f55 = is_full55_checkpoint_file(hf_id, p)
            lbl = short_lbl if is_f55 else short_lbl.replace("Full55-v3", "400K")
            if key in prev_by_key and is_f55 and p.stat().st_mtime < prev_gen_ts:
                cached_results[key] = prev_by_key[key]
                print(f"[WAVE1 CACHE-HIT] Reusing verified Full55-v3 RTX 3050 result for {key} ({p.name})", flush=True)
            else:
                ready_local.append((key, hf_id, lbl, tier_lbl, p, is_f55))

    print(f"[WAVE1 FULL55 QA] Running live RTX 3050 inference on {len(ready_local)} newly upgraded GGUFs across {len(scenarios)} scenarios:", [(x[0], "Full55" if x[5] else "400K") for x in ready_local], flush=True)

    OMNI_FLOW_MGR.set_variant("8l")
    new_results: dict[str, dict[str, Any]] = {}
    if ready_local:
        mgr = StandaloneTrainedDirectorManager(start_background_build=False, default_key=ready_local[0][0])
        try:
            for key, hf_id, short_lbl, tier_lbl, gguf_p, is_f55 in ready_local:
                print(f"\n=== [LIVE RTX 3050 QA] {short_lbl} ({gguf_p.name}) ===", flush=True)
                st = mgr.set_model_key(key, wait_ready_sec=75.0)
                if st.get("state") != "ready":
                    raise RuntimeError(f"Failed to load {key}: {st}")
                strict_cnt, jaw_cnt = 0, 0
                tps_arr, lat_arr = [], []
                sc_out: dict[str, Any] = {}
                for sc in scenarios:
                    nb = int(sc.get("expected_beats", 2))
                    if sc["id"] == "F9_vi_3step_sequential_chain":
                        raw_txt, wall_ms, stats = mgr.generate_omni_or_hef_plan(
                            sc["user_text"], sc["reply_text"], sc["dur_sec"], max_beats=nb
                        )
                    else:
                        raw_txt, wall_ms, stats = mgr.generate_hef_dsl_plan(OMNI_400K_SYSTEM_PROMPT, sc["full_400k_prompt"], max_beats=nb)
                    strict_ok = False
                    try:
                        parsed_raw = parse_omni_dsl(raw_txt, strict=True)
                        strict_ok = True
                        strict_cnt += 1
                    except Exception as exc:
                        print(f"  [WARN non-strict {sc['id']}] {exc}", flush=True)
                        parsed_raw = parse_omni_dsl(raw_txt, strict=False)
                    is_silent = sc["reply_text"] == ""
                    jaw_ok = all((not b.face.speech_active and b.face.jaw_open <= 0.02) if is_silent else (b.face.jaw_open <= 0.02) for b in parsed_raw.beats)
                    if jaw_ok:
                        jaw_cnt += 1
                    stream_raw = compile_omni_plan_to_vrm_stream(parsed_raw, None, 30, 0.14, True)
                    qm_raw = _compute_stream_metrics(stream_raw, is_silent=is_silent)
                    f55_chk = _audit_full55_specific_checks(sc["id"], parsed_raw, stream_raw)
                    tps = float(stats.get("decode_tps", 0.0))
                    tps_arr.append(tps)
                    lat_arr.append(wall_ms)
                    sc_out[sc["id"]] = {
                        "raw_dsl": serialize_omni_dsl(parsed_raw),
                        "strict_schema_pass": strict_ok,
                        "raw_jaw_lock_clean": jaw_ok,
                        "num_beats": len(parsed_raw.beats),
                        "decode_tps": tps,
                        "wall_ms": wall_ms,
                        "qa_3d_raw": qm_raw,
                        "full55_checks": f55_chk,
                    }
                    print(f"  [{sc['id']}] {tps:.1f} tok/s | {wall_ms:.0f}ms | Beats={len(parsed_raw.beats)} | RawStrict={strict_ok} | JawLock={jaw_ok} | {f55_chk}", flush=True)
                new_results[key] = {
                    "key": key,
                    "hf_id": hf_id,
                    "label": short_lbl,
                    "is_full55": is_f55,
                    "vram_mib": float(st.get("vram_alloc_mib", 0.0)),
                    "mean_decode_tps": round(float(np.mean(tps_arr)), 1),
                    "mean_wall_ms": round(float(np.mean(lat_arr)), 1),
                    "strict_schema_pct": round(100.0 * strict_cnt / len(scenarios), 1),
                    "raw_jaw_clean_pct": round(100.0 * jaw_cnt / len(scenarios), 1),
                    "scenarios": sc_out,
                }
        finally:
            mgr.shutdown()

    results: list[dict[str, Any]] = []
    for key, _, _, _ in candidate_local:
        if key in new_results:
            results.append(new_results[key])
        elif key in cached_results:
            results.append(cached_results[key])
    if baseline_2b_400k is not None:
        results.append(baseline_2b_400k)

    out_p.write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({len(results)} total model entries!)", flush=True)


if __name__ == "__main__":
    main()
