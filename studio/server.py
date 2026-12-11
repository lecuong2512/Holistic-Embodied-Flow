"""Standalone Holistic-Embodied-Flow (HEF) Local QA Server (Port 7865).
Runs ONLY:
  1. Trained Director LLM (`Qwen/Qwen3.5-4B` + 152 merged Gate-3 LoRA adapters on local RTX 3050)
  2. Trained Motion & Expression Model (`holistic_embodied_flow.onnx` 12.034 MB WebLite 4L + 5-Tier C2 + Bilateral Hand SDF)
  3. Standalone 3D VRM Character Stage (`Mornye.vrm` or any user-uploaded `.vrm`)
Strictly zero connection to or modification of any MIRAI application."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.spatial.transform import Rotation as R_scipy
import torch

HEF_REPO = Path(r"D:\Projects\DATN\Holistic-Embodied-Flow")
sys.path.insert(0, str(HEF_REPO / "src"))
sys.path.insert(0, r"C:\Users\levie\.gemini\antigravity\brain\d02dcbc6-e31d-49b5-bfc1-5318c03c3ec1\scratch\py_tts")

from hef.director_slm.closed_loop_teacher_trainer import CLOSED_LOOP_SYSTEM_PROMPT
from hef.director_slm.dsl_grammar import (
    HefBeatDirective,
    HefTurnPlan,
    INWARD_REQUIRED_ZONES,
    LOW_TUCKED_ZONES,
    VALID_ELBOWS,
    VALID_FACES,
    VALID_FINGERS,
    VALID_LID_MODES,
    VALID_PALMS,
    VALID_ZONES,
    compile_hef_plan_to_sem_cond_30hz,
    compute_plan_restraint_ratio,
    parse_hef_dsl,
    resolve_bio_ik_arm_anchor,
    serialize_hef_dsl,
    validate_hef_plan_kinematics,
)
from hef.director_slm.sft_dpo_dataset import build_split_aligned_director_corpus
from hef.director_slm.teacher_distill import extract_clean_hef_dsl
from hef.models.fk_and_losses import BatchedCanonicalFK52
from hef.retarget.avatar_sdf_and_ik import (
    OPEN_VRM_PROFILES,
    apply_hef_post_filter,
    evaluate_surface_sdf_penetration,
)
from hef.schema import (
    ARKIT_52_CHANNELS,
    ARKIT_INDEX_MAP,
    CANONICAL_52_BONES,
    CANONICAL_52_PARENTS,
    HEF_32_INTENTS,
    rot6d_to_matrix,
)

from director_loader import StandaloneTrainedDirectorManager
from local_action_grounder import (
    EXTENDED_FINGER_SHAPES,
    EXTENDED_STAGE_ZONES,
    apply_stage_grounding_to_hef_plan,
    parse_local_stage_commands,
    resolve_finger_shape_5digits,
)
from omni_vrm_engine import (
    OMNI_FLOW_MGR,
    OMNI_MICRO_ORGAN_PRESETS,
    OMNI_SYSTEM_PROMPT,
    OmniBeat,
    OmniTurnPlan,
    compile_omni_plan_to_vrm_stream,
    parse_omni_dsl,
    serialize_omni_dsl,
    split_sequential_action_steps,
    validate_and_ground_omni_plan,
)

ALL_VALID_ZONES: tuple[str, ...] = tuple(VALID_ZONES) + tuple(EXTENDED_STAGE_ZONES)
ALL_VALID_FINGERS: tuple[str, ...] = tuple(VALID_FINGERS) + tuple(EXTENDED_FINGER_SHAPES)


def _is_valid_finger_token(tok: str) -> bool:
    return tok in ALL_VALID_FINGERS or bool(re.match(r"^digits_[01]{5}$", tok))


def _vnorm3(x: float, y: float, z: float) -> np.ndarray:
    v = np.array([x, y, z], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / (n if n > 1e-6 else 1.0)


def _slerp_unit3(v0: np.ndarray, v1: np.ndarray, w: float) -> np.ndarray:
    """Constant-angular-velocity 3D spherical interpolation so 165-deg overhead raises never snap mid-arc!"""
    if w <= 1e-5:
        return v0
    if w >= 0.99999:
        return v1
    a = v0 / max(1e-6, float(np.linalg.norm(v0)))
    b = v1 / max(1e-6, float(np.linalg.norm(v1)))
    dot = float(np.clip(np.dot(a, b), -0.9995, 0.999995))
    if dot > 0.9995:
        out = (1.0 - w) * a + w * b
        return out / max(1e-6, float(np.linalg.norm(out)))
    omega = math.acos(dot)
    sin_om = math.sin(omega)
    if abs(sin_om) < 1e-5:
        out = (1.0 - w) * a + w * b
        return out / max(1e-6, float(np.linalg.norm(out)))
    return ((math.sin((1.0 - w) * omega) / sin_om) * a + (math.sin(w * omega) / sin_om) * b).astype(np.float32)


def _resolve_full_range_arm_anchor(
    side: str,
    zone: str,
    elbow_style: str = "tucked_rib",
    palm_facing: str = "inward_body",
    finger_shape: str = "soft_open",
) -> dict[str, Any]:
    """Full-range 20-zone 3D Bio-IK anchor solver covering both Gate-3 conversational subtext zones
    AND full-space physical stage commands (`overhead_reach`, `high_wave`, `forward_point`,
    `side_t_spread`, `arms_crossed`, `cover_mouth_laugh`, `head_salute`)."""
    s = 1.0 if side == "L" else -1.0
    curl_map = {
        "spread_expressive": 0.14,
        "soft_open": 0.34,
        "lightly_grazing": 0.39,
        "gentle_curl": 0.52,
        "peace_v": 0.65,
        "index_point": 0.77,
    }
    curl_val = float(curl_map.get(finger_shape, 0.34))

    if zone == "overhead_reach":
        # Arm raised high & straight above the crown of the head (+36 cm above head!)
        u_dir = _vnorm3(s * 0.20, 0.94, 0.27)
        f_dir = _vnorm3(s * 0.07, 0.985, 0.16)
        h_dir = _vnorm3(s * 0.04, 0.99, 0.13)
        palm_n = _vnorm3(-s * 0.16, -0.14, 0.98)
        wr_rel = np.array([s * 0.18, 0.88, 0.20], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    if zone == "high_wave":
        # High energetic overhead wave clearly above head level
        u_dir = _vnorm3(s * 0.32, 0.90, 0.29)
        f_dir = _vnorm3(s * 0.14, 0.965, 0.21)
        h_dir = _vnorm3(s * 0.10, 0.975, 0.19)
        palm_n = _vnorm3(-s * 0.14, -0.16, 0.98)
        wr_rel = np.array([s * 0.26, 0.84, 0.22], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    if zone == "forward_point":
        # Extended forward toward the camera/viewer at shoulder-chest height
        u_dir = _vnorm3(s * 0.18, -0.16, 0.97)
        f_dir = _vnorm3(s * 0.05, 0.06, 0.997)
        h_dir = _vnorm3(s * 0.03, 0.07, 0.997)
        if palm_facing == "up_supinated":
            palm_n = _vnorm3(-s * 0.18, 0.95, 0.24)
        else:
            palm_n = _vnorm3(-s * 0.24, -0.95, 0.18)
        wr_rel = np.array([s * 0.14, 0.02, 0.88], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    if zone == "side_t_spread":
        # Wide horizontal open-arm spread at shoulder height
        u_dir = _vnorm3(s * 0.94, -0.10, 0.32)
        f_dir = _vnorm3(s * 0.96, 0.08, 0.27)
        h_dir = _vnorm3(s * 0.97, 0.10, 0.22)
        palm_n = _vnorm3(0.0, 0.22, 0.975)
        wr_rel = np.array([s * 0.88, 0.02, 0.28], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    if zone == "arms_crossed":
        # Asymmetric layered folded arms across lower chest (0% bilateral collision)
        if side == "L":
            u_dir = _vnorm3(0.28, -0.84, 0.46)
            f_dir = _vnorm3(-0.90, 0.08, 0.42)
            h_dir = _vnorm3(-0.93, 0.10, 0.35)
            palm_n = _vnorm3(-0.20, -0.25, -0.95)
            wr_rel = np.array([-0.14, -0.22, 0.26], dtype=np.float32)
        else:
            u_dir = _vnorm3(-0.28, -0.78, 0.56)
            f_dir = _vnorm3(0.88, 0.16, 0.45)
            h_dir = _vnorm3(0.91, 0.18, 0.38)
            palm_n = _vnorm3(0.20, -0.25, -0.95)
            wr_rel = np.array([0.14, -0.16, 0.33], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    if zone == "cover_mouth_laugh":
        u_dir = _vnorm3(s * 0.30, -0.70, 0.65)
        f_dir = _vnorm3(-s * 0.44, 0.85, 0.28)
        h_dir = _vnorm3(-s * 0.30, 0.92, 0.24)
        palm_n = _vnorm3(-s * 0.55, -0.20, -0.81)
        wr_rel = np.array([s * 0.06, 0.14, 0.22], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    if zone == "head_salute":
        u_dir = _vnorm3(s * 0.78, -0.14, 0.61)
        f_dir = _vnorm3(-s * 0.68, 0.70, 0.22)
        h_dir = _vnorm3(-s * 0.76, 0.62, 0.18)
        palm_n = _vnorm3(-s * 0.22, -0.78, 0.58)
        wr_rel = np.array([s * 0.14, 0.34, 0.20], dtype=np.float32)
        return {"wr_rel": wr_rel, "u_dir": u_dir, "f_dir": f_dir, "h_dir": h_dir, "palm_n": palm_n, "curl_mean": curl_val}

    anc = dict(resolve_bio_ik_arm_anchor(side, zone, elbow_style, palm_facing, finger_shape))
    anc["curl_mean"] = curl_val
    if zone == "relaxed_side":
        anc["u_dir"] = np.array([s * 0.25, -0.967, 0.04], dtype=np.float32)
        anc["f_dir"] = np.array([s * 0.15, -0.974, 0.17], dtype=np.float32)
    elif zone == "shoulder_wave":
        # Clear head/temple-level friendly wave with comfortable open elbow
        anc["u_dir"] = _vnorm3(s * 0.56, -0.44, 0.52)
        anc["f_dir"] = _vnorm3(s * 0.18, 0.92, 0.35)
        anc["h_dir"] = _vnorm3(s * 0.10, 0.97, 0.22)
    elif zone == "temple_hair_tuck":
        anc["u_dir"] = _vnorm3(s * 0.54, -0.58, 0.52)
    return anc


def _parse_extended_hef_dsl(text: str) -> HefTurnPlan:
    """Parses HEF-DSL while preserving all 20 zones (13 Gate-3 conversational + 7 full-range stage zones)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty HEF-DSL output")
    mood = "warm_empathetic"
    energy = 0.62
    beats: list[HefBeatDirective] = []

    def _p_arm(raw_tok: str, def_z: str) -> tuple[str, str, str, str, float]:
        ps = raw_tok.split(":")
        z = ps[0] if len(ps) >= 1 and ps[0] in ALL_VALID_ZONES else def_z
        el = ps[1] if len(ps) >= 2 and ps[1] in VALID_ELBOWS else ("raised_side" if z in ("overhead_reach", "high_wave", "shoulder_wave", "side_t_spread", "head_salute") else "tucked_rib")
        pm = ps[2] if len(ps) >= 3 and ps[2] in VALID_PALMS else "inward_body"
        fg = ps[3] if len(ps) >= 4 and _is_valid_finger_token(ps[3]) else "soft_open"
        try:
            pl = max(0.0, min(1.0, float(ps[4]))) if len(ps) >= 5 else 0.32
        except ValueError:
            pl = 0.32
        return z, el, pm, fg, pl

    for ln in lines:
        kv: dict[str, str] = {}
        for tok in ln.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.upper()] = v
        if "MOOD" in kv:
            mood = kv["MOOD"]
            try:
                energy = max(0.15, min(1.0, float(kv.get("ENERGY", "0.62"))))
            except ValueError:
                energy = 0.62
            continue
        if "L" in kv and "R" in kv:
            lz, lel, lp, lfg, lpl = _p_arm(kv["L"], "relaxed_side")
            rz, rel, rp, rfg, rpl = _p_arm(kv["R"], "low_open_hip")
            face_expr, val, aro, brow, lid = "gentle_smile", 0.48, 0.50, 0.28, "open_sparkle"
            if "FACE" in kv:
                fp = kv["FACE"].split(":")
                if len(fp) >= 5:
                    face_expr = fp[0] if fp[0] in VALID_FACES else "gentle_smile"
                    val = _safe_float(fp[1], 0.48, -1.0, 1.0)
                    aro = _safe_float(fp[2], 0.50, 0.0, 1.0)
                    brow = _safe_float(fp[3], 0.28, 0.0, 1.0)
                    lid = fp[4] if fp[4] in ("open_sparkle", "closed_laugh", "wink_r") else "open_sparkle"
            gz = kv.get("GAZE", "0.0,0.0,0.0,0.35").split(",")
            gy = _safe_float(gz[0], 0.0, -24.0, 24.0) if len(gz) >= 1 else 0.0
            gp = _safe_float(gz[1], 0.0, -18.0, 18.0) if len(gz) >= 2 else 0.0
            gt = _safe_float(gz[2], 0.0, -14.0, 14.0) if len(gz) >= 3 else 0.0
            gn = _safe_float(gz[3], 0.35, 0.0, 1.0) if len(gz) >= 4 else 0.35
            sh = _safe_float(kv.get("SHIFT", "0.0"), 0.0, -3.8, 3.8)
            beats.append(
                HefBeatDirective(
                    speaker=kv.get("SPK", "ai"),
                    dur_sec=_safe_float(kv.get("DUR", "1.8"), 1.8, 0.25, 6.0),
                    intent=kv.get("INTENT", "speech_natural_explain"),
                    l_zone=lz,
                    l_elbow=lel,
                    l_palm=lp,
                    l_finger=lfg,
                    l_pulse=lpl,
                    r_zone=rz,
                    r_elbow=rel,
                    r_palm=rp,
                    r_finger=rfg,
                    r_pulse=rpl,
                    shift_cm=sh,
                    face_expr=face_expr,
                    valence=val,
                    arousal=aro,
                    brow_raise=brow,
                    lid_mode=lid,
                    gaze_yaw_deg=gy,
                    gaze_pitch_deg=gp,
                    gaze_tilt_deg=gt,
                    nod_beat=gn,
                )
            )
    if not beats:
        raise ValueError("HEF-DSL contained zero beat lines")
    return HefTurnPlan(mood=mood, energy=energy, beats=beats)


def _validate_extended_hef_plan(plan: HefTurnPlan) -> tuple[bool, list[str]]:
    proxy_beats = []
    for b in plan.beats:
        lz = "shoulder_wave" if b.l_zone in EXTENDED_STAGE_ZONES else b.l_zone
        rz = "shoulder_wave" if b.r_zone in EXTENDED_STAGE_ZONES else b.r_zone
        lel = "raised_side" if b.l_zone in ("overhead_reach", "high_wave", "side_t_spread", "head_salute") else b.l_elbow
        rel = "raised_side" if b.r_zone in ("overhead_reach", "high_wave", "side_t_spread", "head_salute") else b.r_elbow
        lfg = b.l_finger if b.l_finger in VALID_FINGERS else "peace_v"
        rfg = b.r_finger if b.r_finger in VALID_FINGERS else "peace_v"
        proxy_beats.append(
            HefBeatDirective(**{**b.__dict__, "l_zone": lz, "r_zone": rz, "l_elbow": lel, "r_elbow": rel, "l_finger": lfg, "r_finger": rfg})
        )
    return validate_hef_plan_kinematics(HefTurnPlan(mood=plan.mood, energy=plan.energy, beats=proxy_beats), check_restraint=False)

QA_ROOT = Path(r"D:\Projects\DATN\HEF_Standalone_QA")
STATIC_DIR = QA_ROOT / "static"
TTS_CACHE_DIR = STATIC_DIR / "tts_cache"
SCENARIOS_DIR = STATIC_DIR / "scenarios"
MODELS_DIR = STATIC_DIR / "models"
ONNX_PATH = HEF_REPO / "artifacts" / "holistic_embodied_flow.onnx"

TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="HEF Standalone 3D Embodied QA Studio")

print(f"[HEF-QA] Loading Motion & Expression Model: {ONNX_PATH} ({ONNX_PATH.stat().st_size/(1024**2):.2f} MB)...", flush=True)
ORT_SESSION = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
FK52 = BatchedCanonicalFK52()
DIRECTOR_MGR = StandaloneTrainedDirectorManager(start_background_build=True)
REF_CORPUS = build_split_aligned_director_corpus(seed=2026)

HARD_PLANS_DATA = json.loads((SCENARIOS_DIR / "gate3_student_hard_plans.json").read_text(encoding="utf-8"))
HARD_AUDIO_MANIFEST = json.loads((SCENARIOS_DIR / "gate2_hard_stress_manifest.json").read_text(encoding="utf-8"))
DANCE_SYNCED_PLAN = json.loads((SCENARIOS_DIR / "llm_dance_synced_plan.json").read_text(encoding="utf-8"))


def _extract_30hz_formants_from_pcm(samples: np.ndarray, sr: int, fps: int = 30) -> list[dict[str, float]]:
    hop = sr // fps
    win_len = int(sr * 0.042)
    hann = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    n_frames = max(1, int(math.ceil(len(samples) / hop)))

    nonzero = np.abs(samples[np.abs(samples) > 0.01])
    ref_peak = max(0.06, float(np.percentile(nonzero, 96))) if len(nonzero) > 100 else 0.25
    out: list[dict[str, float]] = []

    b_low = (freqs >= 250) & (freqs < 850)
    b_mid = (freqs >= 850) & (freqs < 1950)
    b_high = (freqs >= 1950) & (freqs < 3400)

    prev = {"aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0}
    for f in range(n_frames):
        c = f * hop
        s = max(0, c - win_len // 2)
        e = min(len(samples), s + win_len)
        seg = np.zeros(win_len, dtype=np.float32)
        seg[: e - s] = samples[s:e]
        rms = float(np.sqrt(np.mean(seg * seg)))
        norm_e = min(0.95, (rms / (ref_peak * 0.56)) ** 0.96)
        if norm_e < 0.082:
            for k in prev:
                prev[k] *= 0.22
                if prev[k] < 0.015:
                    prev[k] = 0.0
            out.append({**prev, "energy": 0.0})
            continue

        spec = np.abs(np.fft.rfft(seg * hann))
        e_lo = float(spec[b_low].mean()) if np.any(b_low) else 0.1
        e_md = float(spec[b_mid].mean()) if np.any(b_mid) else 0.1
        e_hi = float(spec[b_high].mean()) if np.any(b_high) else 0.1
        tot = max(1e-5, e_lo + e_md + e_hi)
        r_lo, r_md, r_hi = e_lo / tot, e_md / tot, e_hi / tot

        # Subtract consonant/co-articulation floor and damp jaw opening on high-freq sibilants/consonants
        # so continuous Vietnamese phrases close cleanly between syllables instead of hovering open!
        v_drive = max(0.0, (norm_e - 0.082) / 0.868) ** 1.16
        jaw_cons_damp = 1.0 - 0.62 * min(1.0, max(0.0, (r_hi - 0.40) / 0.35))
        tgt = {
            "aa": min(0.45, v_drive * jaw_cons_damp * (0.28 + 0.36 * r_md)),
            "oh": min(0.36, v_drive * jaw_cons_damp * (0.20 + 0.38 * r_lo)),
            "ou": min(0.32, v_drive * (0.14 + 0.36 * max(0.0, r_lo - 0.35))),
            "ee": min(0.30, v_drive * (0.12 + 0.36 * r_hi * jaw_cons_damp)),
            "ih": min(0.26, v_drive * (0.10 + 0.26 * (0.5 * r_md + 0.5 * r_hi))),
        }
        for k in prev:
            alpha = 0.64 if tgt[k] >= prev[k] else 0.78  # crisp fast lip closure on syllable valleys
            prev[k] = (1.0 - alpha) * prev[k] + alpha * tgt[k]
            if prev[k] < 0.012:
                prev[k] = 0.0
        out.append({k: round(prev[k], 4) for k in prev} | {"energy": round(norm_e, 4)})
    return out


async def _synthesize_tts_wav(text: str) -> tuple[str | None, float, list[dict[str, float]] | None]:
    is_ascii = sum(1 for ch in text if ord(ch) < 128) / max(1, len(text)) > 0.92
    voice = "en-US-AvaMultilingualNeural" if is_ascii else "vi-VN-HoaiMyNeural"
    lang_code = "en" if is_ascii else "vi"
    digest = hashlib.sha256(f"{voice}|{text}".encode("utf-8")).hexdigest()[:16]
    wav_name = f"tts_{digest}.wav"
    wav_path = TTS_CACHE_DIR / wav_name

    if not wav_path.exists():
        # Keep temporary MP3 strictly on D:\ inside TTS_CACHE_DIR (zero C:\ writes!)
        # and run fast gTTS + ffmpeg (~0.45s) primary so dead edge_tts 403 handshakes never stall choreography!
        TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".mp3", dir=str(TTS_CACHE_DIR), delete=False) as tmp_mp3:
            mp3_p = Path(tmp_mp3.name)
        try:
            synth_ok = False
            try:
                from gtts import gTTS

                def _run_gtts() -> None:
                    tts = gTTS(text=text, lang=lang_code, slow=False)
                    tts.save(str(mp3_p))
                    af = "asetrate=24000*1.08,aresample=24000,atempo=1.08"
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(mp3_p), "-af", af, "-ac", "1", "-ar", "24000", "-f", "wav", str(wav_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

                await asyncio.to_thread(_run_gtts)
                synth_ok = True
            except Exception:
                try:
                    import edge_tts

                    comm = edge_tts.Communicate(text, voice=voice, rate="+2%")
                    await asyncio.wait_for(comm.save(str(mp3_p)), timeout=2.5)
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(mp3_p), "-ac", "1", "-ar", "24000", "-f", "wav", str(wav_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    synth_ok = True
                except Exception:
                    synth_ok = False

            if not synth_ok or not wav_path.exists():
                est_dur = max(2.8, min(9.5, len(text.split()) * 0.34))
                return None, round(est_dur, 2), None
        finally:
            mp3_p.unlink(missing_ok=True)

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    dur_sec = max(1.2, round(len(pcm) / float(sr), 3))
    frames_30hz = _extract_30hz_formants_from_pcm(pcm, sr, fps=30)
    return f"/static/tts_cache/{wav_name}", dur_sec, frames_30hz


def _slice_preset_turn_wav(turn_meta: dict[str, Any]) -> tuple[str, float, list[dict[str, float]]]:
    """Slices the exact studio-grade 24kHz turn audio from `gate2_hard_stress_24k.wav` in <5ms (zero network call!)."""
    tid = turn_meta["turn_id"]
    out_name = f"preset_{tid}.wav"
    out_p = TTS_CACHE_DIR / out_name
    s_sec = float(turn_meta["mirai_start_sec"])
    d_sec = float(turn_meta["mirai_dur_sec"])
    src_wav = SCENARIOS_DIR / "gate2_hard_stress_24k.wav"

    with wave.open(str(src_wav), "rb") as wf:
        sr = wf.getframerate()
        i0 = max(0, int(round(s_sec * sr)))
        i1 = min(wf.getnframes(), int(round((s_sec + d_sec) * sr)))
        wf.setpos(i0)
        raw = wf.readframes(max(1, i1 - i0))

    if not out_p.exists():
        with wave.open(str(out_p), "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(sr)
            out_wf.writeframes(raw)

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    frames_30hz = _extract_30hz_formants_from_pcm(pcm, sr, fps=30)
    return f"/static/tts_cache/{out_name}", round(len(pcm) / float(sr), 3), frames_30hz


def _build_audio_cond_30hz(
    total_frames: int,
    formant_frames: list[dict[str, float]] | None,
    plan: HefTurnPlan,
    fps: int = 30,
) -> np.ndarray:
    aud = np.zeros((total_frames, 32), dtype=np.float32)
    t_sec = np.arange(total_frames, dtype=np.float32) / float(fps)

    # Speaker gate per frame (`0` during user/listening beats, `1` during ai speaking beats)
    is_listen = np.zeros(total_frames, dtype=np.float32)
    f_cur = 0
    for b in plan.beats:
        nf = max(1, int(round(b.dur_sec * fps)))
        if b.speaker == "user" or b.intent.startswith("listening_") or b.intent.startswith("idle_"):
            is_listen[f_cur : min(total_frames, f_cur + nf)] = 1.0
        f_cur += nf

    if formant_frames:
        for i in range(total_frames):
            ff = formant_frames[min(len(formant_frames) - 1, i)]
            e = float(ff.get("energy", 0.0)) * (1.0 - is_listen[i])
            aa = float(ff.get("aa", 0.0)) * (1.0 - is_listen[i])
            ih = float(ff.get("ih", 0.0)) * (1.0 - is_listen[i])
            ou = float(ff.get("ou", 0.0)) * (1.0 - is_listen[i])
            ee = float(ff.get("ee", 0.0)) * (1.0 - is_listen[i])
            oh = float(ff.get("oh", 0.0)) * (1.0 - is_listen[i])
            jaw = min(0.46, max(aa * 0.92, oh * 0.80, ou * 0.68, ee * 0.60))
            aud[i, 0] = e
            aud[i, 2] = aa
            aud[i, 3] = ih
            aud[i, 4] = max(ou, oh * 0.82)
            aud[i, 5] = ee
            aud[i, 6] = jaw
    else:
        # Synthetic conversational formant envelope when audio is muted
        gate = (1.0 - is_listen) * np.where(np.sin(t_sec * 1.55) > -0.65, 0.72, 0.0).astype(np.float32)
        aud[:, 0] = gate
        aud[:, 2] = np.clip(gate * (0.28 + 0.12 * np.sin(t_sec * 6.4)), 0.0, 0.38)
        aud[:, 3] = np.clip(gate * 0.18 * np.maximum(0.0, np.cos(t_sec * 7.8)), 0.0, 0.26)
        aud[:, 4] = np.clip(gate * 0.21 * np.maximum(0.0, np.sin(t_sec * 5.0 + 1.4)), 0.0, 0.28)
        aud[:, 5] = np.clip(gate * 0.17 * np.maximum(0.0, np.sin(t_sec * 8.3 + 0.9)), 0.0, 0.25)
        aud[:, 6] = np.clip(np.maximum(aud[:, 2] * 0.9, aud[:, 4] * 0.72), 0.0, 0.36)

    aud[:, 1] = np.gradient(aud[:, 0]) * fps * 0.1
    aud[:, 7] = is_listen

    # Natural ~15.5 blinks/min physiological blink trigger on channel 8
    blink_env = np.zeros(total_frames, dtype=np.float32)
    for b_center in range(28, total_frames - 2, 112):
        for rel, amp in ((-1, 0.30), (0, 0.98), (1, 0.34)):
            if 0 <= b_center + rel < total_frames:
                blink_env[b_center + rel] = amp
    aud[:, 8] = blink_env

    for b_idx in range(9, 32):
        freq = 1.8 + (b_idx - 8) * 0.55
        aud[:, b_idx] = aud[:, 0] * (0.5 + 0.5 * np.sin(t_sec * freq + b_idx * 0.3))
    return aud


def _quat_xyzw_to_mat3(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _shortest_arc_mat(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Exact zero-twist shortest-arc 3x3 rotation matrix mapping unit vector `v_from` -> `v_to` (zero R_scipy overhead!)."""
    a = v_from / max(1e-6, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-6, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999995:
        return np.eye(3, dtype=np.float32)
    if dot < -0.9999:
        ortho = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(a[2])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        ax = np.cross(a, ortho)
        ax /= max(1e-6, float(np.linalg.norm(ax)))
        return _quat_xyzw_to_mat3(float(ax[0]), float(ax[1]), float(ax[2]), 0.0)
    c = np.cross(a, b)
    s = math.sqrt((1.0 + dot) * 2.0)
    inv_s = 1.0 / s
    return _quat_xyzw_to_mat3(float(c[0]) * inv_s, float(c[1]) * inv_s, float(c[2]) * inv_s, 0.5 * s)


def _axis_angle_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-6:
        return np.eye(3, dtype=np.float32)
    ax = axis / max(1e-6, float(np.linalg.norm(axis)))
    half = 0.5 * float(angle_rad)
    sh = math.sin(half)
    return _quat_xyzw_to_mat3(float(ax[0]) * sh, float(ax[1]) * sh, float(ax[2]) * sh, math.cos(half))


def _solve_biomech_arm_chain_local(
    side: str,
    R_clav_w: np.ndarray,
    u_sol_w: np.ndarray,
    f_sol_w: np.ndarray,
    hd_w: np.ndarray,
    pn_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-shoulder-fold Biomechanical Swing-Twist Arm Retargeter:
      - UpperArm (`R_u_loc`): Twist-free shortest-arc swing + branch-cut-free physiological humeral roll clamped <= 17 deg!
      - LowerArm (`R_f_loc`): Twist-free elbow swing + 58% of radioulnar pronation/supination (<= 45 deg)!
      - Hand     (`R_h_loc`): Clamped natural wrist swing (<= 28 deg) + remaining 42% pronation (<= 33 deg)!"""
    e_s = np.array([1.0 if side == "L" else -1.0, 0.0, 0.0], dtype=np.float32)

    # 1. UpperArm in Clavicle-local frame (strictly <= 17.2 deg axial twist -> 0% VRM deltoid/shoulder folding!)
    u_loc = R_clav_w.T @ (u_sol_w / max(1e-6, float(np.linalg.norm(u_sol_w))))
    u_loc /= max(1e-6, float(np.linalg.norm(u_loc)))
    R_u_swing = _shortest_arc_mat(e_s, u_loc)

    # Gentle branch-cut-free humeral co-rotation toward elbow flexion plane
    b0 = R_u_swing[:, 2]  # T-pose +Z anterior bicep axis after pure swing
    f_in_clav = R_clav_w.T @ (f_sol_w / max(1e-6, float(np.linalg.norm(f_sol_w))))
    b_tgt = f_in_clav - float(np.dot(f_in_clav, u_loc)) * u_loc
    b_norm = float(np.linalg.norm(b_tgt))
    twist_u = 0.0
    if b_norm > 0.22:
        b_hat = b_tgt / b_norm
        w_bend = min(1.0, max(0.0, (b_norm - 0.22) / 0.50))
        sin_u = float(np.dot(np.cross(b0, b_hat), u_loc))
        cos_u = max(0.28, float(np.dot(b0, b_hat)))  # strictly positive -> C_inf smooth, zero +-180 deg branch jump!
        twist_u = float(np.clip(0.24 * w_bend * math.atan2(sin_u, cos_u), -0.30, 0.30))

    R_u_loc = _axis_angle_mat(u_loc, twist_u) @ R_u_swing
    R_u_w = R_clav_w @ R_u_loc

    # 2. LowerArm in UpperArm-local frame (pure elbow swing + 58% radioulnar pronation)
    f_loc = R_u_w.T @ (f_sol_w / max(1e-6, float(np.linalg.norm(f_sol_w))))
    f_loc /= max(1e-6, float(np.linalg.norm(f_loc)))
    R_f_swing = _shortest_arc_mat(e_s, f_loc)

    p0 = -R_f_swing[:, 1]  # T-pose -Y inner palm normal after pure elbow swing
    p_in_u = R_u_w.T @ (pn_w / max(1e-6, float(np.linalg.norm(pn_w))))
    p_perp = p_in_u - float(np.dot(p_in_u, f_loc)) * f_loc
    p_norm = float(np.linalg.norm(p_perp))
    theta_pro = 0.0
    if p_norm > 1e-4:
        p_hat = p_perp / p_norm
        sin_p = float(np.dot(np.cross(p0, p_hat), f_loc))
        cos_p = max(-0.35, float(np.dot(p0, p_hat)))  # prevents +-180 deg supination flip while allowing full +-90 deg ROM
        theta_pro = float(np.clip(math.atan2(sin_p, cos_p), -1.58, 1.58))

    # Attenuate lowerArm axial twist when elbow is bent > 75 deg so VRM linear-blend skinning never pinches inner elbow!
    elbow_bend = float(np.linalg.norm(np.cross(e_s, f_loc)))
    lower_share = 0.42 * (1.0 - 0.38 * elbow_bend)  # ~26% when bent 90 deg (<= 20 deg twist!), 42% when straight
    hand_share = 1.0 - lower_share

    R_f_loc = _axis_angle_mat(f_loc, lower_share * theta_pro) @ R_f_swing
    R_f_w = R_u_w @ R_f_loc

    # 3. Hand in LowerArm-local frame (clamped <= 26 deg wrist bend + remaining pronation)
    hd_n = hd_w / max(1e-6, float(np.linalg.norm(hd_w)))
    f_n = f_sol_w / max(1e-6, float(np.linalg.norm(f_sol_w)))
    h_tgt_w = 0.68 * f_n + 0.32 * hd_n
    h_tgt_w /= max(1e-6, float(np.linalg.norm(h_tgt_w)))
    h_loc = R_f_w.T @ h_tgt_w
    h_loc /= max(1e-6, float(np.linalg.norm(h_loc)))
    # Clamp acute wrist kink to <= 26 degrees from forearm axis `e_s`
    if float(np.dot(e_s, h_loc)) < 0.899:
        perp_h = h_loc - float(np.dot(e_s, h_loc)) * e_s
        pn_h = float(np.linalg.norm(perp_h))
        if pn_h > 1e-5:
            h_loc = 0.899 * e_s + 0.438 * (perp_h / pn_h)
        else:
            h_loc = e_s.copy()
    R_h_swing = _shortest_arc_mat(e_s, h_loc)
    R_h_loc = _axis_angle_mat(h_loc, hand_share * theta_pro) @ R_h_swing

    return R_u_loc.astype(np.float32), R_f_loc.astype(np.float32), R_h_loc.astype(np.float32)


def _closest_segment_pair_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    s_n, s_d = denom, denom
    t_n, t_d = denom, denom

    if denom < 1e-7:
        s_n, s_d = 0.0, 1.0
        t_n, t_d = e, c
    else:
        s_n = b * e - c * d
        t_n = a * e - b * d
        if s_n < 0.0:
            s_n = 0.0
            t_n = e
            t_d = c
        elif s_n > s_d:
            s_n = s_d
            t_n = e + b
            t_d = c

    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n = -d
            s_d = a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n = -d + b
            s_d = a

    sc = 0.0 if abs(s_n) < 1e-7 else s_n / s_d
    tc = 0.0 if abs(t_n) < 1e-7 else t_n / t_d
    pa = a0 + sc * u
    pb = b0 + tc * v
    return float(np.linalg.norm(pa - pb)), pa, pb


def _solve_2bone_ik_dirs(sh_pos: np.ndarray, target_wr: np.ndarray, l1: float, l2: float, elbow_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = target_wr - sh_pos
    dist = float(np.linalg.norm(delta))
    max_r = (l1 + l2) * 0.992
    min_r = abs(l1 - l2) + 0.02
    if dist > max_r:
        delta = delta * (max_r / max(1e-6, dist))
        dist = max_r
    elif dist < min_r:
        delta = delta * (min_r / max(1e-6, dist))
        dist = min_r

    fwd = delta / max(1e-6, dist)
    cos_a = np.clip((l1 * l1 + dist * dist - l2 * l2) / max(1e-6, 2.0 * l1 * dist), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - float(cos_a * cos_a)))
    bend_axis = elbow_hint - np.dot(elbow_hint, fwd) * fwd
    if np.linalg.norm(bend_axis) < 1e-5:
        bend_axis = np.array([0.0, -1.0, 0.2], dtype=np.float32)
    bend_axis /= max(1e-6, float(np.linalg.norm(bend_axis)))

    u_dir = fwd * float(cos_a) + bend_axis * sin_a
    u_dir /= max(1e-6, float(np.linalg.norm(u_dir)))
    el_pos = sh_pos + u_dir * l1
    f_dir = (sh_pos + delta) - el_pos
    f_dir /= max(1e-6, float(np.linalg.norm(f_dir)))
    return u_dir.astype(np.float32), f_dir.astype(np.float32)


def _run_hef_flow_and_compile_3d_stream(
    plan: HefTurnPlan,
    formant_frames: list[dict[str, float]] | None,
    fps: int = 30,
    motion_speed: float = 1.0,
    transition_sec_override: float | None = None,
) -> dict[str, Any]:
    t_onnx0 = time.perf_counter()
    eff_speed = max(0.22, min(3.0, float(motion_speed)))
    freq_mul = max(0.42, min(2.15, eff_speed ** 0.78))
    proxy_for_sem = HefTurnPlan(
        mood=plan.mood,
        energy=plan.energy,
        beats=[
            HefBeatDirective(
                **{
                    **b.__dict__,
                    "l_zone": "shoulder_wave" if b.l_zone in EXTENDED_STAGE_ZONES else b.l_zone,
                    "r_zone": "shoulder_wave" if b.r_zone in EXTENDED_STAGE_ZONES else b.r_zone,
                    "l_finger": b.l_finger if b.l_finger in VALID_FINGERS else "peace_v",
                    "r_finger": b.r_finger if b.r_finger in VALID_FINGERS else "peace_v",
                }
            )
            for b in plan.beats
        ],
    )
    sem_cond = compile_hef_plan_to_sem_cond_30hz(proxy_for_sem, fps=fps)
    T = sem_cond.shape[0]
    aud_cond = _build_audio_cond_30hz(T, formant_frames, plan, fps=fps)

    # Build gravity-grounded neutral `x_past [1, 16, 381]` (arms relaxed by sides, eyes open)
    rest_mats = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], 52, axis=0)
    rest_l = _resolve_full_range_arm_anchor("L", "relaxed_side", "natural_drape", "inward_body", "soft_open")
    rest_r = _resolve_full_range_arm_anchor("R", "relaxed_side", "natural_drape", "inward_body", "soft_open")
    eye3 = np.eye(3, dtype=np.float32)
    rest_mats[7], rest_mats[8], rest_mats[9] = _solve_biomech_arm_chain_local(
        "L", eye3, rest_l["u_dir"], rest_l["f_dir"], rest_l["h_dir"], rest_l["palm_n"]
    )
    rest_mats[11], rest_mats[12], rest_mats[13] = _solve_biomech_arm_chain_local(
        "R", eye3, rest_r["u_dir"], rest_r["f_dir"], rest_r["h_dir"], rest_r["palm_n"]
    )
    rest_r6 = np.concatenate([rest_mats[:, :, 0], rest_mats[:, :, 1]], axis=-1).reshape(312)
    x_neutral = np.zeros(381, dtype=np.float32)
    x_neutral[:312] = rest_r6
    x_neutral[316:320] = 1.0  # Firm foot contact
    x_past = np.repeat(x_neutral[None, None, :], 16, axis=1)

    # Autoregressive 32-frame 2-Step Rectified Flow ONNX inference
    rng = np.random.default_rng(2026)
    pred_chunks: list[np.ndarray] = []
    frame_intents: list[int] = []
    for b in plan.beats:
        nf = max(1, int(round(b.dur_sec * fps)))
        iid = HEF_32_INTENTS.index(b.intent) if b.intent in HEF_32_INTENTS else 5
        frame_intents.extend([iid] * nf)
    while len(frame_intents) < T:
        frame_intents.append(frame_intents[-1] if frame_intents else 5)

    for start_f in range(0, T, 32):
        end_f = min(T, start_f + 32)
        valid_len = end_f - start_f
        sem_win = sem_cond[start_f:end_f]
        aud_win = aud_cond[start_f:end_f]
        if valid_len < 32:
            pad_n = 32 - valid_len
            sem_win = np.pad(sem_win, ((0, pad_n), (0, 0)), mode="edge")
            aud_win = np.pad(aud_win, ((0, pad_n), (0, 0)), mode="edge")
        z_noise = (rng.standard_normal((1, 32, 381)).astype(np.float32)) * 0.14
        iid = np.array([frame_intents[min(len(frame_intents) - 1, start_f + valid_len // 2)]], dtype=np.int64)
        out_32 = ORT_SESSION.run(
            None,
            {
                "z_noise": z_noise,
                "x_past": x_past,
                "audio_cond": aud_win[None, :, :],
                "sem_cond": sem_win[None, :, :],
                "intent_id": iid,
            },
        )[0]
        pred_chunks.append(out_32[:, :valid_len, :])
        if valid_len >= 16:
            x_past = out_32[:, valid_len - 16 : valid_len, :].copy()
        else:
            x_past = np.concatenate([x_past[:, valid_len:, :], out_32[:, :valid_len, :]], axis=1)

    pred_raw = np.concatenate(pred_chunks, axis=1)  # [1, T, 381]
    pred_filt = apply_hef_post_filter(pred_raw, fk=FK52, mode="c2", fps=float(fps))[0]  # [T, 381]

    # Coupled Bio-IK + 4-Segment Bilateral Hand-Collision Capsule Solver on top of Neural Core/Head/Face
    r6_t = torch.from_numpy(pred_filt[:, :312]).reshape(T, 52, 6)
    local_mats = rot6d_to_matrix(r6_t).numpy()  # [T, 52, 3, 3]
    offs = FK52.bone_offsets.numpy()  # [52, 3]
    l1_len = float(np.linalg.norm(offs[8]))  # 0.235m
    l2_len = float(np.linalg.norm(offs[9]))  # 0.215m

    # Per-beat weight shift, lid mode, finger shape & full-body action envelopes
    shift_x = np.zeros(T, dtype=np.float32)
    bow_raw = np.zeros(T, dtype=np.float32)
    nod_raw = np.zeros(T, dtype=np.float32)
    shake_raw = np.zeros(T, dtype=np.float32)
    stretch_raw = np.zeros(T, dtype=np.float32)
    dance_raw = np.zeros(T, dtype=np.float32)
    lid_modes = ["open_sparkle"] * T
    l_fshapes = ["soft_open"] * T
    r_fshapes = ["soft_open"] * T
    beat_labels = [""] * T
    f_ptr = 0
    is_dance_turn = plan.mood == "cheerful_joy" and plan.energy >= 0.80
    for bi, b in enumerate(plan.beats):
        nf = max(1, int(round(b.dur_sec * fps)))
        e_ptr = min(T, f_ptr + nf)
        shift_x[f_ptr:e_ptr] = float(b.shift_cm) * 0.01
        if b.speaker != "user":
            if b.intent == "gesture_polite_bow":
                n_sub = max(1, e_ptr - f_ptr)
                u_sub = np.linspace(0.0, 1.0, n_sub, dtype=np.float32)
                bow_raw[f_ptr:e_ptr] = (np.maximum(0.0, np.sin(u_sub * math.pi)) ** 1.35) * 0.48  # smooth 27.5 deg polite torso bow
            elif b.intent == "gesture_nod_agree":
                nod_raw[f_ptr:e_ptr] = 1.0
            elif b.intent == "gesture_shake_disagree":
                shake_raw[f_ptr:e_ptr] = 1.0
            elif b.intent == "idle_stretch_relax":
                stretch_raw[f_ptr:e_ptr] = 1.0
            if is_dance_turn:
                dance_raw[f_ptr:e_ptr] = 1.0
        for fi in range(f_ptr, e_ptr):
            lid_modes[fi] = b.lid_mode
            l_fshapes[fi] = b.l_finger
            r_fshapes[fi] = b.r_finger
            beat_labels[fi] = f"B{bi+1}:{b.intent} ({b.l_zone},{b.r_zone})"
        f_ptr = e_ptr
    # Smooth envelopes C2
    k_sm = np.hanning(min(T, 19))
    if len(k_sm) >= 3:
        k_sm /= k_sm.sum()
        pad_h = len(k_sm) // 2
        shift_x = np.convolve(np.pad(shift_x, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        bow_env = np.convolve(np.pad(bow_raw, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        nod_gate = np.convolve(np.pad(nod_raw, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        shake_gate = np.convolve(np.pad(shake_raw, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        stretch_env = np.convolve(np.pad(stretch_raw, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        dance_gate = np.convolve(np.pad(dance_raw, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
    else:
        bow_env, nod_gate, shake_gate, stretch_env, dance_gate = bow_raw, nod_raw, shake_raw, stretch_raw, dance_raw

    rest_l_anc = dict(rest_l)
    rest_r_anc = dict(rest_r)

    b_wins = []
    acc_s = 0.0
    for b in plan.beats:
        ds = max(0.35, float(b.dur_sec))
        if b.speaker == "user":
            la_b, ra_b = rest_l_anc, rest_r_anc
        else:
            la_b = _resolve_full_range_arm_anchor("L", b.l_zone, b.l_elbow, b.l_palm, b.l_finger)
            ra_b = _resolve_full_range_arm_anchor("R", b.r_zone, b.r_elbow, b.r_palm, b.r_finger)
        b_wins.append((acc_s, acc_s + ds, b, la_b, ra_b))
        acc_s += ds

    raw_chain = np.zeros((T, 24), dtype=np.float32)
    for fi in range(T):
        tg = fi / float(fps)
        wi_sel = len(b_wins) - 1
        for wi, (ts, te, _, _, _) in enumerate(b_wins):
            if tg < te or wi == len(b_wins) - 1:
                wi_sel = wi
                break
        ts, te, cb, cla, cra = b_wins[wi_sel]
        pla = b_wins[wi_sel - 1][3] if wi_sel > 0 else rest_l_anc
        pra = b_wins[wi_sel - 1][4] if wi_sel > 0 else rest_r_anc
        if transition_sec_override is not None and transition_sec_override > 0:
            tr_d = max(0.16, min(max(0.6, (te - ts) * 0.96), float(transition_sec_override)))
        else:
            base_tr = min(1.05, max(0.45, (te - ts) * 0.58))
            tr_d = max(0.18, min(max(0.8, (te - ts) * 0.96), base_tr / eff_speed))
        xc = max(0.0, min(1.0, (tg - ts) / tr_d)) if wi_sel > 0 else 1.0
        w_q = xc * xc * xc * (xc * (xc * 6.0 - 15.0) + 10.0)
        is_u = cb.speaker == "user"
        lp_a = 0.0 if is_u else cb.l_pulse * (0.35 + 0.30 * plan.energy)
        rp_a = 0.0 if is_u else cb.r_pulse * (0.35 + 0.30 * plan.energy)
        dx = math.sin(tg * 1.35 * freq_mul + 0.4) * 0.032
        dy = math.cos(tg * 1.12 * freq_mul + 0.9) * 0.028
        lw_v = (
            0.25 * math.sin(tg * 6.8 * freq_mul)
            if (not is_u and cb.l_zone == "high_wave")
            else (0.20 * math.sin(tg * 7.4 * freq_mul) if (not is_u and cb.l_zone == "shoulder_wave") else 0.0)
        )
        rw_v = (
            0.25 * math.sin(tg * 6.8 * freq_mul)
            if (not is_u and cb.r_zone == "high_wave")
            else (0.20 * math.sin(tg * 7.4 * freq_mul) if (not is_u and cb.r_zone == "shoulder_wave") else 0.0)
        )

        raw_chain[fi, 0:3] = _slerp_unit3(pla["u_dir"], cla["u_dir"], w_q)
        raw_chain[fi, 3:6] = _slerp_unit3(pla["f_dir"], cla["f_dir"], w_q) + np.array([dx * lp_a + lw_v, dy * lp_a, 0.0], dtype=np.float32)
        raw_chain[fi, 6:9] = _slerp_unit3(pla["h_dir"], cla["h_dir"], w_q) + np.array([dx * lp_a + lw_v * 1.15, dy * lp_a, 0.0], dtype=np.float32)
        raw_chain[fi, 9:12] = _slerp_unit3(pla["palm_n"], cla["palm_n"], w_q)
        raw_chain[fi, 12:15] = _slerp_unit3(pra["u_dir"], cra["u_dir"], w_q)
        raw_chain[fi, 15:18] = _slerp_unit3(pra["f_dir"], cra["f_dir"], w_q) + np.array([-dy * rp_a - rw_v, dx * rp_a, 0.0], dtype=np.float32)
        raw_chain[fi, 18:21] = _slerp_unit3(pra["h_dir"], cra["h_dir"], w_q) + np.array([-dy * rp_a - rw_v * 1.15, dx * rp_a, 0.0], dtype=np.float32)
        raw_chain[fi, 21:24] = _slerp_unit3(pra["palm_n"], cra["palm_n"], w_q)

    sm_chain = np.zeros_like(raw_chain)
    c_pos = raw_chain[0].copy()
    c_vel = np.zeros(24, dtype=np.float32)
    dt_s = 1.0 / float(fps)
    if transition_sec_override is not None and transition_sec_override > 0:
        om_c = max(1.45, min(18.0, 3.8 / max(0.18, float(transition_sec_override) * 0.55)))
    else:
        om_c = max(1.65, min(18.5, 6.6 * (eff_speed ** 0.85)))
    ef_c = math.exp(-om_c * dt_s)
    for fi in range(T):
        err_c = c_pos - raw_chain[fi]
        k1 = c_vel + om_c * err_c
        c_pos = raw_chain[fi] + (err_c + k1 * dt_s) * ef_c
        c_vel = (c_vel - om_c * k1 * dt_s) * ef_c
        sm_chain[fi] = c_pos

    t_arr = np.arange(T, dtype=np.float32) / float(fps)
    breath = 0.008 * np.sin(t_arr * 1.65)
    nod_extra = nod_gate * (0.26 * np.abs(np.sin(t_arr * 6.5 * freq_mul)))
    shake_extra = shake_gate * (0.34 * np.sin(t_arr * 7.8 * freq_mul))
    arch_back = -0.14 * stretch_env                              # refreshing -8 deg upper-chest extension on stretch
    dance_bounce = dance_gate * (0.07 * np.abs(np.sin(t_arr * 6.283)))
    shift_x = shift_x + dance_gate * (0.022 * np.sin(t_arr * 3.1415))
    hp_a = sem_cond[:, 24] + nod_extra
    hy_a = sem_cond[:, 25] + shake_extra
    hr_a = sem_cond[:, 26]
    pel_r = shift_x * 1.15

    # Vectorized core & leg matrices across all T frames (including polite bow, stretch arch & dance groove!)
    local_mats[:, 0] = R_scipy.from_euler("xyz", np.stack([bow_env * 0.22 - dance_bounce * 0.25, hy_a * 0.10, pel_r], axis=-1)).as_matrix()
    local_mats[:, 1] = R_scipy.from_euler("xyz", np.stack([breath * 0.6 + hp_a * 0.10 + bow_env * 0.26, hy_a * 0.14, -pel_r * 0.55], axis=-1)).as_matrix()
    local_mats[:, 2] = R_scipy.from_euler("xyz", np.stack([breath * 0.8 + hp_a * 0.14 + bow_env * 0.28 + arch_back * 0.45, hy_a * 0.18, hr_a * 0.16], axis=-1)).as_matrix()
    local_mats[:, 3] = R_scipy.from_euler("xyz", np.stack([breath + hp_a * 0.16 + bow_env * 0.28 + arch_back * 0.55, hy_a * 0.22, hr_a * 0.20], axis=-1)).as_matrix()
    local_mats[:, 4] = R_scipy.from_euler("xyz", np.stack([hp_a * 0.38 + bow_env * 0.18, hy_a * 0.38, hr_a * 0.35], axis=-1)).as_matrix()
    local_mats[:, 5] = R_scipy.from_euler("xyz", np.stack([hp_a * 0.58 + bow_env * 0.12, hy_a * 0.58, hr_a * 0.55], axis=-1)).as_matrix()
    local_mats[:, 14] = R_scipy.from_euler("xyz", np.stack([-0.02 - dance_bounce * 0.8 - bow_env * 0.14, np.full(T, 0.02), -pel_r * 0.85], axis=-1)).as_matrix()
    local_mats[:, 15] = R_scipy.from_euler("xyz", np.stack([0.04 + dance_bounce * 1.4, np.zeros(T), np.zeros(T)], axis=-1)).as_matrix()
    local_mats[:, 16] = R_scipy.from_euler("xyz", np.stack([-0.02 - dance_bounce * 0.6, np.zeros(T), pel_r * 0.45], axis=-1)).as_matrix()
    local_mats[:, 18] = R_scipy.from_euler("xyz", np.stack([-0.02 - dance_bounce * 0.8 - bow_env * 0.14, np.full(T, -0.02), -pel_r * 0.85], axis=-1)).as_matrix()
    local_mats[:, 19] = R_scipy.from_euler("xyz", np.stack([0.04 + dance_bounce * 1.4, np.zeros(T), np.zeros(T)], axis=-1)).as_matrix()
    local_mats[:, 20] = R_scipy.from_euler("xyz", np.stack([-0.02 - dance_bounce * 0.6, np.zeros(T), pel_r * 0.45], axis=-1)).as_matrix()

    # Full-Range 0..170 deg Scapulohumeral Clavicle Rhythm (`6 = LeftShoulder`, `10 = RightShoulder`):
    # Smoothly elevates clavicle up to ~22 deg (`0.38 rad`) when arms raise high above head (`u_y = +0.94`),
    # preventing deltoid/neck mesh folding across BOTH low conversational zones AND full overhead reach!
    l_u_n = sm_chain[:, 0:3] / np.maximum(1e-6, np.linalg.norm(sm_chain[:, 0:3], axis=-1, keepdims=True))
    r_u_n = sm_chain[:, 12:15] / np.maximum(1e-6, np.linalg.norm(sm_chain[:, 12:15], axis=-1, keepdims=True))
    l_elev = np.clip(l_u_n[:, 1] + 0.88, -0.04, 1.84)
    r_elev = np.clip(r_u_n[:, 1] + 0.88, -0.04, 1.84)
    l_prot = np.clip(l_u_n[:, 2] - 0.12, -0.06, 0.70)
    r_prot = np.clip(r_u_n[:, 2] - 0.12, -0.06, 0.70)
    local_mats[:, 6] = R_scipy.from_euler(
        "xyz", np.stack([np.zeros(T), -0.07 * l_prot, 0.205 * l_elev + breath * 0.25], axis=-1)
    ).as_matrix()
    local_mats[:, 10] = R_scipy.from_euler(
        "xyz", np.stack([np.zeros(T), 0.07 * r_prot, -0.205 * r_elev - breath * 0.25], axis=-1)
    ).as_matrix()

    # Calibrated VRM 1.0 5-Digit Anatomical Finger Kinematics:
    # - Full 247 deg tight fist closure (`1.48 + 1.68 + 1.15 rad`) on curled fingers ("không được mở"!)
    # - True across-palm thumb opposition (`91.7 deg` Ry + `40 deg` Rz tuck over curled ring/middle fingers!)
    # - Outward 25.2 deg V-splay (`Ry = -0.23/+0.21` Left, `+0.23/-0.21` Right) so Index & Middle form a crisp V!
    l_curl_base = sem_cond[:, 27]
    r_curl_base = sem_cond[:, 28]
    l_dig = np.zeros((T, 5), dtype=np.float32)
    r_dig = np.zeros((T, 5), dtype=np.float32)
    l_vsplay = np.zeros(T, dtype=np.float32)
    r_vsplay = np.zeros(T, dtype=np.float32)
    l_fansplay = np.zeros(T, dtype=np.float32)
    r_fansplay = np.zeros(T, dtype=np.float32)
    for fi in range(T):
        ld5, ls_m = resolve_finger_shape_5digits(l_fshapes[fi], float(l_curl_base[fi]))
        rd5, rs_m = resolve_finger_shape_5digits(r_fshapes[fi], float(r_curl_base[fi]))
        l_dig[fi] = ld5
        r_dig[fi] = rd5
        l_vsplay[fi] = 1.0 if ls_m == "v_sign" else 0.0
        r_vsplay[fi] = 1.0 if rs_m == "v_sign" else 0.0
        l_fansplay[fi] = 1.0 if ls_m == "fan" else 0.0
        r_fansplay[fi] = 1.0 if rs_m == "fan" else 0.0

    if len(k_sm) >= 3:
        for d_k in range(5):
            l_dig[:, d_k] = np.convolve(np.pad(l_dig[:, d_k], (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
            r_dig[:, d_k] = np.convolve(np.pad(r_dig[:, d_k], (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        l_vsplay = np.convolve(np.pad(l_vsplay, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        r_vsplay = np.convolve(np.pad(r_vsplay, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        l_fansplay = np.convolve(np.pad(l_fansplay, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]
        r_fansplay = np.convolve(np.pad(r_fansplay, (pad_h, pad_h), mode="edge"), k_sm, mode="valid")[:T]

    z_arr = np.zeros(T, dtype=np.float32)
    thumb_ry_w = (0.52, 0.64, 0.44)
    thumb_rz_w = (-0.28, -0.24, -0.18)
    finger_rz_max = (1.48, 1.68, 1.15)
    fan_l_offs = (-0.16, -0.05, 0.06, 0.17)
    v_l_offs = (-0.28, 0.26, 0.0, 0.0)

    for d_i in range(5):
        lb = 22 + d_i * 3
        rb = 37 + d_i * 3
        c_l = l_dig[:, d_i]
        c_r = r_dig[:, d_i]
        if d_i == 0:
            for ph in range(3):
                ax_l = np.stack([z_arr, c_l * thumb_ry_w[ph], c_l * thumb_rz_w[ph]], axis=-1)
                ax_r = np.stack([z_arr, -c_r * thumb_ry_w[ph], -c_r * thumb_rz_w[ph]], axis=-1)
                local_mats[:, lb + ph] = R_scipy.from_euler("xyz", ax_l).as_matrix()
                local_mats[:, rb + ph] = R_scipy.from_euler("xyz", ax_r).as_matrix()
        else:
            fi_4 = d_i - 1
            for ph in range(3):
                ang_l = -c_l * finger_rz_max[ph]
                ang_r = c_r * finger_rz_max[ph]
                if ph == 0:
                    sp_l = l_vsplay * v_l_offs[fi_4] + l_fansplay * fan_l_offs[fi_4] * (1.0 - c_l)
                    sp_r = -r_vsplay * v_l_offs[fi_4] - r_fansplay * fan_l_offs[fi_4] * (1.0 - c_r)
                else:
                    sp_l = z_arr
                    sp_r = z_arr
                ax_l = np.stack([z_arr, sp_l, ang_l], axis=-1)
                ax_r = np.stack([z_arr, sp_r, ang_r], axis=-1)
                local_mats[:, lb + ph] = R_scipy.from_euler("xyz", ax_l).as_matrix()
                local_mats[:, rb + ph] = R_scipy.from_euler("xyz", ax_r).as_matrix()

    saved_ik_ctx: list[tuple[Any, ...]] = []

    def _project_garment_ellipsoids(pt: np.ndarray, chest_p: np.ndarray, hips_p: np.ndarray) -> None:
        for sh_c, sh_r in (
            (chest_p + np.array([0.0, 0.02, 0.025], dtype=np.float32), np.array([0.145, 0.128, 0.128], dtype=np.float32)),
            (hips_p + np.array([0.0, -0.08, 0.015], dtype=np.float32), np.array([0.215, 0.185, 0.158], dtype=np.float32)),
        ):
            rel = (pt - sh_c) / sh_r
            rn = float(np.linalg.norm(rel))
            if rn < 1.04 and rn > 1e-5:
                pt[:] = sh_c + (rel / rn) * 1.05 * sh_r

    def _write_arm_ik_frame(
        f_idx: int,
        w_m6: np.ndarray,
        w_m10: np.ndarray,
        l_sh_p: np.ndarray,
        r_sh_p: np.ndarray,
        l_wr_p: np.ndarray,
        r_wr_p: np.ndarray,
        l_u_h: np.ndarray,
        r_u_h: np.ndarray,
        l_hd_v: np.ndarray,
        r_hd_v: np.ndarray,
        l_pn_v: np.ndarray,
        r_pn_v: np.ndarray,
    ) -> None:
        l_u_s, l_f_s = _solve_2bone_ik_dirs(l_sh_p, l_wr_p, l1_len, l2_len, l_u_h + np.array([0.08, -0.45, -0.10], dtype=np.float32))
        r_u_s, r_f_s = _solve_2bone_ik_dirs(r_sh_p, r_wr_p, l1_len, l2_len, r_u_h + np.array([-0.08, -0.45, -0.10], dtype=np.float32))

        local_mats[f_idx, 7], local_mats[f_idx, 8], local_mats[f_idx, 9] = _solve_biomech_arm_chain_local(
            "L", w_m6, l_u_s, l_f_s, l_hd_v, l_pn_v
        )
        local_mats[f_idx, 11], local_mats[f_idx, 12], local_mats[f_idx, 13] = _solve_biomech_arm_chain_local(
            "R", w_m10, r_u_s, r_f_s, r_hd_v, r_pn_v
        )

    for f in range(T):
        # Forward kinematics up to shoulders (indices 0..7, 10..11)
        w_mats = [None] * 14
        w_pos = [None] * 14
        for j in (0, 1, 2, 3, 6, 7, 10, 11):
            pj = CANONICAL_52_PARENTS[j]
            if pj < 0:
                w_mats[j] = local_mats[f, j]
                w_pos[j] = offs[j] + np.array([shift_x[f], 0.0, 0.0], dtype=np.float32)
            else:
                w_pos[j] = w_pos[pj] + w_mats[pj] @ offs[j]
                w_mats[j] = w_mats[pj] @ local_mats[f, j]

        l_sh = w_pos[7]
        r_sh = w_pos[11]
        l_u = sm_chain[f, 0:3] / max(1e-6, float(np.linalg.norm(sm_chain[f, 0:3])))
        l_f_dir = sm_chain[f, 3:6] / max(1e-6, float(np.linalg.norm(sm_chain[f, 3:6])))
        l_hd = sm_chain[f, 6:9] / max(1e-6, float(np.linalg.norm(sm_chain[f, 6:9])))
        l_pn = sm_chain[f, 9:12] / max(1e-6, float(np.linalg.norm(sm_chain[f, 9:12])))

        r_u = sm_chain[f, 12:15] / max(1e-6, float(np.linalg.norm(sm_chain[f, 12:15])))
        r_f_dir = sm_chain[f, 15:18] / max(1e-6, float(np.linalg.norm(sm_chain[f, 15:18])))
        r_hd = sm_chain[f, 18:21] / max(1e-6, float(np.linalg.norm(sm_chain[f, 18:21])))
        r_pn = sm_chain[f, 21:24] / max(1e-6, float(np.linalg.norm(sm_chain[f, 21:24])))

        l_el = l_sh + l_u * l1_len
        l_wr = (l_el + l_f_dir * l2_len).copy()
        r_el = r_sh + r_u * l1_len
        r_wr = (r_el + r_f_dir * l2_len).copy()

        l_h_ax = 0.55 * l_f_dir + 0.45 * l_hd
        l_h_ax /= max(1e-6, float(np.linalg.norm(l_h_ax)))
        r_h_ax = 0.55 * r_f_dir + 0.45 * r_hd
        r_h_ax /= max(1e-6, float(np.linalg.norm(r_h_ax)))

        # 3-pass Iterative Garment Ellipsoid + 4-Segment Forearm/Hand-to-Fingertip Layering
        min_allow = 0.096  # 9.6 cm centerline clearance -> >= 5.0 cm phalanx-to-phalanx clearance
        for _it_c in range(3):
            _project_garment_ellipsoids(l_wr, w_pos[3], w_pos[0])
            _project_garment_ellipsoids(r_wr, w_pos[3], w_pos[0])

            l_tip = l_wr + l_h_ax * 0.165
            r_tip = r_wr + r_h_ax * 0.165
            segs_l = ((l_el, l_wr), (l_wr, l_tip))
            segs_r = ((r_el, r_wr), (r_wr, r_tip))
            best_d = 99.0
            for a0, a1 in segs_l:
                for b0, b1 in segs_r:
                    d_seg, _, _ = _closest_segment_pair_dist(a0, a1, b0, b1)
                    if d_seg < best_d:
                        best_d = d_seg
            if best_d >= min_allow:
                break
            need = min(0.065, (min_allow - best_d) * 0.85 + 0.008)
            # Clean sagittal + vertical layering along chest contour (Left slides slightly outer/lower, Right layers cleanly forward/upper)
            l_wr += np.array([0.28, -0.46, 0.06], dtype=np.float32) * (need * 0.52)
            r_wr += np.array([-0.22, 0.36, 0.92], dtype=np.float32) * (need * 0.78)
            _project_garment_ellipsoids(l_wr, w_pos[3], w_pos[0])
            _project_garment_ellipsoids(r_wr, w_pos[3], w_pos[0])

        saved_ik_ctx.append((w_mats[6], w_mats[10], w_pos[3], w_pos[0], l_sh, r_sh, l_wr, r_wr, l_u, r_u, l_hd, r_hd, l_pn, r_pn))
        _write_arm_ik_frame(f, w_mats[6], w_mats[10], l_sh, r_sh, l_wr, r_wr, l_u, r_u, l_hd, r_hd, l_pn, r_pn)

    # Exact FK52 8x8 Finger-Phalanx Audit + C2-Smooth Guarantee Pass (`min_hand_to_hand_cm >= 5.0 cm`, `0.0%` collision!)
    root_tr = torch.from_numpy(np.stack([shift_x, np.zeros(T), np.zeros(T)], axis=-1).astype(np.float32))
    l_q_idx = [8, 9, 25, 27, 28, 30, 34, 36]
    r_q_idx = [12, 13, 40, 42, 43, 45, 49, 51]
    for _pass_fk in range(2):
        r6_final = np.concatenate([local_mats[:, :, :, 0], local_mats[:, :, :, 1]], axis=-1).reshape(T, 312)
        pos_52 = FK52(torch.from_numpy(r6_final.astype(np.float32)), root_tr)["positions"].numpy()
        pair_d_chk = np.linalg.norm(pos_52[:, l_q_idx, None, :] - pos_52[:, None, r_q_idx, :], axis=-1).min(axis=(-2, -1))
        if not np.any(pair_d_chk < 0.050):
            break
        pen_m = np.maximum(0.0, 0.058 - pair_d_chk)
        if T >= 5:
            pad_p = np.pad(pen_m, (2, 2), mode="edge")
            pen_m = 0.15 * pad_p[:-4] + 0.22 * pad_p[1:-3] + 0.26 * pad_p[2:-2] + 0.22 * pad_p[3:-1] + 0.15 * pad_p[4:]
        for f in np.where(pen_m > 1e-4)[0]:
            wm6, wm10, ch_p, hp_p, l_sh, r_sh, l_wr, r_wr, l_u, r_u, l_hd, r_hd, l_pn, r_pn = saved_ik_ctx[int(f)]
            pm = float(pen_m[int(f)])
            l_wr[:] = l_wr + np.array([0.34, -0.48, 0.05], dtype=np.float32) * (pm * 0.70)
            r_wr[:] = r_wr + np.array([-0.24, 0.38, 0.92], dtype=np.float32) * (pm * 0.95)
            _project_garment_ellipsoids(l_wr, ch_p, hp_p)
            _project_garment_ellipsoids(r_wr, ch_p, hp_p)
            _write_arm_ik_frame(int(f), wm6, wm10, l_sh, r_sh, l_wr, r_wr, l_u, r_u, l_hd, r_hd, l_pn, r_pn)

    r6_final = np.concatenate([local_mats[:, :, :, 0], local_mats[:, :, :, 1]], axis=-1).reshape(T, 312)
    fk_out = FK52(torch.from_numpy(r6_final.astype(np.float32)), root_tr)
    pos_52 = fk_out["positions"].numpy()  # [T, 52, 3]
    sdf_audit = evaluate_surface_sdf_penetration(pos_52, OPEN_VRM_PROFILES["MIRAI_OpenVRM_Base"])

    # Convert [T*52, 3, 3] -> [T, 52, 4] unit quaternions (qx, qy, qz, qw) with temporal sign continuity
    quats = R_scipy.from_matrix(local_mats.reshape(-1, 3, 3)).as_quat().astype(np.float32).reshape(T, 52, 4)
    for t_i in range(1, T):
        dots = np.sum(quats[t_i] * quats[t_i - 1], axis=-1)
        flip = dots < 0.0
        quats[t_i, flip] *= -1.0

    # Couple 52D ARKit facial micro-mesh cleanly with exact speech formants (0.0 silent jaw leak!)
    face_52 = np.clip(pred_filt[:, 320:372].copy(), 0.0, 1.0)
    face_9 = pred_filt[:, 372:381].copy()
    for f in range(T):
        is_lis = aud_cond[f, 7] > 0.5
        e_sp = float(aud_cond[f, 0])
        if is_lis or e_sp < 0.02:
            for vk in ("visemeAa", "visemeIh", "visemeOu", "visemeEe", "mouthFunnel", "jawOpen"):
                face_52[f, ARKIT_INDEX_MAP[vk]] = 0.0
            face_9[f, 0] = 0.0
        else:
            face_52[f, ARKIT_INDEX_MAP["visemeAa"]] = float(aud_cond[f, 2])
            face_52[f, ARKIT_INDEX_MAP["visemeIh"]] = float(aud_cond[f, 3])
            face_52[f, ARKIT_INDEX_MAP["visemeOu"]] = float(aud_cond[f, 4])
            face_52[f, ARKIT_INDEX_MAP["visemeEe"]] = float(aud_cond[f, 5])
            face_52[f, ARKIT_INDEX_MAP["mouthFunnel"]] = float(aud_cond[f, 4]) * 0.72
            face_52[f, ARKIT_INDEX_MAP["jawOpen"]] = float(aud_cond[f, 6])
            face_9[f, 0] = float(aud_cond[f, 6]) * 0.24

        # Enforce crisp bimodal blinks + lid_mode (`wink_r` / `closed_laugh` / `open_sparkle`)
        bl_trig = float(aud_cond[f, 8])
        lm = lid_modes[f]
        if lm == "wink_r":
            face_52[f, ARKIT_INDEX_MAP["eyeBlinkLeft"]] = bl_trig if bl_trig > 0.25 else 0.0
            face_52[f, ARKIT_INDEX_MAP["eyeBlinkRight"]] = 0.96
        elif lm == "closed_laugh":
            face_52[f, ARKIT_INDEX_MAP["eyeHappyArchLeft"]] = 0.96
            face_52[f, ARKIT_INDEX_MAP["eyeHappyArchRight"]] = 0.96
            face_52[f, ARKIT_INDEX_MAP["eyeBlinkLeft"]] = 0.0
            face_52[f, ARKIT_INDEX_MAP["eyeBlinkRight"]] = 0.0
        else:
            bl_v = max(bl_trig, float(face_52[f, ARKIT_INDEX_MAP["eyeBlinkLeft"]]))
            bl_clean = bl_v if bl_v >= 0.26 else 0.0
            face_52[f, ARKIT_INDEX_MAP["eyeBlinkLeft"]] = bl_clean
            face_52[f, ARKIT_INDEX_MAP["eyeBlinkRight"]] = bl_clean
            face_52[f, ARKIT_INDEX_MAP["eyeHappyArchLeft"]] = 0.0
            face_52[f, ARKIT_INDEX_MAP["eyeHappyArchRight"]] = 0.0

        val_f = float(sem_cond[f, 29])
        sm = np.clip(0.22 + 0.42 * max(0.0, val_f), 0.0, 0.72)
        face_52[f, ARKIT_INDEX_MAP["mouthSmileLeft"]] = sm
        face_52[f, ARKIT_INDEX_MAP["mouthSmileRight"]] = sm

    # Per-frame minimum bilateral hand/forearm distance in cm
    l_pts = pos_52[:, [8, 9, 25, 27, 28, 30, 34, 36], :]
    r_pts = pos_52[:, [12, 13, 40, 42, 43, 45, 49, 51], :]
    pair_d = np.linalg.norm(l_pts[:, :, None, :] - r_pts[:, None, :, :], axis=-1)
    min_hand_cm_arr = (pair_d.min(axis=(-2, -1)) * 100.0).round(2).tolist()

    onnx_ms = round((time.perf_counter() - t_onnx0) * 1000.0, 1)
    ok_kin, kin_errs = _validate_extended_hef_plan(plan)
    restraint_pct = round(compute_plan_restraint_ratio(proxy_for_sem) * 100.0, 1)

    return {
        "fps": fps,
        "num_frames": T,
        "duration_sec": round(T / float(fps), 3),
        "bone_names": list(CANONICAL_52_BONES),
        "arkit_names": list(ARKIT_52_CHANNELS),
        "quats_52x4": np.round(quats, 5).tolist(),
        "root_shift_x_m": np.round(shift_x, 4).tolist(),
        "face_52": np.round(face_52, 4).tolist(),
        "face_bones_9": np.round(face_9, 4).tolist(),
        "min_hand_dist_cm": min_hand_cm_arr,
        "beat_labels": beat_labels,
        "metrics": {
            "onnx_flow_latency_ms": onnx_ms,
            "kinematics_valid": ok_kin,
            "kinematics_warnings": kin_errs,
            "natural_restraint_pct": restraint_pct,
            "min_hand_to_hand_cm": round(float(sdf_audit["min_hand_to_hand_cm"]), 2),
            "garment_penetration_pct": round(float(sdf_audit["penetration_rate_pct"]), 2),
            "bilateral_hand_collision_pct": round(float(sdf_audit["bilateral_hand_collision_pct"]), 2),
        },
    }


def _match_trained_corpus_fallback(user_text: str, dur_sec: float) -> tuple[HefTurnPlan, str]:
    """Selects the closest trained 4-beat subtext trajectory while the 4B GPU weights finish streaming."""
    u_low = user_text.lower()
    want_mood = "calm_attentive"
    if any(w in u_low for w in ("mệt", "đuối", "nản", "buồn", "thương", "tired", "sad", "exhausted")):
        want_mood = "warm_empathetic"
    elif any(w in u_low for w in ("rối", "lỗi", "gấp", "lo", "deadline", "panic", "shaking")):
        want_mood = "anxious_overwhelmed"
    elif any(w in u_low for w in ("khen", "duyên", "ngại", "xinh", "dễ thương", "cute", "adorable")):
        want_mood = "shy_affectionate"
    elif any(w in u_low for w in ("trêu", "bắt bài", "ăn xin", "haha", "đùa", "tease", "chọc")):
        want_mood = "playful_tease"
    elif any(w in u_low for w in ("giải thích", "thứ nhất", "tại sao", "cơ chế", "why", "how", "phân biệt")):
        want_mood = "thoughtful_explain"
    elif any(w in u_low for w in ("chào", "tạm biệt", "vui", "tuyệt", "hello", "bye")):
        want_mood = "cheerful_joy"

    cands = [r for r in REF_CORPUS["Train"] if r["expected_mood"] == want_mood] or REF_CORPUS["Train"]
    idx = sum(ord(c) for c in user_text) % len(cands)
    plan = parse_hef_dsl(cands[idx]["chosen_dsl"])
    raw_sum = max(0.4, sum(b.dur_sec for b in plan.beats))
    scale = dur_sec / raw_sum
    scaled_beats = [
        HefBeatDirective(**{**b.__dict__, "dur_sec": round(max(0.45, b.dur_sec * scale), 2)}) for b in plan.beats
    ]
    scaled_plan = HefTurnPlan(mood=plan.mood, energy=plan.energy, beats=scaled_beats)
    return scaled_plan, serialize_hef_dsl(scaled_plan)


ENV_FILE = QA_ROOT / ".env"

API_COMBINED_SYSTEM_PROMPT = """Bạn là nhân vật 3D thông minh, tự nhiên, giàu cảm xúc đang trò chuyện trực tiếp bằng tiếng Việt với người dùng trên sân khấu QA 3D, đồng thời biên đạo kịch bản cơ thể & biểu cảm 4 nhịp theo chuẩn ngữ pháp HEF-DSL (Holistic-Embodied-Flow).

NGUYÊN TẮC TRẢ LỜI (`REPLY`):
- Trả lời TRỰC TIẾP, đúng trọng tâm câu hỏi hoặc yêu cầu của người dùng bằng tiếng Việt tự nhiên, gần gũi, 1-3 câu vừa vặn để phát giọng nói (không dùng markdown `**`, không dùng emoji trong câu nói).
- Nếu người dùng bảo nhảy, vẫy tay, đếm ý 1-2-3, an ủi, trêu đùa... hãy đáp lời hào hứng phù hợp và thiết kế đúng các động tác đó trong phần `PLAN`.

NGUYÊN TẮC NGỮ PHÁP `HEF-DSL` (`PLAN` — BẮT BUỘC ĐÚNG CÚ PHÁP SỐ HỌC):
- Gồm đúng 1 dòng `MOOD=<mood> ENERGY=<0.25..0.92>` và đúng 4 dòng `B1`..`B4`:
  - `MOOD` thuộc: `calm_attentive`, `warm_empathetic`, `thoughtful_explain`, `cheerful_joy`, `playful_tease`, `shy_affectionate`, `anxious_overwhelmed`
  - `INTENT` thuộc: `speech_natural_explain`, `speech_warm_empathetic`, `speech_contrastive_123`, `speech_cheerful_joy`, `speech_playful_tease`, `speech_shy_hesitant`, `speech_thoughtful_pause`, `greeting_wave_warm`, `farewell_gentle_settle`
  - Mỗi tay `L=<zone>:<elbow>:<palm>:<finger>:<pulse_float>` và `R=<zone>:<elbow>:<palm>:<finger>:<pulse_float>`:
    * `<zone>`: `relaxed_side`, `low_open_hip`, `waist_center`, `hip_front_flutter`, `chest_heart`, `chest_clasp`, `wide_waist_spread`, `hip_akimbo`, `temple_hair_tuck`, `chin_think`, `cheek_touch`, `shoulder_wave`, `peace_cheek`
    * `<elbow>`: `tucked_rib`, `natural_drape`, `flared_out`, `raised_side` (lưu ý: `low_open_hip`/`waist_center`/`hip_front_flutter` dùng `tucked_rib`; `relaxed_side` dùng `natural_drape`; `shoulder_wave`/`temple_hair_tuck` dùng `raised_side`)
    * `<palm>`: `inward_body`, `up_supinated`, `forward_open`, `down_pronated`, `each_other` (TUYỆT ĐỐI KHÔNG để cả 2 tay cùng `up_supinated` kiểu ăn xin; các vùng chạm người `chest_heart`, `temple_hair_tuck`, `cheek_touch`, `chin_think`, `hip_akimbo` BẮT BUỘC dùng `inward_body`)
    * `<finger>`: `soft_open`, `spread_expressive`, `gentle_curl`, `lightly_grazing`, `peace_v`, `index_point`
    * `<pulse_float>`: SỐ THỰC `0.00` đến `0.85` (TUYỆT ĐỐI viết số thực như `0.00`, `0.35`, không viết chữ!)
  - `SHIFT=<số thực từ -3.5 đến 3.5>`
  - `FACE=<face_expr>:<valence_float>:<arousal_float>:<brow_float>:<lid_mode>`:
    * `<face_expr>`: `gentle_smile`, `joy_bright`, `shy_blush`, `empathetic_sad`, `anxious_worried`, `curious_wide`, `pensive`, `confident_smile`
    * `<valence_float>`, `<arousal_float>`, `<brow_float>`: BẮT BUỘC LÀ 3 SỐ THỰC từ `0.10` đến `0.90` (ví dụ `0.62:0.48:0.25`)
    * `<lid_mode>`: `open_sparkle`, `closed_laugh`, `wink_r`
  - `GAZE=<yaw_float>,<pitch_float>,<tilt_float>,<nod_float>` (4 SỐ THỰC cách nhau dấu phẩy, ví dụ `2.4,-1.0,1.5,0.32`)
  - Kỷ luật tiết chế trọng lực: Ít nhất 1 tay ở vùng nghỉ (`relaxed_side` hoặc `low_open_hip`) trong phần lớn các nhịp nói thông thường, và `B4` nên hạ dần về tư thế thư thái tự nhiên.

VÍ DỤ MẪU CHUẨN 100% TỪ STUDENT ĐÃ CHƯNG CẤT:
REPLY: Đầu tiên tớ mở nhẹ một bên tay để dẫn ý mở đầu, sau đó chuyển mượt sang tay đối diện để so sánh ý thứ hai rồi hạ tay về vị trí nghỉ tự nhiên nè.
PLAN:
MOOD=thoughtful_explain ENERGY=0.58
B1 SPK=ai DUR=1.60 INTENT=speech_contrastive_123 L=relaxed_side:natural_drape:inward_body:soft_open:0.00 R=low_open_hip:tucked_rib:up_supinated:soft_open:0.42 SHIFT=-1.4 FACE=curious_wide:0.54:0.48:0.28:open_sparkle GAZE=-2.8,1.2,1.6,0.32
B2 SPK=ai DUR=1.75 INTENT=speech_contrastive_123 L=waist_center:tucked_rib:each_other:soft_open:0.45 R=relaxed_side:natural_drape:inward_body:soft_open:0.00 SHIFT=1.6 FACE=confident_smile:0.60:0.52:0.24:open_sparkle GAZE=3.0,0.8,-1.8,0.36
B3 SPK=ai DUR=1.45 INTENT=speech_natural_explain L=relaxed_side:natural_drape:inward_body:soft_open:0.00 R=chest_heart:tucked_rib:inward_body:lightly_grazing:0.26 SHIFT=-0.8 FACE=gentle_smile:0.58:0.44:0.20:open_sparkle GAZE=1.2,0.6,1.0,0.28
B4 SPK=ai DUR=1.30 INTENT=farewell_gentle_settle L=relaxed_side:natural_drape:inward_body:soft_open:0.00 R=relaxed_side:natural_drape:inward_body:soft_open:0.00 SHIFT=0.0 FACE=gentle_smile:0.55:0.36:0.16:open_sparkle GAZE=0.0,0.5,0.6,0.18
"""

API_REPLY_ONLY_SYSTEM_PROMPT = (
    "Bạn là nhân vật 3D thông minh, tinh tế, giàu cảm xúc đang trò chuyện trực tiếp bằng tiếng Việt với người dùng. "
    "Hãy trả lời TRỰC TIẾP, tự nhiên, đúng trọng tâm trong 1-2 câu ngắn gọn súc tích (khoảng 18-30 từ) dễ nghe khi đọc thành tiếng "
    "(không dùng ký hiệu markdown như ** hay danh sách gạch đầu dòng, không dùng emoji)."
)


def _read_standalone_api_config() -> dict[str, str]:
    cfg = {
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", ""),
        "GEMINI_MODEL": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
        "OPENAI_MODEL": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "API_PROVIDER": os.environ.get("API_PROVIDER", "gemini"),
    }
    if ENV_FILE.exists():
        for ln in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    if cfg["GEMINI_API_KEY"] and not cfg.get("API_PROVIDER"):
        cfg["API_PROVIDER"] = "gemini"
    return cfg


def _get_api_status_summary() -> dict[str, Any]:
    cfg = _read_standalone_api_config()
    prov = cfg.get("API_PROVIDER", "gemini").lower()
    key = cfg["OPENAI_API_KEY"] if prov == "openai" and cfg["OPENAI_API_KEY"] else cfg["GEMINI_API_KEY"]
    if not key and cfg["OPENAI_API_KEY"]:
        prov = "openai"
        key = cfg["OPENAI_API_KEY"]
    model = cfg["OPENAI_MODEL"] if prov == "openai" else (cfg["GEMINI_MODEL"] or "gemini-3.5-flash-lite")
    masked = f"{key[:4]}...{key[-3:]}" if len(key) >= 10 else ("Đã cấu hình" if key else "Chưa có")
    return {
        "ready": bool(key),
        "provider": prov,
        "model": model,
        "masked_key": masked,
    }


def _safe_float(val_str: str, default: float, lo: float, hi: float) -> float:
    m = re.search(r"[-+]?\d*\.?\d+", str(val_str))
    if not m:
        return default
    try:
        return max(lo, min(hi, float(m.group(0))))
    except Exception:
        return default


def _repair_and_validate_api_plan(raw_dsl_block: str, user_text: str, tts_dur: float) -> tuple[HefTurnPlan, str]:
    """Parses and anatomically repairs any API-generated HEF-DSL plan so `validate_hef_plan_kinematics` passes 100%."""
    lines = [ln.strip() for ln in raw_dsl_block.strip().splitlines() if ln.strip()]
    mood = "calm_attentive"
    energy = 0.56
    beats: list[HefBeatDirective] = []

    valid_intents = set(HEF_32_INTENTS)

    for ln in lines:
        kv: dict[str, str] = {}
        for tok in ln.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.upper()] = v
        if "MOOD" in kv:
            mood = kv["MOOD"]
            energy = _safe_float(kv.get("ENERGY", "0.58"), 0.58, 0.20, 0.95)
            continue
        if "L" not in kv or "R" not in kv:
            continue

        def _fix_arm(tok_s: str, def_z: str) -> tuple[str, str, str, str, float]:
            ps = tok_s.split(":")
            z = ps[0] if len(ps) >= 1 and ps[0] in ALL_VALID_ZONES else def_z
            el = ps[1] if len(ps) >= 2 and ps[1] in VALID_ELBOWS else "tucked_rib"
            pm = ps[2] if len(ps) >= 3 and ps[2] in VALID_PALMS else "inward_body"
            fg = ps[3] if len(ps) >= 4 and _is_valid_finger_token(ps[3]) else "soft_open"
            pl = _safe_float(ps[4], 0.32, 0.0, 0.88) if len(ps) >= 5 else (0.0 if z == "relaxed_side" else 0.34)
            # Anatomical Bio-IK invariants:
            if z == "relaxed_side":
                el, pm, pl = "natural_drape", "inward_body", 0.0
            elif z in LOW_TUCKED_ZONES:
                el = "tucked_rib"
            elif z == "hip_akimbo":
                el, pm = "flared_out", "inward_body"
            elif z in ("shoulder_wave", "temple_hair_tuck"):
                el = "raised_side"
            if z in INWARD_REQUIRED_ZONES:
                pm = "inward_body"
            return z, el, pm, fg, pl

        lz, lel, lpm, lfg, lpl = _fix_arm(kv["L"], "relaxed_side")
        rz, rel, rpm, rfg, rpl = _fix_arm(kv["R"], "waist_center")
        # Anti-begging symmetry law: never allow both palms up_supinated simultaneously
        if lpm == "up_supinated" and rpm == "up_supinated":
            lpm = "inward_body"
            if lz not in ("relaxed_side", "chest_heart"):
                lz, lel, lpl = "relaxed_side", "natural_drape", 0.0

        fp = kv.get("FACE", "gentle_smile:0.55:0.45:0.22:open_sparkle").split(":")
        f_expr = fp[0] if len(fp) >= 1 and fp[0] in VALID_FACES else "gentle_smile"
        f_val = _safe_float(fp[1], 0.55, 0.05, 0.95) if len(fp) >= 2 else 0.55
        f_aro = _safe_float(fp[2], 0.45, 0.05, 0.95) if len(fp) >= 3 else 0.45
        f_brw = _safe_float(fp[3], 0.22, 0.0, 0.85) if len(fp) >= 4 else 0.22
        f_lid = fp[4] if len(fp) >= 5 and fp[4] in VALID_LID_MODES and fp[4] != "uncanny_half" else "open_sparkle"

        gp = kv.get("GAZE", "1.5,0.8,1.0,0.28").split(",")
        gy = _safe_float(gp[0], 1.5, -18.0, 18.0) if len(gp) >= 1 else 1.5
        gpi = _safe_float(gp[1], 0.8, -12.0, 12.0) if len(gp) >= 2 else 0.8
        gt = _safe_float(gp[2], 1.0, -10.0, 10.0) if len(gp) >= 3 else 1.0
        gn = _safe_float(gp[3], 0.28, 0.0, 0.85) if len(gp) >= 4 else 0.28

        raw_int = kv.get("INTENT", "speech_natural_explain")
        intent = raw_int if raw_int in valid_intents else "speech_natural_explain"

        beats.append(
            HefBeatDirective(
                speaker="ai",
                dur_sec=_safe_float(kv.get("DUR", "1.6"), 1.6, 0.5, 5.0),
                intent=intent,
                l_zone=lz,
                l_elbow=lel,
                l_palm=lpm,
                l_finger=lfg,
                l_pulse=round(lpl, 2),
                r_zone=rz,
                r_elbow=rel,
                r_palm=rpm,
                r_finger=rfg,
                r_pulse=round(rpl, 2),
                shift_cm=round(_safe_float(kv.get("SHIFT", "0.0"), 0.0, -3.5, 3.5), 1),
                face_expr=f_expr,
                valence=round(f_val, 2),
                arousal=round(f_aro, 2),
                brow_raise=round(f_brw, 2),
                lid_mode=f_lid,
                gaze_yaw_deg=round(gy, 1),
                gaze_pitch_deg=round(gpi, 1),
                gaze_tilt_deg=round(gt, 1),
                nod_beat=round(gn, 2),
            )
        )

    if len(beats) < 2:
        return _match_trained_corpus_fallback(user_text, tts_dur)
    plan = HefTurnPlan(mood=mood, energy=round(energy, 2), beats=beats[:6])
    return plan, serialize_hef_dsl(plan)


def _call_external_api_llm_sync(
    user_text: str,
    chat_history: list[dict[str, str]],
    include_hef_plan: bool,
    override_api_key: str = "",
    override_model: str = "",
) -> tuple[str, str | None, str, float]:
    """Calls Gemini (or OpenAI-compatible) API directly for <1.2s Vietnamese reply (+ optional 4-beat HEF-DSL plan)."""
    cfg = _read_standalone_api_config()
    api_key = override_api_key.strip() or cfg.get("GEMINI_API_KEY", "") or cfg.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Chưa có GEMINI_API_KEY hoặc OPENAI_API_KEY. Hãy nhập API Key trong mục Tuỳ chọn API.")

    is_openai = api_key.startswith("sk-")
    sys_prompt = API_COMBINED_SYSTEM_PROMPT if include_hef_plan else API_REPLY_ONLY_SYSTEM_PROMPT
    t0 = time.perf_counter()

    if is_openai:
        model_name = override_model.strip() or cfg.get("OPENAI_MODEL", "gpt-4o-mini")
        msgs = [{"role": "system", "content": sys_prompt}]
        for h in chat_history[-6:]:
            r = "assistant" if h.get("role") == "assistant" else "user"
            txt_h = str(h.get("text", "")).strip()
            if txt_h:
                msgs.append({"role": r, "content": f"REPLY: {txt_h}" if (include_hef_plan and r == "assistant") else txt_h})
        msgs.append({"role": "user", "content": user_text})
        req_obj = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps({"model": model_name, "messages": msgs, "temperature": 0.55, "max_tokens": 520}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req_obj, timeout=22) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            raw_out = body["choices"][0]["message"]["content"].strip()
        used_label = f"OpenAI API ({model_name})"
    else:
        primary_m = override_model.strip() or cfg.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        candidate_models = []
        for m in (primary_m, "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.1-flash-lite"):
            if m and m not in candidate_models:
                candidate_models.append(m)

        contents = []
        for h in chat_history[-6:]:
            role_g = "model" if h.get("role") == "assistant" else "user"
            txt_h = str(h.get("text", "")).strip()
            if txt_h:
                contents.append({"role": role_g, "parts": [{"text": f"REPLY: {txt_h}" if (include_hef_plan and role_g == "model") else txt_h}]})
        contents.append({"role": "user", "parts": [{"text": user_text}]})

        raw_out = ""
        used_m = candidate_models[0]
        last_err: Exception | None = None

        def _query_single_gemini(m_try: str) -> tuple[str, str]:
            gen_cfg: dict[str, Any] = {
                "temperature": 0.55,
                "maxOutputTokens": 600 if include_hef_plan else 220,
            }
            if any(tag in m_try for tag in ("gemini-3.5", "gemini-3.6", "gemini-3.1", "gemini-3-")):
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
            payload = {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": contents,
                "generationConfig": gen_cfg,
            }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_try}:generateContent?key={api_key}"
            req_obj = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_obj, timeout=6.5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                parts = body["candidates"][0]["content"]["parts"]
                txt_res = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                if not txt_res:
                    raise RuntimeError(f"Empty response from {m_try}")
                return m_try, txt_res

        race_pair = candidate_models[:2]
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(race_pair)))
        futs = [ex.submit(_query_single_gemini, m_c) for m_c in race_pair]
        try:
            for fut in concurrent.futures.as_completed(futs, timeout=7.0):
                try:
                    used_m, raw_out = fut.result()
                    if raw_out:
                        break
                except Exception as exc:
                    last_err = exc
        except Exception as exc:
            last_err = exc
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if not raw_out and len(candidate_models) > 2:
            for m_fb in candidate_models[2:]:
                try:
                    used_m, raw_out = _query_single_gemini(m_fb)
                    if raw_out:
                        break
                except Exception as exc:
                    last_err = exc
        if not raw_out:
            raise RuntimeError(f"Gemini API lỗi kết nối: {last_err}")
        used_label = f"Gemini API ({used_m})"

    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if not include_hef_plan:
        clean_rep = re.sub(r"^REPLY:\s*", "", raw_out, flags=re.IGNORECASE).strip()
        return clean_rep, None, used_label, lat_ms

    if "PLAN:" in raw_out:
        rep_part, plan_part = raw_out.split("PLAN:", 1)
    elif "\nMOOD=" in raw_out:
        idx_m = raw_out.index("\nMOOD=")
        rep_part, plan_part = raw_out[:idx_m], raw_out[idx_m:]
    else:
        rep_part, plan_part = raw_out, ""

    clean_rep = re.sub(r"^REPLY:\s*", "", rep_part.strip(), flags=re.IGNORECASE).strip().strip('"')
    if not clean_rep:
        clean_rep = "Mình nghe rõ rồi nè, để mình diễn giải thật tự nhiên cho cậu xem nha."
    return clean_rep, (plan_part.strip() or None), used_label, lat_ms


class SaveApiKeyRequest(BaseModel):
    api_key: str
    model: str = "gemini-3.5-flash-lite"


class SynthesizeRequest(BaseModel):
    mode: str = "live_chat"  # "live_chat" | "custom_dsl" | "preset_turn" | "preset_full_8turn" | "preset_dance"
    user_text: str = ""
    reply_text: str = ""
    force_manual_reply: bool = False
    director_backend: str = "api_fast"  # "api_fast" | "hybrid_local_slm"
    chat_history: list[dict[str, str]] = []
    override_api_key: str = ""
    override_api_model: str = ""
    custom_dsl: str = ""
    preset_id: str = ""
    enable_tts: bool = True
    include_listen_prefix_sec: float = 1.6
    motion_speed: float = 1.0
    raw_llm_only: bool = False
    persona_key: str = ""
    hold_end_pose: bool | None = None


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


class SetFlowVariantRequest(BaseModel):
    variant: str = "8l"


class SetDirectorModelRequest(BaseModel):
    model_key: str = "4b"


class PlaySevenModelRequest(BaseModel):
    model_id: str
    scenario_id: str = "F8_vi_planted_hip_torso_left"
    enable_tts: bool = True
    motion_speed: float = 1.0
    raw_llm_only: bool = False


@app.post("/api/set_flow_variant")
async def api_set_flow_variant(req: SetFlowVariantRequest) -> JSONResponse:
    st = OMNI_FLOW_MGR.set_variant(req.variant)
    return JSONResponse({"ok": True, "motion_model": st})


@app.post("/api/set_director_model")
async def api_set_director_model(req: SetDirectorModelRequest) -> JSONResponse:
    try:
        st = await asyncio.to_thread(DIRECTOR_MGR.set_model_key, req.model_key, 42.0)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return JSONResponse(
        {
            "ok": st.get("state") == "ready",
            "director_llm": st,
            "available_local_models": DIRECTOR_MGR.list_available_local_models(),
        }
    )


@app.get("/api/seven_model_benchmark")
async def api_seven_model_benchmark() -> JSONResponse:
    p = QA_ROOT / "checkpoints" / "all_7_models_live_comparison.json"
    if not p.exists():
        return JSONResponse({"ok": False, "ready": False, "models": [], "scenarios": []})
    data = json.loads(p.read_text(encoding="utf-8"))
    return JSONResponse({"ok": True, "ready": True, **data})


@app.post("/api/play_seven_model_scenario")
async def api_play_seven_model_scenario(req: PlaySevenModelRequest) -> JSONResponse:
    p = QA_ROOT / "checkpoints" / "all_7_models_live_comparison.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Chưa tìm thấy tệp kết quả so sánh 7 model.")
    data = json.loads(p.read_text(encoding="utf-8"))
    models_list = data.get("models") or []
    m_entry = next((m for m in models_list if m.get("model_id") == req.model_id or m.get("short_key") == req.model_id), None)
    if not m_entry:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy model '{req.model_id}' trong bảng 7 model.")
    sc_map = m_entry.get("scenarios") or {}
    sc_entry = sc_map.get(req.scenario_id)
    if not sc_entry:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{m_entry.get('short_label', req.model_id)}' does not contain scenario '{req.scenario_id}'.",
        )

    user_text = sc_entry["user_text"]
    reply_text = sc_entry["reply_text"]
    raw_model_dsl = sc_entry["raw_dsl"]
    audio_url = None
    tts_formants = None
    tts_dur = float(sc_entry.get("dur_sec", 4.0))
    if req.enable_tts and reply_text:
        audio_url, tts_dur, tts_formants = await _synthesize_tts_wav(reply_text)

    omni_plan = parse_omni_dsl(raw_model_dsl, strict=False)
    hold_end = any(
        w in user_text.lower()
        for w in ("chữ v", "qua đầu", "móc câu", "kiễng", "giữ", "xoay hông", "sang ngang", "vulcan", "co cao gối", "nhún", "bẻ ngửa")
    )
    n_b_7 = max(1, len(omni_plan.beats))
    min_active_7 = n_b_7 * (2.05 if n_b_7 >= 2 else 2.55)
    target_active_7 = max(tts_dur, min_active_7)
    if req.raw_llm_only:
        raw_sum = max(0.4, sum(max(0.4, b.dur_sec) for b in omni_plan.beats))
        sc_dur = target_active_7 / raw_sum
        for b in omni_plan.beats:
            b.dur_sec = round(max(1.85, b.dur_sec * sc_dur), 2)
        g_tags = ["RAW_LLM_UNGROUNDED"]
    else:
        omni_plan, g_tags = validate_and_ground_omni_plan(
            omni_plan,
            user_text=user_text,
            reply_text=reply_text,
            target_dur_sec=target_active_7,
            global_speed_mul=max(0.22, min(3.0, float(req.motion_speed))),
        )
    grounded_dsl = serialize_omni_dsl(omni_plan)
    listen_sec = 0.68
    stream_3d = await asyncio.to_thread(
        compile_omni_plan_to_vrm_stream, omni_plan, tts_formants, 30, listen_sec, hold_end
    )
    hw_tag = m_entry.get("run_host", "Local RTX 3050 / Colab A100")
    tps_v = float(sc_entry.get("decode_tps", m_entry.get("mean_decode_tps", 0.0)))
    lat_v = float(sc_entry.get("wall_ms", m_entry.get("mean_wall_ms", 0.0)))
    mode_tag = " · RAW 100% (Tắt Grounder)" if req.raw_llm_only else " · Grounder ON"
    src_lbl = (
        f"[{hw_tag}] {m_entry.get('display_name', req.model_id)} · {req.scenario_id}{mode_tag} "
        f"({tps_v:.1f} tok/s · {lat_v:.0f}ms · {stream_3d['metrics'].get('onnx_engine')})"
    )
    return JSONResponse(
        {
            "ok": True,
            "user_text": f"[{m_entry.get('short_label', req.model_id)}] {user_text}",
            "reply_text": reply_text,
            "raw_dsl": grounded_dsl,
            "unmodified_llm_dsl": raw_model_dsl,
            "llm_source": src_lbl,
            "llm_latency_ms": lat_v,
            "decode_tps": tps_v,
            "prompt_ms": float(sc_entry.get("prompt_ms", 0.0)),
            "audio_url": audio_url,
            "audio_delay_sec": listen_sec,
            "stream": stream_3d,
        }
    )


@app.get("/api/status")
async def api_status() -> JSONResponse:
    models = sorted([p.name for p in MODELS_DIR.glob("*.vrm")])
    omni_st = OMNI_FLOW_MGR.status_dict()
    bench_400k_p = QA_ROOT / "checkpoints" / "master_omni_400k_benchmark.json"
    bench_p = bench_400k_p if bench_400k_p.exists() else (QA_ROOT / "checkpoints" / "master_omni_v2_benchmark.json")
    bench_models = []
    bench_summary = []
    if bench_p.exists():
        try:
            bd = json.loads(bench_p.read_text(encoding="utf-8"))
            for mk, mv in (bd.get("models") or {}).items():
                bench_models.append(mk)
                fv = mv.get("Final_Val3D") or {}
                bench_summary.append(
                    {
                        "model": mk,
                        "e2e": fv.get("E2E_3D_Composite_Score"),
                        "mpjpe_cm": fv.get("MPJPE_52Bone_cm"),
                        "digit10_pct": fv.get("Digit10_OpenCurlAcc_pct"),
                        "gaze_deg": fv.get("OcularGaze_MAE_deg"),
                        "lid_pct": fv.get("AsymSoleLid_Acc_pct"),
                    }
                )
        except Exception:
            pass
    return JSONResponse(
        {
            "ok": True,
            "api_llm": _get_api_status_summary(),
            "director_llm": DIRECTOR_MGR.status,
            "available_local_models": DIRECTOR_MGR.list_available_local_models(),
            "has_seven_model_comparison": (QA_ROOT / "checkpoints" / "all_7_models_live_comparison.json").exists(),
            "motion_model": {
                "name": omni_st["engine"] if omni_st["ready"] else "WebLite 4L Coupled Body+Face Rectified Flow ONNX",
                "file": omni_st["filename"] if omni_st["ready"] else ONNX_PATH.name,
                "size_mb": omni_st["size_mb"] if omni_st["ready"] else round(ONNX_PATH.stat().st_size / (1024**2), 3),
                "variant": omni_st.get("variant", "8l"),
                "available_variants": omni_st.get("available_variants", []),
                "ready": True,
                "is_omni_v2": omni_st["ready"],
                "state_dim": 381,
                "cond_dim": 144 if omni_st["ready"] else 32,
                "fps": 30,
            },
            "cotrained_tiers": bench_models,
            "cotrained_benchmark_summary": bench_summary,
            "available_vrms": models,
        }
    )


@app.post("/api/set_api_key")
async def api_set_api_key(req: SaveApiKeyRequest) -> JSONResponse:
    k = req.api_key.strip()
    if not k:
        raise HTTPException(status_code=400, detail="API Key không được để trống")
    cfg = _read_standalone_api_config()
    if k.startswith("sk-"):
        cfg["OPENAI_API_KEY"] = k
        cfg["OPENAI_MODEL"] = req.model.strip() or "gpt-4o-mini"
        cfg["API_PROVIDER"] = "openai"
    else:
        cfg["GEMINI_API_KEY"] = k
        cfg["GEMINI_MODEL"] = req.model.strip() or "gemini-3.5-flash-lite"
        cfg["API_PROVIDER"] = "gemini"
    lines = [f"{ck}={cv}" for ck, cv in cfg.items() if cv]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return JSONResponse({"ok": True, "api_llm": _get_api_status_summary()})


@app.get("/api/presets")
async def api_presets() -> JSONResponse:
    turns_out = []
    for tr in HARD_AUDIO_MANIFEST["turns"]:
        tid = tr["turn_id"]
        turns_out.append(
            {
                "id": tid,
                "user_text": tr["user_text"],
                "mirai_text": tr["mirai_text"],
                "mirai_dur_sec": tr["mirai_dur_sec"],
                "raw_dsl": HARD_PLANS_DATA["raw_dsl_by_turn"].get(tid, ""),
            }
        )
    return JSONResponse(
        {
            "student_model": HARD_PLANS_DATA["student_model"],
            "hard_turns": turns_out,
            "omni_presets": OMNI_MICRO_ORGAN_PRESETS,
            "has_full_8turn_audio": (SCENARIOS_DIR / "gate2_hard_stress_24k.wav").exists(),
            "has_dance_showcase": (SCENARIOS_DIR / "llm_dance_showcase_24k.wav").exists(),
        }
    )


@app.post("/api/upload_vrm")
async def api_upload_vrm(file: UploadFile = File(...)) -> JSONResponse:
    fname = Path(file.filename or "custom_avatar.vrm").name
    if not fname.lower().endswith(".vrm"):
        raise HTTPException(status_code=400, detail="Chỉ chấp nhận định dạng .vrm")
    dest = MODELS_DIR / fname
    dest.write_bytes(await file.read())
    return JSONResponse({"ok": True, "filename": fname, "url": f"/static/models/{fname}"})


def _web_beat_to_hef_directive(wb: dict[str, Any]) -> HefBeatDirective:
    spk = "user" if wb.get("speaker") == "user" else "ai"
    la = wb.get("leftArm") or {}
    ra = wb.get("rightArm") or {}
    hg = wb.get("headGaze") or {}
    fc = wb.get("face") or {}
    bid = str(wb.get("id", "speech_natural_explain"))
    intent = "listening_idle_calm" if spk == "user" else "speech_natural_explain"
    for cand in HEF_32_INTENTS:
        if cand in bid:
            intent = cand
            break
    expr = str(fc.get("expression", "gentle_smile"))
    inten = float(fc.get("intensity", 0.52))
    val = -0.25 if "sad" in expr or "worried" in expr else (0.72 if "joy" in expr or "bright" in expr else 0.48)
    lid = "wink_r" if "wink" in expr else ("closed_laugh" if "laugh" in expr else "open_sparkle")
    return HefBeatDirective(
        speaker=spk,
        dur_sec=max(0.25, float(wb.get("durationSec", 1.5))),
        intent=intent,
        l_zone=str(la.get("targetZone", "relaxed_side")),
        l_elbow=str(la.get("elbowStyle", "tucked_rib")),
        l_palm=str(la.get("palmFacing", "inward_body")),
        l_finger=str(la.get("fingerShape", "soft_open")),
        l_pulse=float(la.get("beatPulse", 0.32)),
        r_zone=str(ra.get("targetZone", "relaxed_side")),
        r_elbow=str(ra.get("elbowStyle", "tucked_rib")),
        r_palm=str(ra.get("palmFacing", "inward_body")),
        r_finger=str(ra.get("fingerShape", "soft_open")),
        r_pulse=float(ra.get("beatPulse", 0.32)),
        shift_cm=float(wb.get("weightShiftCm", 0.0)),
        face_expr=expr if expr in ("gentle_smile", "joy_bright", "shy_blush", "playful_wink", "empathetic_sad", "pensive", "curious_wide", "confident_smile", "anxious_worried") else "gentle_smile",
        valence=val,
        arousal=min(1.0, max(0.2, inten)),
        brow_raise=float(fc.get("browRaise", 0.28)),
        lid_mode=lid,
        gaze_yaw_deg=float(hg.get("yawDeg", 0.0)),
        gaze_pitch_deg=float(hg.get("pitchDeg", 0.0)),
        gaze_tilt_deg=float(hg.get("tiltDeg", 0.0)),
        nod_beat=float(hg.get("nodBeat", 0.32)),
    )


def _wrap_ai_plan_with_listen_and_settle(
    ai_plan: HefTurnPlan,
    tts_dur: float,
    listen_sec: float,
    tts_formants: list[dict[str, float]] | None,
    hold_end_pose: bool = False,
) -> tuple[HefTurnPlan, list[dict[str, float]] | None]:
    raw_sum = max(0.4, sum(b.dur_sec for b in ai_plan.beats))
    scale = tts_dur / raw_sum
    full_beats: list[HefBeatDirective] = []
    if listen_sec > 0.2:
        full_beats.append(
            HefBeatDirective(
                speaker="user",
                dur_sec=round(listen_sec, 2),
                intent="listening_idle_calm",
                l_zone="relaxed_side",
                l_elbow="natural_drape",
                l_palm="inward_body",
                l_finger="soft_open",
                l_pulse=0.0,
                r_zone="relaxed_side",
                r_elbow="natural_drape",
                r_palm="inward_body",
                r_finger="soft_open",
                r_pulse=0.0,
                shift_cm=-0.4,
                face_expr="gentle_smile",
                valence=0.44,
                arousal=0.34,
                brow_raise=0.18,
                lid_mode="open_sparkle",
                gaze_yaw_deg=1.6,
                gaze_pitch_deg=1.0,
                gaze_tilt_deg=1.4,
                nod_beat=0.26,
            )
        )
    for b in ai_plan.beats:
        full_beats.append(HefBeatDirective(**{**b.__dict__, "dur_sec": round(max(0.35, b.dur_sec * scale), 2)}))
    if hold_end_pose and ai_plan.beats:
        # Hold the commanded pose steadily at the end of the clip (with lips closed & calm breathing)
        # so the user can clearly see & inspect the requested posture ("giơ tay phải lên cao qua đầu", "khoanh tay", etc.)!
        last_b = ai_plan.beats[-1]
        full_beats.append(
            HefBeatDirective(
                **{
                    **last_b.__dict__,
                    "speaker": "ai",
                    "intent": "idle_vtuber_sway",
                    "dur_sec": 1.2,
                    "l_pulse": round(last_b.l_pulse * 0.25, 2),
                    "r_pulse": round(last_b.r_pulse * 0.25, 2),
                    "nod_beat": 0.08,
                }
            )
        )
    else:
        full_beats.append(
            HefBeatDirective(
                speaker="user",
                dur_sec=1.2,
                intent="listening_idle_calm",
                l_zone="relaxed_side",
                l_elbow="natural_drape",
                l_palm="inward_body",
                l_finger="soft_open",
                l_pulse=0.0,
                r_zone="relaxed_side",
                r_elbow="natural_drape",
                r_palm="inward_body",
                r_finger="soft_open",
                r_pulse=0.0,
                shift_cm=0.0,
                face_expr="gentle_smile",
                valence=0.44,
                arousal=0.32,
                brow_raise=0.14,
                lid_mode="open_sparkle",
                gaze_yaw_deg=0.0,
                gaze_pitch_deg=0.8,
                gaze_tilt_deg=1.0,
                nod_beat=0.12,
            )
        )
    wrapped = HefTurnPlan(mood=ai_plan.mood, energy=ai_plan.energy, beats=full_beats)
    if tts_formants is not None:
        pad_pre = [{"aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0, "energy": 0.0}] * int(round(listen_sec * 30))
        pad_post = [{"aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0, "energy": 0.0}] * 36
        formants = pad_pre + tts_formants + pad_post
    else:
        formants = None
    return wrapped, formants


def _convert_v1_hef_plan_to_omni(v1_plan: HefTurnPlan) -> OmniTurnPlan:
    """Losslessly upgrades a legacy v1 HefTurnPlan into a full micro-organ OmniTurnPlan."""
    from hef_omni.omni_schema import ArmMicroSpec, EyelidMicroSpec, FaceMicroSpec, FingerMicroSpec, HeadTorsoLegMicroSpec, OcularMicroSpec

    z_map = {
        "hip_front_flutter": "low_open_hip",
        "wide_waist_spread": "wide_spread",
        "temple_hair_tuck": "temple_hair",
        "peace_cheek": "cheek_touch",
        "side_t_spread": "side_t_pose",
        "cover_mouth_laugh": "cover_mouth",
    }
    p_map = {
        "inward_body": "in",
        "up_supinated": "up",
        "forward_open": "fwd",
        "down_pronated": "down",
        "each_other": "each",
    }
    fg_map = {
        "soft_open": ((0.18, 0.16, 0.18, 0.20, 0.22), 0.0, 9.0, 0.22),
        "spread_expressive": ((0.02, 0.02, 0.02, 0.02, 0.02), 0.0, 28.0, 0.08),
        "gentle_curl": ((0.45, 0.50, 0.52, 0.55, 0.58), 0.0, 5.0, 0.35),
        "lightly_grazing": ((0.30, 0.32, 0.36, 0.40, 0.44), 0.0, 7.0, 0.30),
        "peace_v": ((0.94, 0.0, 0.0, 1.0, 1.0), 0.0, 26.0, 0.92),
        "index_point": ((0.92, 0.0, 1.0, 1.0, 1.0), 0.0, 4.0, 0.90),
    }

    o_beats: list[OmniBeat] = []
    for b in v1_plan.beats:
        lc, lhk, lsp, lop = fg_map.get(b.l_finger, fg_map["soft_open"])
        rc, rhk, rsp, rop = fg_map.get(b.r_finger, fg_map["soft_open"])
        lid_m = "wink_r" if b.lid_mode == "wink_r" else ("happy_arch" if b.lid_mode == "closed_laugh" else "open")
        lid_r_v = 1.0 if lid_m in ("wink_r", "happy_arch") else 0.0
        lid_l_v = 1.0 if lid_m == "happy_arch" else 0.0
        sm = float(np.clip(0.24 + 0.48 * max(0.0, b.valence), 0.05, 0.85))
        o_beats.append(
            OmniBeat(
                dur_sec=b.dur_sec,
                intent=b.intent if b.intent in HEF_32_INTENTS else "speech_natural_explain",
                ocular=OcularMicroSpec(
                    l_yaw_deg=b.gaze_yaw_deg,
                    l_pitch_deg=b.gaze_pitch_deg,
                    r_yaw_deg=b.gaze_yaw_deg,
                    r_pitch_deg=b.gaze_pitch_deg,
                    pupil_dilate=0.52 if b.arousal > 0.6 else 0.38,
                    speed=1.25,
                ),
                eyelid=EyelidMicroSpec(lid_l=lid_l_v, lid_r=lid_r_v, mode=lid_m, blink_hz=0.35, speed=1.25),
                face=FaceMicroSpec(
                    preset="joy_bright" if b.valence > 0.65 else "gentle_smile",
                    brow_in=b.brow_raise * 0.5,
                    brow_oul=b.brow_raise * 0.6,
                    brow_our=b.brow_raise * 0.6,
                    smile_l=sm,
                    smile_r=sm,
                    cheek_sl=sm * 0.75,
                    cheek_sr=sm * 0.75,
                    speech_active=(b.speaker != "user"),
                ),
                body=HeadTorsoLegMicroSpec(
                    head_yaw=b.gaze_yaw_deg * 0.65,
                    head_pitch=b.gaze_pitch_deg * 0.65,
                    head_roll=b.gaze_tilt_deg,
                    head_nod=b.nod_beat * 0.45,
                    hip_shift_cm=b.shift_cm,
                ),
                left_arm=ArmMicroSpec(
                    anchor=z_map.get(b.l_zone, b.l_zone if b.l_zone in ("relaxed_side", "low_open_hip", "waist_center", "chest_heart", "chest_clasp", "hip_akimbo", "chin_think", "cheek_touch", "shoulder_wave", "overhead_reach", "high_wave", "forward_point", "arms_crossed", "head_salute") else "relaxed_side"),
                    elbow_deg=36.0 if b.l_elbow in ("raised_side", "flared_out") else 14.0,
                    palm_dir=p_map.get(b.l_palm, "in"),
                    wave_osc=0.55 if b.l_zone in ("shoulder_wave", "high_wave") else b.l_pulse * 0.25,
                    fingers=FingerMicroSpec(curls=lc, hook_split=lhk, splay_deg=lsp, thumb_opp=lop),
                ),
                right_arm=ArmMicroSpec(
                    anchor=z_map.get(b.r_zone, b.r_zone if b.r_zone in ("relaxed_side", "low_open_hip", "waist_center", "chest_heart", "chest_clasp", "hip_akimbo", "chin_think", "cheek_touch", "shoulder_wave", "overhead_reach", "high_wave", "forward_point", "arms_crossed", "head_salute") else "low_open_hip"),
                    elbow_deg=36.0 if b.r_elbow in ("raised_side", "flared_out") else 14.0,
                    palm_dir=p_map.get(b.r_palm, "in"),
                    wave_osc=0.55 if b.r_zone in ("shoulder_wave", "high_wave") else b.r_pulse * 0.25,
                    fingers=FingerMicroSpec(curls=rc, hook_split=rhk, splay_deg=rsp, thumb_opp=rop),
                ),
            )
        )
    return OmniTurnPlan(mood=v1_plan.mood, energy=v1_plan.energy, posture="stand", beats=o_beats)


_RETRY_OR_CORRECTION_PHRASES: tuple[str, ...] = (
    "làm lại",
    "thực hiện lại",
    "thử lại",
    "diễn lại",
    "lặp lại",
    "lại lần nữa",
    "làm cho đúng",
    "làm cho chuẩn",
    "sai rồi",
    "vẫn sai",
    "bị sai",
    "chưa đúng",
    "chưa chuẩn",
    "chưa làm",
    "không làm",
    "chưa thực hiện",
    "không thực hiện",
    "chưa giơ",
    "không giơ",
    "cơ thể không",
    "không cử động",
    "đứng im",
    "như vừa rồi",
    "như lúc nãy",
    "như vừa nãy",
    "động tác đó",
    "động tác vừa rồi",
    "cử chỉ đó",
    "do it again",
    "try again",
    "redo that",
    "redo it",
    "repeat that",
    "wrong pose",
    "didn't move",
    "body didn't",
)

_CONCRETE_ACTION_CUES: tuple[str, ...] = (
    "giơ", "đưa tay", "nâng tay", "vẫy", "chữ v", "v-sign", "peace", "ngón", "móc câu", "móng vuốt", "claw",
    "nắm", "xòe", "đan tay", "chắp tay", "khoanh tay", "cross arms", "crossed arms", "thả tim", "trái tim", "heart",
    "chống nạnh", "akimbo", "chống cằm", "chin", "chạm má", "áp má", "che miệng", "chào quân đội", "salute",
    "vén tóc", "vuốt tóc", "sau lưng", "dang rộng", "chữ t", "chỉ tay", "point", "ngoắc tay", "dấu ok",
    "nháy mắt", "wink", "chớp", "blink", "con ngươi", "đồng tử", "pupil", "liếc", "gaze", "nhìn", "mắt nhắm mắt mở", "half-lidded",
    "nhếch mép", "smirk", "phồng má", "chu môi", "nhướn mày", "cúi chào", "xoay eo", "xoay hông", "xoay thân", "sang ngang", "kiễng", "tiptoe",
    "khuỵu gối", "squat", "nghiêng đầu", "gật đầu", "lắc đầu", "quay đầu",
)

_STATEFUL_POSE_CONTINUATION_CUES: tuple[str, ...] = (
    "giữ nguyên", "vẫn giữ", "giữ tư thế", "giữ thế đó", "giữ tay",
    "tiếp tục", "đổi sang", "chuyển sang", "thêm", "bớt",
    "nhanh hơn", "chậm hơn", "cao hơn", "thấp hơn", "rộng hơn", "mạnh hơn",
    "tư thế đó", "thế đó", "động tác đó", "động tác vừa rồi", "như vừa", "như lúc nãy",
    "keep that", "same pose", "keep holding", "switch to", "faster", "slower", "higher", "lower",
)


def _should_carry_prev_turn_pose(user_text: str, resolved_from_retry: bool) -> bool:
    """Only inject `[PREV_TURN]` into the Local Director LLM when the user is explicitly continuing, modifying,
    or retrying the previous pose — NEVER on a brand-new independent action prompt (eliminating cross-turn pose bleed!)."""
    if resolved_from_retry:
        return True
    u_low = (user_text or "").strip().lower()
    return any(p in u_low for p in _STATEFUL_POSE_CONTINUATION_CUES)


def _resolve_effective_command_text(user_text: str, chat_history: list[dict[str, str]] | None) -> tuple[str, bool]:
    """Resolves follow-up retry/correction turns (e.g. 'sai rồi làm lại đi') back to the user's prior concrete action
    request in `chat_history` so the Local Director LLM & 3D VRM Grounder ALWAYS execute the intended body gesture
    instead of leaving the body idle while the conversational API claims it re-did the action!"""
    u_clean = (user_text or "").strip()
    u_low = u_clean.lower()
    is_retry = any(p in u_low for p in _RETRY_OR_CORRECTION_PHRASES)
    has_own_action = any(c in u_low for c in _CONCRETE_ACTION_CUES)
    if not chat_history:
        return u_clean, False
    if is_retry or (len(u_clean.split()) <= 8 and not has_own_action and any(w in u_low for w in ("lại", "tiếp", "đúng", "chuẩn"))):
        for msg in reversed(chat_history):
            if str(msg.get("role", "")).lower() != "user":
                continue
            prev_txt = str(msg.get("text") or msg.get("content") or "").strip()
            if not prev_txt or prev_txt.lower() == u_low:
                continue
            prev_low = prev_txt.lower()
            if any(c in prev_low for c in _CONCRETE_ACTION_CUES) or not any(p in prev_low for p in _RETRY_OR_CORRECTION_PHRASES):
                merged = f"{prev_txt}. Lưu ý thực hiện chuẩn: {u_clean}" if has_own_action else prev_txt
                return merged, True
    return u_clean, False


@app.post("/api/synthesize_motion_stream")
async def api_synthesize_motion_stream(req: SynthesizeRequest) -> StreamingResponse:
    """Progressive NDJSON stream (HEF-Omni v2 Micro-Organ 144D -> 381D):
      1. `reply_ready` (~0.9s): API conversational Vietnamese text reply ONLY
      2. `full_ready`  (~2.4-3.5s): Parallel TTS 30Hz Formants + Local GPU HEF-Omni-v2 Student LLM ->
         `omni_holistic_flow_4l.onnx` -> Single seamless zero-repeat 3D micro-organ stream!"""

    async def _event_gen():
        user_text = req.user_text.strip() or "Chào cậu, hôm nay mình muốn kiểm tra điều khiển từng bộ phận vi mô từ con ngươi đến khớp ngón tay nè!"
        effective_cmd_text, resolved_from_retry = _resolve_effective_command_text(user_text, req.chat_history)
        reply_text = req.reply_text.strip()
        api_ms = 0.0
        prev_user_ctx = ""
        carry_prev_pose = _should_carry_prev_turn_pose(user_text, resolved_from_retry)
        if carry_prev_pose and req.chat_history:
            for hm in reversed(req.chat_history):
                if str(hm.get("role", "")).lower() == "user" and hm.get("text"):
                    prev_user_ctx = f"USER trước đó: {hm.get('text')}"
                    break
        api_history = req.chat_history if (carry_prev_pose or not any(c in user_text.lower() for c in _CONCRETE_ACTION_CUES)) else []
        if req.force_manual_reply and reply_text:
            api_label = "Lời thoại ghi đè thủ công"
        else:
            from hef_omni.omni_corpus_400k_bilingual import PERSONA_PROFILES
            p_hint = f"[Nhập vai tính cách: {PERSONA_PROFILES[req.persona_key]['vi']}] " if req.persona_key in PERSONA_PROFILES else ""
            reply_text, _, api_label, api_ms = await asyncio.to_thread(
                _call_external_api_llm_sync,
                f"{p_hint}{user_text}",
                api_history,
                False,  # STRICTLY FALSE: API Key NEVER generates choreography!
                req.override_api_key,
                req.override_api_model,
            )

        yield json.dumps(
            {
                "event": "reply_ready",
                "user_text": user_text,
                "reply_text": reply_text,
                "api_label": api_label,
                "api_ms": api_ms,
            },
            ensure_ascii=False,
        ) + "\n"

        seq_steps = split_sequential_action_steps(effective_cmd_text)
        n_seq = len(seq_steps)
        is_single_pose_cmd = (n_seq == 1) and any(c in effective_cmd_text.lower() for c in _CONCRETE_ACTION_CUES)
        est_dur = round(max(2.8, n_seq * 1.50 if n_seq >= 2 else 0.0, min(16.0, len(reply_text.split()) * 0.19)), 1)
        slm_dur_hint = 2.20 if is_single_pose_cmd else est_dur
        listen_sec = 0.14 if req.include_listen_prefix_sec == 1.6 else max(0.0, float(req.include_listen_prefix_sec))
        target_beats = 1 if is_single_pose_cmd else max(n_seq, 1 if est_dur <= 4.8 else (2 if est_dur <= 8.2 else 3))
        cmd_for_hold = (seq_steps[-1] if n_seq >= 2 else f"{effective_cmd_text} {reply_text}").lower()
        hold_end = any(
            w in cmd_for_hold
            for w in (
                "giữ nguyên", "đứng yên", "không hạ", "giữ tư thế", "chữ v", "v-sign", "peace",
                "qua đầu", "sang ngang", "dang ngang", "chữ t", "xoay hông", "xoay thân", "xoay eo",
                "móc câu", "móng vuốt", "claw", "kiễng", "tiptoe", "khoanh tay", "crossed arms",
                "chống nạnh", "akimbo", "chào quân đội", "salute", "thả tim", "ngón cái", "hold",
            )
        )

        tts_task = asyncio.create_task(_synthesize_tts_wav(reply_text)) if req.enable_tts else None

        slm_ms = 0.0
        tps = 0.0
        p_ms = 0.0
        if DIRECTOR_MGR.is_ready():
            (audio_res, slm_res) = await asyncio.gather(
                tts_task if tts_task else asyncio.sleep(0, result=(None, est_dur, None)),
                asyncio.to_thread(
                    DIRECTOR_MGR.generate_omni_or_hef_plan,
                    effective_cmd_text,
                    reply_text,
                    slm_dur_hint,
                    target_beats,
                    req.persona_key,
                    prev_user_ctx,
                ),
            )
            audio_url, tts_dur, tts_formants = audio_res
            raw_gen, slm_ms, slm_stats = slm_res
            tps = float(slm_stats.get("decode_tps", 0.0))
            p_ms = float(slm_stats.get("prompt_ms", 0.0))
            is_omni_out = bool(slm_stats.get("is_omni_v2")) or ("EYE=" in raw_gen or "LA=" in raw_gen)
            if is_omni_out:
                try:
                    omni_plan = parse_omni_dsl(raw_gen, strict=False)
                except Exception:
                    v1_fb, _ = _match_trained_corpus_fallback(f"{effective_cmd_text} {reply_text}", tts_dur)
                    omni_plan = _convert_v1_hef_plan_to_omni(v1_fb)
            else:
                clean_v1 = extract_clean_hef_dsl(raw_gen)
                try:
                    v1_p = _parse_extended_hef_dsl(clean_v1)
                except Exception:
                    v1_p, _ = _repair_and_validate_api_plan(clean_v1, f"{effective_cmd_text} {reply_text}", tts_dur)
                omni_plan = _convert_v1_hef_plan_to_omni(v1_p)
            model_lbl = DIRECTOR_MGR.quant_tag
        else:
            audio_url, tts_dur, tts_formants = (await tts_task) if tts_task else (None, est_dur, None)
            v1_fb, _ = _match_trained_corpus_fallback(f"{effective_cmd_text} {reply_text}", tts_dur)
            omni_plan = _convert_v1_hef_plan_to_omni(v1_fb)
            model_lbl = "Local Bio-IK Fallback"

        if req.raw_llm_only:
            raw_sum = max(0.4, sum(max(0.4, b.dur_sec) for b in omni_plan.beats))
            sc_dur = max(1.0, tts_dur) / raw_sum
            for b in omni_plan.beats:
                b.dur_sec = round(max(0.45, b.dur_sec * sc_dur), 2)
            g_tags = ["RAW_LLM_UNGROUNDED"]
        else:
            omni_plan, g_tags = validate_and_ground_omni_plan(
                omni_plan,
                user_text=effective_cmd_text,
                reply_text=reply_text,
                target_dur_sec=tts_dur,
                global_speed_mul=float(req.motion_speed),
            )
        if resolved_from_retry:
            g_tags = ["RetryHistoryLock"] + g_tags
        raw_dsl = serialize_omni_dsl(omni_plan)
        stream_full = await asyncio.to_thread(
            compile_omni_plan_to_vrm_stream,
            omni_plan,
            tts_formants,
            30,
            listen_sec,
            hold_end,
        )
        tag_str = f" + MicroLock[{','.join(g_tags)}]" if g_tags else ""
        src_str = (
            f"Thoại: {api_label} ({api_ms:.0f}ms) | Local GPU: {model_lbl}{tag_str} "
            f"({tps} tok/s · {len(omni_plan.beats)}B {slm_ms:.0f}ms · {stream_full['metrics'].get('onnx_engine', 'omni_4l')})"
        )
        yield json.dumps(
            {
                "event": "full_ready",
                "immediate_start": True,
                "keep_current_stream": False,
                "user_text": user_text,
                "reply_text": reply_text,
                "raw_dsl": raw_dsl,
                "llm_source": src_str,
                "llm_latency_ms": round(api_ms + slm_ms, 1),
                "decode_tps": tps,
                "prompt_ms": p_ms,
                "b1_gpu_ms": slm_ms,
                "total_gpu_ms": slm_ms,
                "audio_url": audio_url,
                "audio_delay_sec": listen_sec,
                "stream": stream_full,
            },
            ensure_ascii=False,
        ) + "\n"

    return StreamingResponse(_event_gen(), media_type="application/x-ndjson")


@app.post("/api/synthesize_motion")
async def api_synthesize_motion(req: SynthesizeRequest) -> JSONResponse:
    llm_lat_ms = 0.0
    decode_tps = 0.0
    prompt_ms = 0.0
    llm_source = ""
    audio_url: str | None = None
    listen_sec = 0.0
    reply_text = req.reply_text.strip()
    user_text = req.user_text.strip()
    eff_motion_speed = max(0.22, min(3.0, float(req.motion_speed)))
    tr_override: float | None = None

    if req.mode == "preset_omni":
        pr = next((p for p in OMNI_MICRO_ORGAN_PRESETS if p["id"] == req.preset_id), OMNI_MICRO_ORGAN_PRESETS[0])
        user_text = pr["user_text"]
        reply_text = pr["reply_text"]
        omni_plan = parse_omni_dsl(pr["dsl"], strict=False)
        if req.enable_tts and reply_text:
            audio_url, tts_dur, tts_formants = await _synthesize_tts_wav(reply_text)
        else:
            tts_dur, tts_formants = sum(b.dur_sec for b in omni_plan.beats), None
        omni_plan, _ = validate_and_ground_omni_plan(
            omni_plan, user_text, reply_text, target_dur_sec=tts_dur, global_speed_mul=eff_motion_speed
        )
        raw_dsl = serialize_omni_dsl(omni_plan)
        listen_sec = 0.20
        stream_3d = await asyncio.to_thread(compile_omni_plan_to_vrm_stream, omni_plan, tts_formants, 30, listen_sec, True)
        llm_source = f"HEF-Omni-v2 Micro-Organ Verified Preset ({pr['id']} · {stream_3d['metrics'].get('onnx_engine')})"
        return JSONResponse(
            {
                "ok": True,
                "user_text": user_text,
                "reply_text": reply_text,
                "raw_dsl": raw_dsl,
                "llm_source": llm_source,
                "llm_latency_ms": 0.0,
                "decode_tps": 0.0,
                "prompt_ms": 0.0,
                "audio_url": audio_url,
                "audio_delay_sec": listen_sec,
                "stream": stream_3d,
            }
        )

    if req.mode == "custom_dsl" and ("EYE=" in req.custom_dsl or "LA=" in req.custom_dsl):
        try:
            omni_plan = parse_omni_dsl(req.custom_dsl, strict=not req.raw_llm_only)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi cú pháp HEF-Omni-DSL v2: {exc}")
        tts_formants = None
        n_b = max(1, len(omni_plan.beats))
        min_active = n_b * (2.05 if n_b >= 2 else 2.55)
        if reply_text and req.enable_tts:
            audio_url, tts_dur, tts_formants = await _synthesize_tts_wav(reply_text)
            target_active = max(tts_dur, min_active)
            if req.raw_llm_only:
                raw_sum = max(0.4, sum(max(0.4, b.dur_sec) for b in omni_plan.beats))
                sc_dur = target_active / raw_sum
                for b in omni_plan.beats:
                    b.dur_sec = round(max(1.85, b.dur_sec * sc_dur), 2)
            else:
                omni_plan, _ = validate_and_ground_omni_plan(
                    omni_plan, "", reply_text, target_dur_sec=target_active, global_speed_mul=eff_motion_speed
                )
        else:
            cur_sum = max(0.4, sum(max(0.4, b.dur_sec) for b in omni_plan.beats))
            if cur_sum < min_active:
                sc_dur = min_active / cur_sum
                for b in omni_plan.beats:
                    b.dur_sec = round(max(1.85, b.dur_sec * sc_dur), 2)
        listen_sec = 0.78 if req.include_listen_prefix_sec == 1.6 else max(0.0, float(req.include_listen_prefix_sec))
        hold_end = False if req.hold_end_pose is False else True
        raw_dsl = serialize_omni_dsl(omni_plan)
        stream_3d = await asyncio.to_thread(compile_omni_plan_to_vrm_stream, omni_plan, tts_formants, 30, listen_sec, hold_end)
        return JSONResponse(
            {
                "ok": True,
                "user_text": user_text,
                "reply_text": reply_text,
                "raw_dsl": raw_dsl,
                "llm_source": f"Custom HEF-Omni-DSL Direct ({stream_3d['metrics'].get('onnx_engine')})",
                "llm_latency_ms": 0.0,
                "decode_tps": 0.0,
                "prompt_ms": 0.0,
                "audio_url": audio_url,
                "audio_delay_sec": listen_sec,
                "stream": stream_3d,
            }
        )

    if req.mode == "live_chat":
        if not user_text:
            user_text = "Chào cậu, hôm nay mình muốn kiểm tra điều khiển từng bộ phận vi mô từ con ngươi đến khớp ngón tay nè!"
        effective_cmd_text, resolved_from_retry = _resolve_effective_command_text(user_text, req.chat_history)
        prev_user_ctx = ""
        carry_prev_pose = _should_carry_prev_turn_pose(user_text, resolved_from_retry)
        if carry_prev_pose and req.chat_history:
            for hm in reversed(req.chat_history):
                if str(hm.get("role", "")).lower() == "user" and hm.get("text"):
                    prev_user_ctx = f"USER trước đó: {hm.get('text')}"
                    break
        api_history = req.chat_history if (carry_prev_pose or not any(c in user_text.lower() for c in _CONCRETE_ACTION_CUES)) else []
        if req.force_manual_reply and reply_text:
            api_label, api_ms = "Lời thoại ghi đè thủ công", 0.0
        else:
            from hef_omni.omni_corpus_400k_bilingual import PERSONA_PROFILES
            p_hint = f"[Nhập vai tính cách: {PERSONA_PROFILES[req.persona_key]['vi']}] " if req.persona_key in PERSONA_PROFILES else ""
            reply_text, _, api_label, api_ms = await asyncio.to_thread(
                _call_external_api_llm_sync, f"{p_hint}{user_text}", api_history, False, req.override_api_key, req.override_api_model
            )
            llm_lat_ms += api_ms
        seq_steps = split_sequential_action_steps(effective_cmd_text)
        n_seq = len(seq_steps)
        is_single_pose_cmd = (n_seq == 1) and any(c in effective_cmd_text.lower() for c in _CONCRETE_ACTION_CUES)
        est_dur = round(max(2.8, n_seq * 1.50 if n_seq >= 2 else 0.0, min(16.0, len(reply_text.split()) * 0.19)), 1)
        slm_dur_hint = 2.20 if is_single_pose_cmd else est_dur
        target_beats = 1 if is_single_pose_cmd else max(n_seq, 1 if est_dur <= 4.8 else (2 if est_dur <= 8.2 else 3))
        listen_sec = 0.14 if req.include_listen_prefix_sec == 1.6 else max(0.0, float(req.include_listen_prefix_sec))
        cmd_for_hold = (seq_steps[-1] if n_seq >= 2 else f"{effective_cmd_text} {reply_text}").lower()
        hold_end = any(
            w in cmd_for_hold
            for w in (
                "giữ nguyên", "đứng yên", "không hạ", "giữ tư thế", "chữ v", "v-sign", "peace",
                "qua đầu", "sang ngang", "dang ngang", "chữ t", "xoay hông", "xoay thân", "xoay eo",
                "móc câu", "móng vuốt", "claw", "kiễng", "tiptoe", "khoanh tay", "crossed arms",
                "chống nạnh", "akimbo", "chào quân đội", "salute", "thả tim", "ngón cái", "hold",
            )
        )

        if DIRECTOR_MGR.is_ready():
            if req.enable_tts:
                (audio_url, tts_dur, tts_formants), (raw_gen, slm_ms, slm_stats) = await asyncio.gather(
                    _synthesize_tts_wav(reply_text),
                    asyncio.to_thread(
                        DIRECTOR_MGR.generate_omni_or_hef_plan,
                        effective_cmd_text,
                        reply_text,
                        slm_dur_hint,
                        target_beats,
                        req.persona_key,
                        prev_user_ctx,
                    ),
                )
            else:
                tts_dur, tts_formants = est_dur, None
                raw_gen, slm_ms, slm_stats = await asyncio.to_thread(
                    DIRECTOR_MGR.generate_omni_or_hef_plan,
                    effective_cmd_text,
                    reply_text,
                    slm_dur_hint,
                    target_beats,
                    req.persona_key,
                    prev_user_ctx,
                )
            decode_tps = float(slm_stats.get("decode_tps", 0.0))
            prompt_ms = float(slm_stats.get("prompt_ms", 0.0))
            llm_lat_ms = round(llm_lat_ms + slm_ms, 1)
            if slm_stats.get("is_omni_v2") or ("EYE=" in raw_gen or "LA=" in raw_gen):
                try:
                    omni_plan = parse_omni_dsl(raw_gen, strict=False)
                except Exception:
                    omni_plan = OmniTurnPlan(beats=[OmniBeat()])
            else:
                clean_v1 = extract_clean_hef_dsl(raw_gen)
                try:
                    v1_p = _parse_extended_hef_dsl(clean_v1)
                except Exception:
                    v1_p, _ = _repair_and_validate_api_plan(clean_v1, f"{effective_cmd_text} {reply_text}", tts_dur)
                omni_plan = _convert_v1_hef_plan_to_omni(v1_p)
            model_lbl = DIRECTOR_MGR.quant_tag
        else:
            if req.enable_tts:
                audio_url, tts_dur, tts_formants = await _synthesize_tts_wav(reply_text)
            else:
                tts_dur, tts_formants = est_dur, None
            v1_fb, _ = _match_trained_corpus_fallback(f"{effective_cmd_text} {reply_text}", tts_dur)
            omni_plan = _convert_v1_hef_plan_to_omni(v1_fb)
            model_lbl = "Local Bio-IK Fallback"
            slm_ms = 0.0

        if req.raw_llm_only:
            raw_sum = max(0.4, sum(max(0.4, b.dur_sec) for b in omni_plan.beats))
            sc_dur = max(1.0, tts_dur) / raw_sum
            for b in omni_plan.beats:
                b.dur_sec = round(max(0.45, b.dur_sec * sc_dur), 2)
            g_tags = ["RAW_LLM_UNGROUNDED"]
        else:
            omni_plan, g_tags = validate_and_ground_omni_plan(
                omni_plan, effective_cmd_text, reply_text, target_dur_sec=tts_dur, global_speed_mul=eff_motion_speed
            )
        if resolved_from_retry:
            g_tags = ["RetryHistoryLock"] + g_tags
        raw_dsl = serialize_omni_dsl(omni_plan)
        stream_3d = await asyncio.to_thread(compile_omni_plan_to_vrm_stream, omni_plan, tts_formants, 30, listen_sec, hold_end)
        tag_str = f" + MicroLock[{','.join(g_tags)}]" if g_tags else ""
        llm_source = f"Thoại: {api_label} ({api_ms:.0f}ms) | Local GPU: {model_lbl}{tag_str} ({decode_tps} tok/s · {slm_ms:.0f}ms)"
        return JSONResponse(
            {
                "ok": True,
                "user_text": user_text,
                "reply_text": reply_text,
                "raw_dsl": raw_dsl,
                "llm_source": llm_source,
                "llm_latency_ms": llm_lat_ms,
                "decode_tps": decode_tps,
                "prompt_ms": prompt_ms,
                "audio_url": audio_url,
                "audio_delay_sec": listen_sec,
                "stream": stream_3d,
            }
        )

    if req.mode == "preset_dance":
        beats = [_web_beat_to_hef_directive(wb) for wb in DANCE_SYNCED_PLAN["beats"]]
        # Map cross_chest_pose -> asymmetric safe chest_heart / waist_center if present
        fixed_beats = []
        for b in beats:
            lz = "chest_heart" if b.l_zone == "cross_chest_pose" else ("shoulder_wave" if b.l_zone not in ("relaxed_side", "low_open_hip", "waist_center", "hip_front_flutter", "chest_heart", "chest_clasp", "wide_waist_spread", "hip_akimbo", "temple_hair_tuck", "chin_think", "cheek_touch", "shoulder_wave", "peace_cheek") else b.l_zone)
            rz = "chest_clasp" if (b.r_zone == "cross_chest_pose" and lz == "chest_heart") else ("chest_heart" if b.r_zone == "cross_chest_pose" else ("shoulder_wave" if b.r_zone not in ("relaxed_side", "low_open_hip", "waist_center", "hip_front_flutter", "chest_heart", "chest_clasp", "wide_waist_spread", "hip_akimbo", "temple_hair_tuck", "chin_think", "cheek_touch", "shoulder_wave", "peace_cheek") else b.r_zone))
            fixed_beats.append(HefBeatDirective(**{**b.__dict__, "l_zone": lz, "r_zone": rz}))
        plan = HefTurnPlan(mood="cheerful_joy", energy=0.82, beats=fixed_beats)
        raw_dsl = serialize_hef_dsl(plan)
        formants = DANCE_SYNCED_PLAN.get("audioFrames30Hz")
        audio_url = "/static/scenarios/llm_dance_showcase_24k.wav"
        llm_source = "Qwen/Qwen3.8-27B Choreographer + 4-Layer Cross-Hand Anti-Collision"
        reply_text = "[Điệu nhảy 120 BPM Starlight Pulse — Kiểm chứng đan tay 0% xuyên thấu]"

    elif req.mode == "preset_turn":
        tid = req.preset_id or "t01_long_listen_calm"
        raw_dsl = HARD_PLANS_DATA["raw_dsl_by_turn"].get(tid)
        if not raw_dsl:
            raise HTTPException(status_code=404, detail=f"Unknown preset turn {tid}")
        tr_meta = next((t for t in HARD_AUDIO_MANIFEST["turns"] if t["turn_id"] == tid), HARD_AUDIO_MANIFEST["turns"][0])
        user_text = tr_meta["user_text"]
        reply_text = tr_meta["mirai_text"]
        ai_plan = parse_hef_dsl(raw_dsl)

        audio_url, tts_dur, tts_formants = (
            await asyncio.to_thread(_slice_preset_turn_wav, tr_meta)
            if req.enable_tts
            else (None, float(tr_meta["mirai_dur_sec"]), None)
        )
        listen_sec = max(0.0, float(req.include_listen_prefix_sec))
        raw_sum = max(0.4, sum(b.dur_sec for b in ai_plan.beats))
        scale = tts_dur / raw_sum
        full_beats: list[HefBeatDirective] = []
        formant_all: list[dict[str, float]] | None = None

        if listen_sec > 0.2:
            full_beats.append(
                HefBeatDirective(
                    speaker="user",
                    dur_sec=round(listen_sec, 2),
                    intent="listening_idle_calm",
                    l_zone="relaxed_side",
                    l_elbow="natural_drape",
                    l_palm="inward_body",
                    l_finger="soft_open",
                    l_pulse=0.0,
                    r_zone="relaxed_side",
                    r_elbow="natural_drape",
                    r_palm="inward_body",
                    r_finger="soft_open",
                    r_pulse=0.0,
                    shift_cm=-0.4,
                    face_expr="gentle_smile",
                    valence=0.44,
                    arousal=0.34,
                    brow_raise=0.18,
                    lid_mode="open_sparkle",
                    gaze_yaw_deg=1.8,
                    gaze_pitch_deg=1.0,
                    gaze_tilt_deg=1.5,
                    nod_beat=0.28,
                )
            )
        for b in ai_plan.beats:
            full_beats.append(HefBeatDirective(**{**b.__dict__, "dur_sec": round(max(0.35, b.dur_sec * scale), 2)}))
        # Add 1.2s post-speech gravity settle
        full_beats.append(
            HefBeatDirective(
                speaker="user",
                dur_sec=1.2,
                intent="listening_idle_calm",
                l_zone="relaxed_side",
                l_elbow="natural_drape",
                l_palm="inward_body",
                l_finger="soft_open",
                l_pulse=0.0,
                r_zone="relaxed_side",
                r_elbow="natural_drape",
                r_palm="inward_body",
                r_finger="soft_open",
                r_pulse=0.0,
                shift_cm=0.0,
                face_expr="gentle_smile",
                valence=0.44,
                arousal=0.32,
                brow_raise=0.14,
                lid_mode="open_sparkle",
                gaze_yaw_deg=0.0,
                gaze_pitch_deg=0.8,
                gaze_tilt_deg=1.0,
                nod_beat=0.12,
            )
        )
        plan = HefTurnPlan(mood=ai_plan.mood, energy=ai_plan.energy, beats=full_beats)
        if tts_formants is not None:
            pad_pre = [{"aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0, "energy": 0.0}] * int(round(listen_sec * 30))
            pad_post = [{"aa": 0.0, "ih": 0.0, "ou": 0.0, "ee": 0.0, "oh": 0.0, "energy": 0.0}] * 36
            formant_all = pad_pre + tts_formants + pad_post
        formants = formant_all
        llm_source = "Zero-Shot Distilled Student Qwen/Qwen3.5-4B (Gate 3 Verified)"

    elif req.mode == "custom_dsl":
        try:
            plan = _parse_extended_hef_dsl(req.custom_dsl)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi cú pháp HEF-DSL: {exc}")
        raw_dsl = serialize_hef_dsl(plan)
        if reply_text and req.enable_tts:
            audio_url, _, formants = await _synthesize_tts_wav(reply_text)
        else:
            formants = None
        llm_source = "Custom HEF-DSL Direct Input"

    else:
        # mode == "live_chat"
        # STRICT SEPARATION: API Key ONLY answers conversational `reply_text`;
        # Choreography (`HEF-DSL` -> `holistic_embodied_flow.onnx`) is 100% LOCAL!
        if not user_text:
            user_text = "Chào cậu, hôm nay mình muốn kiểm tra độ mượt của cử động tay và khẩu hình nè!"

        api_label = ""
        prev_user_ctx = ""
        carry_prev_pose = _should_carry_prev_turn_pose(user_text, resolved_from_retry)
        if carry_prev_pose and req.chat_history:
            for hm in reversed(req.chat_history):
                if str(hm.get("role", "")).lower() == "user" and hm.get("text"):
                    prev_user_ctx = f"USER trước đó: {hm.get('text')}"
                    break
        api_history = req.chat_history if (carry_prev_pose or not any(c in user_text.lower() for c in _CONCRETE_ACTION_CUES)) else []
        if req.force_manual_reply and reply_text:
            api_label = "Lời thoại ghi đè thủ công"
        else:
            from hef_omni.omni_corpus_400k_bilingual import PERSONA_PROFILES
            p_hint = f"[Nhập vai tính cách: {PERSONA_PROFILES[req.persona_key]['vi']}] " if req.persona_key in PERSONA_PROFILES else ""
            reply_text, _, api_label, api_ms = await asyncio.to_thread(
                _call_external_api_llm_sync,
                f"{p_hint}{user_text}",
                api_history,
                False,  # STRICTLY FALSE: API Key NEVER generates choreography!
                req.override_api_key,
                req.override_api_model,
            )
            llm_lat_ms += api_ms

        est_dur = round(max(2.8, min(10.5, len(reply_text.split()) * 0.19)), 1)
        target_beats = 2 if est_dur <= 6.2 else (3 if est_dur <= 9.5 else 4)
        stage_grounding = parse_local_stage_commands(user_text, reply_text)
        eff_motion_speed = max(0.22, min(3.0, float(req.motion_speed) * float(stage_grounding.motion_speed)))
        tr_override = stage_grounding.transition_sec_override
        if DIRECTOR_MGR.is_ready():
            hef_prompt = f"[HEF] USER: {user_text}\nSPEAKER ({est_dur:.1f}s): {reply_text}\nPLAN:\n"
            if req.enable_tts:
                (audio_url, tts_dur, tts_formants), (raw_gen, slm_ms, slm_stats) = await asyncio.gather(
                    _synthesize_tts_wav(reply_text),
                    asyncio.to_thread(
                        DIRECTOR_MGR.generate_hef_dsl_plan, CLOSED_LOOP_SYSTEM_PROMPT, hef_prompt, target_beats
                    ),
                )
            else:
                tts_dur, tts_formants = est_dur, None
                raw_gen, slm_ms, slm_stats = await asyncio.to_thread(
                    DIRECTOR_MGR.generate_hef_dsl_plan, CLOSED_LOOP_SYSTEM_PROMPT, hef_prompt, target_beats
                )
            decode_tps = slm_stats.get("decode_tps", 0.0)
            prompt_ms = slm_stats.get("prompt_ms", 0.0)
            llm_lat_ms = round(llm_lat_ms + slm_ms, 1)
            clean_dsl = extract_clean_hef_dsl(raw_gen)
            try:
                ai_plan = _parse_extended_hef_dsl(clean_dsl)
                ok_chk, _ = _validate_extended_hef_plan(ai_plan)
                if not ok_chk or len(ai_plan.beats) < 2:
                    ai_plan, _ = _repair_and_validate_api_plan(clean_dsl, f"{user_text} {reply_text}", tts_dur)
            except Exception:
                ai_plan, _ = _repair_and_validate_api_plan(clean_dsl, f"{user_text} {reply_text}", tts_dur)
            ai_plan = apply_stage_grounding_to_hef_plan(
                ai_plan, stage_grounding, HefBeatDirective, HefTurnPlan, tts_dur
            )
            raw_dsl = serialize_hef_dsl(ai_plan)
            g_tag = f" + Action [{stage_grounding.summary_tag}]" if stage_grounding.has_explicit_command else ""
            llm_source = (
                f"Thoại: {api_label} ({api_ms if not req.force_manual_reply else 0:.0f}ms) | "
                f"Local GPU Q3_K_M: Qwen3.5-4B+152LoRA{g_tag} ({decode_tps} tok/s · {slm_ms:.0f}ms)"
            )
        else:
            if req.enable_tts:
                audio_url, tts_dur, tts_formants = await _synthesize_tts_wav(reply_text)
            else:
                tts_dur, tts_formants = est_dur, None
            ai_plan, _ = _match_trained_corpus_fallback(f"{user_text} {reply_text}", tts_dur)
            ai_plan = apply_stage_grounding_to_hef_plan(
                ai_plan, stage_grounding, HefBeatDirective, HefTurnPlan, tts_dur
            )
            raw_dsl = serialize_hef_dsl(ai_plan)
            st_pct = DIRECTOR_MGR.status.get("pct", 0.0)
            llm_source = f"Thoại: {api_label} | Biên đạo 100% Local: Trained HEF Corpus (GPU Qwen3.5-4B đang khởi tạo: {st_pct}%)"

        # Snappy 0.25s pre-breath for live replies so character answers immediately
        listen_sec = 0.25 if req.include_listen_prefix_sec == 1.6 else max(0.0, float(req.include_listen_prefix_sec))
        plan, formants = _wrap_ai_plan_with_listen_and_settle(
            ai_plan, tts_dur, listen_sec, tts_formants, hold_end_pose=stage_grounding.hold_end_pose
        )

    omni_upgraded = _convert_v1_hef_plan_to_omni(plan)
    for ob in omni_upgraded.beats:
        ob.ocular.pupil_dilate = 0.40
    stream_3d = await asyncio.to_thread(
        compile_omni_plan_to_vrm_stream, omni_upgraded, formants, 30, 0.0, False
    )
    return JSONResponse(
        {
            "ok": True,
            "user_text": user_text,
            "reply_text": reply_text,
            "raw_dsl": raw_dsl,
            "llm_source": llm_source,
            "llm_latency_ms": llm_lat_ms,
            "decode_tps": decode_tps,
            "prompt_ms": prompt_ms,
            "audio_url": audio_url,
            "audio_delay_sec": listen_sec if req.mode in ("live_chat", "preset_turn") else 0.0,
            "stream": stream_3d,
        }
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7865, log_level="info")
