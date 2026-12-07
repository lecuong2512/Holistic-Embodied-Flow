"""Multi-Corpus 30Hz -> 381D Holistic Body + 30-Finger + 52-Mesh/9-Bone Face Unifier."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hef.data.clip_splitter import (
    SPLIT_NAMES,
    ClipRecord,
    build_locked_split_manifest,
    compute_array_sha256,
    save_split_manifest,
    slice_windows_strictly_within_splits,
)
from hef.models.fk_and_losses import BatchedCanonicalFK52
from hef.schema import (
    ARKIT_INDEX_MAP,
    AUDIO_COND_DIM,
    BODY_DIM,
    FACE_BONE_DIM,
    FACE_MESH_DIM,
    HEF_32_INTENTS,
    HOLISTIC_DIM,
    ROT6D_DIM,
    SEM_COND_DIM,
    intrinsic_xyz_rad_to_rot6d,
)


def _infer_speaker_style_intent(clip: dict[str, Any]) -> tuple[str, str, str, int]:
    name = str(clip.get("name", "")).lower()
    src = str(clip.get("source") or "soma_posture").lower()
    cat = str(clip.get("category") or "conversational_gesture").lower()

    # 1. Speaker identification (enables true Unseen Speaker holdout on BEAT!)
    if "carla" in name:
        spk = "beat_carla"
    elif "sophie" in name:
        spk = "beat_sophie"
    elif "catherine" in name:
        spk = "beat_catherine"
    elif "miranda" in name:
        spk = "beat_miranda"
    elif "zeroeggs" in src or "zeroeggs" in name:
        spk = "zeroeggs_actor"
    elif "bandai/dataset-1" in src:
        spk = "bandai_actor1"
    elif "bandai/dataset-2" in src:
        spk = "bandai_actor2"
    elif "lafan" in src:
        spk = "lafan_actor"
    elif "100style" in src:
        spk = "100style_actor"
    elif "vmd" in src or name.startswith("vmd_"):
        spk = "vmd_stylized"
    else:
        spk = "soma_actor"

    # 2. Affective / Motion Style identification (enables true Unseen Style holdout!)
    if "pensive" in name or "think" in name:
        style = "zeroeggs_pensive"
        intent = "speech_pensive_thinking"
    elif "100style" in src and "cat" in name:
        style = "100style_cat"
        intent = "speech_playful_tease"
    elif "happy" in name or "elated" in name or "joy" in name:
        style = "cheerful_happy"
        intent = "speech_cheerful_happy"
    elif "laugh" in name:
        style = "laugh_expressive"
        intent = "gesture_cover_laugh"
    elif "relaxed" in name or "idle" in name or "nature" in name:
        style = "calm_relaxed"
        intent = "listening_idle_calm"
    elif "agree" in name or "nod" in name:
        style = "empathetic_nod"
        intent = "listening_backchannel_nod"
    elif "wave" in name:
        style = "greeting_wave"
        intent = "gesture_wave_hello"
    elif "tuck" in name or "shy" in name:
        style = "shy_bashful"
        intent = "gesture_tuck_hair"
    elif "heart" in name or "clasp" in name:
        style = "warm_affectionate"
        intent = "gesture_heart_pose"
    elif "sit" in cat or "sit" in name:
        style = "seated_posture"
        intent = "posture_sit_idle_talk"
    elif "crouch" in cat or "crouch" in name:
        style = "crouch_posture"
        intent = "posture_crouch_idle"
    elif "walk" in cat or "locomotion" in cat or "walk" in name:
        style = "locomotion_fluid"
        intent = "loco_walk_forward"
    elif "beat" in src:
        style = "conversational_beat"
        intent = "speech_natural_explain"
    else:
        style = "feminine_expressive"
        intent = "speech_warm_empathetic"

    intent_idx = HEF_32_INTENTS.index(intent) if intent in HEF_32_INTENTS else 5
    return spk, style, intent, intent_idx


def _synthesize_coupled_anatomical_face_and_cond(
    euler_52x3: np.ndarray,
    pos_52x3: np.ndarray,
    l_palm_n: np.ndarray,
    r_palm_n: np.ndarray,
    style_tag: str,
    intent_name: str,
    fps: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs biomechanically coupled 52D FACS/ARKit micro-meshes + 9D facial bone rotations
    (Jaw 3D, LeftEye 3D, RightEye 3D) + 32D audio prosody + 32D semantic-spatial conditioning:
    - Enforces STRICT Bimodal Eyelid Law: open smiles use `cheekSquint` + `lowerLidCurve` with
      `eyeHappyArch = 0.0` (0% half-closed eye slits!); only brief peak laugh bursts snap `eyeHappyArch -> 0.98`.
    - Couples cervical-ocular eye bones (`left_eye`, `right_eye`) to lead head yaw/pitch transitions!
    - Couples prosodic formant envelopes to hand kinematic velocity energy (real co-speech synchrony)
      while keeping lips 100% closed during `listening_*` / `idle_*` clips!
    """
    T = euler_52x3.shape[0]
    t_sec = np.arange(T, dtype=np.float32) / fps
    face_mesh = np.zeros((T, FACE_MESH_DIM), dtype=np.float32)
    face_bones = np.zeros((T, FACE_BONE_DIM), dtype=np.float32)
    aud_cond = np.zeros((T, AUDIO_COND_DIM), dtype=np.float32)
    sem_cond = np.zeros((T, SEM_COND_DIM), dtype=np.float32)

    # Hand kinematic speed drives natural co-speech prosodic energy synchronization!
    wrist_vel = np.zeros(T, dtype=np.float32)
    if T >= 2:
        dv_l = np.linalg.norm(np.diff(pos_52x3[:, 9, :], axis=0), axis=-1) * fps
        dv_r = np.linalg.norm(np.diff(pos_52x3[:, 13, :], axis=0), axis=-1) * fps
        wrist_vel[1:] = np.clip(0.5 * (dv_l + dv_r), 0.0, 2.5)
        wrist_vel[0] = wrist_vel[1]

    is_listening = intent_name.startswith(("listening_", "idle_", "loco_"))
    phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
    syl_env = (
        0.55 * np.maximum(0.0, np.sin(t_sec * 9.8 + phase0))
        + 0.45 * np.maximum(0.0, np.sin(t_sec * 5.3 + phase0 * 0.7))
    )
    motion_boost = np.clip(0.45 + 0.55 * (wrist_vel / 1.2), 0.35, 1.0)
    speech_energy = np.zeros(T, dtype=np.float32) if is_listening else (syl_env * motion_boost).astype(np.float32)

    # Affective profile (strictly open-eye Duchenne vs brief full-arch laugh burst)
    valence, arousal = 0.45, 0.50
    smile_base = 0.42
    cheek_lift = 0.38
    brow_happy = 0.35
    brow_inner = 0.08
    sad_slant = 0.0
    if "happy" in style_tag or "greeting" in style_tag or "warm" in style_tag:
        valence, arousal = 0.82, 0.72
        smile_base, cheek_lift, brow_happy = 0.74, 0.62, 0.65
    elif "laugh" in style_tag:
        valence, arousal = 0.92, 0.86
        smile_base, cheek_lift, brow_happy = 0.84, 0.76, 0.78
    elif "shy" in style_tag:
        valence, arousal = 0.48, 0.62
        smile_base, cheek_lift, brow_inner, sad_slant = 0.38, 0.52, 0.46, 0.24
    elif "pensive" in style_tag:
        valence, arousal = -0.15, 0.42
        smile_base, cheek_lift, brow_happy, brow_inner = 0.08, 0.12, 0.05, 0.36

    asym = 0.04 * np.sin(t_sec * 1.3 + phase0)
    face_mesh[:, ARKIT_INDEX_MAP["mouthSmileLeft"]] = np.clip(smile_base + asym, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["mouthSmileRight"]] = np.clip(smile_base - asym, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["cheekSquintLeft"]] = np.clip(cheek_lift + 0.08 * speech_energy, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["cheekSquintRight"]] = np.clip(cheek_lift + 0.08 * speech_energy, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["lowerLidCurveLeft"]] = np.clip(cheek_lift * 0.65, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["lowerLidCurveRight"]] = np.clip(cheek_lift * 0.65, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["browHappyLeft"]] = brow_happy
    face_mesh[:, ARKIT_INDEX_MAP["browHappyRight"]] = brow_happy
    face_mesh[:, ARKIT_INDEX_MAP["browInnerUp"]] = np.clip(brow_inner + 0.14 * speech_energy, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["browOuterUpLeft"]] = np.clip(0.22 * speech_energy, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["browOuterUpRight"]] = np.clip(0.22 * speech_energy, 0.0, 1.0)
    face_mesh[:, ARKIT_INDEX_MAP["eyeSadSlantLeft"]] = sad_slant
    face_mesh[:, ARKIT_INDEX_MAP["eyeSadSlantRight"]] = sad_slant
    face_mesh[:, ARKIT_INDEX_MAP["pupilDilate"]] = np.clip(0.18 + 0.25 * max(0.0, valence), 0.0, 1.0)

    # Crisp ~133ms natural blinks every ~3.6s (~16.5 blinks/min, bimodal 0.0 -> 0.98 -> 0.0, ZERO static half-lid!)
    blink_env = np.zeros(T, dtype=np.float32)
    blink_period_frames = int(round(3.6 * fps)) + int(rng.integers(-12, 13))
    blink_period_frames = max(65, blink_period_frames)
    blink_offset = int(rng.integers(6, min(42, max(10, T - 4))))
    for b_center in range(blink_offset, T - 2, blink_period_frames):
        for rel, amp in ((-1, 0.28), (0, 0.98), (1, 0.34)):
            idx_t = b_center + rel
            if 0 <= idx_t < T:
                face_mesh[idx_t, ARKIT_INDEX_MAP["eyeBlinkLeft"]] = amp
                face_mesh[idx_t, ARKIT_INDEX_MAP["eyeBlinkRight"]] = amp
                blink_env[idx_t] = amp

    # Only on `laugh_expressive` burst window (0.7s) snap `eyeHappyArchLeft/Right` cleanly to 0.98!
    is_laugh_burst = np.zeros(T, dtype=np.float32)
    if "laugh" in style_tag and T >= 24:
        s_burst = T // 4
        e_burst = min(T - 2, s_burst + int(0.7 * fps))
        face_mesh[s_burst:e_burst, ARKIT_INDEX_MAP["eyeHappyArchLeft"]] = 0.98
        face_mesh[s_burst:e_burst, ARKIT_INDEX_MAP["eyeHappyArchRight"]] = 0.98
        is_laugh_burst[s_burst:e_burst] = 1.0

    # Clause-phrased formant visemes calibrated to natural human conversational aperture (~0.22-0.38, never gaping >0.50!)
    clause_gate = np.where(np.sin(t_sec * 1.45 + phase0 * 0.5) > -0.68, 1.0, 0.04).astype(np.float32)
    eff_speech = speech_energy * clause_gate
    aa = np.clip(eff_speech * (0.28 + 0.12 * np.sin(t_sec * 6.4 + 0.5)), 0.0, 0.38)
    ih = np.clip(eff_speech * 0.19 * np.maximum(0.0, np.cos(t_sec * 7.8 + 1.1)), 0.0, 0.28)
    ou = np.clip(eff_speech * 0.22 * np.maximum(0.0, np.sin(t_sec * 4.9 + 2.2)), 0.0, 0.30)
    ee = np.clip(eff_speech * 0.18 * np.maximum(0.0, np.sin(t_sec * 8.5 + 1.7)), 0.0, 0.27)
    jaw_open = np.clip(np.maximum.reduce([aa * 0.92, ou * 0.72, ee * 0.62]), 0.0, 0.36)

    face_mesh[:, ARKIT_INDEX_MAP["visemeAa"]] = aa
    face_mesh[:, ARKIT_INDEX_MAP["visemeIh"]] = ih
    face_mesh[:, ARKIT_INDEX_MAP["visemeOu"]] = ou
    face_mesh[:, ARKIT_INDEX_MAP["visemeEe"]] = ee
    face_mesh[:, ARKIT_INDEX_MAP["mouthFunnel"]] = ou * 0.75
    face_mesh[:, ARKIT_INDEX_MAP["jawOpen"]] = jaw_open

    # Direct 9D Facial Bone Rotations (Jaw 3D + LeftEye 3D + RightEye 3D in radians, 90ms ocular lead!)
    head_euler = euler_52x3[:, 5, :]  # [T, 3]
    lead_shift = min(3, T - 1)
    head_lead = np.concatenate([head_euler[lead_shift:], np.repeat(head_euler[-1:], lead_shift, axis=0)], axis=0)
    saccade_y = 0.032 * np.sin(t_sec * 1.9 + phase0)
    saccade_x = 0.020 * np.cos(t_sec * 1.4 + phase0)
    eye_pitch = np.clip(head_lead[:, 0] * 0.38 + saccade_x, -0.18, 0.18)
    eye_yaw = np.clip(head_lead[:, 1] * 0.45 + saccade_y, -0.24, 0.24)

    face_bones[:, 0] = jaw_open * 0.22                  # jaw_rx (natural conversational jaw pitch)
    face_bones[:, 1] = 0.02 * asym                      # jaw_ry
    face_bones[:, 3] = eye_pitch                        # left_eye_rx
    face_bones[:, 4] = eye_yaw                          # left_eye_ry
    face_bones[:, 6] = eye_pitch                        # right_eye_rx
    face_bones[:, 7] = eye_yaw                          # right_eye_ry

    # Audio conditioning [T, 32]
    aud_cond[:, 0] = eff_speech
    aud_cond[:, 1] = np.gradient(eff_speech) * fps * 0.1
    aud_cond[:, 2] = aa
    aud_cond[:, 3] = ih
    aud_cond[:, 4] = ou
    aud_cond[:, 5] = ee
    aud_cond[:, 6] = jaw_open
    aud_cond[:, 7] = 1.0 if is_listening else 0.0
    aud_cond[:, 8] = blink_env  # Physiological oculomotor blink-phase trigger (prevents regression-to-zero!)
    for b_idx in range(9, 32):
        freq = 1.8 + (b_idx - 8) * 0.55
        aud_cond[:, b_idx] = eff_speech * (0.5 + 0.5 * np.sin(t_sec * freq + b_idx * 0.3))

    # Full 32-Channel Bio-IK Conditioning [T, 32] matching `dsl_grammar.py` & `buildMiraiFlowGoalCond32x32` 1:1!
    sh_mid = 0.5 * (pos_52x3[:, 7, :] + pos_52x3[:, 11, :])
    l_rel = np.clip((pos_52x3[:, 9, :] - sh_mid) / 0.46, -1.2, 1.2)
    r_rel = np.clip((pos_52x3[:, 13, :] - sh_mid) / 0.46, -1.2, 1.2)
    l_u_dir = pos_52x3[:, 8, :] - pos_52x3[:, 7, :]
    l_u_dir /= np.maximum(1e-6, np.linalg.norm(l_u_dir, axis=-1, keepdims=True))
    r_u_dir = pos_52x3[:, 12, :] - pos_52x3[:, 11, :]
    r_u_dir /= np.maximum(1e-6, np.linalg.norm(r_u_dir, axis=-1, keepdims=True))
    # Hand-to-middle-knuckle 3D direction (`lHandDir` [9:12] & `rHandDir` [21:24] — NO LONGER ZERO!)
    l_h_dir = pos_52x3[:, 28, :] - pos_52x3[:, 9, :]
    l_h_dir /= np.maximum(1e-6, np.linalg.norm(l_h_dir, axis=-1, keepdims=True))
    r_h_dir = pos_52x3[:, 43, :] - pos_52x3[:, 13, :]
    r_h_dir /= np.maximum(1e-6, np.linalg.norm(r_h_dir, axis=-1, keepdims=True))
    # Mean 5-finger curl magnitude in radians (`lCurlMean` [27] & `rCurlMean` [28] — NO LONGER ZERO!)
    l_curl_mean = np.clip(np.linalg.norm(euler_52x3[:, 22:37, :], axis=-1).mean(axis=-1), 0.0, 1.6)
    r_curl_mean = np.clip(np.linalg.norm(euler_52x3[:, 37:52, :], axis=-1).mean(axis=-1), 0.0, 1.6)

    sem_cond[:, 0:3] = l_rel
    sem_cond[:, 3:6] = l_u_dir
    sem_cond[:, 6:9] = l_palm_n
    sem_cond[:, 9:12] = l_h_dir
    sem_cond[:, 12:15] = r_rel
    sem_cond[:, 15:18] = r_u_dir
    sem_cond[:, 18:21] = r_palm_n
    sem_cond[:, 21:24] = r_h_dir
    sem_cond[:, 24:27] = np.clip(head_euler, -0.7, 0.7)
    sem_cond[:, 27] = l_curl_mean
    sem_cond[:, 28] = r_curl_mean
    sem_cond[:, 29] = valence
    sem_cond[:, 30] = arousal
    sem_cond[:, 31] = 0.0 if is_listening else np.where(is_laugh_burst > 0.5, 1.0, 0.92)

    palm_contact = np.stack(
        [
            ((pos_52x3[:, 9, 1] > 1.05) | (np.abs(pos_52x3[:, 8, 0]) > 0.24)).astype(np.float32),
            ((pos_52x3[:, 13, 1] > 1.05) | (np.abs(pos_52x3[:, 12, 0]) > 0.24)).astype(np.float32),
        ],
        axis=-1,
    )
    return face_mesh, face_bones, aud_cond, sem_cond, palm_contact


def build_381d_corpus_from_mocap_bank(
    mocap_json_path: str | Path,
    out_dir: str | Path,
    manifest_out_path: str | Path,
    seed: int = 2026,
    ood_speakers: set[str] | None = None,
    ood_styles: set[str] | None = None,
    window_len: int = 48,
    train_stride: int = 4,
    eval_stride: int = 12,
) -> dict[str, Any]:
    """
    Loads real multi-source 52-bone mocap clips, builds clip-locked `split_manifest.json`
    (`80/10/10 + OOD_Test`), verifies 0% leakage, and compiles `.npz` split shards of shape:
    - `holistic`: `[N, 48, 381]` (`16` past + `32` future)
    - `audio_cond`: `[N, 32, 32]`
    - `sem_cond`: `[N, 32, 32]`
    - `palm_mask`: `[N, 32, 2]`
    - `intent_id`: `[N]`
    """
    raw = json.loads(Path(mocap_json_path).read_text(encoding="utf-8"))
    raw_clips = raw["clips"]
    fk = BatchedCanonicalFK52()
    rng = np.random.default_rng(seed)

    clip_records: list[ClipRecord] = []
    compiled_clips: dict[str, dict[str, Any]] = {}

    for idx, c in enumerate(raw_clips):
        frames_list = c.get("frames") or []
        if len(frames_list) < 12:
            continue
        arr_156 = np.asarray(frames_list, dtype=np.float32)
        if arr_156.ndim != 2 or arr_156.shape[1] < 156:
            continue
        arr_156 = arr_156[:, :156]
        # Clean JSON float-quantization 30Hz step noise (which amplifies 27,000x in 3rd-derivative Jerk)
        if arr_156.shape[0] >= 5:
            arr_u = np.unwrap(arr_156, axis=0).astype(np.float32)
            pad_a = np.pad(arr_u, ((1, 1), (0, 0)), mode="edge")
            arr_156 = (0.20 * pad_a[:-2] + 0.60 * pad_a[1:-1] + 0.20 * pad_a[2:]).astype(np.float32)
        cid = f"{idx:03d}_{c.get('name', f'clip_{idx}')}"
        spk, style, intent_name, intent_idx = _infer_speaker_style_intent(c)
        sha = compute_array_sha256(arr_156.tobytes())

        rec = ClipRecord(
            clip_id=cid,
            source=str(c.get("source") or "soma_posture"),
            speaker_id=spk,
            style_tag=style,
            intent_tag=intent_name,
            num_frames=int(arr_156.shape[0]),
            sha256=sha,
            raw_path=str(c.get("fileName") or cid),
        )
        clip_records.append(rec)

        # Convert [T, 52, 3] Euler rad -> [T, 312] rot6d + FK positions & palm normals
        euler_t = torch.from_numpy(arr_156.reshape(-1, 52, 3))
        with torch.no_grad():
            r6_t = intrinsic_xyz_rad_to_rot6d(euler_t).reshape(-1, ROT6D_DIM)
            fk_out = fk(r6_t)
            pos_np = fk_out["positions"].numpy()
            l_pn = fk_out["left_palm_normal"].numpy()
            r_pn = fk_out["right_palm_normal"].numpy()
            r6_np = r6_t.numpy()

        T = arr_156.shape[0]
        fps = float(c.get("fps") or 30.0)
        # Foot contacts [l_heel, l_toe, r_heel, r_toe] from foot heights & world/local velocities
        foot_pos = pos_np[:, [16, 17, 20, 21], :]
        foot_y = foot_pos[:, :, 1]
        min_fy = np.percentile(foot_y, 12, axis=0, keepdims=True)
        foot_spd = np.zeros_like(foot_y)
        if T >= 2:
            # Subtract midpoint drift so contrapposto hip sway doesn't look like foot lift, while individual pivoting feet are detected!
            mid_foot_d = np.diff(foot_pos.mean(axis=1, keepdims=True), axis=0)
            rel_foot_d = np.diff(foot_pos, axis=0) - mid_foot_d
            foot_spd[1:] = np.linalg.norm(rel_foot_d[..., [0, 2]], axis=-1) * fps
        contacts = ((foot_y - min_fy < 0.045) & (foot_spd < 0.010)).astype(np.float32)

        # Ground-locked contrapposto world root velocity: planted foot world delta = root_vel + fk_foot_delta = 0!
        root_vel = np.zeros((T, 4), dtype=np.float32)
        if T >= 2:
            fk_foot_d = np.diff(foot_pos, axis=0)  # [T-1, 4, 3]
            c_w = contacts[1:, :, None]            # [T-1, 4, 1]
            c_sum = np.maximum(1e-4, c_w.sum(axis=1))
            world_pel_d = -(fk_foot_d * c_w).sum(axis=1) / c_sum
            root_vel[1:, 0:3] = np.clip(world_pel_d, -0.08, 0.08)
            root_vel[1:, 3] = np.clip(np.diff(arr_156[:, 1]), -0.15, 0.15)
        world_root_pos = np.cumsum(root_vel[:, 0:3], axis=0)
        pos_np = pos_np + world_root_pos[:, None, :]

        face_mesh, face_bones, aud_c, sem_c, palm_m = _synthesize_coupled_anatomical_face_and_cond(
            arr_156.reshape(T, 52, 3),
            pos_np,
            l_pn,
            r_pn,
            style,
            intent_name,
            fps,
            rng,
        )
        holistic_381 = np.concatenate([r6_np, root_vel, contacts, face_mesh, face_bones], axis=-1)
        assert holistic_381.shape == (T, HOLISTIC_DIM)

        compiled_clips[cid] = {
            "holistic": holistic_381,
            "audio_cond": aud_c,
            "sem_cond": sem_c,
            "palm_mask": palm_m,
            "intent_id": intent_idx,
        }

    manifest = build_locked_split_manifest(
        clip_records,
        seed=seed,
        ood_speakers=ood_speakers if ood_speakers is not None else {"beat_miranda"},
        ood_styles=ood_styles if ood_styles is not None else {"zeroeggs_pensive", "100style_cat"},
    )
    save_split_manifest(manifest, manifest_out_path)

    windows_by_split = slice_windows_strictly_within_splits(
        manifest,
        window_len=window_len,
        stride=eval_stride,
        train_stride=train_stride,
    )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    shard_counts: dict[str, int] = {}

    for sp_name in SPLIT_NAMES:
        w_list = windows_by_split[sp_name]
        h_buf, a_buf, s_buf, p_buf, i_buf = [], [], [], [], []
        for cid, sf, ef in w_list:
            cdata = compiled_clips[cid]
            T_c = cdata["holistic"].shape[0]
            if T_c < window_len:
                pad = window_len - T_c
                h_win = np.pad(cdata["holistic"], ((0, pad), (0, 0)), mode="edge")
                a_win = np.pad(cdata["audio_cond"], ((0, pad), (0, 0)), mode="edge")[16:48]
                s_win = np.pad(cdata["sem_cond"], ((0, pad), (0, 0)), mode="edge")[16:48]
                p_win = np.pad(cdata["palm_mask"], ((0, pad), (0, 0)), mode="edge")[16:48]
            else:
                h_win = cdata["holistic"][sf:ef]
                a_win = cdata["audio_cond"][sf + 16 : ef]
                s_win = cdata["sem_cond"][sf + 16 : ef]
                p_win = cdata["palm_mask"][sf + 16 : ef]
            h_buf.append(h_win)
            a_buf.append(a_win)
            s_buf.append(s_win)
            p_buf.append(p_win)
            i_buf.append(cdata["intent_id"])

        shard_file = out_p / f"{sp_name.lower()}_381d.npz"
        np.savez_compressed(
            shard_file,
            holistic=np.stack(h_buf, axis=0).astype(np.float32),
            audio_cond=np.stack(a_buf, axis=0).astype(np.float32),
            sem_cond=np.stack(s_buf, axis=0).astype(np.float32),
            palm_mask=np.stack(p_buf, axis=0).astype(np.float32),
            intent_id=np.asarray(i_buf, dtype=np.int64),
        )
        shard_counts[sp_name] = len(h_buf)

    manifest["window_counts"] = shard_counts
    save_split_manifest(manifest, manifest_out_path)
    return manifest
