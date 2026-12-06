"""Strict Clip-Level Train / Val / InDomain_Test / OOD_Test Splitter & Zero-Leakage Auditor."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    source: str
    speaker_id: str
    style_tag: str
    intent_tag: str
    num_frames: int
    sha256: str
    raw_path: str = ""


SPLIT_NAMES: tuple[str, ...] = ("Train", "Val", "InDomain_Test", "OOD_Test")


def compute_array_sha256(arr_bytes: bytes) -> str:
    return hashlib.sha256(arr_bytes).hexdigest()


def build_locked_split_manifest(
    records: list[ClipRecord],
    seed: int = 2026,
    ood_speakers: set[str] | None = None,
    ood_styles: set[str] | None = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> dict[str, Any]:
    """
    Partitions clips strictly at the `clip_id` & `sha256` level BEFORE any windowing:
    1. All clips matching `ood_speakers` or `ood_styles` are isolated into `OOD_Test`.
    2. Remaining clips are grouped by `(source)` and stratified deterministically (`seed`)
       into `80% Train / 10% Val / 10% InDomain_Test`.
    """
    ood_spk = ood_speakers or set()
    ood_sty = ood_styles or set()

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    ood_clips: list[ClipRecord] = []
    indomain_pool: list[ClipRecord] = []

    for rec in sorted(records, key=lambda r: r.clip_id):
        if rec.clip_id in seen_ids:
            raise ValueError(f"Duplicate clip_id detected: {rec.clip_id}")
        if rec.sha256 in seen_hashes:
            # Skip exact byte-identical duplicate clips so identical motion never lands in two splits!
            continue
        seen_ids.add(rec.clip_id)
        seen_hashes.add(rec.sha256)

        if rec.speaker_id in ood_spk or rec.style_tag in ood_sty:
            ood_clips.append(rec)
        else:
            indomain_pool.append(rec)

    rng = random.Random(seed)
    by_source: dict[str, list[ClipRecord]] = defaultdict(list)
    for rec in indomain_pool:
        by_source[rec.source].append(rec)

    train_clips: list[ClipRecord] = []
    val_clips: list[ClipRecord] = []
    test_clips: list[ClipRecord] = []

    for src_key in sorted(by_source.keys()):
        group = list(by_source[src_key])
        rng.shuffle(group)
        n = len(group)
        if n >= 5:
            n_val = max(1, round(n * val_ratio))
            n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
            n_train = max(1, n - n_val - n_test)
            train_clips.extend(group[:n_train])
            val_clips.extend(group[n_train : n_train + n_val])
            test_clips.extend(group[n_train + n_val :])
        elif n >= 3:
            train_clips.extend(group[:-2])
            val_clips.append(group[-2])
            test_clips.append(group[-1])
        else:
            train_clips.extend(group)

    splits = {
        "Train": [asdict(c) for c in sorted(train_clips, key=lambda x: x.clip_id)],
        "Val": [asdict(c) for c in sorted(val_clips, key=lambda x: x.clip_id)],
        "InDomain_Test": [asdict(c) for c in sorted(test_clips, key=lambda x: x.clip_id)],
        "OOD_Test": [asdict(c) for c in sorted(ood_clips, key=lambda x: x.clip_id)],
    }

    summary = {
        k: {
            "num_clips": len(v),
            "total_frames": sum(item["num_frames"] for item in v),
            "total_seconds_30hz": round(sum(item["num_frames"] for item in v) / 30.0, 2),
        }
        for k, v in splits.items()
    }

    manifest = {
        "version": "hef_split_manifest_v1",
        "seed": seed,
        "ood_speakers": sorted(ood_spk),
        "ood_styles": sorted(ood_sty),
        "summary": summary,
        "splits": splits,
    }
    verify_zero_clip_and_frame_leakage(manifest, {})
    return manifest


def slice_windows_strictly_within_splits(
    manifest: dict[str, Any],
    window_len: int = 48,
    stride: int = 8,
    train_stride: int | None = None,
) -> dict[str, list[tuple[str, int, int]]]:
    """
    Slices `[start, start + window_len)` windows strictly INSIDE each split's clip list.
    Short clips (`< window_len`) are padded at clip-load time and emitted as `(clip_id, 0, window_len)`.
    """
    out: dict[str, list[tuple[str, int, int]]] = {}
    for split_name in SPLIT_NAMES:
        st = (train_stride if (split_name == "Train" and train_stride is not None) else stride)
        win_list: list[tuple[str, int, int]] = []
        for item in manifest["splits"].get(split_name, []):
            cid = item["clip_id"]
            nf = int(item["num_frames"])
            if nf <= window_len:
                win_list.append((cid, 0, window_len))
            else:
                last_start = 0
                for s in range(0, nf - window_len + 1, st):
                    win_list.append((cid, s, s + window_len))
                    last_start = s
                if last_start + window_len < nf:
                    win_list.append((cid, nf - window_len, nf))
        out[split_name] = win_list
    verify_zero_clip_and_frame_leakage(manifest, out)
    return out


def verify_zero_clip_and_frame_leakage(
    manifest: dict[str, Any],
    windows_by_split: dict[str, list[tuple[str, int, int]]],
) -> None:
    """Hard gate: raises `ValueError('Data leakage detected ...')` on any cross-split overlap."""
    split_clip_sets: dict[str, set[str]] = {}
    split_hash_sets: dict[str, set[str]] = {}

    for s_name in SPLIT_NAMES:
        items = manifest["splits"].get(s_name, [])
        c_ids = {it["clip_id"] for it in items}
        c_hashes = {it["sha256"] for it in items}
        split_clip_sets[s_name] = c_ids
        split_hash_sets[s_name] = c_hashes

    names = list(SPLIT_NAMES)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            inter_ids = split_clip_sets[s1] & split_clip_sets[s2]
            if inter_ids:
                raise ValueError(f"Data leakage detected: shared clip_ids between {s1} and {s2}: {sorted(inter_ids)}")
            inter_hash = split_hash_sets[s1] & split_hash_sets[s2]
            if inter_hash:
                raise ValueError(f"Data leakage detected: identical clip sha256 between {s1} and {s2}")

    for s_name, w_list in windows_by_split.items():
        allowed = split_clip_sets.get(s_name, set())
        for cid, start_f, end_f in w_list:
            if cid not in allowed:
                raise ValueError(
                    f"Data leakage detected: window ({cid}, {start_f}, {end_f}) in {s_name} "
                    f"does not belong to {s_name} clip set!"
                )


def save_split_manifest(manifest: dict[str, Any], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
