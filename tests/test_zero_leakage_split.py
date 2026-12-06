import pytest
from hef.data.clip_splitter import (
    ClipRecord,
    build_locked_split_manifest,
    slice_windows_strictly_within_splits,
    verify_zero_clip_and_frame_leakage,
)


def test_clip_locked_80_10_10_and_ood_split_has_zero_leakage():
    clips = []
    for i in range(60):
        spk = "beat_miranda" if i < 4 else f"spk_{i % 5}"
        sty = "zeroeggs_pensive" if 4 <= i < 8 else f"style_{i % 3}"
        clips.append(
            ClipRecord(
                clip_id=f"clip_{i:03d}",
                source="beat2" if i % 2 == 0 else "zeroeggs",
                speaker_id=spk,
                style_tag=sty,
                intent_tag=f"intent_{i % 4}",
                num_frames=180,
                sha256=f"hash_{i:03d}",
                raw_path=f"dummy/{i:03d}.npz",
            )
        )
    manifest = build_locked_split_manifest(
        clips,
        seed=2026,
        ood_speakers={"beat_miranda"},
        ood_styles={"zeroeggs_pensive"},
    )
    assert len(manifest["splits"]["OOD_Test"]) == 8
    in_dom_total = (
        len(manifest["splits"]["Train"])
        + len(manifest["splits"]["Val"])
        + len(manifest["splits"]["InDomain_Test"])
    )
    assert in_dom_total == 52

    windows = slice_windows_strictly_within_splits(manifest, window_len=48, stride=16, train_stride=4)
    verify_zero_clip_and_frame_leakage(manifest, windows)

    # Inject deliberate frame leak -> verifier MUST catch and raise ValueError!
    leaked_clip = manifest["splits"]["Train"][0]["clip_id"]
    windows["Val"].append((leaked_clip, 0, 48))
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_zero_clip_and_frame_leakage(manifest, windows)


def test_duplicate_sha256_clips_are_deduplicated_preventing_hidden_leakage():
    clips = [
        ClipRecord(f"c_{i}", "src_a", "spk1", "sty1", "int1", 90, "identical_hash" if i < 2 else f"h_{i}")
        for i in range(12)
    ]
    manifest = build_locked_split_manifest(clips, seed=2026)
    total_kept = sum(len(v) for v in manifest["splits"].values())
    assert total_kept == 11
