"""Zero-leakage clip-level dataset splitter and 381D holistic corpus builder."""

from .clip_splitter import (
    ClipRecord,
    build_locked_split_manifest,
    slice_windows_strictly_within_splits,
    verify_zero_clip_and_frame_leakage,
)

__all__ = [
    "ClipRecord",
    "build_locked_split_manifest",
    "slice_windows_strictly_within_splits",
    "verify_zero_clip_and_frame_leakage",
]
