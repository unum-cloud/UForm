"""Idempotent downloader for MSVD (1,970 YouTube clips, ~40 captions each, ~2 GB) — pulls AND repacks.

Modality: video. MSVD is MSR-VTT's older sibling: short single-action clips, each with dozens of
crowd-sourced one-sentence descriptions, the same multi-positive caption anchor MSR-VTT feeds.

The `friedrichor/MSVD` snapshot ships `MSVD_Videos.zip` (H.264 in AVI) and per-split caption JSON
(`{"video_id", "video": "<id>.avi", "caption": [...]}`). The train and validation splits are remuxed
to MP4 by `repack_video_clips`, whole when under 20 s and cut into ~10 s clips otherwise; the test
split is held out for evaluation and packed apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_msvd.py
    uv run scripts/data/download_msvd.py --raw-dir /path/to/msvd-snapshot --out-dir /custom/path

File: scripts/data/download_msvd.py
Author: Ash Vardanian
Date: December 13, 2026
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub",
#     "pyarrow>=21.0.0",
#     "xxhash",
# ]
# ///

import json
import sys
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "friedrichor/MSVD"
_SPLITS = ("msvd_train.json", "msvd_val.json")
_HELD_OUT = ("msvd_test.json",)


def collect(raw_dir: Path, splits: tuple[str, ...] = _SPLITS) -> list[Source]:
    """Join the splits' caption lists to the extracted AVI files."""
    videos = {path.name: path for path in extract_archives(raw_dir).rglob("*.avi")}
    sources = []
    for split in splits:
        for entry in json.loads((raw_dir / split).read_text()):
            if entry["video"] in videos:
                sources.append(Source(videos[entry["video"]], entry["video_id"], "", whole(entry["caption"])))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "msvd").parse_args()
    sys.exit(
        repack_dataset(args, _PRIMARY_REPO_ID, "MSVD", collect, held_out=lambda raw_dir: collect(raw_dir, _HELD_OUT))
    )
