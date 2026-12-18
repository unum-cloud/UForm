"""Repack DiDeMo's training videos into time-grounded clip shards (8,395 Flickr videos, ~43 GB).

Modality: video. DiDeMo (Distinct Describable Moments) splits each Flickr video of up to 30 s into
5-second segments and pins every description to the segments it names, so a cut clip carries only the
moments it shows, unlike `download_didemo.py`, which packs whole videos with all their descriptions.

Reads the `friedrichor/DiDeMo` snapshot that `download_didemo.py --no-repack` leaves: the official
`raw_data/didemo_train.json` (`description`, `video`, `train_times` as `[[first, last]]` segment
indices) and the videos under `extracted/video/train/`, joined by file stem. About 640 of them are VP6,
H.263, MPEG-1 or DV whatever their suffix, which `repack_video_clips` transcodes to H.264 first. Each
video is cut into ~10 s keyframe-aligned clips captioned with the descriptions whose moment overlaps
them; the rest go to the uncaptioned shards. The test split is held out and packed apart with `--held-out`;
the validation videos are not in the mirror.

CLI usage:
    uv run scripts/data/download_didemo_clips.py --raw-dir /path/to/didemo
    uv run scripts/data/download_didemo_clips.py --raw-dir /path/to/didemo --out-dir /custom/path

File: scripts/data/download_didemo_clips.py
Author: Ash Vardanian
Date: December 15, 2026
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
from collections import defaultdict
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset

_PRIMARY_REPO_ID = "friedrichor/DiDeMo"
_SEGMENT_SECONDS = 5.0


def collect(raw_dir: Path, split: str = "train") -> list[Source]:
    """Join a split's descriptions, each on its consensus segments, to the extracted videos."""
    spans: dict[str, set[tuple[float, float, str]]] = defaultdict(set)
    for entry in json.loads((raw_dir / "raw_data" / f"didemo_{split}.json").read_text()):
        for first, last in entry["train_times"]:
            moment = (first * _SEGMENT_SECONDS, (last + 1) * _SEGMENT_SECONDS, entry["description"].strip())
            spans[Path(entry["video"]).stem].add(moment)
    return [
        Source(path, path.stem, "", tuple(sorted(spans[path.stem])))
        for path in sorted((raw_dir / "extracted" / "video" / split).iterdir())
        if path.stem in spans
    ]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "didemo").parse_args()
    patterns = ["raw_data/*", "DiDeMo_Videos_mp4_*"]
    sys.exit(
        repack_dataset(args, _PRIMARY_REPO_ID, "DiDeMo", collect, patterns, lambda raw_dir: collect(raw_dir, "test"))
    )
