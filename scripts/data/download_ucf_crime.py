"""Idempotent downloader for UCF-Crime with UCA descriptions (1,854 surveillance videos, ~100 GB) — pulls AND repacks.

Modality: video. UCF-Crime is 128 hours of real surveillance footage over 13 crime classes plus normal
activity. UCA (UCF-Crime Annotation, CVPR 2024) adds 23,542 time-stamped sentences, one per event,
which makes the untrimmed recordings usable for video-text contrastive training.

The `jinmang2/ucf_crime` snapshot ships the videos as zips (`Anomaly-Videos-Part-*.zip`, the normal
video zips); UCA lives on GitHub as per-split JSON
(`{"<video>": {"duration", "timestamps": [[start, end], ...], "sentences": [...]}}`). Each recording is
cut by `repack_video_clips` into ~10 s keyframe-aligned clips, each carrying the UCA sentences whose
span overlaps it and grounded by its class; clips no sentence covers go to the uncaptioned shards, as do
the recordings in no UCA split. The train and validation splits are packed, the test split is held out
for evaluation and packed apart with `--held-out`. Video names differ in underscores between the zips and UCA
(`Normal_Videos003_x264` vs `Normal_Videos_003_x264`), so they are joined with underscores removed; the
54 videos both a normal and an event zip ship are listed once per copy.

CLI usage:
    uv run scripts/data/download_ucf_crime.py
    uv run scripts/data/download_ucf_crime.py --raw-dir /path/to/ucf_crime --uca-dir /path/to/uca

File: scripts/data/download_ucf_crime.py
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
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from acquire_shared import data_root
from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "jinmang2/ucf_crime"
_UCA_REPOSITORY = "https://github.com/Xuange923/Surveillance-Video-Understanding"
_UCA_SPLITS = ("UCF Annotation/json/UCFCrime_Train.json", "UCF Annotation/json/UCFCrime_Val.json")
_UCA_HELD_OUT = "UCF Annotation/json/UCFCrime_Test.json"


def _join_key(name: str) -> str:
    """A video name with underscores and case removed, equal across the zips and UCA."""
    return name.replace("_", "").lower()


def _category(name: str) -> str:
    """The crime class a video name starts with, such as `Abuse` or `Normal`."""
    category = re.match(r"[A-Za-z]+", name)
    return category.group(0) if category else ""


def collect(raw_dir: Path, uca_dir: Path, splits: tuple[str, ...] = _UCA_SPLITS) -> list[Source]:
    """Join UCA's time-stamped sentences to the extracted recordings, then list the recordings UCA never splits.

    For the held-out split alone, the unsplit recordings are left to the repack's catch-all.
    """
    videos: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(extract_archives(raw_dir).rglob("*.mp4")):
        videos[_join_key(path.stem)].append(path)
    sources = []
    seen = {_join_key(name) for name in json.loads((uca_dir / _UCA_HELD_OUT).read_text())}
    for split in splits:
        for name, entry in json.loads((uca_dir / split).read_text()).items():
            seen.add(_join_key(name))
            spans = tuple(
                (float(start), float(end), text)
                for (start, end), text in zip(entry["timestamps"], entry["sentences"], strict=True)
                if text
            )
            sources += [
                Source(path, name, _category(name), spans, whole([_category(name)])) for path in videos[_join_key(name)]
            ]
    for join_key, paths in sorted(videos.items()):
        if join_key not in seen and splits == _UCA_SPLITS:
            sources += [
                Source(path, path.stem, _category(path.stem), (), whole([_category(path.stem)])) for path in paths
            ]
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    arguments = parser(summary, "ucf-crime")
    arguments.add_argument(
        "--uca-dir",
        type=Path,
        default=data_root() / "uca",
        help="A clone of the UCA repository (default: clone it into $UFORM_DATA_ROOT/uca).",
    )
    args = arguments.parse_args()
    if not (args.uca_dir / _UCA_SPLITS[0]).exists():
        subprocess.run(["git", "clone", "--depth", "1", _UCA_REPOSITORY, str(args.uca_dir)], check=True)
    held_out = (_UCA_HELD_OUT,)
    sys.exit(
        repack_dataset(
            args,
            _PRIMARY_REPO_ID,
            "UCF-Crime",
            lambda raw_dir: collect(raw_dir, args.uca_dir),
            held_out=lambda raw_dir: collect(raw_dir, args.uca_dir, held_out),
        )
    )
