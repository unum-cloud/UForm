"""Idempotent downloader for AVA v2.2 (235 training movies, atomic actions each second, ~130 GB) — pulls AND repacks.

Modality: video. AVA (Atomic Visual Actions) labels every person in minutes 15 to 30 of feature films
once a second with 80 atomic actions, such as "stand", "talk to (e.g., self, a person, a group)" or
"carry/hold (an object)", which turns long films into action-captioned clips.

The public `s3://ava-dataset` bucket ships the films under `trainval/<id>.<mkv|mp4|webm>` and the
labels in `annotations/ava_v2.2.zip` (`ava_train_v2.2.csv` rows of video id, second, box, action id,
person; `ava_action_list_v2.2.pbtxt` names). Each film is cut by `repack_video_clips` into ~10 s
keyframe-aligned clips captioned with the action names labelled within 1.5 s of the clip; the rest of
each film, and the training films v2.2 never labels, go to the uncaptioned shards. The validation films
are held out and packed apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_ava.py
    uv run scripts/data/download_ava.py --raw-dir /path/to/ava --out-dir /custom/path

File: scripts/data/download_ava.py
Author: Ash Vardanian
Date: December 14, 2026
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub",
#     "pyarrow>=21.0.0",
#     "xxhash",
# ]
# ///

import csv
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

from acquire_shared import data_root
from repack_video_clips import Source, extract_archives, parser, repack

_BUCKET_URL = "https://s3.amazonaws.com/ava-dataset"
_ANNOTATIONS = ("annotations/ava_v2.2.zip", "annotations/ava_file_names_trainval_v2.1.txt")
_LABEL_REACH_SECONDS = 1.5
"""How far either side of a labelled second its action is taken to hold."""


def _pull(raw_dir: Path, name: str) -> None:
    """Download one bucket object under `raw_dir` unless it is already there."""
    target = raw_dir / name
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{_BUCKET_URL}/{name}", f"{target}.part")
    Path(f"{target}.part").replace(target)


def fetch(raw_dir: Path) -> None:
    """Download the annotations and every train-and-validation film not yet under `raw_dir`."""
    for name in _ANNOTATIONS:
        _pull(raw_dir, name)
    for film in (raw_dir / _ANNOTATIONS[1]).read_text().split():
        _pull(raw_dir, f"trainval/{film}")


def collect(raw_dir: Path, split: str = "train") -> list[Source]:
    """Join the films of a split to their per-second action names; training also lists the films v2.2 never labels."""
    labels = extract_archives(raw_dir / "annotations")
    listing = (labels / "ava_action_list_v2.2.pbtxt").read_text()
    actions = {label_id: name for name, label_id in re.findall(r'name: "([^"]+)"\s+label_id: (\d+)', listing)}
    spans: dict[str, dict[str, set[tuple[float, float, str]]]] = defaultdict(lambda: defaultdict(set))
    for name in ("train", "val"):
        with (labels / f"ava_{name}_v2.2.csv").open(newline="") as handle:
            for film, second, _, _, _, _, action, _ in csv.reader(handle):
                if action in actions:
                    middle = float(second)
                    moment = (middle - _LABEL_REACH_SECONDS, middle + _LABEL_REACH_SECONDS, actions[action])
                    spans[name][film].add(moment)
    films = {path.stem: path for path in (raw_dir / "trainval").iterdir()}
    chosen = spans[split]
    labelled = [Source(films[film], film, "", tuple(sorted(chosen[film]))) for film in sorted(chosen) if film in films]
    if split != "train":
        return labelled
    named = {film for split_spans in spans.values() for film in split_spans}
    return labelled + [Source(films[film], film, "", ()) for film in sorted(films) if film not in named]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "ava").parse_args()
    if args.raw_dir is None:
        args.raw_dir = data_root() / "ava-raw"
        fetch(args.raw_dir)
    sys.exit(repack(collect(args.raw_dir), "AVA", args, args.raw_dir, collect(args.raw_dir, "val")))
