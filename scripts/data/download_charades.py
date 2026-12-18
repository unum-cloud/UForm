"""Idempotent downloader for Charades (9,848 indoor home videos, ~16 GB at 480p) — pulls AND repacks.

Modality: video. Charades films scripted everyday indoor activity: each video has crowd-written
descriptions, a scene, the objects used and 157 action classes localized in time.

The `linxxx3/Charades_v1_480` snapshot ships only `Charades/Charades_v1_480.zip`; the annotations come
from AI2's `Charades.zip` (`Charades_v1_{train,test}.csv` with `id, scene, objects, descriptions,
actions, ...`, and `Charades_v1_classes.txt`), where `actions` reads `c092 11.90 21.20;c147 0.00 12.60`.
Each video is cut by `repack_video_clips` into ~10 s keyframe-aligned clips, all captioned by the
video's descriptions and grounded by the actions whose span overlaps the clip, its scene and objects.
The test split is held out and shipped apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_charades.py
    uv run scripts/data/download_charades.py --raw-dir /path/to/charades --annotations-dir /path/to/Charades

File: scripts/data/download_charades.py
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

import csv
import math
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

from acquire_shared import data_root
from repack_video_clips import Source, extract_archives, parser, repack_dataset

_PRIMARY_REPO_ID = "linxxx3/Charades_v1_480"
_ANNOTATIONS_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip"
_SPLITS = ("Charades_v1_train.csv",)
_HELD_OUT = ("Charades_v1_test.csv",)


def fetch_annotations(annotations_dir: Path) -> None:
    """Download and unpack AI2's annotation zip unless its training table is already there."""
    if (annotations_dir / _SPLITS[0]).exists():
        return
    annotations_dir.mkdir(parents=True, exist_ok=True)
    archive = annotations_dir / "Charades.zip"
    urllib.request.urlretrieve(_ANNOTATIONS_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if not member.is_dir():
                (annotations_dir / Path(member.filename).name).write_bytes(bundle.read(member))


def collect(raw_dir: Path, annotations_dir: Path, splits: tuple[str, ...] = _SPLITS) -> list[Source]:
    """Join the splits' descriptions and timed actions to the extracted videos."""
    classes = {}
    for line in (annotations_dir / "Charades_v1_classes.txt").read_text().splitlines():
        if found := re.fullmatch(r"(c\d{3}) (.+)", line.strip()):
            classes[found.group(1)] = found.group(2)
    videos = {path.stem: path for path in extract_archives(raw_dir).rglob("*.mp4")}
    sources = []
    for split in splits:
        with (annotations_dir / split).open(newline="") as handle:
            for row in csv.DictReader(handle):
                path = videos.get(row["id"])
                if path is None:
                    continue
                captions = tuple(
                    (0.0, math.inf, text.strip()) for text in row["descriptions"].split(";") if text.strip()
                )
                actions = re.findall(r"(c\d{3}) ([\d.]+) ([\d.]+)", row["actions"])
                grounding = tuple((float(start), float(end), classes.get(code, code)) for code, start, end in actions)
                context = [row["scene"], *(name for name in row["objects"].split(";") if name)]
                grounding += tuple((0.0, math.inf, label) for label in context if label)
                sources.append(Source(path, row["id"], row["scene"], captions, grounding))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    arguments = parser(summary, "charades")
    arguments.add_argument(
        "--annotations-dir",
        type=Path,
        default=data_root() / "charades-annotations",
        help="Where AI2's Charades.zip is unpacked (default: download it into $UFORM_DATA_ROOT/charades-annotations).",
    )
    args = arguments.parse_args()
    fetch_annotations(args.annotations_dir)
    sys.exit(
        repack_dataset(
            args,
            _PRIMARY_REPO_ID,
            "Charades",
            lambda raw_dir: collect(raw_dir, args.annotations_dir),
            held_out=lambda raw_dir: collect(raw_dir, args.annotations_dir, _HELD_OUT),
        )
    )
