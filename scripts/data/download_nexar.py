"""Idempotent downloader for Nexar Collision Prediction (1,500 forty-second dashcam videos, ~31 GB) — pulls AND repacks.

Modality: video. Nexar's training set pairs 750 dashcam videos that end in a collision or near miss
with 750 of uneventful driving, each tagged with its light, weather and road scene.

The `akhil0790/nexar_collision_prediction` snapshot ships `train/{positive,negative}/<N>.mp4` with a
`metadata.csv` per folder (`file_name, time_of_event, time_of_alert, light_conditions, weather,
scene`). Each video is cut by `repack_video_clips` into ~10 s keyframe-aligned clips: a negative video
is captioned throughout as normal driving, a positive one only on the clips overlapping the span from
the first alert to the event, so the uneventful lead-up and the aftermath are dropped rather than
mislabelled as captions; they go to the uncaptioned shards, grounded like every clip by the folder's
label over the event span and by its scene, weather and light. The test sets are held out and packed apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_nexar.py
    uv run scripts/data/download_nexar.py --raw-dir /path/to/nexar --out-dir /custom/path

File: scripts/data/download_nexar.py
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
import math
import sys
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "akhil0790/nexar_collision_prediction"
_EVENTS = {"positive": "dashcam video of a collision or near miss", "negative": "dashcam video of normal driving"}


def collect(raw_dir: Path, splits: tuple[str, ...] = ("train",)) -> list[Source]:
    """List the videos of the splits with their event span and driving conditions as captions."""
    sources = []
    for split, (folder, event) in ((split, item) for split in splits for item in _EVENTS.items()):
        with (raw_dir / split / folder / "metadata.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                path = raw_dir / split / folder / row["file_name"]
                if not path.exists():
                    continue
                begin, end = (
                    (float(row["time_of_alert"]), float(row["time_of_event"]))
                    if row["time_of_event"]
                    else (0.0, math.inf)
                )
                conditions = f"{row['scene']} road, {row['weather']} weather, {row['light_conditions']} light".lower()
                spans = ((begin, end, event), (begin, end, conditions))
                readings = [f"{row['scene']} road", f"{row['weather']} weather", f"{row['light_conditions']} light"]
                labels = ((begin, end, folder), *whole([label.lower() for label in readings]))
                sources.append(Source(path, path.stem, folder, spans, labels))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "nexar").parse_args()
    held_out = ("test-public", "test-private")
    sys.exit(
        repack_dataset(
            args, _PRIMARY_REPO_ID, "Nexar", collect, ["train/*"], lambda raw_dir: collect(raw_dir, held_out)
        )
    )
