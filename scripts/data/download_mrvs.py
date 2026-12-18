"""Idempotent downloader for MRVS (20 long public-safety videos, 170 timed events, ~39 GB) — pulls AND repacks.

Modality: video. MRVS (CHI 2026) films staged and real public-safety incidents from ground robots,
such as bag snatching, falls, fights and theft from cars, annotated with event spans in long recordings.

The `Puqi7/MRVS_anomaly_long_video_dataset` snapshot ships the 1080p recordings at its root and
`event_annotations.csv` (`Event, Video File, Start Time, End Time` as `MM:SS`). Each recording is cut by
`repack_video_clips` into ~10 s keyframe-aligned clips captioned with the events their span overlaps;
events without a range and clips no event covers are dropped. The release has no split.

CLI usage:
    uv run scripts/data/download_mrvs.py
    uv run scripts/data/download_mrvs.py --raw-dir /path/to/mrvs --out-dir /custom/path

File: scripts/data/download_mrvs.py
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
import sys
from collections import defaultdict
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset

_PRIMARY_REPO_ID = "Puqi7/MRVS_anomaly_long_video_dataset"


def _seconds(clock: str) -> float:
    """Seconds from an `[HH:]MM:SS` clock reading."""
    total = 0.0
    for field in clock.split(":"):
        total = total * 60 + float(field)
    return total


def collect(raw_dir: Path) -> list[Source]:
    """Join every recording to its timed event descriptions."""
    spans: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    annotations = next(raw_dir.rglob("event_annotations.csv"))
    with annotations.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["Start Time"] and row["End Time"] and row["Event"]:
                event = (_seconds(row["Start Time"]), _seconds(row["End Time"]), row["Event"].strip())
                spans[row["Video File"].strip()].append(event)
    return [
        Source(raw_dir / name, Path(name).stem, "", tuple(events))
        for name, events in sorted(spans.items())
        if (raw_dir / name).exists()
    ]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "mrvs").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "MRVS", collect))
