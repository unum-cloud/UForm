"""Idempotent downloader for TVPReid (6,559 pedestrian tracklets with descriptions, ~7 GB) — pulls AND repacks.

Modality: video. TVPReid (text-to-video person re-identification) describes each surveillance
tracklet of one person, their clothing, carried objects and ordered actions, over the PRID-2011,
iLIDS-VID and DukeMTMC-VideoReID cameras.

The `bassatbassat/TVPReid` snapshot ships `TVPReid-<subset>/videos/person<N>.mp4`, a
`captions/TVPReid-<subset>.json` of `{"person<N>.mp4": [descriptions]}` and `captions/<split>.csv`
lists of `video_id`. `repack_video_clips` remuxes each tracklet to MP4 with its descriptions, cutting
the few over 20 s; the train and validation splits are packed and the test split is held out and packed apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_tvpreid.py
    uv run scripts/data/download_tvpreid.py --raw-dir /path/to/tvpreid --out-dir /custom/path

File: scripts/data/download_tvpreid.py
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
import json
import sys
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "bassatbassat/TVPReid"
_SPLITS = ("train.csv", "val.csv")
_HELD_OUT = ("test.csv",)


def collect(raw_dir: Path, splits: tuple[str, ...] = _SPLITS) -> list[Source]:
    """Join each subset's tracklets of the given splits to their descriptions."""
    sources = []
    for subset in sorted(raw_dir.glob("TVPReid-*/")):
        _, _, camera = subset.name.partition("-")
        descriptions = json.loads((subset / "captions" / f"{subset.name}.json").read_text())
        for split in splits:
            with (subset / "captions" / split).open(newline="") as handle:
                for row in csv.DictReader(handle):
                    path = subset / "videos" / f"{row['video_id']}.mp4"
                    if path.exists() and path.name in descriptions:
                        sources.append(
                            Source(path, f"{camera}/{row['video_id']}", camera, whole(descriptions[path.name]))
                        )
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "tvpreid").parse_args()
    patterns = ["TVPReid-*/videos/*", "TVPReid-*/captions/*"]
    sys.exit(
        repack_dataset(
            args, _PRIMARY_REPO_ID, "TVPReid", collect, patterns, lambda raw_dir: collect(raw_dir, _HELD_OUT)
        )
    )
