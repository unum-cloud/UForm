"""Idempotent downloader for MEVA (3,956 five-minute 1080p surveillance recordings, ~476 GB) — pulls AND repacks.

Modality: video. MEVA (Multiview Extended Video with Activities) films scripted and spontaneous
activity across the admin, bus, hospital and school cameras of the Muscatatuck facility, annotated
with 37 ActEV activities such as `person_opens_facility_door` or `vehicle_turns_left`.

The public `mevadata-public-01` bucket ships the videos under `drops-123-r13/<date>/<hour>/` as
`<date>.<start>.<end>.<site>.<camera>.r13.avi` (H.264 in AVI, 30 fps). The activities live in Kitware's
`meva-data-repo` on GitLab as KPF `<clip>.activities.yml` files, one Python-literal record per line
with the activity name and its frame span. MEVA has no descriptions, so every clip lands uncaptioned,
grounded by the activities whose span overlaps it, plus the site and camera from the file name.

CLI usage:
    uv run scripts/data/download_meva.py
    uv run scripts/data/download_meva.py --raw-dir /path/to/meva --annotations-dir /path/to/meva-data-repo

File: scripts/data/download_meva.py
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

import ast
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from acquire_shared import data_root
from repack_video_clips import Source, parser, repack

_BUCKET_PREFIX = "s3://mevadata-public-01/drops-123-r13/"
_ANNOTATIONS_REPOSITORY = "https://gitlab.kitware.com/meva/meva-data-repo.git"
_FRAMES_PER_SECOND = 30.0
_NAME = re.compile(r"\d{4}-\d{2}-\d{2}\.[\d-]+\.[\d-]+\.(?P<site>[a-z]+)\.(?P<camera>G\d+)")


def activities(annotations_dir: Path) -> dict[str, set[tuple[float, float, str]]]:
    """Every annotated clip's `(start, end, activity)` spans in seconds, keyed by clip name."""
    spans: dict[str, set[tuple[float, float, str]]] = defaultdict(set)
    for path in annotations_dir.rglob("*.activities.yml"):
        clip = path.name.removesuffix(".activities.yml")
        for line in path.read_text().splitlines():
            if not line.startswith("- {'act'"):
                continue
            record = ast.literal_eval(line.removeprefix("- "))["act"]
            for name in record.get("act2", {}):
                for span in record.get("timespan", []):
                    first, last = span["tsr0"]
                    spans[clip].add((first / _FRAMES_PER_SECOND, last / _FRAMES_PER_SECOND, name.replace("_", " ")))
    return spans


def collect(raw_dir: Path, annotations_dir: Path) -> list[Source]:
    """List the recordings with their overlapping activities, site and camera as grounding."""
    annotated = activities(annotations_dir)
    sources = []
    for path in sorted(raw_dir.rglob("*.avi")):
        clip = path.name.removesuffix(".r13.avi")
        found = _NAME.match(path.name)
        place = (
            ((0.0, math.inf, f"{found['site']} site"), (0.0, math.inf, f"camera {found['camera']}")) if found else ()
        )
        grounding = (*place, *sorted(annotated.get(clip, ())))
        sources.append(Source(path, clip, found["site"] if found else "", (), grounding))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    arguments = parser(summary, "meva")
    arguments.add_argument(
        "--annotations-dir",
        type=Path,
        default=data_root() / "meva-annotations",
        help="A copy of meva-data-repo (default: clone it into $UFORM_DATA_ROOT/meva-annotations).",
    )
    args = arguments.parse_args()
    if args.raw_dir is None:
        args.raw_dir = data_root() / "meva-raw"
        subprocess.run(["aws", "s3", "sync", _BUCKET_PREFIX, str(args.raw_dir), "--no-sign-request"], check=True)
    if not args.annotations_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", _ANNOTATIONS_REPOSITORY, str(args.annotations_dir)], check=True)
    sys.exit(repack(collect(args.raw_dir, args.annotations_dir), "MEVA", args, args.raw_dir))
