"""Idempotent downloader for MEVID's source videos (289 five-minute 1080p surveillance recordings, ~48 GB) — pulls AND repacks.

Modality: video. MEVID is the person re-identification extension of MEVA: 289 recordings from the
admin, bus, hospital and school cameras of the same Muscatatuck facility, filmed in May 2018.

The public `mevadata-public-01` bucket ships them under `drop-5-mevid/` as
`<date>.<start>.<end>.<site>.<camera>.r13.avi` (H.264 in AVI). The identity tracklets come as cropped
person images in a separate annotation release, not as spans of these recordings, so every clip lands
uncaptioned, grounded by the site and camera its file name carries.

CLI usage:
    uv run scripts/data/download_mevid.py
    uv run scripts/data/download_mevid.py --raw-dir /path/to/mevid --out-dir /custom/path

File: scripts/data/download_mevid.py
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

import re
import subprocess
import sys
from pathlib import Path

from acquire_shared import data_root
from repack_video_clips import Source, parser, repack, whole

_BUCKET_PREFIX = "s3://mevadata-public-01/drop-5-mevid/"
_NAME = re.compile(r"\d{4}-\d{2}-\d{2}\.[\d-]+\.[\d-]+\.(?P<site>[a-z]+)\.(?P<camera>G\d+)")


def collect(raw_dir: Path) -> list[Source]:
    """List the recordings, grounded by the site and camera in each file name."""
    sources = []
    for path in sorted(raw_dir.rglob("*.avi")):
        found = _NAME.match(path.name)
        labels = [f"{found['site']} site", f"camera {found['camera']}"] if found else []
        sources.append(
            Source(path, path.name.removesuffix(".r13.avi"), found["site"] if found else "", (), whole(labels))
        )
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "mevid").parse_args()
    if args.raw_dir is None:
        args.raw_dir = data_root() / "mevid-raw"
        subprocess.run(["aws", "s3", "sync", _BUCKET_PREFIX, str(args.raw_dir), "--no-sign-request"], check=True)
    sys.exit(repack(collect(args.raw_dir), "MEVID", args, args.raw_dir))
