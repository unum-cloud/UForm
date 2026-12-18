"""Idempotent downloader for HMDB-51 as clip shards (6,766 clips over 51 actions, ~2 GB) — pulls AND repacks.

Modality: video. `download_hmdb51.py` stages the `jxie/hmdb51` parquet as a smoke target; this listing
cuts the original AVI release into the clip-shard layout the other Video sets share.

The `CVML-TueAI/HMDB51` snapshot ships the original `hmdb51_org/<action>/<name>.avi` files beside
`web-dataset/*.tar` and `data/*.parquet` copies that repeat them. HMDB-51 has no descriptions, so every
clip lands uncaptioned, grounded by its action and by the meta tags each file name ends with: visible
body part, camera motion, number of people, viewpoint and quality.

CLI usage:
    uv run scripts/data/download_hmdb51_clips.py
    uv run scripts/data/download_hmdb51_clips.py --raw-dir /path/to/hmdb51 --out-dir /custom/path

File: scripts/data/download_hmdb51_clips.py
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
import sys
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "CVML-TueAI/HMDB51"
_TAGS = re.compile(
    r"_(?P<body>[fulh])_(?P<motion>cm|nm)_(?P<people>np\d+)_(?P<view>fr|ba|le|ri)_(?P<quality>bad|med|goo)_\d+$"
)
_MEANINGS = {
    "f": "full body visible",
    "u": "upper body visible",
    "l": "lower body visible",
    "h": "only the head visible",
    "cm": "moving camera",
    "nm": "static camera",
    "np1": "one person",
    "np2": "two people",
    "fr": "front view",
    "ba": "back view",
    "le": "left side view",
    "ri": "right side view",
    "bad": "low video quality",
    "med": "medium video quality",
    "goo": "good video quality",
}


def collect(raw_dir: Path) -> list[Source]:
    """List the original AVI files with their action and decoded file-name tags as grounding."""
    sources = []
    for path in sorted((raw_dir / "hmdb51_org").glob("*/*.avi")):
        action = path.parent.name
        tags = _TAGS.search(path.stem)
        labels = (
            [
                action.replace("_", " "),
                *(_MEANINGS.get(value, "three or more people") for value in tags.groupdict().values()),
            ]
            if tags
            else [action.replace("_", " ")]
        )
        sources.append(Source(path, path.stem, action, (), whole(labels)))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "hmdb51").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "HMDB-51", collect, ["hmdb51_org/*"]))
