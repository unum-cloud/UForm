"""Idempotent downloader for Real Life Violence Situations (2,000 short street clips, ~2 GB) — pulls AND repacks.

Modality: video. Half of the clips are real fights and assaults from street and CCTV footage, half
are everyday activity such as sports, eating and walking, balancing the other violence sets.

The `34data/real-life-violence` snapshot ships four zips of `Violence/V_<N>.mp4` and
`NonViolence/NV_<N>.mp4`, a few of them AVI. `repack_video_clips` remuxes each to MP4, cutting the few
over 20 s, captioned with its class in the words `download_xd_violence.py` uses and grounded by its class
folder name. The release has no split, so every clip is packed.

CLI usage:
    uv run scripts/data/download_real_life_violence.py
    uv run scripts/data/download_real_life_violence.py --raw-dir /path/to/real-life-violence

File: scripts/data/download_real_life_violence.py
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

import sys
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "34data/real-life-violence"
_LABELS = {"Violence": "fighting", "NonViolence": "non-violent scene"}


def collect(raw_dir: Path) -> list[Source]:
    """List every clip with its class folder as the caption."""
    return [
        Source(path, path.stem, path.parent.name, whole([_LABELS[path.parent.name]]), whole([path.parent.name]))
        for path in sorted(extract_archives(raw_dir).rglob("*"))
        if path.parent.name in _LABELS and path.suffix in (".mp4", ".avi")
    ]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "real-life-violence").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "Real Life Violence", collect))
