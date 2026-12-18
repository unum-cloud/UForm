"""Idempotent downloader for XD-Violence (4,750 movie and web videos, 217 hours, ~120 GB) — pulls AND repacks.

Modality: video. XD-Violence is the largest weakly-labelled violence corpus: film scenes, sports,
news and web footage, each tagged with up to three of six violence classes or as non-violent.

The `jherng/xd-violence` snapshot ships every video as MP4 under `data/video/<range>/`, its labels
in the filename (`<title>__#<from>_<to>_label_B2-G-0.mp4`; `A` non-violent, `B1` fighting, `B2`
shooting, `B4` riot, `B5` abuse, `B6` car accident, `G` explosion, `0` padding). Each video is cut by
`repack_video_clips` into ~10 s keyframe-aligned clips captioned with its class names and grounded by
the same classes in EmbedEval's prompt phrases, so the labels stay video-level: a violent video's calm
clips carry its violent labels too. The few 10-bit videos are transcoded to 8-bit H.264 first. The training ranges are
packed and `test_videos/` is held out for evaluation, packed apart with `--held-out`; the C3D and I3D feature arrays are not pulled.

CLI usage:
    uv run scripts/data/download_xd_violence.py
    uv run scripts/data/download_xd_violence.py --raw-dir /path/to/xd-violence --out-dir /custom/path

File: scripts/data/download_xd_violence.py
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

import sys
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "jherng/xd-violence"
_LABELS = {
    "A": "non-violent scene",
    "B1": "fighting",
    "B2": "shooting",
    "B4": "riot",
    "B5": "abuse",
    "B6": "car accident",
    "G": "explosion",
}
_GROUNDING = {
    "A": "normal activity",
    "B1": "fighting",
    "B2": "shooting",
    "B4": "a riot",
    "B5": "abuse",
    "B6": "a car accident",
    "G": "an explosion",
}


def collect(raw_dir: Path, test: bool = False) -> list[Source]:
    """List the training or test videos with their filename labels as captions."""
    sources = []
    for path in sorted((raw_dir / "data" / "video").rglob("*.mp4")):
        if (path.parent.name == "test_videos") != test:
            continue
        _, _, codes = path.stem.rpartition("_label_")
        labels = [code for code in codes.split("-") if code in _LABELS]
        captions, grounding = whole([_LABELS[code] for code in labels]), whole([_GROUNDING[code] for code in labels])
        sources.append(Source(path, path.stem, "-".join(labels), captions, grounding))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "xd-violence").parse_args()
    patterns = ["data/video/*", "data/*.txt"]
    sys.exit(
        repack_dataset(args, _PRIMARY_REPO_ID, "XD-Violence", collect, patterns, lambda raw_dir: collect(raw_dir, True))
    )
