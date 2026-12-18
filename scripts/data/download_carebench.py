"""Idempotent downloader for CaReBench (1,000 videos with detailed human captions, ~4 GB) — pulls AND repacks.

Modality: video. CaReBench is a fine-grained captioning and retrieval benchmark: each video carries one
detailed human caption plus manually separated spatial and temporal captions, its activity category,
the events in order and the objects present.

The `MCG-NJU/CaReBench` snapshot ships `videos/videos.zip` and `json/metadata.json`
(`{"video", "category", "subcategory", "caption", "spatial_caption", "temporal_caption", "events",
"objects"}`). Each video is remuxed by `repack_video_clips`, whole under 20 s and cut into ~10 s clips
otherwise; the three captions describe every clip, and the subcategory, events and objects ground it.

CLI usage:
    uv run scripts/data/download_carebench.py
    uv run scripts/data/download_carebench.py --raw-dir /path/to/carebench --out-dir /custom/path

File: scripts/data/download_carebench.py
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

import json
import sys
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "MCG-NJU/CaReBench"


def collect(raw_dir: Path) -> list[Source]:
    """Join each video's three captions and its labels to the extracted MP4."""
    videos = {path.name: path for path in extract_archives(raw_dir).rglob("*.mp4")}
    sources = []
    for entry in json.loads((raw_dir / "json" / "metadata.json").read_text()):
        path = videos.get(entry["video"])
        if path is None:
            continue
        captions = whole([entry["caption"], entry["spatial_caption"], entry["temporal_caption"]])
        labels = whole([entry["subcategory"].replace("_", " "), *entry["events"], *entry["objects"]])
        sources.append(Source(path, path.stem, entry["category"], captions, labels))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "carebench").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "CaReBench", collect))
