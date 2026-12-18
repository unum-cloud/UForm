"""Idempotent downloader for VideoDetailCaption (500 ActivityNet videos with detailed descriptions, ~11 GB) — pulls AND repacks.

Modality: video. VideoDetailCaption is the detailed-description benchmark of the Video-ChatGPT suite:
one long human-checked paragraph per video naming the subjects, their actions and the background.

The `lmms-lab/VideoDetailCaption` snapshot ships `videos.zip` (`Test_Videos/<name>.{mp4,mkv}`) and
`data/test-*.parquet` (`video_name, question, answer`), whose answer is the description. Each video is
cut by `repack_video_clips` into ~10 s keyframe-aligned clips, every one captioned by its video's
description; the one video without a row lands uncaptioned.

CLI usage:
    uv run scripts/data/download_video_detail_caption.py
    uv run scripts/data/download_video_detail_caption.py --raw-dir /path/to/snapshot --out-dir /custom/path

File: scripts/data/download_video_detail_caption.py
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

import sys
from pathlib import Path

import pyarrow.parquet as pq
from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "lmms-lab/VideoDetailCaption"


def collect(raw_dir: Path) -> list[Source]:
    """Join each description to its extracted video by file stem."""
    descriptions = {}
    for shard in sorted((raw_dir / "data").glob("*.parquet")):
        for row in pq.read_table(shard, columns=["video_name", "answer"]).to_pylist():
            descriptions[row["video_name"]] = row["answer"]
    videos = [path for path in extract_archives(raw_dir).rglob("*") if path.suffix in (".mp4", ".mkv")]
    return [Source(path, path.stem, "", whole([descriptions.get(path.stem, "")])) for path in sorted(videos)]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "video-detail-caption").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "VideoDetailCaption", collect))
