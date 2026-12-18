"""Idempotent downloader for MSR-VTT as clip shards (10,000 YouTube clips, 20 captions each, ~2 GB) — pulls AND repacks.

Modality: video. `download_msrvtt.py` packs the 9K training videos whole into one `train_9k.parquet`
for the smoke run; this listing cuts all 10,000 videos into the clip-shard layout the other Video sets
share, so the whole release fits one mixture glob.

The `friedrichor/MSR-VTT` snapshot ships `MSRVTT_Videos.zip` (`video/video<N>.mp4`), and
`raw_data/MSRVTT_data.json` lists every video with its category index and its 20 sentences, while
`raw_data/category.txt` names the 20 categories. Each video is remuxed by `repack_video_clips`, whole
under 20 s and cut into ~10 s clips otherwise, with its sentences as captions and its category name as
grounding. The 1K-A test videos are packed too; EmbedEval scores against its own copy.

CLI usage:
    uv run scripts/data/download_msrvtt_clips.py
    uv run scripts/data/download_msrvtt_clips.py --raw-dir /path/to/msr-vtt --out-dir /custom/path

File: scripts/data/download_msrvtt_clips.py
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
import re
import sys
from collections import defaultdict
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "friedrichor/MSR-VTT"


def collect(raw_dir: Path) -> list[Source]:
    """Join every video's 20 sentences and category name to its extracted MP4."""
    videos = {path.stem: path for path in extract_archives(raw_dir).rglob("*.mp4")}
    names = {}
    for line in (raw_dir / "raw_data" / "category.txt").read_text().splitlines():
        if found := re.fullmatch(r"(.+)\t(\d+)", line.strip()):
            names[int(found.group(2))] = found.group(1)
    index = json.loads((raw_dir / "raw_data" / "MSRVTT_data.json").read_text())
    sentences = defaultdict(list)
    for sentence in index["sentences"]:
        sentences[sentence["video_id"]].append(sentence["caption"])
    sources = []
    for video in index["videos"]:
        path = videos.get(video["video_id"])
        if path is not None:
            category = names.get(video["category"], "")
            sources.append(
                Source(path, video["video_id"], category, whole(sentences[video["video_id"]]), whole([category]))
            )
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "msr-vtt").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "MSR-VTT", collect))
