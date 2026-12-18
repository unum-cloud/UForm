"""Idempotent downloader for PE-Video (PVD extended: 95K short motion-centred videos, ~146 GB) — pulls AND repacks.

Modality: video. The Perception Encoder Video Dataset gathers motion-centred stock videos of about 17 s
across hand actions, objects, sports, animals and scenery, each with a one-sentence description and
a keyword list.

The `facebook/PE-Video` snapshot ships `extended/NNNNNN.tar` shards of `<id>.mp4` beside `<id>.json`
(`description`, comma-separated `keywords`, frame rate, motion statistics). Shards are unpacked into
scratch a batch at a time and their videos cut by `repack_video_clips` into ~10 s keyframe-aligned
clips captioned with the description and grounded by the keywords; each batch retires its tar shards.
The release has no split, so every video is packed.

CLI usage:
    uv run scripts/data/download_pe_video.py
    uv run scripts/data/download_pe_video.py --raw-dir /path/to/pe-video --out-dir /custom/path

File: scripts/data/download_pe_video.py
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
import shutil
import sys
import tarfile
from pathlib import Path

from huggingface_hub import snapshot_download
from repack_video_clips import BATCH_BYTES, Source, parser, repack, whole

_PRIMARY_REPO_ID = "facebook/PE-Video"


def _unpack(archive: Path, into: Path) -> list[Source]:
    """Unpack one tar shard into scratch and list its videos with their description and keywords."""
    with tarfile.open(archive) as bundle:
        bundle.extractall(into, filter="data")
    sources = []
    for path in sorted(into.glob("*.mp4")):
        metadata = json.loads(path.with_suffix(".json").read_text())
        description, keywords = (metadata.get(field) for field in ("description", "keywords"))
        description, keywords = (text if isinstance(text, str) else "" for text in (description, keywords))
        labels = [word.strip() for word in keywords.split(",") if word.strip()]
        sources.append(Source(path, path.stem, "", whole([description]), whole(labels), archive))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "pe-video").parse_args()
    raw_dir = args.raw_dir or Path(
        snapshot_download(repo_id=_PRIMARY_REPO_ID, repo_type="dataset", allow_patterns=["extended/*"], max_workers=8)
    )
    groups: list[list[Path]] = []
    size = BATCH_BYTES
    for archive in sorted((raw_dir / "extended").glob("*.tar")):
        if size + archive.stat().st_size > BATCH_BYTES:
            groups.append([])
            size = 0
        groups[-1].append(archive)
        size += archive.stat().st_size
    status = 0
    for group in groups:
        sources = [source for archive in group for source in _unpack(archive, args.scratch_dir / archive.stem)]
        status = repack(sources, "PE-Video", args, raw_dir)
        for archive in group:
            shutil.rmtree(args.scratch_dir / archive.stem, ignore_errors=True)
        if status:
            break
    sys.exit(status)
