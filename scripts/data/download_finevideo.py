"""Streaming downloader for FineVideo (~43,000 YouTube videos in 1,357 Parquet files, 673 GB) — pulls AND repacks.

Modality: video. FineVideo rows hold one whole video in `mp4` and its annotation in `json`: scenes with
timed activities, props and narrative beats, a video-level description, and parent and fine content
categories. The release is too large to stage at once, so a few Parquet files at a time are downloaded
into `--raw-dir`, each row's video is written into `--scratch-dir` as a member of its Parquet file, and
`repack_video_clips` cuts them into ~10 s keyframe-aligned clips; the batch retires the Parquet files.

Each clip is captioned by the activities and scenes whose span overlaps it, a scene by its title and
first narrative beat, and by the video's description; it is grounded by the overlapping props and the
video's two categories. Speech transcripts, question-answer pairs and YouTube statistics are left out.
FineVideo has no test split, so nothing is held out. A rerun skips the Parquet files a ledger holds.

CLI usage:
    uv run scripts/data/download_finevideo.py --parquet-shards 2
    uv run scripts/data/download_finevideo.py --raw-dir /path/to/raw --bucket s3://my-bucket

File: scripts/data/download_finevideo.py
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
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from acquire_shared import data_root
from repack_video_clips import Source, Spans, parser, repack, whole

_RELEASE = "s3://uform-data-eu-north-1/finevideo/data"
_MIN_FREE_BYTES = 60 * 10**9
"""The free space a group leaves after its Parquet files, videos and shards, about thrice the download."""


def _seconds(stamp: str | None) -> float | None:
    """Seconds from a `HH:MM:SS.mmm` or `MM:SS.mmm` timestamp, or None when it does not parse."""
    found = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d*)?)", (stamp or "").strip())
    if found is None:
        return None
    hours, minutes, seconds = found.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds)


def _span(timestamps: dict | None, text: str | None) -> Spans:
    """One `(start, end, text)` span, or none when the text is empty or the times do not parse or are reversed."""
    timestamps, text = timestamps or {}, (text or "").strip()
    start, end = _seconds(timestamps.get("start_timestamp")), _seconds(timestamps.get("end_timestamp"))
    return ((start, end, text),) if text and start is not None and end is not None and end > start else ()


def annotate(record: dict) -> tuple[Spans, Spans]:
    """The caption spans and grounding spans of one video's `json` record."""
    metadata = record.get("content_metadata") or {}
    captions, grounding = whole([(metadata.get("description") or "").strip()]), ()
    for scene in metadata.get("scenes") or []:
        for activity in scene.get("activities") or []:
            captions += _span(activity.get("timestamp"), activity.get("description"))
        beats = [beat.get("description") or "" for beat in scene.get("narrativeProgression") or []]
        title = (scene.get("title") or "").strip().rstrip(".")
        summary = ". ".join(text for text in (title, beats[0].strip() if beats else "") if text)
        captions += _span(scene.get("timestamps"), summary)
        for prop in scene.get("props") or []:
            grounding += _span(prop.get("timestamp"), prop.get("name"))
    categories = [record.get(name) or "" for name in ("content_parent_category", "content_fine_category")]
    grounding += whole([category.strip() for category in categories])
    return tuple(dict.fromkeys(captions)), tuple(dict.fromkeys(grounding))


def unpack(archive: Path, scratch_dir: Path) -> list[Source]:
    """Write each row's video of one Parquet file into scratch, listed as a member of that file."""
    into = scratch_dir / archive.stem
    into.mkdir(parents=True, exist_ok=True)
    sources = []
    for rows in pq.ParquetFile(archive).iter_batches(batch_size=1, columns=["mp4", "json"]):
        for row in rows.to_pylist():
            record = row["json"] or {}
            video_id = Path(record.get("original_video_filename") or "").stem
            if not video_id or not row["mp4"]:
                continue
            path = into / f"{video_id}.mp4"
            path.write_bytes(row["mp4"])
            captions, grounding = annotate(record)
            category = (record.get("content_parent_category") or "").strip()
            sources.append(Source(path, video_id, category, captions, grounding, archive))
    return sources


def release(url: str) -> list[tuple[str, int]]:
    """The `(name, bytes)` of every `train-*.parquet` file under an S3 prefix, in order."""
    bucket, _, prefix = url.removeprefix("s3://").partition("/")
    listing = ["aws", "s3api", "list-objects-v2", "--bucket", bucket, "--prefix", f"{prefix}/"]
    listing += ["--query", "Contents[].[Key, Size]", "--output", "json"]
    objects = json.loads(subprocess.run(listing, capture_output=True, text=True, check=True).stdout)
    return sorted(
        (Path(key).name, size) for key, size in objects if re.fullmatch(r"train-\d+-of-\d+\.parquet", Path(key).name)
    )


def main() -> int:
    """Download, cut and ship the release group by group, until done, out of disk, or past `--parquet-shards`."""
    summary, _, _ = __doc__.partition("\n")
    arguments = parser(summary, "finevideo-clips")
    arguments.add_argument("--release", default=_RELEASE, help="The S3 prefix holding the Parquet files.")
    arguments.add_argument("--parquet-shards", type=int, default=None, help="Take only the first N Parquet files.")
    arguments.add_argument("--group", type=int, default=16, help="Parquet files downloaded and cut per batch.")
    args = arguments.parse_args()
    args.raw_dir = args.raw_dir or data_root() / ".raw" / "finevideo-clips"
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for ledger in args.ledger_dir.glob("batch-*.json"):
        done |= set(json.loads(ledger.read_text())["sources"])
    todo = [
        (name, size)
        for name, size in release(args.release)[: args.parquet_shards]
        if str(args.raw_dir / name) not in done
    ]
    print(f"[finevideo] {len(todo)} Parquet files to go, {len(done)} done", flush=True)
    for first in range(0, len(todo), args.group):
        group = todo[first : first + args.group]
        staged = 3 * sum(size for _, size in group)
        free = shutil.disk_usage(args.raw_dir).free
        if free - staged < _MIN_FREE_BYTES:
            print(f"[finevideo] stopped: {free / 1e9:.1f} GB free cannot stage {staged / 1e9:.1f} GB", flush=True)
            return 1
        archives = [args.raw_dir / name for name, _ in group]
        for archive in archives:
            if not archive.exists():
                pull = ["aws", "s3", "cp", f"{args.release}/{archive.name}", str(archive), "--only-show-errors"]
                subprocess.run(pull, check=True)
        sources = [source for archive in archives for source in unpack(archive, args.scratch_dir)]
        if status := repack(sources, "finevideo", args, args.raw_dir):
            return status
        for archive in archives:
            if (args.scratch_dir / archive.stem).is_dir() and not any((args.scratch_dir / archive.stem).iterdir()):
                (args.scratch_dir / archive.stem).rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(main())
