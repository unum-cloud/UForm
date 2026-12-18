"""Idempotent downloader for BodyCam-VQA (359 one-minute body-worn camera videos, ~5 GB) — pulls AND repacks.

Modality: video. BWC-VideoText-359 is police body-camera footage released by Chicago's Civilian
Office of Police Accountability: occlusion, rapid motion, night lighting and loud ambient audio, a
viewpoint no web-video corpus covers.

The `BodyCam-VQA/BWC-VideoText-359` snapshot ships `train_videos.zip` (`video<N>.mp4`) and
`train_transcripts.zip` (`Video<N>Transcript_timestamped.txt`, WhisperX utterances as
`[HH:MM:SS.mmm --> HH:MM:SS.mmm] [speaker]` followed by the text). Each video is cut by
`repack_video_clips` into ~10 s keyframe-aligned clips, each captioned with the utterances its span
overlaps, the same ASR-as-caption pairing HowTo100M uses; utterances under 30% distinct words are
WhisperX repetition loops and are dropped. The human-annotated evaluation split is held out and packed apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_bodycam_vqa.py
    uv run scripts/data/download_bodycam_vqa.py --raw-dir /path/to/bodycam-vqa --out-dir /custom/path

File: scripts/data/download_bodycam_vqa.py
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

import re
import sys
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset

_PRIMARY_REPO_ID = "BodyCam-VQA/BWC-VideoText-359"
_UTTERANCE = re.compile(r"\[(\d+):(\d+):([\d.]+) --> (\d+):(\d+):([\d.]+)\][^\n]*\n(.+?)(?:\n\s*\n|\Z)", re.DOTALL)
_MIN_DISTINCT_WORDS = 0.3


def _seconds(hours: str, minutes: str, seconds: str) -> float:
    """Seconds from a transcript timestamp's fields."""
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _utterances(transcript: Path) -> tuple[tuple[float, float, str], ...]:
    """The transcript's `(start, end, text)` utterances, without repetition loops."""
    spans = []
    for match in _UTTERANCE.finditer(transcript.read_text(errors="replace")):
        start_hours, start_minutes, start_seconds, end_hours, end_minutes, end_seconds, text = match.groups()
        words = text.lower().split()
        if words and len(set(words)) >= _MIN_DISTINCT_WORDS * len(words):
            begin = _seconds(start_hours, start_minutes, start_seconds)
            spans.append((begin, _seconds(end_hours, end_minutes, end_seconds), " ".join(text.split())))
    return tuple(spans)


def collect(raw_dir: Path, split: str = "train") -> list[Source]:
    """Join each video of a split to its timestamped transcript."""
    extracted = extract_archives(raw_dir)
    transcripts = {
        path.name.lower().removesuffix("transcript_timestamped.txt"): path
        for path in (extracted / f"{split}_transcripts").glob("*.txt")
    }
    return [
        Source(path, path.stem, "", _utterances(transcripts[path.stem.lower()]))
        for path in sorted((extracted / f"{split}_videos").glob("*.mp4"))
        if path.stem.lower() in transcripts
    ]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "bodycam-vqa").parse_args()
    sys.exit(
        repack_dataset(
            args, _PRIMARY_REPO_ID, "BodyCam-VQA", collect, held_out=lambda raw_dir: collect(raw_dir, "eval")
        )
    )
