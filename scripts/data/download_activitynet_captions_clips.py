"""Idempotent downloader for ActivityNet Captions as clip shards (14,950 videos, ~42 GB) — pulls AND repacks.

Modality: video. `download_activitynet_captions.py` fetches each video from YouTube; this listing cuts
the `friedrichor/ActivityNet_Captions` mirror, which ships the videos themselves, into the clip-shard
layout the other Video sets share.

The snapshot splits `ActivityNet_Videos.tar` into `.part-NNN` files (`Activity_Videos/v_<id>.{mp4,mkv,webm}`,
MPEG-4 Part 2 at 3 fps), and `raw_data/{train,val_1,val_2}.json` map `v_<id>` to `timestamps` and
`sentences`. Each video is cut by `repack_video_clips` into ~10 s keyframe-aligned clips, each captioned
by the sentences whose span overlaps it, and clips no sentence covers land uncaptioned. The videos of
the two validation annotations, the benchmark's test set, are held out and shipped apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_activitynet_captions_clips.py
    uv run scripts/data/download_activitynet_captions_clips.py --raw-dir /path/to/snapshot --out-dir /custom/path

File: scripts/data/download_activitynet_captions_clips.py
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

import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from repack_video_clips import Source, parser, repack_dataset

_PRIMARY_REPO_ID = "friedrichor/ActivityNet_Captions"
_SPLITS = ("train.json",)
_HELD_OUT = ("val_1.json", "val_2.json")


class _Concatenation(io.RawIOBase):
    """The byte stream of several files read one after another."""

    def __init__(self, paths: list[Path]) -> None:
        """Open the first of `paths`."""
        self.paths, self.handle = list(paths), None

    def readable(self) -> bool:
        """Always readable."""
        return True

    def readinto(self, buffer: memoryview) -> int:
        """Fill `buffer` from the current file, moving on at its end."""
        while True:
            if self.handle is None:
                if not self.paths:
                    return 0
                self.handle = self.paths.pop(0).open("rb")
            if read := self.handle.readinto(buffer):
                return read
            self.handle.close()
            self.handle = None


def extract_parts(raw_dir: Path) -> Path:
    """Stream the split tar into `raw_dir/extracted` unless it is already there."""
    into = raw_dir / "extracted"
    parts = sorted(raw_dir.glob("ActivityNet_Videos.tar.part-*"))
    if parts and not (into / "Activity_Videos").is_dir():
        with tarfile.open(fileobj=io.BufferedReader(_Concatenation(parts), 1 << 23), mode="r|") as bundle:
            bundle.extractall(into, filter="data")
    return into


def collect(raw_dir: Path, splits: tuple[str, ...] = _SPLITS) -> list[Source]:
    """Join the splits' time-stamped sentences to the extracted videos; the training pass also takes unannotated ones."""
    held_out = set()
    for split in _HELD_OUT:
        held_out |= json.loads((raw_dir / "raw_data" / split).read_text()).keys()
    spans = defaultdict(list)
    for split in splits:
        for name, entry in json.loads((raw_dir / "raw_data" / split).read_text()).items():
            for (start, end), sentence in zip(entry["timestamps"], entry["sentences"], strict=True):
                if sentence.strip():
                    spans[name].append((float(start), float(end), sentence.strip()))
    training = splits == _SPLITS
    videos = (extract_parts(raw_dir) / "Activity_Videos").iterdir()
    return [
        Source(path, path.stem, "", tuple(dict.fromkeys(spans[path.stem])))
        for path in sorted(videos)
        if path.is_file() and (path.stem not in held_out if training else path.stem in held_out)
    ]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "activitynet-captions").parse_args()
    sys.exit(
        repack_dataset(
            args,
            _PRIMARY_REPO_ID,
            "ActivityNet-Captions",
            collect,
            held_out=lambda raw_dir: collect(raw_dir, _HELD_OUT),
        )
    )
