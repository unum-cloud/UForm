"""Idempotent downloader for LoVR (467 long videos cut into 40K captioned scenes, ~96 GB) — pulls AND repacks.

Modality: video. LoVR (long video retrieval) splits long YouTube videos of films, news, sports and
vlogs into scenes, each with a dense paragraph caption, plus one caption per whole video.

The `debugger123/LoVR-benchmark` snapshot ships one gzip tar of `long_video_clip/<vid>/<vid>-Scene-NNN.mp4`, byte-split
into `video_data/part_aa`, `part_ab` and `part_ac`, and `caption_data/clip_{train,test}.parquet` with the
scene captions by `path`. The parts are streamed as one archive: training scenes are unpacked into
scratch and cut by `repack_video_clips` into ~10 s keyframe-aligned clips captioned with their scene
caption, one batch per part, retiring the part once the stream has moved past it. Test scenes are held
out, unpacked under `<raw-dir>/extracted/`, and packed apart from there with `--held-out`.

CLI usage:
    uv run scripts/data/download_lovr.py
    uv run scripts/data/download_lovr.py --raw-dir /path/to/lovr --out-dir /custom/path

File: scripts/data/download_lovr.py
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
import shutil
import sys
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from repack_video_clips import BATCH_BYTES, MIN_FREE_BYTES, Source, parser, repack, whole

_PRIMARY_REPO_ID = "debugger123/LoVR-benchmark"
_PREFIX = "long_video_clip/"


class _Parts(io.RawIOBase):
    """The byte-split parts of one archive read as one stream, tracking the part being read."""

    def __init__(self, parts: list[Path]) -> None:
        """Open the first part."""
        self.parts, self.index = parts, 0
        self.handle = parts[0].open("rb")

    def readable(self) -> bool:
        """The stream is readable."""
        return True

    def readinto(self, buffer: bytearray) -> int:
        """Fill `buffer` from the current part, moving to the next one when it ends."""
        while not (count := self.handle.readinto(buffer)) and self.index + 1 < len(self.parts):
            self.handle.close()
            self.index += 1
            self.handle = self.parts[self.index].open("rb")
        return count


def _captions(raw_dir: Path, split: str) -> dict[str, str]:
    """The scene captions of one split by archive path below `long_video_clip/`."""
    table = pq.read_table(raw_dir / "caption_data" / f"clip_{split}.parquet", columns=["path", "cap"])
    return dict(zip(table["path"].to_pylist(), table["cap"].to_pylist(), strict=True))


def main() -> int:
    """Stream the parts, repacking the training scenes of each part once the stream has left it."""
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "lovr").parse_args()
    raw_dir = args.raw_dir or Path(snapshot_download(repo_id=_PRIMARY_REPO_ID, repo_type="dataset", max_workers=8))
    train, held_out = _captions(raw_dir, "train"), _captions(raw_dir, "test")
    if args.held_out:
        sources = [
            Source(path, path.stem, path.parent.name, whole([caption]))
            for relative, caption in sorted(held_out.items())
            if (path := raw_dir / "extracted" / _PREFIX / relative).exists()
        ]
        return repack([], "LoVR", args, raw_dir, sources)
    parts = sorted((raw_dir / "video_data").glob("part_*"))
    if len(parts) < 3:
        print(f"[LoVR] expected 3 parts under {raw_dir / 'video_data'}, found {len(parts)}; the stream cannot start")
        return 1
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    stream = _Parts(parts)
    group: list[Source] = []
    part = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as bundle:
        for member in bundle:
            relative = member.name.removeprefix(_PREFIX)
            if not member.isfile() or not relative.endswith(".mp4"):
                continue
            if shutil.disk_usage(args.scratch_dir).free < MIN_FREE_BYTES + BATCH_BYTES:
                print(f"[LoVR] stopped: too little free space to unpack {relative}")
                return 1
            into = raw_dir / "extracted" if relative in held_out else args.scratch_dir
            bundle.extract(member, into, filter="data")
            if stream.index > part:
                if status := repack(group, "LoVR", args, raw_dir):
                    return status
                group, part = [], stream.index
            if relative not in held_out:
                path = into / member.name
                group.append(
                    Source(
                        path, path.stem, Path(relative).parent.name, whole([train.get(relative, "")]), (), parts[part]
                    )
                )
    return repack(group, "LoVR", args, raw_dir)


if __name__ == "__main__":
    sys.exit(main())
