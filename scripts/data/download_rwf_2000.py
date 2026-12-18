"""Idempotent downloader for RWF-2000 (2,000 five-second surveillance clips, ~12 GB) — pulls AND repacks.

Modality: video. RWF-2000 (Real World Fight) gathers five-second surveillance clips from YouTube, half
of them real fights and half ordinary activity, split 1,600 for training and 400 for validation.

The `DanJoshua/RWF-2000` snapshot ships `RWF-2000.tar.gz` of `RWF-2000/{train,val}/{Fight,NonFight}/*.avi`,
all Motion JPEG, which `repack_video_clips` transcodes to H.264 before cutting. Each clip is captioned
with its class in the words `download_real_life_violence.py` uses and grounded by its folder name. Twenty
training members carry mis-encoded names over 255 bytes, which `extract_archives` cannot write; they are
unpacked into scratch under short names and listed with the archive, which retires with them. The
validation split is held out and packed apart with `--held-out`.

CLI usage:
    uv run scripts/data/download_rwf_2000.py
    uv run scripts/data/download_rwf_2000.py --raw-dir /path/to/rwf-2000 --out-dir /custom/path

File: scripts/data/download_rwf_2000.py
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

import os
import shutil
import sys
import tarfile
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "DanJoshua/RWF-2000"
_LABELS = {"Fight": "fighting", "NonFight": "non-violent scene"}
_NAME_BYTES = 255


def _source(path: Path, video_id: str, folder: str, archive: Path | None = None) -> Source:
    """One training clip captioned and grounded by its class folder."""
    return Source(path, video_id, folder, whole([_LABELS[folder]]), whole([folder]), archive)


def _unpack_long_names(archive: Path, into: Path) -> list[Source]:
    """Unpack the training members whose names the filesystem refuses under short names."""
    into.mkdir(parents=True, exist_ok=True)
    sources = []
    with tarfile.open(archive) as bundle:
        for member in bundle:
            path = Path(member.name)
            if not member.isfile() or len(path.name.encode(errors="surrogateescape")) <= _NAME_BYTES:
                continue
            if path.parent.parent.name != "train" or path.parent.name not in _LABELS:
                continue
            target = into / f"{path.parent.name}-long-{len(sources):02d}.avi"
            if not target.exists():
                with bundle.extractfile(member) as stream, Path(f"{target}.part").open("wb") as copy:
                    shutil.copyfileobj(stream, copy)
                os.replace(f"{target}.part", target)
            sources.append(_source(target, f"train/{target.stem}", path.parent.name, archive))
    return sources


def collect(raw_dir: Path, scratch_dir: Path) -> list[Source]:
    """List the extracted training clips, then the long-named ones unpacked into scratch."""
    train = extract_archives(raw_dir) / "RWF-2000" / "train"
    sources = [
        _source(path, f"train/{path.parent.name}/{path.stem}", path.parent.name)
        for path in sorted(train.glob("*/*.avi"))
        if path.parent.name in _LABELS
    ]
    for archive in sorted(raw_dir.glob("*.tar.gz")):
        sources += _unpack_long_names(archive, scratch_dir / "long-names")
    return sources


def held_out(raw_dir: Path) -> list[Source]:
    """List the extracted validation clips."""
    val = raw_dir / "extracted" / "RWF-2000" / "val"
    return [
        _source(path, f"val/{path.parent.name}/{path.stem}", path.parent.name)
        for path in sorted(val.glob("*/*.avi"))
        if path.parent.name in _LABELS
    ]


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "rwf-2000").parse_args()
    sys.exit(
        repack_dataset(
            args,
            _PRIMARY_REPO_ID,
            "RWF-2000",
            lambda raw_dir: collect(raw_dir, args.scratch_dir),
            held_out=held_out,
        )
    )
