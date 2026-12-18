"""Idempotent downloader for the shoplifting surveillance videos (855 store-camera clips, ~2 GB) — pulls AND repacks.

Modality: video. Short in-store CCTV clips of shoplifting and of ordinary shopping, for safety
classifiers.

The `34data/shoplifting-videos` snapshot ships one flat `data_001.zip` with no labels file and no
folders, so the only per-video signal is the file-name family (`shop_lifter_<N>`, `shop_lifter_n_<N>`
and six `vide...ss_<N>` families). There are no descriptions: every clip lands uncaptioned, grounded as
store surveillance, with the family as its category.

CLI usage:
    uv run scripts/data/download_shoplifting.py
    uv run scripts/data/download_shoplifting.py --raw-dir /path/to/shoplifting --out-dir /custom/path

File: scripts/data/download_shoplifting.py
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

import re
import sys
from pathlib import Path

from repack_video_clips import Source, extract_archives, parser, repack_dataset, whole

_PRIMARY_REPO_ID = "34data/shoplifting-videos"


def collect(raw_dir: Path) -> list[Source]:
    """List the extracted clips with their file-name family as category."""
    sources = []
    for path in sorted(extract_archives(raw_dir).rglob("*.mp4")):
        family = re.sub(r"(_\d+)+$", "", path.stem)
        sources.append(Source(path, path.stem, family, (), whole(["store surveillance camera"])))
    return sources


if __name__ == "__main__":
    summary, _, _ = __doc__.partition("\n")
    args = parser(summary, "shoplifting").parse_args()
    sys.exit(repack_dataset(args, _PRIMARY_REPO_ID, "Shoplifting", collect))
