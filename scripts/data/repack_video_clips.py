"""Cut long source videos into keyframe-aligned clips and pack them as Parquet shards, batch by batch.

Modality: video. The surveillance, dashcam and body-camera corpora ship whole recordings with
time-stamped descriptions or per-video labels, while the video loader fits one whole container into
one row. This module is the one repack those downloaders share: each `download_<name>.py` resolves its
raw snapshot, lists its videos as `Source` records with the descriptions and labels that apply to spans
of them, and calls `repack_dataset`; a corpus shipped as archives unpacks them first with
`extract_archives`, or lists members it unpacked into scratch with their `archive`.

A source shorter than `WHOLE_BELOW_SECONDS` stays one clip; a longer one is split by ffmpeg's segment
muxer at the first keyframe after every `CLIP_SECONDS`, stream-copied. A source whose codec
`demux_video` cannot read, or whose pixels are deeper than 8 bits, is first transcoded to 8-bit H.264
with NVENC, or libx264 when no card frees up. Only the first video stream is kept, remuxed to MP4. A
clip carries every description and every label whose span overlaps it; clips with a description go to
`<out-dir>/clips-NNNNN.parquet`, the rest to `uncaptioned-NNNNN.parquet`, numbered after the shards
already there, rolled near 1 GB, with row groups bounded by payload bytes so the loader's reservoir
stays small. Captioned clips of a source already in the existing `clips-*` shards are not written again:

    mp4:         binary        # one keyframe-aligned clip
    captions:    list<string>  # the descriptions overlapping the clip
    grounding:   list<string>  # the labels overlapping the clip, empty when none
    video_id:    string        # the source video's name
    source:      string        # the corpus name
    category:    string        # the source's class or label, empty when none
    start_time:  double        # the clip's start within the source video, seconds
    end_time:    double        # the clip's end within the source video, seconds
    key:         string        # xxh64 of the source file's bytes

Sources are cut in batches of at most `BATCH_BYTES` of raw files. Each batch closes its shards and
writes `<ledger-dir>/batch-NNNN.json`; with `--bucket` it uploads the shards and checks each object's
size and footer row count first, and with `--retire-with` it then hands the ledger to that gate, which
deletes the batch's raw files. A rerun skips sources a ledger already holds. Transcoded, dropped and
kept files are logged with their reasons in `<ledger-dir>/files.tsv`, the totals in `report.json`.

File: scripts/data/repack_video_clips.py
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

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from itertools import repeat
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from acquire_shared import data_root
from huggingface_hub import snapshot_download

CLIP_SECONDS = 10.0
WHOLE_BELOW_SECONDS = 20.0
SHARD_BYTES = 1 << 30
ROW_GROUP_BYTES = 128 << 20
BATCH_BYTES = 30 * 10**9
MIN_FREE_BYTES = 40 * 10**9
"""The free space a batch leaves on the shard volume, counting its raw bytes as written once more."""
DEMUXABLE_CODECS = {"h264", "hevc", "vp9", "av1", "mpeg2video", "mpeg4", "vc1"}
"""The ffprobe names of the codecs `uform::media::video_codec_t` carries."""
DEEP_PIXELS = re.compile(r"1[0-6](le|be)$")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".webm", ".flv", ".mov", ".mpg", ".mpeg", ".m4v", ".wmv", ".3gp"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")
TRANSCODE = [
    "-vf",
    "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range=tv,format=yuv420p",
    "-force_key_frames",
    "expr:gte(t,n_forced*2)",
]
NVENC = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23", "-b:v", "0", "-forced-idr", "1"]
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "8"]
NVENC_SESSIONS = 4
NVENC_FREE_MIB = 4096
CARD_HOLD_SECONDS = 600
CARD_WAIT_SECONDS = 1800
CARD_GAP_SECONDS = 20
_card_wait_seconds = CARD_WAIT_SECONDS
"""How long `_card` still waits for an idle card; zero once a wait has timed out in this process."""
SCHEMA = pa.schema(
    [
        ("mp4", pa.binary()),
        ("captions", pa.list_(pa.string())),
        ("grounding", pa.list_(pa.string())),
        ("video_id", pa.string()),
        ("source", pa.string()),
        ("category", pa.string()),
        ("start_time", pa.float64()),
        ("end_time", pa.float64()),
        ("key", pa.string()),
    ]
)

Spans = tuple[tuple[float, float, str], ...]


@dataclass(frozen=True)
class Source:
    """One source video with its description spans, its label spans and the archive it was unpacked from.

    `grounding` holds `(start, end, label)` spans like `spans`, `whole` for labels of the whole source. `archive`
    is set only for a member unpacked into scratch: the batch retires the archive in the member's place.
    """

    path: Path
    video_id: str
    category: str
    spans: Spans
    grounding: Spans = ()
    archive: Path | None = None


def whole(texts: list[str]) -> Spans:
    """Spans that describe a whole video."""
    return tuple((0.0, math.inf, text) for text in texts if text)


def _london() -> str:
    """The London wall-clock time, to the second."""
    return datetime.now(ZoneInfo("Europe/London")).strftime("%Y-%m-%d %H:%M:%S")


def _tool(name: str) -> str:
    """The path of an ffmpeg tool, which must be on `PATH`."""
    found = shutil.which(name)
    if found is None:
        raise FileNotFoundError(f"{name} is not on PATH")
    return found


def _failure(error: Exception) -> str:
    """A one-line reason from a failed tool run or file error."""
    if isinstance(error, subprocess.CalledProcessError):
        _, _, last_line = (error.stderr or b"").decode(errors="replace").strip().rpartition("\n")
        return f"{Path(error.cmd[0]).name}: {last_line or error.returncode}"
    return str(error)


def _probe(path: Path) -> tuple[str, str, float]:
    """The first video stream's codec and pixel format, and the container's duration in seconds."""
    command = [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-of", "json"]
    command += ["-show_entries", "stream=codec_name,pix_fmt:format=duration", str(path)]
    report = json.loads(subprocess.run(command, capture_output=True, check=True).stdout)
    stream = (report.get("streams") or [{}])[0]
    duration = report.get("format", {}).get("duration")
    return (
        stream.get("codec_name", ""),
        stream.get("pix_fmt", ""),
        float(duration) if duration not in (None, "N/A") else 0.0,
    )


def _triage(path: Path) -> tuple[str, str]:
    """Why a source must be transcoded and why it must be dropped, each empty when it does not apply."""
    try:
        codec, pixels, _ = _probe(path)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        return "", _failure(error)
    if not codec:
        return "", "no video stream"
    if codec not in DEMUXABLE_CODECS or DEEP_PIXELS.search(pixels):
        return f"{codec} {pixels}", ""
    return "", ""


def cut(path: Path, scratch: Path) -> list[tuple[float, float, bytes]]:
    """Stream-copy one video into `(start, end, mp4)` clips split at keyframes."""
    codec, _, duration = _probe(path)
    if codec not in DEMUXABLE_CODECS:
        raise ValueError(f"codec {codec or 'none'} is outside video_codec_t")
    command = [_tool("ffmpeg"), "-v", "error", "-fflags", "+genpts", "-i", str(path)]
    command += ["-map", "0:v:0", "-an", "-sn", "-dn", "-c", "copy"]
    if duration < WHOLE_BELOW_SECONDS:
        subprocess.run([*command, "-f", "mp4", str(scratch / "whole.mp4")], capture_output=True, check=True)
        return [(0.0, duration, (scratch / "whole.mp4").read_bytes())]
    listing = scratch / "clips.csv"
    command += ["-f", "segment", "-segment_time", f"{CLIP_SECONDS}", "-reset_timestamps", "1"]
    command += ["-segment_format", "mp4", "-segment_list", str(listing), "-segment_list_type", "csv"]
    subprocess.run([*command, str(scratch / "clip-%05d.mp4")], capture_output=True, check=True)
    with listing.open(newline="") as handle:
        return [(float(start), float(end), (scratch / name).read_bytes()) for name, start, end in csv.reader(handle)]


def _transcode(path: Path, into: Path, card: int | None, ends: float) -> tuple[str, str]:
    """Re-encode the first video stream to 8-bit H.264 on NVENC card `card`, else libx264, unless `ends` passed.

    Returns the encoder used and the failure, both empty when the slice ended first.
    """
    if time.monotonic() > ends:
        return "", ""
    command = [_tool("ffmpeg"), "-v", "error", "-y", "-fflags", "+genpts", "-i", str(path)]
    command += ["-map", "0:v:0", "-an", "-sn", "-dn", *TRANSCODE]
    if card is not None:
        nvenc = [*command, *NVENC, "-gpu", str(card), str(into)]
        if (
            subprocess.run(nvenc, capture_output=True, env=os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}).returncode
            == 0
        ):
            return "h264_nvenc", ""
    try:
        subprocess.run([*command, *X264, str(into)], capture_output=True, check=True)
    except subprocess.CalledProcessError as error:
        return "", _failure(error)
    return "libx264", ""


def _lock_entries(lock: Path) -> list[str]:
    """The `lslocks` lines of other processes holding or awaiting `lock`."""
    listing = subprocess.run(["lslocks", "-n", "-o", "PID,MODE,PATH"], capture_output=True, text=True).stdout
    own = f"{os.getpid()} "
    return [line for line in listing.splitlines() if line.endswith(str(lock)) and not line.lstrip().startswith(own)]


def _free_mib(card: int) -> int:
    """The free memory of a card in MiB, by PCI bus order."""
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(card)]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip())


@contextmanager
def _card(locks: list[Path]) -> Iterator[int | None]:
    """Hold an idle card's lock shared for one slice and yield its index, or None if none idles in time.

    A card is idle when no other process holds or awaits its lock and it has `NVENC_FREE_MIB` free. Without
    locks, card 0 is used as is. After one wait of `--card-wait` seconds times out, later calls look once.
    """
    global _card_wait_seconds
    if not locks:
        yield 0
        return
    deadline = time.monotonic() + _card_wait_seconds
    while True:
        for card, lock in enumerate(locks):
            if _lock_entries(lock) or _free_mib(card) < NVENC_FREE_MIB:
                continue
            with lock.open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if _lock_entries(lock):
                    continue
                try:
                    yield card
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)
                time.sleep(CARD_GAP_SECONDS)
                return
        if time.monotonic() >= deadline:
            break
        time.sleep(CARD_GAP_SECONDS)
    _card_wait_seconds = 0
    yield None


def _transcode_all(targets: dict[Path, Path], locks: list[Path]) -> dict[Path, tuple[str, str]]:
    """Transcode every `source -> target` slice by slice, returning each source's encoder and failure."""
    results: dict[Path, tuple[str, str]] = {}
    queue = list(targets)
    while queue:
        with _card(locks) as card:
            ends = time.monotonic() + CARD_HOLD_SECONDS if card is not None else math.inf
            with ThreadPoolExecutor(NVENC_SESSIONS if card is not None else 1) as pool:
                outcomes = list(
                    pool.map(_transcode, queue, [targets[path] for path in queue], repeat(card), repeat(ends))
                )
        results.update((path, outcome) for path, outcome in zip(queue, outcomes, strict=True) if any(outcome))
        queue = [path for path in queue if path not in results]
    return results


def _source_key(path: Path) -> str:
    """The xxh64 hex digest of a source file's bytes."""
    digest = xxhash.xxh64()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 23):
            digest.update(chunk)
    return digest.hexdigest()


def _overlapping(spans: Spans, start: float, end: float) -> list[str]:
    """The distinct texts of the spans overlapping `[start, end)`."""
    return list(dict.fromkeys(text for begin, finish, text in spans if begin < end and finish > start))


def _clip_rows(source: Source, corpus: str, scratch_root: Path, media: Path) -> tuple[list[dict], str]:
    """Cut one source, read from `media`, into rows with their captions and labels, or return a failure."""
    try:
        with tempfile.TemporaryDirectory(dir=scratch_root) as scratch:
            clips = cut(media, Path(scratch))
        key = _source_key(source.path)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        return [], _failure(error)
    rows = [
        {
            "mp4": payload,
            "captions": _overlapping(source.spans, start, end),
            "grounding": _overlapping(source.grounding, start, end),
            "video_id": source.video_id,
            "source": corpus,
            "category": source.category,
            "start_time": start,
            "end_time": end,
            "key": key,
        }
        for start, end, payload in clips
    ]
    return rows, "" if rows else "no clips cut"


class _ShardWriter:
    """Rolls `<prefix>-NNNNN.parquet.pending` shards near `SHARD_BYTES`, each row group near `ROW_GROUP_BYTES`."""

    def __init__(self, out_dir: Path, prefix: str) -> None:
        """Number shards after the last published `<prefix>-NNNNN.parquet` under `out_dir`."""
        self.out_dir, self.prefix = out_dir, prefix
        published = [int(path.stem.removeprefix(f"{prefix}-")) for path in out_dir.glob(f"{prefix}-*.parquet")]
        self.index = max(published, default=-1) + 1
        self.rows = self.shard_rows = self.shard_bytes = self.group_bytes = 0
        self.group: list[dict] = []
        self.closed: list[tuple[Path, int]] = []
        self.writer: pq.ParquetWriter | None = None

    def _path(self) -> Path:
        """The current shard's final path."""
        return self.out_dir / f"{self.prefix}-{self.index:05d}.parquet"

    def _flush_group(self) -> None:
        """Write the buffered rows as one row group."""
        if self.writer is None:
            self.writer = pq.ParquetWriter(f"{self._path()}.pending", SCHEMA, compression="zstd")
        self.writer.write_table(pa.Table.from_pylist(self.group, schema=SCHEMA))
        self.group, self.group_bytes = [], 0
        pa.default_memory_pool().release_unused()

    def close_shard(self) -> None:
        """Flush and close the current shard, leaving it pending until its batch publishes it."""
        if self.group:
            self._flush_group()
        if self.writer is not None:
            self.writer.close()
            self.closed.append((self._path(), self.shard_rows))
            self.writer, self.index, self.shard_rows, self.shard_bytes = None, self.index + 1, 0, 0

    def add(self, row: dict) -> None:
        """Buffer one row, flushing a row group or rolling a shard when either fills."""
        size = len(row["mp4"])
        self.group.append(row)
        self.rows, self.shard_rows = self.rows + 1, self.shard_rows + 1
        self.shard_bytes, self.group_bytes = self.shard_bytes + size, self.group_bytes + size
        if self.group_bytes >= ROW_GROUP_BYTES:
            self._flush_group()
        if self.shard_bytes >= SHARD_BYTES:
            self.close_shard()

    def publish(self) -> list[dict]:
        """Close the current shard and rename every pending one, returning their ledger entries."""
        self.close_shard()
        entries = []
        for path, rows in self.closed:
            os.replace(f"{path}.pending", path)
            entries.append({"name": path.name, "bytes": path.stat().st_size, "rows": rows})
        self.closed = []
        return entries


def _existing_clips(out_dir: Path) -> dict[tuple[str, str], tuple[int, set[str]]]:
    """The captioned clip count and shard names of every `(key, video_id)` in the published `clips-*` shards."""
    found: dict[tuple[str, str], tuple[int, set[str]]] = {}
    for shard in sorted(out_dir.glob("clips-*.parquet")):
        table = pq.read_table(shard, columns=["key", "video_id"])
        for pair, count in Counter(
            zip(*(table[name].to_pylist() for name in ("key", "video_id")), strict=True)
        ).items():
            total, names = found.get(pair, (0, set()))
            found[pair] = (total + count, names | {shard.name})
    return found


def _aws(*arguments: str) -> str:
    """Run one `aws` command and return its standard output."""
    return subprocess.run(["aws", *arguments], capture_output=True, text=True, check=True).stdout


def _remote_shape(url: str) -> tuple[int, int]:
    """The byte size and footer row count of a Parquet object, the footer read by ranged GETs."""
    bucket, _, key = url.removeprefix("s3://").partition("/")
    size = json.loads(_aws("s3api", "head-object", "--bucket", bucket, "--key", key))["ContentLength"]
    with tempfile.TemporaryDirectory() as scratch:
        tail = Path(scratch) / "tail"
        _aws("s3api", "get-object", "--bucket", bucket, "--key", key, "--range", "bytes=-8", str(tail))
        footer = int.from_bytes(tail.read_bytes()[:4], "little") + 8
        _aws("s3api", "get-object", "--bucket", bucket, "--key", key, "--range", f"bytes=-{footer}", str(tail))
        rows = pq.ParquetFile(pa.BufferReader(b"PAR1" + tail.read_bytes())).metadata.num_rows
    return size, rows


def _write_json(path: Path, value: dict) -> None:
    """Write JSON atomically."""
    Path(f"{path}.pending").write_text(json.dumps(value, indent=1) + "\n")
    os.replace(f"{path}.pending", path)


def _ship(ledger_path: Path, ledger: dict, args: argparse.Namespace) -> None:
    """Upload a batch's new shards, check every shard against the bucket, then hand the ledger to the retire gate."""
    if args.bucket and not ledger["rows_verified"]:
        for shard in ledger["shards"]:
            url = f"{args.bucket}/{ledger['set']}/{shard['name']}"
            if not shard.get("existing"):
                _aws("s3", "cp", str(args.out_dir / shard["name"]), url, "--only-show-errors")
            if _remote_shape(url) != (shard["bytes"], shard["rows"]):
                raise SystemExit(f"[{ledger['set']}] {url} differs from its local shard")
        ledger["rows_verified"] = True
        _write_json(ledger_path, ledger)
    if args.retire_with and ledger["rows_verified"] and not ledger.get("retired"):
        subprocess.run([*shlex.split(args.retire_with), str(ledger_path)], check=True)
        ledger["retired"] = True
        _write_json(ledger_path, ledger)


def _batches(sources: list[Source]) -> list[list[Source]]:
    """Consecutive sources grouped up to `BATCH_BYTES` of raw files, never splitting one archive."""
    batches: list[list[Source]] = []
    size, last = math.inf, None
    for source in sources:
        unit = source.archive or source.path
        if unit != last:
            grow = unit.stat().st_size
            if size + grow > BATCH_BYTES:
                batches.append([])
                size = 0
            size, last = size + grow, unit
        batches[-1].append(source)
    return batches


def _log_files(ledger_dir: Path, entries: list[tuple[str, str, str]]) -> None:
    """Append `(path, status, reason)` lines to `files.tsv`."""
    stamp = _london()
    with (ledger_dir / "files.tsv").open("a") as log:
        log.writelines(f"{stamp}\t{path}\t{status}\t{reason}\n" for path, status, reason in entries)


def _cut_batch(batch: list[Source], corpus: str, args: argparse.Namespace, existing: dict, ledger: dict) -> None:
    """Transcode and cut one batch into pending shards, filling the ledger's counts, files and shard names."""
    scratch_root = args.scratch_dir
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        triage = dict(zip(batch, pool.map(_triage, [source.path for source in batch]), strict=True))
    targets = {
        source.path: scratch_root / f"transcoded-{index:05d}.mp4"
        for index, source in enumerate(batch)
        if triage[source][0] and not triage[source][1]
    }
    encoded = _transcode_all(targets, args.card_locks)
    media, failures = {}, {}
    for source in batch:
        reason, failure = triage[source]
        encoder, failure = encoded.get(source.path, ("", failure)) if reason else ("", failure)
        if failure:
            failures[source] = failure
        else:
            media[source] = targets[source.path] if reason else source.path
        if reason and encoder:
            ledger["transcoded"].append({"path": str(source.path), "reason": f"{reason} to {encoder}"})
    writers = {prefix: _ShardWriter(args.out_dir, prefix) for prefix in ("clips", "uncaptioned")}
    cuttable = [source for source in batch if source in media]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cuts = pool.map(
            _clip_rows,
            cuttable,
            [corpus] * len(cuttable),
            [scratch_root] * len(cuttable),
            [media[source] for source in cuttable],
        )
        for source, (rows, failure) in zip(cuttable, cuts, strict=True):
            if failure:
                failures[source] = failure
                continue
            captioned = [row for row in rows if row["captions"]]
            found, shards = existing.get((rows[0]["key"], source.video_id), (0, set()))
            if found and found != len(captioned):
                ledger["kept"].append(
                    {"path": str(source.path), "reason": f"{found} captioned clips in shards, {len(captioned)} cut now"}
                )
                continue
            ledger["existing"] |= shards
            for row in rows:
                if not (found and row["captions"]):
                    writers["clips" if row["captions"] else "uncaptioned"].add(row)
            ledger["captioned"] += 0 if found else len(captioned)
            ledger["captioned_existing"] += found
            ledger["uncaptioned"] += len(rows) - len(captioned)
    ledger["dropped"] = [{"path": str(source.path), "reason": reason} for source, reason in failures.items()]
    ledger["shards"] = [entry for writer in writers.values() for entry in writer.publish()]
    for target in targets.values():
        target.unlink(missing_ok=True)


def _report(name: str, args: argparse.Namespace, unlisted: list[Path]) -> dict:
    """Total every ledger of the set into `report.json` and one line of `progress.log`."""
    ledgers = [json.loads(path.read_text()) for path in sorted(args.ledger_dir.glob("batch-*.json"))]
    new_shards = [shard for ledger in ledgers for shard in ledger["shards"] if not shard.get("existing")]
    report = {
        "set": name,
        "batches": len(ledgers),
        "files_in": sum(len(ledger["sources"]) + len(ledger["kept"]) for ledger in ledgers),
        "captioned": sum(ledger["captioned"] for ledger in ledgers),
        "captioned_existing": sum(ledger["captioned_existing"] for ledger in ledgers),
        "uncaptioned": sum(ledger["uncaptioned"] for ledger in ledgers),
        "shards": len(new_shards),
        "bytes_uploaded": sum(
            shard["bytes"]
            for ledger in ledgers
            if ledger["rows_verified"]
            for shard in ledger["shards"]
            if not shard.get("existing")
        ),
        "transcoded": sum(len(ledger["transcoded"]) for ledger in ledgers),
        "dropped": dict(Counter(entry["reason"] for ledger in ledgers for entry in ledger["dropped"])),
        "kept": sum(len(ledger["kept"]) for ledger in ledgers),
        "raw_bytes_retired": sum(ledger["source_bytes"] for ledger in ledgers if ledger.get("retired")),
        "unlisted_files": len(unlisted),
        "unlisted_bytes": sum(path.stat().st_size for path in unlisted),
    }
    _write_json(args.ledger_dir / "report.json", report)
    line = (
        f"{_london()} {name}: {report['files_in']} files in, {report['captioned']} captioned and "
        f"{report['uncaptioned']} uncaptioned clips, {report['shards']} shards, {report['bytes_uploaded'] / 1e9:.2f} GB "
        f"uploaded, {report['transcoded']} transcoded, {sum(report['dropped'].values())} dropped, {report['kept']} kept, "
        f"{report['raw_bytes_retired'] / 1e9:.2f} GB raw retired, {report['unlisted_files']} raw videos not listed\n"
    )
    with (args.ledger_dir.parent / "progress.log").open("a") as log:
        log.write(line)
    print(line, end="", flush=True)
    return report


def _raw_videos(raw_dir: Path) -> list[Path]:
    """Every video file under `raw_dir`, by suffix, symbolic links aside."""
    return sorted(
        path
        for path in raw_dir.rglob("*")
        if path.suffix.lower() in VIDEO_SUFFIXES and not path.is_symlink() and path.is_file()
    )


def repack(
    sources: list[Source], corpus: str, args: argparse.Namespace, raw_dir: Path, held_out: list[Source] | None = None
) -> int:
    """Cut the sources no ledger holds yet, batch by batch, into shards under `args.out_dir`, shipping each batch.

    With `--held-out`, cuts `held_out` and every raw video neither list names into `<out-dir>-heldout` instead.
    """
    global _card_wait_seconds
    _card_wait_seconds = min(_card_wait_seconds, args.card_wait)
    raw_set = args.out_dir.name
    listed = {source.path for source in [*sources, *(held_out or [])]}
    if args.held_out:
        unnamed = [Source(path, path.stem, path.parent.name, ()) for path in _raw_videos(raw_dir) if path not in listed]
        sources = [*(held_out or []), *unnamed]
        folders = {key: getattr(args, key) for key in ("out_dir", "ledger_dir", "scratch_dir")}
        args = argparse.Namespace(
            **vars(args) | {key: path.with_name(f"{path.name}-heldout") for key, path in folders.items()}
        )
    name = args.out_dir.name
    for folder in (args.out_dir, args.ledger_dir, args.scratch_dir):
        folder.mkdir(parents=True, exist_ok=True)
    for stale in args.out_dir.glob("*.parquet.pending"):
        stale.unlink()
    done: set[str] = set()
    for ledger_path in sorted(args.ledger_dir.glob("batch-*.json")):
        ledger = json.loads(ledger_path.read_text())
        done |= {*ledger["sources"], *(entry["path"] for entry in ledger["kept"])}
        _ship(ledger_path, ledger, args)
    unlisted = [path for path in _raw_videos(raw_dir) if path not in listed | {source.path for source in sources}]
    files_log = args.ledger_dir / "files.tsv"
    seen = set()
    if files_log.exists():
        with files_log.open(newline="") as handle:
            seen = {path for _, path, *_ in csv.reader(handle, delimiter="\t")}
    unlogged = [
        (str(path), "unlisted", "not listed by the downloader, kept") for path in unlisted if str(path) not in seen
    ]
    _log_files(args.ledger_dir, unlogged)
    todo = [
        source for source in sources if str(source.archive or source.path) not in done and str(source.path) not in done
    ]
    batches = _batches(todo)
    number = len(list(args.ledger_dir.glob("batch-*.json")))
    print(
        f"[{corpus}] {len(todo)} of {len(sources)} sources in {len(batches)} batch(es), {len(unlisted)} raw videos unlisted",
        flush=True,
    )
    existing = _existing_clips(args.out_dir)
    for batch in batches:
        units = {source.archive or source.path for source in batch}
        source_bytes = sum(unit.stat().st_size for unit in units)
        free = shutil.disk_usage(args.out_dir).free
        if free - source_bytes < MIN_FREE_BYTES:
            print(
                f"[{corpus}] stopped: {free / 1e9:.1f} GB free cannot take a {source_bytes / 1e9:.1f} GB batch",
                flush=True,
            )
            _report(name, args, unlisted)
            return 1
        ledger = {
            "set": name,
            "raw_set": raw_set,
            "sources": [],
            "rows_verified": False,
            "shards": [],
            "clips": 0,
            "captioned": 0,
            "captioned_existing": 0,
            "uncaptioned": 0,
        }
        ledger |= {"transcoded": [], "dropped": [], "kept": [], "existing": set(), "source_bytes": 0}
        _cut_batch(batch, corpus, args, existing, ledger)
        kept = {entry["path"] for entry in ledger["kept"]}
        retired = sorted(units - {source.archive or source.path for source in batch if str(source.path) in kept})
        ledger["sources"] = [str(unit) for unit in retired]
        ledger["source_bytes"] = sum(unit.stat().st_size for unit in retired)
        ledger["clips"] = ledger["captioned"] + ledger["uncaptioned"]
        ledger["all_dropped"] = not ledger["clips"] and bool(ledger["dropped"])
        for shard_name in sorted(ledger.pop("existing")):
            shard = args.out_dir / shard_name
            ledger["shards"].append(
                {
                    "name": shard_name,
                    "bytes": shard.stat().st_size,
                    "rows": pq.read_metadata(shard).num_rows,
                    "existing": True,
                }
            )
        ledger_path = args.ledger_dir / f"batch-{number:04d}.json"
        _write_json(ledger_path, ledger)
        _log_files(
            args.ledger_dir,
            [
                (entry["path"], status, entry["reason"])
                for status in ("transcoded", "dropped", "kept")
                for entry in ledger[status]
            ],
        )
        print(
            f"[{corpus}] batch {number}: {len(batch)} sources, {ledger['captioned']} captioned and {ledger['uncaptioned']} "
            f"uncaptioned clips, {len(ledger['transcoded'])} transcoded, {len(ledger['dropped'])} dropped",
            flush=True,
        )
        _ship(ledger_path, ledger, args)
        for source in batch:
            if source.archive and args.scratch_dir in source.path.parents:
                source.path.unlink(missing_ok=True)
        number += 1
    _report(name, args, unlisted)
    return 0


def extract_archives(raw_dir: Path) -> Path:
    """Unpack every zip or tar under `raw_dir` into `raw_dir/extracted`, skipping members already there.

    Members the filesystem refuses, such as mis-encoded names over 255 bytes, are skipped and counted.
    """
    into = raw_dir / "extracted"
    archives = sorted(
        path for path in raw_dir.rglob("*") if path.name.endswith(ARCHIVE_SUFFIXES) and into not in path.parents
    )
    refused = 0
    for archive in archives:
        print(f"[extract] {archive.relative_to(raw_dir)}", flush=True)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    try:
                        if not (into / member.filename).exists():
                            bundle.extract(member, into)
                    except OSError:
                        refused += 1
            continue
        with tarfile.open(archive) as bundle:
            for member in bundle:
                try:
                    if not (into / member.name).exists():
                        bundle.extract(member, into, filter="data")
                except OSError:
                    refused += 1
    if refused:
        print(f"[extract] skipped {refused} member(s) the filesystem refused", flush=True)
    return into


def parser(description: str, name: str) -> argparse.ArgumentParser:
    """The command line every clip downloader shares: where the raw snapshot is, where shards go and how they ship."""
    arguments = argparse.ArgumentParser(description=description)
    arguments.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="An already-downloaded copy of the upstream release (default: pull it).",
    )
    arguments.add_argument(
        "--out-dir",
        type=Path,
        default=data_root() / name,
        help=f"Destination for the clip shards (default: $UFORM_DATA_ROOT/{name} or the repository's data/{name}).",
    )
    arguments.add_argument(
        "--ledger-dir",
        type=Path,
        default=data_root() / ".repack" / name,
        help="Batch ledgers, files.tsv and report.json; progress.log goes one level up.",
    )
    arguments.add_argument(
        "--scratch-dir",
        type=Path,
        default=data_root() / ".repack-tmp" / name,
        help="Scratch for transcoded sources and cutting, emptied after each batch.",
    )
    arguments.add_argument("--workers", type=int, default=20, help="Processes probing and cutting sources.")
    arguments.add_argument(
        "--held-out",
        action="store_true",
        help="Cut the held-out split, and every raw video the training listing leaves out, into <out-dir>-heldout.",
    )
    arguments.add_argument(
        "--bucket",
        default=None,
        help="Upload each batch's shards to <bucket>/<out-dir name>/ and check size and footer rows, e.g. s3://my-bucket.",
    )
    arguments.add_argument(
        "--retire-with",
        default=None,
        help="A command given each verified batch ledger to delete that batch's raw files, e.g. 'python3 retire_raw.py'.",
    )
    arguments.add_argument(
        "--card-locks",
        type=Path,
        nargs="*",
        default=[],
        help="One flock file per card, in PCI order, held shared while NVENC transcodes on it (default: card 0, no lock).",
    )
    arguments.add_argument(
        "--card-wait",
        type=float,
        default=CARD_WAIT_SECONDS,
        help="Seconds to wait for an idle card before transcoding with libx264; 0 looks once (default: %(default)s).",
    )
    return arguments


def repack_dataset(
    args: argparse.Namespace,
    repo_id: str,
    corpus: str,
    collect: Callable[[Path], list[Source]],
    allow_patterns: list[str] | None = None,
    held_out: Callable[[Path], list[Source]] | None = None,
) -> int:
    """Resolve or pull the raw snapshot, list its sources and repack them, or with `--held-out` the held-out ones."""
    raw_dir = args.raw_dir or Path(
        snapshot_download(repo_id=repo_id, repo_type="dataset", allow_patterns=allow_patterns, max_workers=8)
    )
    sources = collect(raw_dir)
    if not sources and not args.held_out:
        print(f"[{corpus}] no source videos found under {raw_dir}")
        return 1
    return repack(sources, corpus, args, raw_dir, held_out(raw_dir) if held_out and args.held_out else None)
