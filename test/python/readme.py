"""The Python the READMEs show, run as written.

Each test executes fenced blocks from a README in a directory holding the files the blocks name:
`model.safetensors`, the checkpoint the suites share, and `cat.png`, a small valid PNG. The root Quickstart runs
unchanged, and the Python README's blocks run in order in one namespace, each fragment reading what the blocks
above it made. On the stub library every caption ties, so the tests check that the blocks run and print, not which
caption wins.

Run:
    uv run pytest test/python/readme.py

File: test/python/readme.py
Author: Ash Vardanian
Date: November 16, 2026
"""

import ast
import asyncio
import importlib
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from base import encoder_dtype_compiled, numpy_available, png, pyarrow_available

import uform

ROOT = Path(__file__).resolve().parents[2]


def block(readme: str, section: str, position: int = 0) -> str:
    """The `position`-th ```python block of `## section` in `readme`, relative to the repository root."""
    text = (ROOT / readme).read_text(encoding="utf-8")
    body = text.split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
    return body.split("```python\n")[position + 1].split("\n```", 1)[0]


@pytest.fixture
def workspace(tmp_path: Path, checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory holding `model.safetensors` and `cat.png`, made the working directory."""
    (tmp_path / "model.safetensors").write_bytes(checkpoint.read_bytes())
    (tmp_path / "cat.png").write_bytes(png(32))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_readme_quickstart(workspace: Path, capsys: pytest.CaptureFixture[str]):
    """The root Quickstart encodes two captions and a photo and names the caption closest to the photo."""
    exec(compile(block("README.md", "Quickstart"), "README.md", "exec"), {})
    printed = capsys.readouterr().out
    assert printed.endswith("describes the photo best\n")
    assert printed.startswith(("'a cat on a mat'", "'a sunrise over the bay'"))


BLOCKS = re.findall(r"```python\n(.*?)```", (ROOT / "python" / "README.md").read_text(encoding="utf-8"), re.S)
"""Every fenced Python block of the Python README, in order."""


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_readme_blocks_run_in_order(workspace: Path):
    """Every Python block of the Python README runs as written, in order, in one namespace.

    Blocks whose hardware, build or package this machine lacks are skipped, and the names the page leaves to the
    reader, `files`, `batches`, `index` and the `pyarrow` module, are supplied.
    """
    namespace = {
        "files": [(workspace / "cat.png").read_bytes()],
        "batches": [([1, 2], ["first document", "the second"])],
        "index": SimpleNamespace(insert=lambda keys, vectors: None),
    }
    if pyarrow_available:
        namespace["pyarrow"] = importlib.import_module("pyarrow")
    for source in BLOCKS:
        lacking = (
            ("pyarrow" in source and not pyarrow_available)
            or ("text_choose" in source and not namespace["model"].describe().choice_temperature_groups)
            or ("Scalar.E4M3" in source and not encoder_dtype_compiled(uform.Scalar.E4M3))
            or ("for_vram" in source and len(uform.gpu_devices()) < 2)
        )
        if lacking:
            continue
        code = compile(source, "python/README.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        if code.co_flags & inspect.CO_COROUTINE:
            asyncio.run(eval(code, namespace))
        else:
            exec(code, namespace)
