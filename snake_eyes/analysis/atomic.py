"""Crash-safe artifact writes: render fully, then atomically rename into place.

Step 4 runs games in parallel and is resumable by checking whether a game's
``box_score.json`` exists. That guarantee only holds if a file never appears
half-written — so every artifact is built in full, written to a sibling ``.tmp``,
fsync'd, and ``os.replace``d onto the final path (atomic on POSIX). A killed
process leaves at most a stray ``.tmp`` (ignored on resume), never a truncated
artifact. Content is identical to a plain write, so log hashes stay byte-stable.
"""

from __future__ import annotations

import os
from pathlib import Path


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Write ``text`` to ``path`` atomically (tmp file + fsync + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding=encoding) as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path
