"""Local git-ignored PDF cache with deterministic Paper-ID filenames and rolling pruning."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path
import re
from urllib.parse import quote

_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MTIME_EPSILON_SECONDS = 1e-3


def _pdf_filename_for_paper_id(paper_id: str) -> str:
    if _SAFE_STEM_RE.fullmatch(paper_id) and ".." not in paper_id:
        return f"{paper_id}.pdf"
    sanitized = _UNSAFE_CHARS_RE.sub("_", paper_id).strip("._-")[:64] or "paper"
    digest = hashlib.sha256(paper_id.encode("utf-8")).hexdigest()[:12]
    return f"{sanitized}-{digest}.pdf"


class PdfCache:
    """Manages cached open-access PDFs inside the runtime data directory."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def path_for(self, paper_id: str) -> Path:
        return self._cache_dir / _pdf_filename_for_paper_id(paper_id)

    def exists(self, paper_id: str) -> bool:
        return self.path_for(paper_id).is_file()

    def relative_href_from(self, paper_id: str, *, from_dir: Path) -> str | None:
        target = self.path_for(paper_id)
        if not target.is_file():
            return None
        rel_posix = Path(
            os.path.relpath(target.resolve(), start=from_dir.resolve())
        ).as_posix()
        return quote(rel_posix, safe="/._-~")

    def store(self, paper_id: str, pdf_bytes: bytes, *, now: datetime) -> Path:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.path_for(paper_id)
        target.write_bytes(pdf_bytes)
        timestamp = now.timestamp()
        os.utime(target, (timestamp, timestamp))
        return target

    def prune(self, *, now: datetime, retention_days: int) -> list[Path]:
        """Delete cached PDFs aged at or beyond retention_days relative to now."""
        if not self._cache_dir.is_dir():
            return []
        cutoff = (now - timedelta(days=retention_days)).timestamp() + _MTIME_EPSILON_SECONDS
        deleted: list[Path] = []
        for pdf_path in sorted(self._cache_dir.glob("*.pdf")):
            if not pdf_path.is_file():
                continue
            if pdf_path.stat().st_mtime <= cutoff:
                pdf_path.unlink()
                deleted.append(pdf_path)
        return deleted
