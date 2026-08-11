"""
Loading a single academic paper from disk, for the audit path.

The corpus loaders in :mod:`vera.data.registry` all yield (paper, reviews)
pairs from a peer-review dataset.  Auditing works on a paper that has no
reviews and belongs to no dataset — a PDF someone hands you, or a LaTeX source
tree — so it needs its own, much smaller loader.

Supported inputs (see :func:`load_documents`):

- ``paper.pdf``            one document, text extracted with pypdf
- ``paper.txt|md|tex``     one document, read as UTF-8
- ``dir/`` with PDFs       one document per PDF (audit a batch)
- ``dir/`` without PDFs    one document, the ``.tex``/``.md``/``.txt`` files
                           concatenated in filename order (a source tree)
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = (".txt", ".md", ".tex", ".markdown", ".text")
PDF_SUFFIX = ".pdf"

_SURROGATES = re.compile(r"[\ud800-\udfff]")
_TEX_TITLE = re.compile(r"\\title\s*\{(.+?)\}", re.DOTALL)


@dataclass
class Document:
    """One paper to audit, in the shape the audit pipeline consumes."""

    paper_id: str
    full_text: str
    title: str = ""
    source_path: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return len(self.full_text)

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "n_chars": self.n_chars}


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------


def _clean(text: str) -> str:
    """Collapse the worst extraction artefacts and drop unpaired surrogates.

    PDF extraction emits lone UTF-16 surrogates for some maths glyphs; they are
    legal in a ``str`` but raise on ``json.dump`` to a UTF-8 file, which would
    lose a whole audit at the last step.
    """
    text = _SURROGATES.sub("", text or "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            f"Reading {path.name} needs pypdf (pip install pypdf), or convert "
            f"the paper to text first."
        ) from exc

    reader = PdfReader(str(path))
    pages: List[str] = []
    for i, page in enumerate(reader.pages, 1):
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            logger.warning("%s: page %d could not be extracted — skipped", path.name, i)
    return _clean("\n\n".join(pages))


def _read_text(path: Path) -> str:
    return _clean(path.read_text(encoding="utf-8", errors="replace"))


def _read_any(path: Path) -> str:
    if path.suffix.lower() == PDF_SUFFIX:
        return _read_pdf(path)
    return _read_text(path)


# ---------------------------------------------------------------------------
# Titles
# ---------------------------------------------------------------------------


def _infer_title(text: str, path: Path) -> str:
    """Best-effort title: ``\\title{...}`` if present, else the first real line.

    Deliberately cheap and fallible — the title is only used to label the report
    and to head the prompt, so a wrong guess costs nothing and the caller can
    always pass ``title=`` explicitly.
    """
    # Searched over the whole text, not just the head: in a LaTeX source tree
    # the file declaring \title is rarely the one that sorts first.
    match = _TEX_TITLE.search(text)
    if match:
        title = re.sub(r"\\\\|\s+", " ", match.group(1))
        title = re.sub(r"\\[a-zA-Z]+\s*", "", title).strip(" {}")
        if title:
            return title

    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        # Skip comments (including our own source-file separators), preprint
        # banners, arXiv stamps and other boilerplate.
        if (
            len(line) < 8
            or line.startswith("%")
            or line.lower().startswith(("arxiv:", "preprint", "under review"))
        ):
            continue
        return line[:300]
    return path.stem


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_document(
    path: str | Path,
    *,
    paper_id: Optional[str] = None,
    title: Optional[str] = None,
) -> Document:
    """Load exactly one document from a file (or a source directory)."""
    documents = load_documents(path, paper_id=paper_id, title=title)
    if not documents:
        raise ValueError(f"No readable paper text found at {path}")
    if len(documents) > 1:
        raise ValueError(
            f"{path} contains {len(documents)} PDFs; use load_documents() to audit them all"
        )
    return documents[0]


def load_documents(
    path: str | Path,
    *,
    paper_id: Optional[str] = None,
    title: Optional[str] = None,
) -> List[Document]:
    """Load one or more documents from *path* (see the module docstring)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Paper not found: {path}")

    if path.is_file():
        return [_document_from_file(path, paper_id=paper_id, title=title)]

    pdfs = sorted(p for p in path.iterdir() if p.suffix.lower() == PDF_SUFFIX)
    if pdfs:
        logger.info("%s: %d PDF(s) — auditing each as its own paper", path, len(pdfs))
        return [_document_from_file(p) for p in pdfs]

    sources = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES
    )
    if not sources:
        raise ValueError(
            f"{path} holds no PDF or {'/'.join(TEXT_SUFFIXES)} files to read"
        )
    logger.info("%s: concatenating %d source file(s) into one paper", path, len(sources))
    text = _clean("\n\n".join(
        f"% ---- {p.relative_to(path)} ----\n{_read_text(p)}" for p in sources
    ))
    return [Document(
        paper_id=paper_id or _slug(path.name),
        full_text=text,
        title=title or _infer_title(text, path),
        source_path=str(path),
        metadata={"n_source_files": len(sources),
                  "source_files": [str(p.relative_to(path)) for p in sources]},
    )]


def _document_from_file(
    path: Path,
    *,
    paper_id: Optional[str] = None,
    title: Optional[str] = None,
) -> Document:
    text = _read_any(path)
    if not text.strip():
        raise ValueError(
            f"{path} yielded no text. A scanned or image-only PDF needs OCR before auditing."
        )
    return Document(
        paper_id=paper_id or _slug(path.stem),
        full_text=text,
        title=title or _infer_title(text, path),
        source_path=str(path),
        metadata={"format": path.suffix.lower().lstrip(".")},
    )


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "paper"
