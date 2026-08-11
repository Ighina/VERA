"""
Resolving *which revision of a paper the reviewers actually read*, and
fetching that revision's PDF.

Why this exists
---------------
:mod:`vera.data.openreview_loader` downloads ``/pdf?id=<forum>``, which is
whatever revision is current **today**.  For a rejected ICLR submission that is
usually a post-rebuttal revision — a paper the reviewers never saw.  Verifying
that text against errors mined from those reviews compares a model's reading of
one document with humans' reading of another, and every error the authors fixed
during the discussion period becomes a spurious "the reviewers found it and the
LLM did not".

So the version is resolved from timestamps: take the PDF revision that was
current at the moment the reviews were written.

On "did all reviewers read the same version"
--------------------------------------------
Usually, but not reliably, and the pipeline should not assume it.  On OpenReview
authors may post revisions while reviews are being written, and reviews of one
paper are not posted simultaneously.  So this module resolves a version and
*also* reports whether the assumption held for that paper:
``revised_during_review`` is true when a PDF revision landed strictly between
the earliest and the latest review.  Papers with that flag are the ones where a
single paper text cannot represent what all reviewers saw, and it is a
per-paper measurement rather than a modelling assumption.

Policies (``--paper-version``)

    earliest_review  the last revision at or before the FIRST review — the
                     version every reviewer certainly had.  Default: it is the
                     only choice that is safe when a paper was revised
                     mid-review.
    latest_review    the last revision at or before the LAST review.
    submission       the original submission (first revision).
    current          today's PDF — the pre-existing behaviour, kept for
                     comparison.

Disk
----
PDFs are downloaded to a temporary file, read, and deleted; pass ``keep_dir``
(CLI: ``--keep-pdfs DIR``) to retain them.  Extracted *text* is cached (a few
hundred KB per paper against several MB for the PDF), which is what makes a
resumed run cheap; ``--no-text-cache`` disables that too.

API endpoints
-------------
Taken from the official ``openreview-py`` client: revisions are note edits
(``GET /notes/edits?note.id=<id>``), and a revision's PDF is an attachment of
its edit.  Because the exact attachment URL has varied across API versions,
:meth:`OpenReviewVersions.download_pdf` tries the known forms in order and
accepts the first response that is really a PDF.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

logger = logging.getLogger(__name__)

API_BASE = "https://api2.openreview.net"
WEB_BASE = "https://openreview.net"

POLICIES = ("earliest_review", "latest_review", "submission", "current")
DEFAULT_POLICY = "earliest_review"

_PDF_MAGIC = b"%PDF"


@dataclass
class Revision:
    """One edit of a submission note that carried a PDF."""

    edit_id: str
    tcdate: Optional[int] = None       # ms since epoch
    pdf_ref: str = ""                  # the content.pdf value, when present

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VersionInfo:
    """Which revision was chosen for a paper, and how sound that choice is."""

    forum_id: str
    policy: str = DEFAULT_POLICY
    edit_id: str = ""                  # "" => the current PDF
    pdf_ref: str = ""                  # the chosen revision's content.pdf value
    revision_time: Optional[int] = None
    target_time: Optional[int] = None  # the review timestamp resolved against
    n_revisions: int = 0
    review_times: Dict[str, int] = field(default_factory=dict)
    revised_during_review: bool = False
    resolved: bool = False             # False => fell back to the current PDF
    note: str = ""
    source_url: str = ""               # filled in by download_pdf

    @property
    def label(self) -> str:
        return f"{self.policy}:{self.edit_id or 'current'}"

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "label": self.label}


class OpenReviewVersions:
    """Resolve and fetch paper revisions, with an on-disk metadata cache.

    One instance per run: it holds the authenticated session and the caches, so
    a corpus pass costs at most two API calls per paper (forum notes + edits),
    and none at all on a resumed run.
    """

    def __init__(
        self,
        *,
        cache_dir: str | Path = "data/openreview_versions",
        session=None,
        text_cache: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.text_dir = self.cache_dir / "text"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = session
        self._text_cache = text_cache
        self._meta: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Session / metadata
    # ------------------------------------------------------------------

    @property
    def session(self):
        if self._session is None:
            from vera.data.openreview_loader import build_session

            self._session = build_session()
        return self._session

    def _fetch_meta(self, forum_id: str) -> Dict[str, Any]:
        """Review timestamps and PDF revisions for one forum, cached to disk."""
        if forum_id in self._meta:
            return self._meta[forum_id]

        path = self.cache_dir / f"{forum_id}.json"
        if path.is_file():
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                self._meta[forum_id] = meta
                return meta
            except (json.JSONDecodeError, OSError):
                logger.warning("Corrupt version cache %s — refetching", path.name)
                path.unlink(missing_ok=True)

        from vera.data.openreview_loader import _get, _iter_notes

        review_times: Dict[str, int] = {}
        for note in _iter_notes(self.session, {"forum": forum_id}):
            stamp = note.get("cdate") or note.get("tcdate")
            if stamp:
                review_times[str(note.get("id"))] = int(stamp)

        # Revisions of the submission note itself.  The submission's note id is
        # the forum id, so one query covers it.
        revisions: List[Dict[str, Any]] = []
        payload = _get(self.session, f"{API_BASE}/notes/edits",
                       {"note.id": forum_id, "sort": "tcdate:asc"})
        for edit in payload.get("edits", []) or []:
            content = ((edit.get("note") or {}).get("content") or {})
            pdf = content.get("pdf")
            if isinstance(pdf, dict):
                pdf = pdf.get("value")
            revisions.append(Revision(
                edit_id=str(edit.get("id") or ""),
                tcdate=edit.get("tcdate") or edit.get("tmdate"),
                pdf_ref=str(pdf or ""),
            ).to_dict())

        meta = {"forum_id": forum_id, "note_times": review_times, "revisions": revisions}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        self._meta[forum_id] = meta
        return meta

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def resolve(
        self,
        forum_id: str,
        *,
        review_ids: Optional[Sequence[str]] = None,
        review_times: Optional[Dict[str, int]] = None,
        policy: str = DEFAULT_POLICY,
    ) -> VersionInfo:
        """Pick the revision of *forum_id* that policy says the reviewers read.

        ``review_times`` (from the sample's cached review blocks) avoids one API
        call; when absent, or when it covers none of ``review_ids``, the
        timestamps are fetched.
        """
        if policy not in POLICIES:
            raise ValueError(f"Unknown version policy {policy!r}. Known: {POLICIES}")

        info = VersionInfo(forum_id=forum_id, policy=policy)
        if policy == "current":
            info.note = "Using the current PDF, as asked (--paper-version current)."
            return info

        times = {k: int(v) for k, v in (review_times or {}).items() if v}
        if review_ids is not None:
            times = {k: v for k, v in times.items() if k in set(review_ids)}

        try:
            meta = self._fetch_meta(forum_id)
        except Exception as exc:
            info.note = f"Version metadata unavailable ({exc}); using the current PDF."
            logger.warning("%s: %s", forum_id, info.note)
            return info

        if not times:
            known = meta.get("note_times", {})
            wanted = set(review_ids or known)
            times = {k: int(v) for k, v in known.items() if k in wanted and v}

        info.review_times = times
        revisions = [
            Revision(**r) for r in meta.get("revisions", []) if r.get("tcdate")
        ]
        # Only revisions that actually carried a PDF can be downloaded as one;
        # metadata-only edits (title fixes, withdrawals) are not versions of the
        # paper text.
        pdf_revisions = [r for r in revisions if r.pdf_ref] or revisions
        pdf_revisions.sort(key=lambda r: r.tcdate or 0)
        info.n_revisions = len(pdf_revisions)

        if not pdf_revisions:
            info.note = "No revision history returned; using the current PDF."
            return info

        if policy == "submission":
            chosen = pdf_revisions[0]
            info.target_time = chosen.tcdate
        else:
            if not times:
                info.note = (
                    "No review timestamps available; using the current PDF. "
                    "Re-scrape the paper, or pass --paper-version submission."
                )
                logger.warning("%s: %s", forum_id, info.note)
                return info
            target = min(times.values()) if policy == "earliest_review" else max(times.values())
            info.target_time = target
            eligible = [r for r in pdf_revisions if (r.tcdate or 0) <= target]
            if not eligible:
                # Every recorded revision post-dates the reviews: the original
                # submission is the best available approximation of what was read.
                chosen = pdf_revisions[0]
                info.note = (
                    "All recorded revisions post-date the reviews; "
                    "falling back to the earliest revision."
                )
            else:
                chosen = eligible[-1]

        info.edit_id = chosen.edit_id
        info.pdf_ref = chosen.pdf_ref
        info.revision_time = chosen.tcdate
        info.resolved = bool(chosen.edit_id)

        if times:
            first, last = min(times.values()), max(times.values())
            info.revised_during_review = any(
                first < (r.tcdate or 0) <= last for r in pdf_revisions
            )
            if info.revised_during_review:
                logger.info(
                    "%s: the PDF was revised between the first and last review — "
                    "reviewers did not all read the same version",
                    forum_id,
                )
        if not info.resolved and not info.note:
            info.note = "The chosen revision has no edit id; using the current PDF."
        return info

    # ------------------------------------------------------------------
    # Fetching
    # ------------------------------------------------------------------

    def _candidate_urls(self, info: VersionInfo) -> List[tuple]:
        """Known URL forms for a revision's PDF, best first."""
        candidates: List[tuple] = []
        if info.edit_id:
            # The edit's own content.pdf value is the most direct address when
            # the API gave us one (e.g. "/attachment?id=...&name=pdf").
            if info.pdf_ref.startswith("/"):
                candidates.append((f"{WEB_BASE}{info.pdf_ref}", None))
            candidates += [
                (f"{API_BASE}/attachment", {"id": info.edit_id, "name": "pdf"}),
                (f"{API_BASE}/references/pdf", {"id": info.edit_id}),
                (f"{WEB_BASE}/references/pdf", {"id": info.edit_id}),
                (f"{WEB_BASE}/attachment", {"id": info.edit_id, "name": "pdf"}),
            ]
        candidates.append((f"{WEB_BASE}/pdf", {"id": info.forum_id}))
        return candidates

    def download_pdf(self, info: VersionInfo, dest: str | Path) -> Path:
        """Download the resolved revision to *dest*. Returns the path.

        Falls back through the known URL forms and finally to the current PDF,
        so a paper is never lost to a revision that cannot be addressed; what
        was actually fetched is recorded in ``info.source_url``.
        """
        from vera.data.openreview_loader import _request

        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        errors: List[str] = []

        for url, params in self._candidate_urls(info):
            try:
                resp = _request(self.session, "GET", url, params=params, attempts=3)
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                continue
            body = resp.content
            if not body.startswith(_PDF_MAGIC):
                errors.append(f"{url}: not a PDF ({body[:16]!r})")
                continue
            dest.write_bytes(body)
            info.source_url = resp.url
            if params and params.get("id") == info.forum_id and info.edit_id:
                info.resolved = False
                info.note = (info.note + " " if info.note else "") + (
                    "The revision's PDF could not be addressed; fell back to the "
                    "current PDF."
                )
                logger.warning("%s: %s", info.forum_id, info.note)
            return dest

        raise RuntimeError(
            f"Could not download a PDF for {info.forum_id}: " + "; ".join(errors)
        )

    # ------------------------------------------------------------------
    # The public entry points
    # ------------------------------------------------------------------

    @contextmanager
    def paper_pdf(
        self,
        info: VersionInfo,
        *,
        keep_dir: Optional[str | Path] = None,
    ) -> Iterator[Path]:
        """Yield a path to the resolved PDF, deleting it on exit.

        With ``keep_dir`` the file is written there and kept instead — the
        difference between an audit trail and a full disk.
        """
        if keep_dir:
            path = Path(keep_dir) / f"{info.forum_id}__{info.edit_id or 'current'}.pdf"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                self.download_pdf(info, path)
            yield path
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix="vera_pdf_"))
        path = tmp_dir / f"{info.forum_id}.pdf"
        try:
            self.download_pdf(info, path)
            yield path
        finally:
            # The temp file is the whole point: a corpus run must not leave
            # thousands of PDFs behind, including when a call raises.
            path.unlink(missing_ok=True)
            try:
                tmp_dir.rmdir()
            except OSError:
                logger.debug("Temp dir %s not empty — left in place", tmp_dir)

    def paper_text(
        self,
        forum_id: str,
        *,
        review_ids: Optional[Sequence[str]] = None,
        review_times: Optional[Dict[str, int]] = None,
        policy: str = DEFAULT_POLICY,
        keep_dir: Optional[str | Path] = None,
    ) -> tuple:
        """``(text, VersionInfo)`` for the revision the reviewers read.

        Text is served from the cache when available; otherwise the PDF is
        downloaded to a temporary file, extracted, and the PDF discarded.
        """
        info = self.resolve(
            forum_id, review_ids=review_ids, review_times=review_times, policy=policy
        )

        cache_path = self.text_dir / f"{forum_id}__{info.edit_id or 'current'}.txt"
        if self._text_cache and cache_path.is_file():
            info.source_url = info.source_url or f"cache:{cache_path.name}"
            return cache_path.read_text(encoding="utf-8"), info

        with self.paper_pdf(info, keep_dir=keep_dir) as pdf_path:
            text = extract_pdf_text(pdf_path)

        if self._text_cache and text.strip():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".txt.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, cache_path)
        return text, info


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def extract_pdf_text(path: str | Path) -> str:
    """Extract text from a PDF, cleaned the same way the corpus loader cleans it."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[str] = []
    for i, page in enumerate(reader.pages, 1):
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            logger.debug("%s: page %d not extractable — skipped", path, i)
    text = "\n\n".join(pages)
    text = re.sub(r"[\ud800-\udfff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def forum_id_of(sample: Dict[str, Any]) -> str:
    """The OpenReview forum id of a unified sample.

    Prefers the explicit metadata field, then the forum URL, then the suffix of
    ``paper_id`` (``iclr_2024/030cjlZm4a``) — caches written before the field
    existed only have the last of these.
    """
    meta = sample.get("metadata") or {}
    if meta.get("forum_id"):
        return str(meta["forum_id"])
    match = re.search(r"[?&]id=([A-Za-z0-9_-]+)", str(meta.get("forum_url") or ""))
    if match:
        return match.group(1)
    return str(sample.get("paper_id", "")).split("/")[-1]


def review_times_of(sample: Dict[str, Any]) -> Dict[str, int]:
    """``{review note id: cdate}`` from a sample's cached review blocks."""
    return {
        str(block.get("reviewer_id")): int(block["cdate"])
        for block in (sample.get("reviews") or [])
        if block.get("cdate") and block.get("reviewer_id")
    }
