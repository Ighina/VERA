"""
OpenReview loader — fetches rejected submissions and their reviews live
from the OpenReview API v2 (works for ICLR 2024+, whose rejected
submissions and reviews are public).

For each paper we build the unified sample schema:
  - full_text:  text extracted from the submission PDF (via pypdf), or
                title + abstract as a fallback when the PDF is unavailable
  - full_review: all official reviews concatenated (scores + free text)

Everything fetched is cached under ``cache_dir`` so repeated runs are
offline after the first pass.

NOTE: OpenReview now blocks anonymous API access with a challenge
("ChallengeRequiredError").  Set the environment variables
``OPENREVIEW_USERNAME`` and ``OPENREVIEW_PASSWORD`` (a free OpenReview
account) so the loader can authenticate.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

API_BASE = "https://api2.openreview.net"
PDF_BASE = "https://openreview.net/pdf"

DEFAULT_VENUES = [
    "ICLR.cc/2024/Conference",
    "ICLR.cc/2025/Conference",
]

# Review content fields that are numeric/categorical scores (rendered as
# bullet lines) vs. long free text (rendered as paragraphs).
_LONG_FIELDS = ("summary", "strengths", "weaknesses", "questions", "review", "comment")


class TransientFetchError(Exception):
    """A fetch failed for a reason that may succeed later (429/5xx/network).

    Distinguished from a genuine "this paper is unusable" outcome because the
    two must be cached differently: caching a rate-limited fetch as a negative
    silently removes the paper from every future run.
    """


# Statuses worth retrying rather than treating as the paper's verdict.
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def _request(session, method: str, url: str, *, attempts: int = 6, **kwargs):
    """Issue a request, backing off on throttling and transient server errors."""
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            resp = session.request(method, url, timeout=120, **kwargs)
        except Exception as exc:  # connection reset, read timeout, ...
            if attempt == attempts:
                raise TransientFetchError(f"{method} {url}: {exc}") from exc
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
            continue

        if resp.status_code == 403 and "Challenge" in resp.text:
            raise PermissionError(
                "OpenReview blocked anonymous API access (challenge required). "
                "Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD (a free "
                "openreview.net account) so VERA can authenticate."
            )
        if resp.status_code == 401:
            # Long corpus runs outlive the auth token.  Refresh it and retry
            # rather than letting a 401 be mistaken for a verdict on the paper.
            relogin = getattr(session, "_vera_relogin", None)
            if relogin is None or attempt == attempts:
                raise TransientFetchError(f"{method} {url}: HTTP 401 (not authenticated)")
            logger.warning("OpenReview token rejected — re-authenticating (attempt %d/%d)",
                           attempt, attempts)
            try:
                relogin()
            except Exception as exc:
                raise TransientFetchError(f"re-login failed: {exc}") from exc
            continue

        if resp.status_code in _RETRY_STATUS:
            if attempt == attempts:
                raise TransientFetchError(
                    f"{method} {url}: HTTP {resp.status_code} after {attempts} attempts"
                )
            # Honour Retry-After when the server sends one.
            wait = delay
            header = resp.headers.get("Retry-After", "")
            if header.strip().isdigit():
                wait = max(wait, float(header.strip()))
            logger.warning("OpenReview HTTP %s — retrying in %.0fs (attempt %d/%d)",
                           resp.status_code, wait, attempt, attempts)
            time.sleep(wait)
            delay = min(delay * 2, 60.0)
            continue

        resp.raise_for_status()
        return resp
    raise TransientFetchError(f"{method} {url}: retries exhausted")


def _get(session, url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    return _request(session, "GET", url, params=params).json()


def build_session():
    """An authenticated, retry-aware OpenReview session.

    Shared with :mod:`vera.data.versions` so that both the corpus loader and
    the version resolver use the same auth, backoff and token-refresh policy —
    OpenReview rate-limits by IP, and two independently written clients would
    throttle each other.
    """
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = "VERA-benchmark/0.1 (research; peer-review analysis)"
    _login(session)
    # Lets _request refresh an expired token mid-run (see the 401 branch).
    session._vera_relogin = lambda: _login(session)  # type: ignore[attr-defined]
    return session


def _login(session) -> bool:
    """Authenticate against OpenReview if credentials are available.

    Returns True when an auth token was obtained.
    """
    import os

    username = os.environ.get("OPENREVIEW_USERNAME", "")
    password = os.environ.get("OPENREVIEW_PASSWORD", "")
    if not username or not password:
        logger.warning(
            "OPENREVIEW_USERNAME / OPENREVIEW_PASSWORD not set — trying "
            "anonymous access (OpenReview may reject it with a challenge)."
        )
        return False
    resp = session.post(
        f"{API_BASE}/login",
        json={"id": username, "password": password},
        timeout=60,
    )
    resp.raise_for_status()
    token = resp.json().get("token", "")
    if not token:
        raise RuntimeError("OpenReview login succeeded but returned no token")
    session.headers["Authorization"] = f"Bearer {token}"
    logger.info("Authenticated with OpenReview as %s", username)
    return True


def _strip_surrogates(text: str) -> str:
    """Drop unpaired UTF-16 surrogates.

    PDF extraction yields them for some maths glyphs (e.g. 𝑥 as a lone
    \\ud835).  Python tolerates them in a str, but json.dump to a UTF-8 file
    raises, which would abort a whole corpus fetch over one bad character.
    """
    return _SURROGATES.sub("", text) if text else text


_SURROGATES = re.compile(r"[\ud800-\udfff]")


def _unwrap(value: Any) -> Any:
    """OpenReview v2 wraps content values as {'value': ...}."""
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _iter_notes(session, params: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Paginate through /notes results."""
    offset = 0
    while True:
        page = _get(session, f"{API_BASE}/notes", {**params, "limit": 1000, "offset": offset})
        notes = page.get("notes", [])
        if not notes:
            return
        yield from notes
        offset += len(notes)
        if offset >= page.get("count", 0):
            return
        time.sleep(0.2)  # be polite to the API


def _fetch_pdf_text(session, note_id: str) -> str:
    """Download the submission PDF and extract its text."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf not installed — falling back to title+abstract only")
        return ""

    resp = _request(session, "GET", PDF_BASE, params={"id": note_id})
    reader = PdfReader(io.BytesIO(resp.content))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            continue
    text = "\n\n".join(pages)
    # Collapse the worst PDF-extraction artefacts
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return _strip_surrogates(text).strip()


def _split_reviews(reviews: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Render each official review separately (scores first, then long fields).

    Per-reviewer isolation is required by the mining stage (REVISED_PLAN.md
    §E1); ``full_review`` is rebuilt from these blocks for the legacy pipeline.
    """
    blocks: List[Dict[str, Any]] = []
    for i, rev in enumerate(reviews):
        content = {k: _unwrap(v) for k, v in (rev.get("content") or {}).items()}
        lines: List[str] = [f"### Review {i + 1}"]
        scores: Dict[str, Any] = {}
        for key in sorted(content):
            if key in _LONG_FIELDS:
                continue
            val = content[key]
            if val is not None and str(val).strip():
                lines.append(f"- **{key}**: {val}")
                scores[key] = val
        for key in _LONG_FIELDS:
            val = content.get(key)
            if val and str(val).strip():
                lines.append(f"\n**{key.capitalize()}**:\n{val}")
        blocks.append({
            "reviewer_id": str(rev.get("id") or f"R{i + 1}"),
            "text": "\n".join(lines),
            "scores": scores,
            # Posting time (ms since epoch). Kept because it is what pins down
            # *which revision of the PDF this reviewer read* — see
            # :mod:`vera.data.versions`.  Caches written before this field
            # existed simply lack it, and the resolver refetches it.
            "cdate": rev.get("cdate") or rev.get("tcdate"),
        })
    return blocks


def _join_reviews(blocks: List[Dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(b["text"] for b in blocks)


def load_openreview_samples(
    *,
    venues: Optional[List[str]] = None,
    only_rejected: bool = True,
    cache_dir: str | Path = "data/openreview_cache",
    max_papers: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield unified samples for the given OpenReview venues.

    Parameters
    ----------
    venues:
        Base venue ids, e.g. ``["ICLR.cc/2024/Conference"]``.  With
        ``only_rejected`` (default) the loader queries the venue's
        ``Rejected_Submission`` group; otherwise the accepted venue id.
    cache_dir:
        Per-paper JSON cache; repeated runs skip the network entirely.
    max_papers:
        Stop after this many yielded samples (across all venues).
    """
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "The 'requests' package is required for the openreview dataset: "
            "pip install requests"
        ) from exc

    venues = venues or DEFAULT_VENUES
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    session = build_session()

    yielded = 0
    transient = 0
    for venue in venues:
        venueid = f"{venue}/Rejected_Submission" if only_rejected else venue
        conf_slug = venue.replace("/", "_").replace(".", "_")
        logger.info("Fetching OpenReview submissions for venueid=%s", venueid)

        try:
            notes = list(_iter_notes(session, {"content.venueid": venueid}))
        except PermissionError:
            raise  # missing credentials — no point trying other venues
        except Exception:
            logger.exception("Failed to list submissions for %s", venueid)
            continue

        logger.info("%s: %d submissions", venueid, len(notes))

        for note in notes:
            if max_papers is not None and yielded >= max_papers:
                return

            note_id = note.get("id", "")
            cache_path = cache_dir / f"{conf_slug}__{note_id}.json"

            if cache_path.is_file():
                try:
                    with open(cache_path, encoding="utf-8") as fh:
                        sample = json.load(fh)
                except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                    # A cache file truncated by an earlier crash must not abort
                    # the corpus: drop it and re-fetch below.
                    logger.warning("Corrupt cache entry %s — refetching", cache_path.name)
                    cache_path.unlink(missing_ok=True)
                    sample = None
                if sample is None:
                    pass  # fall through to the fetch
                elif sample:  # empty dict = cached negative (no reviews / no text)
                    if not sample.get("reviews"):
                        # Cache written before per-reviewer blocks existed.
                        from vera.data.loader import split_full_review

                        sample["reviews"] = split_full_review(sample.get("full_review", ""))
                    yielded += 1
                    yield sample
                    continue
                else:
                    continue

            try:
                sample = _build_sample(session, note, venue, only_rejected)
            except TransientFetchError as exc:
                # Leave no cache file at all: the paper stays eligible for the
                # next run instead of being written off as unusable.
                transient += 1
                logger.warning("Transient fetch failure for %s (%s) — not cached",
                               note_id, exc)
                continue

            # Serialise fully before touching the destination, then rename:
            # a crash mid-write must never leave a half-written entry that
            # poisons every later run.
            blob = json.dumps(sample or {}, ensure_ascii=False)
            tmp_path = cache_path.with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(blob)
            os.replace(tmp_path, cache_path)

            if sample:
                yielded += 1
                yield sample

    if transient:
        logger.warning(
            "OpenReview: %d paper(s) skipped on transient failures and left "
            "uncached — re-run to pick them up", transient,
        )
    logger.info("OpenReview loading complete: %d samples yielded", yielded)


def _build_sample(
    session, note: Dict[str, Any], venue: str, only_rejected: bool
) -> Optional[Dict[str, Any]]:
    """Fetch reviews + PDF text for one submission; None if unusable."""
    note_id = note.get("id", "")
    content = {k: _unwrap(v) for k, v in (note.get("content") or {}).items()}
    title = _strip_surrogates(str(content.get("title") or ""))
    abstract = _strip_surrogates(str(content.get("abstract") or ""))

    # --- Reviews: all forum notes whose invitation is an Official_Review ---
    try:
        forum_notes = list(_iter_notes(session, {"forum": note_id}))
    except TransientFetchError:
        raise  # not this paper's verdict — must not be cached as a negative
    except Exception as exc:
        # Any failure to *fetch* is evidence about the network, never about
        # the paper.  Only a successful fetch can conclude "unusable", so an
        # unexpected error is transient by default and leaves no cache entry.
        logger.warning("Failed to fetch forum for %s (%s) — treating as transient",
                       note_id, exc)
        raise TransientFetchError(f"forum fetch for {note_id}: {exc}") from exc

    reviews = [
        n for n in forum_notes
        if any(inv.endswith("Official_Review") for inv in n.get("invitations", []))
    ]
    if not reviews:
        logger.debug("No official reviews for %s — skipped", note_id)
        return None

    review_blocks = _split_reviews(reviews)
    for block in review_blocks:
        block["text"] = _strip_surrogates(block["text"])
    full_review = _strip_surrogates(_join_reviews(review_blocks))
    if len(full_review.strip()) < 50:
        return None

    # --- Paper text: PDF extraction with title+abstract fallback ---
    try:
        full_text = _fetch_pdf_text(session, note_id)
    except TransientFetchError:
        # Falling back to the abstract here would cache a throttled paper as
        # permanently abstract-only, quietly crippling the verify conditions.
        raise
    except Exception:
        logger.warning("PDF fetch/extraction failed for %s — using abstract", note_id)
        full_text = ""
    if len(full_text.strip()) < 500:
        full_text = f"# {title}\n\n**Abstract**: {abstract}"
    if len(full_text.strip()) < 100:
        return None

    conference = venue.split("/")[0].split(".")[0].lower() + "_" + venue.split("/")[1]

    return {
        "paper_id": f"{conference}/{note_id}",
        "full_text": full_text.strip(),
        "full_review": full_review.strip(),
        "reviews": review_blocks,
        "metadata": {
            "conference": conference,
            "split": "all",
            "title": title,
            "authors": content.get("authors") or [],
            "year": _safe_year(venue),
            "accepted": False if only_rejected else None,
            "source": "openreview",
            "forum_id": note_id,
            "forum_url": f"https://openreview.net/forum?id={note_id}",
            "num_reviews": len(reviews),
            "num_sections": 0,
            # The PDF text above is the *current* revision. Version-aware runs
            # re-resolve it from the review timestamps (vera.data.versions).
            "pdf_version": "current",
        },
    }


def _safe_year(venue: str) -> Optional[int]:
    m = re.search(r"/(\d{4})/", venue)
    return int(m.group(1)) if m else None
