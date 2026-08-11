"""
Auditing one paper with one or more models.

One audit is one LLM call per model: every model sees the same paper and the
same taxonomy, and they are run concurrently because they are independent.  A
model that fails (API error, unparseable reply) is recorded as failed and the
audit continues with the rest — a three-model audit must not be lost to one
timeout.

When more than one model is used, the findings are aligned across models with
the matcher from :mod:`vera.wild.matching`, so the report can say *which errors
were found independently by several models*.  That corroboration is the whole
reason to run an ensemble: single-model findings on a paper have no external
check on them, and cross-model agreement is the cheapest one available.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from vera.audit import prompts
from vera.data.document import Document
from vera.providers.base import BaseProvider
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"fatal": 0, "major": 1, "minor": 2, "cosmetic": 3, "": 4}


@dataclass
class ProviderAudit:
    """What one model returned for one paper."""

    provider: str
    findings: List[ErrorRecord] = field(default_factory=list)
    module_coverage: List[Dict[str, str]] = field(default_factory=list)
    ok: bool = True
    error: str = ""
    elapsed_s: float = 0.0
    raw: str = ""            # the unparsed reply, kept for debugging

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "ok": self.ok,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 2),
            "n_findings": len(self.findings),
            "module_coverage": self.module_coverage,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class ConsensusGroup:
    """One distinct error, as reported by one or more models."""

    representative: str
    error_ids: List[str] = field(default_factory=list)
    providers: List[str] = field(default_factory=list)
    module_ids: List[str] = field(default_factory=list)
    severity: str = ""
    location: str = ""
    max_confidence: float = 0.0

    @property
    def n_providers(self) -> int:
        return len(self.providers)

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "n_providers": self.n_providers}


@dataclass
class AuditResult:
    """Everything one audit produced."""

    paper_id: str
    paper_title: str = ""
    source_path: str = ""
    n_chars: int = 0
    taxonomy_name: str = ""
    module_ids: List[str] = field(default_factory=list)
    audits: List[ProviderAudit] = field(default_factory=list)
    consensus: List[ConsensusGroup] = field(default_factory=list)
    consensus_note: str = ""
    timestamp: str = ""
    elapsed_s: float = 0.0

    @property
    def findings(self) -> List[ErrorRecord]:
        """Every finding from every model that succeeded."""
        return [f for a in self.audits for f in a.findings]

    @property
    def ok_providers(self) -> List[str]:
        return [a.provider for a in self.audits if a.ok]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "paper_title": self.paper_title,
            "source_path": self.source_path,
            "n_chars": self.n_chars,
            "taxonomy": self.taxonomy_name,
            "module_ids": self.module_ids,
            "timestamp": self.timestamp,
            "elapsed_s": round(self.elapsed_s, 2),
            "providers": [a.provider for a in self.audits],
            "failed_providers": [a.provider for a in self.audits if not a.ok],
            "n_findings": len(self.findings),
            "consensus_note": self.consensus_note,
            "consensus": [c.to_dict() for c in self.consensus],
            "audits": [a.to_dict() for a in self.audits],
        }


# ---------------------------------------------------------------------------
# Running an audit
# ---------------------------------------------------------------------------


def run_audit(
    document: Document,
    providers: List[BaseProvider],
    taxonomy: List[Dict[str, Any]],
    *,
    taxonomy_name: str = "",
    concurrency: Optional[int] = None,
    consensus: bool = True,
    matcher_kind: str = "embedding",
    match_threshold: float = 0.72,
    related_threshold: float = 0.60,
    judge_provider: Optional[BaseProvider] = None,
    cache_dir: Optional[str] = None,
    max_paper_chars: int = 0,
) -> AuditResult:
    """Audit *document* against *taxonomy* with every provider in *providers*."""
    if not providers:
        raise ValueError("run_audit needs at least one provider")
    if not taxonomy:
        raise ValueError("run_audit needs a taxonomy")

    system_prompt = prompts.build_audit_system_prompt(taxonomy, taxonomy_name=taxonomy_name)
    user_prompt = prompts.build_audit_user_prompt(
        document.full_text, paper_title=document.title, max_chars=max_paper_chars
    )
    metadata = {
        "paper_title": document.title,
        "source_path": document.source_path,
        "taxonomy": taxonomy_name,
    }

    logger.info(
        "Auditing %s (%d chars) against '%s' (%d modules) with %d model(s): %s",
        document.paper_id, document.n_chars, taxonomy_name or "taxonomy",
        len(taxonomy), len(providers), ", ".join(p.name for p in providers),
    )

    started = time.time()

    def audit_with(provider: BaseProvider) -> ProviderAudit:
        t0 = time.time()
        raw = provider.complete(system_prompt, user_prompt, context=document.paper_id)
        elapsed = time.time() - t0
        if not raw.strip():
            logger.error("%s: no response for %s", provider.name, document.paper_id)
            return ProviderAudit(
                provider=provider.name, ok=False, elapsed_s=elapsed,
                error="the API call failed or returned nothing (see the log above)",
                module_coverage=_unreported(taxonomy, "The model returned no response."),
            )

        findings, coverage = prompts.parse_audit_response(
            raw,
            paper_id=document.paper_id,
            extractor=provider.name,
            taxonomy=taxonomy,
            metadata=metadata,
        )
        unreported = all(c["verdict"] == "unreported" for c in coverage)
        if not findings and unreported:
            logger.error(
                "%s: reply could not be parsed for %s (%d chars) — likely truncated; "
                "raise --max-tokens",
                provider.name, document.paper_id, len(raw),
            )
            return ProviderAudit(
                provider=provider.name, ok=False, elapsed_s=elapsed, raw=raw,
                error="the reply was not valid audit JSON (truncated or off-format)",
                module_coverage=coverage,
            )

        logger.info(
            "%s: %d finding(s) for %s in %.1fs",
            provider.name, len(findings), document.paper_id, elapsed,
        )
        return ProviderAudit(
            provider=provider.name, findings=findings, module_coverage=coverage,
            elapsed_s=elapsed, raw=raw,
        )

    workers = max(1, min(concurrency or len(providers), len(providers)))
    if workers == 1:
        audits = [audit_with(p) for p in providers]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            audits = list(pool.map(audit_with, providers))

    result = AuditResult(
        paper_id=document.paper_id,
        paper_title=document.title,
        source_path=document.source_path,
        n_chars=document.n_chars,
        taxonomy_name=taxonomy_name,
        module_ids=[m["id"] for m in taxonomy],
        audits=audits,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        elapsed_s=time.time() - started,
    )

    if not consensus:
        result.consensus_note = "Cross-model alignment was skipped (--no-consensus)."
    else:
        result.consensus, result.consensus_note = _build_consensus(
            result,
            matcher_kind=matcher_kind,
            match_threshold=match_threshold,
            related_threshold=related_threshold,
            judge_provider=judge_provider,
            cache_dir=cache_dir,
        )
    return result


def _unreported(taxonomy: List[Dict[str, Any]], note: str) -> List[Dict[str, str]]:
    return [{"module_id": m["id"], "verdict": "unreported", "note": note} for m in taxonomy]


# ---------------------------------------------------------------------------
# Cross-model consensus
# ---------------------------------------------------------------------------


def _build_consensus(
    result: AuditResult,
    *,
    matcher_kind: str,
    match_threshold: float,
    related_threshold: float,
    judge_provider: Optional[BaseProvider],
    cache_dir: Optional[str],
) -> tuple[List[ConsensusGroup], str]:
    """Align findings across models. Returns ``(groups, note)``.

    Degrades to one group per finding rather than failing: an audit is still
    worth reading without corroboration counts, and the embedding backend can
    legitimately be unavailable.
    """
    records = result.findings
    if not records:
        return [], "No findings to align."
    n_ok = len(result.ok_providers)
    if n_ok < 2:
        return _singletons(records), "Single model — nothing to corroborate against."

    try:
        from vera.wild.matching import align_paper, build_matcher

        matcher = build_matcher(
            matcher_kind,
            provider=judge_provider,
            threshold=match_threshold,
            related_threshold=related_threshold,
            cache_dir=cache_dir,
        )
        components, _ = align_paper(records, matcher)
    except Exception as exc:
        logger.warning("Cross-model alignment unavailable (%s) — reporting findings unmerged", exc)
        return _singletons(records), f"Alignment unavailable ({exc}); findings are not merged."

    by_id = {r.error_id: r for r in records}
    groups: List[ConsensusGroup] = []
    for component in components:
        members = [by_id[e] for e in component.error_ids if e in by_id]
        if not members:
            continue
        groups.append(_group(members))

    return _sorted(groups), (
        f"Aligned with the {matcher.name} matcher across {n_ok} models."
    )


def _singletons(records: List[ErrorRecord]) -> List[ConsensusGroup]:
    return _sorted([_group([r]) for r in records])


def _group(members: List[ErrorRecord]) -> ConsensusGroup:
    best = max(members, key=lambda r: r.confidence)
    return ConsensusGroup(
        representative=best.claim,
        error_ids=[m.error_id for m in members],
        providers=sorted({m.extractor for m in members}),
        module_ids=sorted({m.module_id for m in members if m.module_id}),
        severity=min((m.severity for m in members), key=lambda s: SEVERITY_ORDER.get(s, 4), default=""),
        location=best.location,
        max_confidence=max(m.confidence for m in members),
    )


def _sorted(groups: List[ConsensusGroup]) -> List[ConsensusGroup]:
    """Most corroborated first, then most severe, then most confident."""
    return sorted(
        groups,
        key=lambda g: (-g.n_providers, SEVERITY_ORDER.get(g.severity, 4), -g.max_confidence),
    )
