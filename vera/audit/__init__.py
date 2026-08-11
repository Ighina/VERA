"""
Auditing a single academic paper against a taxonomy with one or more LLMs.

    from vera.audit import run_audit, write_audit
    from vera.data.document import load_document
    from vera.providers.registry import create_provider
    from vera import taxonomy as taxonomies

    document = load_document("paper.pdf")
    name, modules = taxonomies.load("paperaudit")
    providers = [create_provider("claude"), create_provider("openai")]

    result = run_audit(document, providers, modules, taxonomy_name=name)
    write_audit(result, "output", modules)

The CLI entry point is ``python run.py audit --paper <path>``.
"""

from vera.audit.pipeline import AuditResult, ConsensusGroup, ProviderAudit, run_audit
from vera.audit.report import render_report, write_audit

__all__ = [
    "AuditResult",
    "ConsensusGroup",
    "ProviderAudit",
    "run_audit",
    "render_report",
    "write_audit",
]
