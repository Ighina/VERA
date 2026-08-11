"""
"In the wild" error mining and verification (REVISED_PLAN.md).

Unlike ``vera.pipeline``, nothing here is conditioned on a pre-defined error
taxonomy: errors are free-text records recovered from peer reviews and from
LLM verifiers reading the paper, and the taxonomy is *induced* afterwards
(see ``vera.cluster``).
"""

from vera.wild.schema import ErrorRecord, CONDITIONS, SOURCES

__all__ = ["ErrorRecord", "CONDITIONS", "SOURCES"]
