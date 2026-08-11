"""
Taxonomy induction over observed errors (REVISED_PLAN.md §3.4).

Two independent routes, deliberately kept separate so that agreement between
them is evidence rather than construction:

- ``embeddings`` + ``algorithms``: embed the error statements and cluster them
  with standard algorithms, sweeping k and scoring the sweep;
- ``llm_cluster``: an LLM judge induces categories batch-wise, consolidates
  them, and assigns every error.

``compare`` scores one partition against the other (and against a baseline
taxonomy's module assignment).
"""

from vera.cluster.embeddings import get_embedder, list_embedders
from vera.cluster.algorithms import cluster, list_algorithms, sweep

__all__ = ["get_embedder", "list_embedders", "cluster", "list_algorithms", "sweep"]
