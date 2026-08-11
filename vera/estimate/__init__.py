"""
Estimating how complete and how accurate the human reference is.

The benchmark measures systems *against* the reviewer reference.  This package
asks the prior question — how good is that reference? — using the blind LLM arm
as a second, independent discovery channel (OPENAI_NEW_METRICS_PLAN).

    python run.py candidates          # build the H u L universe with votes
    python run.py estimate            # capture-recapture + Bayesian LCA

Nothing here feeds back into the reference or the benchmark.  That separation is
the point: the reference stays a fixed, immutable evaluation target, and this
layer reports on it from outside.
"""

from vera.estimate.candidates import Candidate, build_candidates, pattern_table
from vera.estimate.estimators import (
    LCAPrior,
    capture_recapture,
    dependence_bracket,
    fit_lca,
)

__all__ = [
    "Candidate",
    "build_candidates",
    "pattern_table",
    "capture_recapture",
    "fit_lca",
    "dependence_bracket",
    "LCAPrior",
]
