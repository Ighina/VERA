"""
End-to-end orchestration of the two induction routes.

Both return the same envelope — ``{"route", "assignments", "taxonomy", ...}``
— so :mod:`vera.cluster.compare` and :mod:`vera.wild.baseline` can consume
either without caring which produced it.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from vera.cluster import algorithms, llm_cluster
from vera.cluster.embeddings import get_embedder
from vera.providers.base import BaseProvider
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)


def embedding_route(
    records: List[ErrorRecord],
    *,
    embedder_name: str = "auto",
    embedder_model: Optional[str] = None,
    algorithm: str = "kmeans",
    k: Optional[int] = None,
    k_range: Sequence[int] = range(3, 26),
    criterion: str = "silhouette",
    with_stability: bool = True,
    cache_dir: Optional[str] = None,
    label_provider: Optional[BaseProvider] = None,
    n_representatives: int = 8,
    random_state: int = 0,
    **params: Any,
) -> Dict[str, Any]:
    """Embed, sweep k, cluster, and (optionally) name the clusters."""
    if not records:
        return {"route": "embedding", "assignments": {}, "taxonomy": [], "sweep": []}

    embedder = get_embedder(embedder_name, model=embedder_model)
    vectors = embedder.encode_cached([r.text for r in records], cache_dir)
    logger.info("Embedded %d errors into %d dims via %s",
                vectors.shape[0], vectors.shape[1], embedder.name)

    sweep_rows = algorithms.sweep(
        vectors,
        algorithm=algorithm,
        k_range=k_range,
        with_stability=with_stability,
        random_state=random_state,
        **params,
    )

    chosen_k = k
    if algorithms.needs_k(algorithm) and chosen_k is None:
        chosen_k = algorithms.pick_k(sweep_rows, criterion=criterion)
        if chosen_k is None:
            chosen_k = min(10, max(2, len(records) // 10))
            logger.warning("Model selection produced no k; falling back to k=%d", chosen_k)
        else:
            logger.info("Selected k=%d by %s (see the full sweep before trusting it)",
                        chosen_k, criterion)

    labels = algorithms.cluster(
        vectors, algorithm=algorithm, k=chosen_k, random_state=random_state, **params
    )
    scores = algorithms.internal_scores(vectors, labels)
    representatives = algorithms.medoids(vectors, labels, n_per_cluster=n_representatives)

    assignments: Dict[str, Dict[str, Any]] = {}
    for record, label in zip(records, labels):
        category = "noise" if int(label) == -1 else f"c{int(label)}"
        assignments[record.error_id] = {"category_id": category, "confidence": 1.0}

    result: Dict[str, Any] = {
        "route": "embedding",
        "embedder": embedder.name,
        "embedder_model": embedder.model,
        "algorithm": algorithm,
        "k": chosen_k,
        "selection_criterion": criterion,
        "sweep": sweep_rows,
        "scores": scores,
        "assignments": assignments,
        "labels": {r.error_id: int(l) for r, l in zip(records, labels)},
        "taxonomy": [],
    }

    if label_provider is not None:
        named = llm_cluster.label_clusters(records, labels, representatives, label_provider)
        result["cluster_labels"] = named
        result["taxonomy"] = [
            {
                "id": f"c{info['cluster']}" if info["cluster"] != -1 else "noise",
                "name": info["name"],
                "criterion": info["criterion"],
                "parent": "",
                "absorbed": [],
                "coherent": info["coherent"],
            }
            for info in named.values()
        ]
        incoherent = [i for i in named.values() if not i["coherent"]]
        if incoherent:
            logger.info(
                "%d/%d clusters were judged incoherent: treat the induced "
                "categories accordingly", len(incoherent), len(named),
            )
    else:
        result["taxonomy"] = [
            {"id": f"c{c}", "name": f"Cluster {c}", "criterion": "", "parent": "", "absorbed": []}
            for c in sorted({int(l) for l in labels if int(l) != -1})
        ]

    return result


def llm_route(
    records: List[ErrorRecord],
    provider: BaseProvider,
    **kwargs: Any,
) -> Dict[str, Any]:
    """The LLM-judge induction route (thin wrapper, for symmetry)."""
    return llm_cluster.induce_taxonomy(records, provider, **kwargs)
