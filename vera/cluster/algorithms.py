"""
Clustering algorithms and model selection for the embedding route.

Everything here returns a plain integer label array with ``-1`` reserved for
noise, so density-based and partitional algorithms are interchangeable
downstream.

On model selection: internal indices (silhouette, Calinski-Harabasz,
Davies-Bouldin) are weak evidence on text embeddings — they routinely prefer
k=2 or k=k_max regardless of structure.  :func:`sweep` therefore returns the
whole curve rather than an argmax, and :func:`stability` (mean ARI across
bootstrap resamples) is provided as the tie-breaker, since a category that
survives resampling is a better candidate for a taxonomy entry than one that
merely has a tight centroid.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Algorithms that need an explicit number of clusters.
_NEEDS_K = ("kmeans", "agglomerative", "agglomerative_cosine", "spectral", "birch")

# Algorithms that discover the number of clusters themselves.
_AUTO_K = ("hdbscan", "dbscan", "agglomerative_threshold")


def list_algorithms() -> List[str]:
    return [*_NEEDS_K, *_AUTO_K]


def needs_k(algorithm: str) -> bool:
    return algorithm in _NEEDS_K


def cluster(
    vectors: np.ndarray,
    *,
    algorithm: str = "kmeans",
    k: Optional[int] = None,
    random_state: int = 0,
    **params: Any,
) -> np.ndarray:
    """Cluster row vectors; returns labels (``-1`` = noise)."""
    n = vectors.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=int)
    if needs_k(algorithm):
        if k is None:
            raise ValueError(f"algorithm '{algorithm}' requires k")
        k = max(1, min(int(k), n))
        if k == 1:
            return np.zeros(n, dtype=int)

    if algorithm == "kmeans":
        from sklearn.cluster import KMeans

        return KMeans(
            n_clusters=k, random_state=random_state, n_init=params.get("n_init", 10)
        ).fit_predict(vectors)

    if algorithm == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering

        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(vectors)

    if algorithm == "agglomerative_cosine":
        return _agglomerative(vectors, n_clusters=k, metric="cosine", linkage="average")

    if algorithm == "agglomerative_threshold":
        return _agglomerative(
            vectors,
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=params.get("distance_threshold", 0.4),
        )

    if algorithm == "spectral":
        from sklearn.cluster import SpectralClustering

        return SpectralClustering(
            n_clusters=k,
            affinity=params.get("affinity", "nearest_neighbors"),
            n_neighbors=min(params.get("n_neighbors", 10), max(2, n - 1)),
            random_state=random_state,
            assign_labels="kmeans",
        ).fit_predict(vectors)

    if algorithm == "birch":
        from sklearn.cluster import Birch

        return Birch(
            n_clusters=k, threshold=params.get("threshold", 0.3)
        ).fit_predict(vectors)

    if algorithm == "dbscan":
        from sklearn.cluster import DBSCAN

        return DBSCAN(
            eps=params.get("eps", 0.35),
            min_samples=params.get("min_samples", 4),
            metric="cosine",
        ).fit_predict(vectors)

    if algorithm == "hdbscan":
        return _hdbscan(vectors, **params)

    raise ValueError(f"Unknown algorithm '{algorithm}'. Known: {list_algorithms()}")


def _agglomerative(
    vectors: np.ndarray,
    *,
    n_clusters: Optional[int],
    metric: str,
    linkage: str,
    distance_threshold: Optional[float] = None,
) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    kwargs: Dict[str, Any] = {
        "n_clusters": n_clusters,
        "linkage": linkage,
        "distance_threshold": distance_threshold,
    }
    try:  # scikit-learn >= 1.2
        return AgglomerativeClustering(metric=metric, **kwargs).fit_predict(vectors)
    except TypeError:  # older scikit-learn spells it 'affinity'
        return AgglomerativeClustering(affinity=metric, **kwargs).fit_predict(vectors)


def _hdbscan(vectors: np.ndarray, **params: Any) -> np.ndarray:
    """HDBSCAN from scikit-learn (>=1.3) or the standalone ``hdbscan`` package."""
    min_cluster_size = params.get("min_cluster_size", 5)
    min_samples = params.get("min_samples")
    try:
        from sklearn.cluster import HDBSCAN

        return HDBSCAN(
            min_cluster_size=min_cluster_size, min_samples=min_samples
        ).fit_predict(vectors)
    except ImportError:
        pass
    try:
        import hdbscan as hdbscan_pkg
    except ImportError as exc:
        raise ImportError(
            "HDBSCAN needs scikit-learn>=1.3 or the 'hdbscan' package: "
            "pip install hdbscan"
        ) from exc
    return hdbscan_pkg.HDBSCAN(
        min_cluster_size=min_cluster_size, min_samples=min_samples
    ).fit_predict(vectors)


# ---------------------------------------------------------------------------
# Scoring and model selection
# ---------------------------------------------------------------------------


def internal_scores(vectors: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Silhouette / Calinski-Harabasz / Davies-Bouldin, ignoring noise points.

    All three are ``None`` when undefined (fewer than two non-noise clusters).
    """
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )

    mask = labels != -1
    n_noise = int((~mask).sum())
    sub_labels, sub_vectors = labels[mask], vectors[mask]
    n_clusters = len(set(sub_labels.tolist()))

    scores: Dict[str, Any] = {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_fraction": round(n_noise / len(labels), 4) if len(labels) else 0.0,
        "cluster_sizes": _sizes(labels),
        "silhouette": None,
        "calinski_harabasz": None,
        "davies_bouldin": None,
    }
    if n_clusters < 2 or len(sub_vectors) <= n_clusters:
        return scores

    scores["silhouette"] = round(float(silhouette_score(sub_vectors, sub_labels, metric="cosine")), 4)
    scores["calinski_harabasz"] = round(float(calinski_harabasz_score(sub_vectors, sub_labels)), 4)
    scores["davies_bouldin"] = round(float(davies_bouldin_score(sub_vectors, sub_labels)), 4)
    return scores


def _sizes(labels: np.ndarray) -> Dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(u)): int(c) for u, c in zip(unique, counts)}


def sweep(
    vectors: np.ndarray,
    *,
    algorithm: str = "kmeans",
    k_range: Sequence[int] = range(3, 26),
    random_state: int = 0,
    with_stability: bool = False,
    n_bootstrap: int = 5,
    **params: Any,
) -> List[Dict[str, Any]]:
    """Score a range of k.  Returns the whole curve, deliberately not an argmax."""
    if not needs_k(algorithm):
        labels = cluster(vectors, algorithm=algorithm, random_state=random_state, **params)
        row = {"k": None, **internal_scores(vectors, labels)}
        if with_stability:
            row["stability_ari"] = stability(
                vectors, algorithm=algorithm, k=None,
                n_bootstrap=n_bootstrap, random_state=random_state, **params,
            )
        return [row]

    rows: List[Dict[str, Any]] = []
    n = vectors.shape[0]
    for k in k_range:
        if k < 2 or k >= n:
            continue
        try:
            labels = cluster(
                vectors, algorithm=algorithm, k=k, random_state=random_state, **params
            )
        except Exception:
            logger.exception("Clustering failed for %s at k=%d", algorithm, k)
            continue
        row = {"k": int(k), **internal_scores(vectors, labels)}
        if with_stability:
            row["stability_ari"] = stability(
                vectors, algorithm=algorithm, k=k,
                n_bootstrap=n_bootstrap, random_state=random_state, **params,
            )
        rows.append(row)
    return rows


def stability(
    vectors: np.ndarray,
    *,
    algorithm: str,
    k: Optional[int],
    n_bootstrap: int = 5,
    subsample: float = 0.8,
    random_state: int = 0,
    **params: Any,
) -> Optional[float]:
    """Mean ARI between the full clustering and clusterings of resamples.

    Measured on the overlapping points only.  ``None`` when it cannot be
    computed (too few points, or every resample degenerates).
    """
    from sklearn.metrics import adjusted_rand_score

    n = vectors.shape[0]
    if n < 10:
        return None
    try:
        reference = cluster(vectors, algorithm=algorithm, k=k, random_state=random_state, **params)
    except Exception:
        return None

    rng = np.random.default_rng(random_state)
    size = max(2, int(n * subsample))
    scores: List[float] = []
    for i in range(n_bootstrap):
        idx = rng.choice(n, size=size, replace=False)
        try:
            resampled = cluster(
                vectors[idx], algorithm=algorithm, k=k, random_state=random_state + i + 1, **params
            )
        except Exception:
            continue
        if len(set(resampled.tolist())) < 2:
            continue
        scores.append(float(adjusted_rand_score(reference[idx], resampled)))
    return round(sum(scores) / len(scores), 4) if scores else None


def medoids(
    vectors: np.ndarray, labels: np.ndarray, *, n_per_cluster: int = 8
) -> Dict[int, List[int]]:
    """Representative member indices per cluster: the medoid and its neighbours.

    These are what the cluster-labeling prompt sees, so they must characterise
    the cluster rather than sample it randomly.
    """
    out: Dict[int, List[int]] = {}
    for label in sorted(set(labels.tolist())):
        if label == -1:
            continue
        idx = np.flatnonzero(labels == label)
        if len(idx) == 1:
            out[int(label)] = [int(idx[0])]
            continue
        members = vectors[idx]
        centroid = members.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm:
            centroid = centroid / norm
        # Vectors are L2-normalised, so a dot product is cosine similarity.
        order = np.argsort(-(members @ centroid))
        out[int(label)] = [int(idx[j]) for j in order[:n_per_cluster]]
    return out


def pick_k(rows: List[Dict[str, Any]], *, criterion: str = "silhouette") -> Optional[int]:
    """Best k under one criterion.  A convenience, never a substitute for the curve."""
    scored: List[Tuple[float, int]] = []
    for row in rows:
        k, value = row.get("k"), row.get(criterion)
        if k is None or value is None:
            continue
        # Davies-Bouldin is the only one where lower is better.
        scored.append((-float(value) if criterion == "davies_bouldin" else float(value), int(k)))
    return max(scored)[1] if scored else None
