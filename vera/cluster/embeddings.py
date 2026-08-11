"""
Text-embedding backends for the embedding-based clustering route.

Four backends, tried in this order when ``--embedder auto``:

1. ``sentence-transformers`` — local, free, good enough for short statements;
   the default when installed (``all-MiniLM-L6-v2``).
2. ``openai`` — ``text-embedding-3-small``; needs ``OPENAI_API_KEY``.
3. ``tfidf`` — TF-IDF + truncated SVD via scikit-learn.  Corpus-relative
   rather than semantic, so it should be reported as a robustness check, not
   as the primary result.
4. ``hashing`` — dependency-free character-n-gram hashing.  It exists so the
   pipeline never hard-fails (and so the offline smoke test runs); its
   clusters are not meaningful and it warns when used.

Embeddings are cached to ``.npy`` keyed by (backend, model, corpus hash), so
re-running clustering with different algorithms costs nothing.
"""

from __future__ import annotations

import hashlib
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_ST_MODEL = "all-MiniLM-L6-v2"
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"


class Embedder(ABC):
    """Maps texts to L2-normalised row vectors."""

    name: str = "embedder"
    model: str = ""

    @abstractmethod
    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vectors = np.asarray(self._encode(texts), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def encode_cached(
        self, texts: Sequence[str], cache_dir: Optional[str | Path] = None
    ) -> np.ndarray:
        """Encode with an on-disk cache keyed by backend, model and corpus."""
        if cache_dir is None:
            return self.encode(texts)
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            "||".join([self.name, self.model, *texts]).encode("utf-8")
        ).hexdigest()[:24]
        path = cache_dir / f"emb_{self.name}_{digest}.npy"
        if path.is_file():
            cached = np.load(path)
            if cached.shape[0] == len(texts):
                logger.info("Loaded cached embeddings from %s", path)
                return cached
            logger.warning("Cached embedding shape mismatch at %s — recomputing", path)
        vectors = self.encode(texts)
        np.save(path, vectors)
        logger.info("Cached embeddings to %s", path)
        return vectors


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model: str = DEFAULT_ST_MODEL, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = model
        self._batch_size = batch_size
        self._st = SentenceTransformer(model)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._st.encode(
            list(texts), batch_size=self._batch_size, show_progress_bar=False
        )


class OpenAIEmbedder(Embedder):
    name = "openai"

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL, batch_size: int = 128):
        from openai import OpenAI

        self.model = model
        self._batch_size = batch_size
        self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out: List[List[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [t or " " for t in texts[start : start + self._batch_size]]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            out.extend(d.embedding for d in resp.data)
        return np.asarray(out, dtype=np.float32)


class TfidfEmbedder(Embedder):
    """TF-IDF + truncated SVD.  Corpus-relative, not semantic."""

    name = "tfidf"

    def __init__(self, n_components: int = 128, model: str = "tfidf-svd"):
        self.model = model
        self._n_components = n_components

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(
            sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=1
        )
        matrix = vec.fit_transform(list(texts))
        n_components = min(self._n_components, max(1, min(matrix.shape) - 1))
        if n_components < 2:
            return np.asarray(matrix.todense(), dtype=np.float32)
        return TruncatedSVD(n_components=n_components, random_state=0).fit_transform(matrix)


class HashingEmbedder(Embedder):
    """Character-n-gram hashing.  A fallback so nothing hard-fails."""

    name = "hashing"

    def __init__(self, dim: int = 256, model: str = "char-3gram-hash"):
        self.model = model
        self._dim = dim
        logger.warning(
            "Using the hashing embedder: clusters from it are NOT semantically "
            "meaningful. Install sentence-transformers or scikit-learn for a "
            "usable embedding route."
        )

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            t = (text or "").lower()
            for j in range(max(1, len(t) - 2)):
                gram = t[j : j + 3]
                idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % self._dim
                vectors[i, idx] += 1.0
        return vectors


_BACKENDS = {
    "sentence-transformers": SentenceTransformerEmbedder,
    "openai": OpenAIEmbedder,
    "tfidf": TfidfEmbedder,
    "hashing": HashingEmbedder,
}

_AUTO_ORDER = ("sentence-transformers", "openai", "tfidf", "hashing")


def list_embedders() -> List[str]:
    return ["auto", *_BACKENDS]


def get_embedder(name: str = "auto", *, model: Optional[str] = None) -> Embedder:
    """Instantiate an embedding backend; ``auto`` falls back down the chain."""
    if name != "auto":
        cls = _BACKENDS.get(name)
        if cls is None:
            raise ValueError(f"Unknown embedder '{name}'. Known: {list_embedders()}")
        return cls(model=model) if model else cls()

    for candidate in _AUTO_ORDER:
        if candidate == "openai" and not os.environ.get("OPENAI_API_KEY"):
            continue
        try:
            embedder = _BACKENDS[candidate]()
        except Exception as exc:
            logger.debug("Embedder '%s' unavailable: %s", candidate, exc)
            continue
        logger.info("Using embedding backend: %s (%s)", embedder.name, embedder.model)
        return embedder
    raise RuntimeError("No embedding backend available")  # unreachable: hashing always works
