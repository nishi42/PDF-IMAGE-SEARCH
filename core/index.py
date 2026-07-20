"""
index.py
A minimal local vector index: a numpy array of embeddings plus a parallel
JSON list of metadata. Good enough for dozens (even low thousands) of
images without needing FAISS/Qdrant. Persisted to disk so you don't have
to re-extract/re-embed every time you reopen the app.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .extractor import ExtractedImage


@dataclass
class SearchResult:
    metadata: dict
    score: float  # cosine similarity, range [-1, 1], higher = more similar


class VectorIndex:
    def __init__(self):
        self.embeddings: Optional[np.ndarray] = None  # shape (N, D)
        self.metadata: List[dict] = []
        self.model_name: Optional[str] = None  # which model produced these vectors

    def build(self, embeddings: np.ndarray, metadata: List[ExtractedImage], model_name: str):
        assert embeddings.shape[0] == len(metadata), "embeddings/metadata length mismatch"
        self.embeddings = embeddings
        self.metadata = [m.to_dict() for m in metadata]
        self.model_name = model_name

    def is_empty(self) -> bool:
        return self.embeddings is None or len(self.metadata) == 0

    def save(self, index_dir: str):
        os.makedirs(index_dir, exist_ok=True)
        np.save(os.path.join(index_dir, "embeddings.npy"), self.embeddings)
        with open(os.path.join(index_dir, "metadata.json"), "w") as f:
            json.dump(self.metadata, f, indent=2)
        with open(os.path.join(index_dir, "manifest.json"), "w") as f:
            json.dump({"model_name": self.model_name, "count": len(self.metadata)}, f, indent=2)

    def load(self, index_dir: str) -> bool:
        emb_path = os.path.join(index_dir, "embeddings.npy")
        meta_path = os.path.join(index_dir, "metadata.json")
        manifest_path = os.path.join(index_dir, "manifest.json")
        if not (os.path.exists(emb_path) and os.path.exists(meta_path)):
            return False
        self.embeddings = np.load(emb_path)
        with open(meta_path) as f:
            self.metadata = json.load(f)
        if os.path.exists(manifest_path):
            with open(manifest_path) as f:
                self.model_name = json.load(f).get("model_name")
        return True

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[SearchResult]:
        """
        Cosine similarity search. Assumes both index embeddings and the
        query vector are L2-normalized (see embedder.py), so a simple dot
        product gives cosine similarity directly.
        """
        if self.is_empty():
            return []

        scores = self.embeddings @ query_vector  # shape (N,)
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(-scores)[:top_k]

        return [
            SearchResult(metadata=self.metadata[i], score=float(scores[i]))
            for i in top_indices
        ]
