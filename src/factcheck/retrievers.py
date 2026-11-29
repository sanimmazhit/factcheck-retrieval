"""Retrievers: given a claim, return the most relevant document ids."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"


def tokenize(text: str) -> list[str]:
    """Lowercase the text and split it into words."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Lexical retriever: scores documents by shared words (BM25)."""

    name = "bm25"

    def __init__(self, corpus: pd.DataFrame):
        self.doc_ids = corpus["doc_id"].tolist()
        self.bm25 = BM25Okapi([tokenize(t) for t in corpus["text"]])

    def search(self, claim: str, k: int = 10) -> list[int]:
        """Return the ids of the k best-matching documents."""
        scores = self.bm25.get_scores(tokenize(claim))
        top = np.argsort(scores)[::-1][:k]
        return [self.doc_ids[i] for i in top]


class DenseRetriever:
    """Semantic retriever: compares the meaning of texts using embeddings."""

    name = "dense"

    def __init__(self, corpus: pd.DataFrame, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.doc_ids = corpus["doc_id"].tolist()
        self.model = SentenceTransformer(model_name, device="cpu")

        cache_file = CACHE_DIR / f"{model_name.replace('/', '_')}.npy"
        if cache_file.exists():
            self.doc_emb = np.load(cache_file)
        else:
            self.doc_emb = self.model.encode(
                corpus["text"].tolist(),
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self.doc_emb)

    def search(self, claim: str, k: int = 10) -> list[int]:
        """Return the ids of the k documents closest in meaning."""
        q = self.model.encode(claim, normalize_embeddings=True)
        scores = self.doc_emb @ q
        top = np.argsort(scores)[::-1][:k]
        return [self.doc_ids[i] for i in top]


class HybridRetriever:
    """Combines two retrievers with Reciprocal Rank Fusion (RRF)."""

    name = "hybrid"

    def __init__(self, lexical, dense, rrf_k: int = 60, depth: int = 100):
        self.lexical = lexical
        self.dense = dense
        self.rrf_k = rrf_k
        self.depth = depth

    def search(self, claim: str, k: int = 10) -> list[int]:
        """Fuse the two ranked lists and return the top k documents."""
        scores = {}
        for retriever in (self.lexical, self.dense):
            for rank, doc_id in enumerate(retriever.search(claim, k=self.depth), start=1):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (self.rrf_k + rank)
        return sorted(scores, key=scores.get, reverse=True)[:k]