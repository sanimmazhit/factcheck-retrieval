"""Retrievers: given a claim, return the most relevant document ids."""
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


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