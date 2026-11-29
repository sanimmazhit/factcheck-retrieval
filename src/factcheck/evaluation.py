"""Retrieval metrics: recall@k and nDCG@k."""
import numpy as np
import pandas as pd
from tqdm import tqdm


def recall_at_k(retrieved: list, gold: list, k: int) -> float:
    """Share of the correct documents found in the top k."""
    return len(set(retrieved[:k]) & set(gold)) / len(gold)


def ndcg_at_k(retrieved: list, gold: list, k: int) -> float:
    """Like recall, but documents found higher in the list count more."""
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in gold)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal


def evaluate_retriever(retriever, claims: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Run the retriever on every claim and score each result."""
    rows = []
    for _, c in tqdm(claims.iterrows(), total=len(claims), desc=retriever.name):
        retrieved = retriever.search(c["claim"], k=k)
        gold = c["gold_doc_ids"]
        rows.append({
            "id": c["id"],
            "retriever": retriever.name,
            "retrieved": retrieved,
            "recall@1": recall_at_k(retrieved, gold, 1),
            "recall@5": recall_at_k(retrieved, gold, 5),
            "recall@10": recall_at_k(retrieved, gold, 10),
            "ndcg@10": ndcg_at_k(retrieved, gold, 10),
        })
    return pd.DataFrame(rows)