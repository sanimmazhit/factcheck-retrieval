"""Full fact-checking pipeline: pick a document, then verify the claim."""
import pandas as pd
from tqdm import tqdm


def run_verification(claims: pd.DataFrame, verifier, corpus: pd.DataFrame,
                     condition: str, retriever=None) -> pd.DataFrame:
    """For each claim, choose a document and ask the verifier for a verdict.

    condition: a name for this run, e.g. "gold", "bm25", "dense".
    retriever: if None, use the oracle (gold) document; otherwise use the
               retriever's top-1 result.
    """
    texts = corpus.set_index("doc_id")["text"]
    rows = []
    for _, c in tqdm(claims.iterrows(), total=len(claims), desc=condition):
        if retriever is None:
            doc_id = c["oracle_doc_id"]
        else:
            doc_id = retriever.search(c["claim"], k=1)[0]

        rows.append({
            "id": c["id"],
            "condition": condition,
            "label": c["label"],
            "doc_id": doc_id,
            "doc_is_gold": doc_id in c["gold_doc_ids"],
            "predicted": verifier.verify(c["claim"], texts[doc_id]),
        })
    return pd.DataFrame(rows)