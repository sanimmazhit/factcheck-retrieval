"""Run verification on all claims in 3 conditions and save the results."""
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path

import pandas as pd

from factcheck.data import SciFact
from factcheck.pipeline import run_verification
from factcheck.retrievers import BM25Retriever, DenseRetriever
from factcheck.verifier import LLMVerifier

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    sf = SciFact()
    claims = pd.concat(
        [sf.load_claims("train"), sf.load_claims("dev")], ignore_index=True
    )
    verifier = LLMVerifier()

    conditions = {
        "gold": None,
        "bm25": BM25Retriever(sf.corpus),
        "bm25_stem": BM25Retriever(sf.corpus, stem=True),
        "dense": DenseRetriever(sf.corpus),
    }

    for name, retriever in conditions.items():
        out = RESULTS / f"verification_{name}.csv"
        if out.exists():
            print(f"Skipping {name}: already done")
            continue
        df = run_verification(claims, verifier, sf.corpus, name, retriever)
        df.to_csv(out, index=False)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()