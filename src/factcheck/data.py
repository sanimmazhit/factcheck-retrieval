"""Load the SciFact corpus and claims in a clean format."""
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "data"


class SciFact:
    """Loads SciFact documents and claims."""

    def __init__(self, data_dir: Path = DEFAULT_DIR):
        self.data_dir = Path(data_dir)
        self.corpus = self._load_corpus()

    def _load_corpus(self) -> pd.DataFrame:
        """Return one row per document: doc_id, title, full text."""
        df = pd.read_json(self.data_dir / "corpus.jsonl", lines=True)
        df["text"] = df["title"] + ". " + df["abstract"].apply(" ".join)
        return df[["doc_id", "title", "text"]]

    def load_claims(self, split: str = "dev") -> pd.DataFrame:
        """Return one row per claim with its label and correct documents."""
        df = pd.read_json(self.data_dir / f"claims_{split}.jsonl", lines=True)
        df["label"] = df["evidence"].apply(self._claim_label)
        df["gold_doc_ids"] = df["evidence"].apply(lambda ev: [int(d) for d in ev])
        df["oracle_doc_id"] = df.apply(self._oracle_doc, axis=1)
        return df[["id", "claim", "label", "gold_doc_ids", "oracle_doc_id"]]

    @staticmethod
    def _claim_label(evidence: dict) -> str:
        """SUPPORT, CONTRADICT, or NEI (Not Enough Info) if evidence is empty."""
        if not evidence:
            return "NEI"
        labels = {s["label"] for sets in evidence.values() for s in sets}
        return labels.pop() if len(labels) == 1 else "MIXED"

    @staticmethod
    def _oracle_doc(row) -> int:
        """The document the LLM should read in the 'gold' condition."""
        if row["gold_doc_ids"]:
            return row["gold_doc_ids"][0]
        return int(row["cited_doc_ids"][0])