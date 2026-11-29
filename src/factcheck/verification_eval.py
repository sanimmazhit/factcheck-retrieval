"""Metrics for the verification stage: accuracy, macro-F1, confusion matrix."""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["SUPPORT", "CONTRADICT", "NEI"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per condition with accuracy, macro-F1 and % unparseable answers."""
    rows = []
    for condition, g in df.groupby("condition"):
        rows.append({
            "condition": condition,
            "n_claims": len(g),
            "accuracy": accuracy_score(g["label"], g["predicted"]),
            "macro_f1": f1_score(g["label"], g["predicted"], labels=LABELS, average="macro"),
            "unparseable": (g["predicted"] == "UNPARSEABLE").mean(),
        })
    return pd.DataFrame(rows).round(3)


def confusion(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Table of true labels (rows) vs predicted labels (columns)."""
    g = df[df["condition"] == condition]
    return pd.crosstab(g["label"], g["predicted"], rownames=["true"], colnames=["predicted"])