"""Error attribution: did a wrong verdict come from retrieval or verification?"""
import pandas as pd


def attribute_errors(verif: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Label each claim (with evidence) as correct, retrieval error, verification error or other."""
    gold = verif[verif["condition"] == "gold"].set_index("id")
    ret = verif[verif["condition"] == condition].set_index("id")

    df = ret[["label", "predicted", "doc_is_gold"]].join(gold["predicted"].rename("pred_with_gold"))
    df = df[df["label"] != "NEI"]

    def category(row) -> str:
        if row["predicted"] == row["label"]:
            return "correct"
        if row["pred_with_gold"] != row["label"]:
            return "verification error"
        if not row["doc_is_gold"]:
            return "retrieval error"
        return "other"

    df["category"] = df.apply(category, axis=1)
    df["condition"] = condition
    return df.reset_index()