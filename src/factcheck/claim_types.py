"""Tag claims by type: contains a number, contains a negation."""
import re

import pandas as pd

NEGATION_WORDS = {
    "not", "no", "never", "none", "neither", "nor", "without",
    "cannot", "lack", "lacks", "absence", "fail", "fails",
}


def has_number(claim: str) -> bool:
    """True if a word starts with a digit (e.g. '5%', '1,000'), so gene names like 'CHEK2' do not count."""    
    return bool(re.search(r"\b\d", claim))


def has_negation(claim: str) -> bool:
    """True if the claim contains a negation word (e.g. 'not', "doesn't")."""
    words = re.findall(r"[a-z']+", claim.lower())
    return any(w in NEGATION_WORDS or w.endswith("n't") for w in words)


def add_claim_types(claims: pd.DataFrame) -> pd.DataFrame:
    """Add two True/False columns: has_number and has_negation."""
    claims = claims.copy()
    claims["has_number"] = claims["claim"].apply(has_number)
    claims["has_negation"] = claims["claim"].apply(has_negation)
    return claims