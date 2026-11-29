"""Bootstrap confidence intervals: are differences real or chance?"""
import numpy as np
import pandas as pd


def bootstrap_ci(values, n_boot: int = 10000, seed: int = 42):
    """Return (mean, lower 95% bound, upper 95% bound) by resampling."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = samples.mean(axis=1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def paired_difference(results: pd.DataFrame, a: str, b: str, metric: str = "recall@1") -> dict:
    """Compare retriever a vs b on the same claims, with a 95% interval."""
    table = results.pivot_table(index="id", columns="retriever", values=metric)
    diff = (table[a] - table[b]).to_numpy()
    mean, low, high = bootstrap_ci(diff)
    return {
        "comparison": f"{a} - {b}",
        "metric": metric,
        "diff": round(mean, 3),
        "ci_low": round(low, 3),
        "ci_high": round(high, 3),
        "significant": not (low <= 0 <= high),
    }