# Lexical vs Semantic Retrieval for Scientific Fact-Checking

Where do errors in an LLM fact-checking pipeline come from: finding the evidence, or judging it?
And what happens with claims that contain **negation**?

Final project for *Natural Language Processing* (Università degli Studi di Milano, 2026–27), Track 2: Fact-Checking and Retrieval.

## Key findings

1. **Dense retrieval beats BM25** on SciFact (recall@1 0.79 vs 0.69, paired bootstrap 95% CI [+0.07, +0.13]). Naive hybrid fusion (RRF) brings no measurable gain over dense alone.
2. **The verifier, not retrieval, is the main bottleneck.** About 26% of claims are judged wrongly even with the correct document; dense retrieval cuts retrieval errors from 12% to 5%.
3. **Negation breaks verification, not retrieval.** Negated claims are retrieved as well as others, but verified much less accurately (0.49 vs 0.67 accuracy with the gold document, non-overlapping 95% CIs). The LLM over-predicts CONTRADICT when it sees negation cues, even when the cue only describes the experiment (e.g. "mice that lack IFN-γ").

## Pipeline

```
claim ──► retrieval (BM25 / dense / hybrid) ──► top-1 abstract ──► LLM verifier ──► SUPPORT / CONTRADICT / NEI
```

The verifier is run in three conditions: with the **gold** document, with **BM25**'s top-1 and with **dense**'s top-1. Comparing them separates retrieval errors from verification errors.

## Setup

Tested on macOS (Apple M3 Pro, 18 GB RAM), Python 3.11, no GPU.

```bash
conda create -n factcheck python=3.11 -y
conda activate factcheck
pip install -r requirements.txt
pip install -e .
```

For verification, install [Ollama](https://ollama.com) and pull the model:

```bash
ollama pull llama3.2:3b
```

## Reproduce the results

```bash
python scripts/download_data.py          # SciFact corpus and claims (~3 MB)
python scripts/run_verification.py       # LLM verdicts, 3 conditions (~45 min on a laptop)
```

Then run the notebooks in order:

| Notebook | Content | Runtime |
|---|---|---|
| `notebooks/01_retrieval.ipynb` | Retrievers, recall@k, nDCG@10, results by claim type, significance | ~2 min (first run +3 min to embed the corpus) |
| `notebooks/02_verification_analysis.ipynb` | Accuracy, macro-F1, error attribution, negation stress test, figures | seconds |

All randomness uses fixed seeds, and the LLM runs at temperature 0.

## Repository structure

```
src/factcheck/
├── data.py                 # SciFact loader (corpus, claims, labels, gold documents)
├── claim_types.py          # tags claims with numbers / negation cues
├── retrievers.py           # BM25, dense (bge-small-en-v1.5), hybrid (RRF)
├── evaluation.py           # recall@k, nDCG@k
├── bootstrap.py            # bootstrap confidence intervals, paired comparisons
├── verifier.py             # LLM verifier through Ollama
├── pipeline.py             # retrieve + verify for one condition
├── verification_eval.py    # accuracy, macro-F1, confusion matrix
├── error_analysis.py       # retrieval vs verification error attribution
└── plots.py                # paper figures
scripts/                    # data download, long verification run
notebooks/                  # experiments and analysis (import from src/)
results/                    # CSV results and figures
```

## Results

**Retrieval** (693 claims with evidence)

| Retriever | Recall@1 | Recall@5 | Recall@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.693 | 0.889 | 0.924 | 0.821 |
| Dense | **0.792** | **0.940** | **0.971** | **0.896** |
| Hybrid (RRF) | 0.766 | 0.924 | 0.954 | 0.876 |

**Verification** (1,109 claims; always answering SUPPORT would give 0.41 accuracy)

| Condition | Accuracy | Macro-F1 |
|---|---|---|
| Gold document | **0.656** | **0.646** |
| Dense top-1 | 0.635 | 0.626 |
| BM25 top-1 | 0.603 | 0.595 |

![Error attribution](results/figures/error_attribution.png)
![Negation effect](results/figures/negation_effect.png)
![Confusion matrix](results/figures/confusion_gold.png)

## Limitations

- One small verifier (Llama 3.2 3B) and one prompt; larger models may behave differently.
- The negation detector is a word list. A manual check of 40 claims found no false positives and one miss ("ineffective"); it detects negation **cues**, not negated claims.
- The negation group is small (109 claims), so its estimates have wide confidence intervals.
- Negation is partly confounded with the label (negated claims are more often CONTRADICT); per-label comparisons are reported in notebook 02.

## References

- Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP. (SciFact, reference paper)
- Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks.
- Gururangan et al. (2018). *Annotation Artifacts in Natural Language Inference Data.* NAACL.
- Cormack, Clarke and Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.

## AI usage disclaimer

Claude (Anthropic) was used as a coding and writing assistant: to plan the project, draft code and documentation, and explain methods. All code was run, checked and integrated by the author, and all results come from the experiments in this repository.