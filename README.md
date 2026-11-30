# Finding It Is Not Enough: Retrieval and Verification Errors in LLM-Based Scientific Fact-Checking

**Author:** Sanim Mazhit (Student ID 33176A) · Master's Degree in Data Science for Economics, Università degli Studi di Milano

Final project for *Natural Language Processing* (2026–27), Track 2: Fact-Checking and Retrieval.
📄 **Full report:** [report.pdf](report.pdf)  
📊 **Presentation slides:** [presentation.pptx](presentation.pptx)

**Where do errors in an LLM fact-checker come from: finding the evidence, or judging it?**
Building on SciFact (Wadden et al., EMNLP 2020), this project compares four retrievers and a zero-training LLM verifier on 5,183 scientific abstracts and 1,109 expert-labelled claims.

## Research questions

- **RQ1:** Which retrieval method best finds the evidence for scientific claims: lexical, dense, or a combination?
- **RQ2:** When the pipeline gives a wrong verdict, does the error come from retrieval or from verification?
- **RQ3:** Are claims containing negation cues or numbers harder to retrieve or to verify?

## How it works

```
claim ──► search (BM25 / BM25 + stemming / dense / hybrid) ──► top abstract ──► LLM verifier ──► SUPPORT / CONTRADICT / NEI
```

1. **Search:** four retrievers look for the evidence: BM25 (exact words), BM25 with stemming and stopword removal, dense embeddings (`bge-small-en-v1.5`, meaning), and a hybrid of BM25 and dense (Reciprocal Rank Fusion).
2. **Verify:** a small local LLM (Llama 3.2, 3B, temperature 0, zero-shot) reads the claim plus one abstract and gives a verdict.
3. **Find the blame:** the LLM runs in four conditions: with the *gold* abstract and with the top-1 abstract of BM25, BM25 + stemming and dense. Comparing the runs labels every wrong verdict as a **retrieval error** or a **verification error**.
4. **Stress test:** claims with **negation** cues ("X does *not* cause Y") and **numbers** are analysed separately, with 95% bootstrap confidence intervals.

## Main results

| | BM25 | BM25 + stemming | Dense | Hybrid |
|---|---|---|---|---|
| Retrieval Recall@1 (693 claims) | 0.693 | 0.737 | **0.792** | 0.766 |
| Retrieval nDCG@10 (693 claims) | 0.821 | 0.851 | **0.896** | 0.876 |
| Verification accuracy (1,109 claims) | 0.603 | 0.609 | **0.635** | – |

With the gold abstract, the verifier reaches 0.656 accuracy (always answering SUPPORT would give 0.411).

### RQ1: Dense search finds the evidence best
Dense retrieval beats even the stemmed BM25 (+5.5 points Recall@1, 95% CI [2.5, 8.6]). Stemming improves BM25 by 4.5 points. Hybrid fusion brings no measurable gain over dense alone.

### RQ2: The verifier, not retrieval, is the bottleneck
As retrieval improves, retrieval errors fall from 12% (BM25) to 9% (stemmed BM25) and 5% (dense), but about 26% of claims are judged wrongly **even with the gold abstract**, in every pipeline. The verifier over-predicts CONTRADICT (422 predictions for 237 true cases).

![Error attribution](results/figures/error_attribution.png)

### RQ3: Negation breaks verification, not retrieval
Claims with negation cues are retrieved as well as others, but verified much worse: 0.49 vs 0.67 accuracy with the gold abstract (95% CIs do not overlap). The effect holds within each true label, and the model answers CONTRADICT for 69 of the 109 negated claims, even when words like *lack* or *without* only describe a knockout experiment. Numbers show no clear effect. The negation detector was checked by hand on 40 claims: no false alarms, one miss.

![Negation effect](results/figures/negation_effect.png)

## Setup

Tested on macOS (Apple M3 Pro, 18 GB), Python 3.11, no GPU.

```bash
conda create -n factcheck python=3.11 -y
conda activate factcheck
pip install -r requirements.txt
pip install -e .
ollama pull llama3.2:3b        # requires Ollama: https://ollama.com
```

## Reproduce

```bash
python scripts/download_data.py      # download SciFact
python scripts/run_verification.py   # LLM verdicts in 4 conditions (~15 min each)
```

Then run the notebooks in order:
- `notebooks/01_retrieval.ipynb`: retrieval experiments and significance tests (~2 min)
- `notebooks/02_verification_analysis.ipynb`: verification, error attribution, negation stress test and figures (seconds)

Results are saved in `results/`. Seeds are fixed (bootstrap: 10,000 resamples, seed 42) and the LLM runs at temperature 0.

## Repository structure

```
src/factcheck/   code: data loading, claim tagging, retrievers, verifier, evaluation, statistics, plots
scripts/         data download and the long verification run
notebooks/       experiments and analysis (import from src/)
results/         CSV results and figures
report.pdf       the final report
presentation.pptx the slides of the 10-minute talk
```

## Limitations

One small verifier (3B) and one prompt; the verifier reads only the top-1 abstract; the negation detector is a word list and the negated subset is small (109 claims). See the report for details.

## AI usage

Claude Opus 5.5 (Anthropic) was used as an assistant to plan the project, draft and debug the code, explain methods and results, design the figures and draft parts of the report. All code was run, checked and integrated by the author, and every number comes from the experiments in this repository. Llama 3.2 (3B) is not an assistant: it is the verifier studied in the experiments.
