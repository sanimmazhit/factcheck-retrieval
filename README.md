# Lexical vs Semantic Retrieval for Scientific Fact-Checking

**Where do errors in an LLM fact-checker come from: finding the evidence, or judging it?**

Final project for *Natural Language Processing* (Università degli Studi di Milano, 2026–27), Track 2: Fact-Checking and Retrieval.
Built on the SciFact dataset (Wadden et al., EMNLP 2020): 5,183 scientific abstracts and 1,109 expert-labelled claims.

## How it works

```
claim ──► search (BM25 / dense / hybrid) ──► top abstract ──► LLM verifier ──► SUPPORT / CONTRADICT / NEI
```

1. **Search:** four retrievers look for the evidence: BM25 (exact words), BM25 with stemming, dense embeddings (meaning), and a hybrid of BM25 and dense.
2. **Verify:** a small local LLM (Llama 3.2, 3B) reads the claim plus the abstract and gives a verdict.
3. **Find the blame:** the LLM runs once with the *correct* abstract and once with each retriever's result. Comparing the runs shows whether a wrong verdict came from search or from the LLM.
4. **Stress test:** claims with **negation** ("X does *not* cause Y") and **numbers** are analysed separately.

## Main results

| | BM25 | BM25 + stemming | Dense | Hybrid |
|---|---|---|---|---|
| Retrieval recall@1 (693 claims) | 0.69 | 0.74 | **0.79** | 0.77 |
| Verification accuracy (1,109 claims) | 0.60 | 0.61 | **0.64** | – |

With the correct abstract, the LLM reaches 0.66 accuracy (always answering SUPPORT would give 0.41).

### 1. The LLM is the bottleneck, not search
Dense retrieval cuts search errors from 12% to 5%, but about 26% of claims are judged wrongly **even with the correct abstract**.

![Error attribution](results/figures/error_attribution.png)

### 2. Negation breaks verification
Claims with negation are found just as well by search, but verified much worse: 0.49 vs 0.67 accuracy with the correct abstract (95% confidence intervals do not overlap). The LLM tends to answer CONTRADICT whenever it sees words like *not*, *no* or *lack of*, even when the claim is true.

![Negation effect](results/figures/negation_effect.png)

### 3. Other findings
- Dense beats BM25 significantly, even after adding stemming and stopword removal to BM25 (recall@1 0.79 vs 0.74); naive hybrid fusion brings no measurable gain.
- Numbers in claims do not measurably hurt retrieval or verification.
- The negation detector was checked by hand on 40 claims: no false alarms, one miss.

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
python scripts/run_verification.py   # LLM verdicts in 3 conditions (~45 min)
```

Then run the notebooks in order:
- `notebooks/01_retrieval.ipynb`: retrieval experiments (~2 min)
- `notebooks/02_verification_analysis.ipynb`: verification analysis and figures (seconds)

Results are saved in `results/`. Seeds are fixed and the LLM runs at temperature 0.

## Repository structure

```
src/factcheck/   code: data loading, retrievers, verifier, evaluation, statistics, plots
scripts/         data download and the long verification run
notebooks/       experiments and analysis (import from src/)
results/         CSV results and figures
```

## AI usage

Claude (Anthropic) was used as a coding and writing assistant. All code was run, checked and integrated by the author, and all results come from the experiments in this repository.