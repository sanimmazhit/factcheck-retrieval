# Lexical vs Semantic Retrieval for Scientific Fact-Checking

Final project for *Natural Language Processing* (Università degli Studi di Milano, 2026–27), Track 2.
Compares BM25, dense and hybrid retrieval on SciFact, and tests where an LLM fact-checker's errors come from.

**Key findings**
- Dense retrieval beats BM25 (recall@1 0.79 vs 0.69); hybrid fusion adds nothing.
- Most errors come from the LLM verifier, not from retrieval.
- Claims with negation are retrieved fine but verified much worse (accuracy 0.49 vs 0.67).

The full method and discussion are in the paper.

## Setup

```bash
conda create -n factcheck python=3.11 -y
conda activate factcheck
pip install -r requirements.txt
pip install -e .
ollama pull llama3.2:3b        # needs Ollama: https://ollama.com
```

## Reproduce

```bash
python scripts/download_data.py      # SciFact data
python scripts/run_verification.py   # LLM verdicts (~45 min)
```

Then run `notebooks/01_retrieval.ipynb` and `notebooks/02_verification_analysis.ipynb`.
Results and figures are saved in `results/`.

## Structure

```
src/factcheck/   code (data, retrievers, verifier, evaluation, plots)
scripts/         data download and the long verification run
notebooks/       experiments and analysis
results/         CSV results and figures
```

## AI usage

Claude (Anthropic) was used as a coding and writing assistant. All code was run, checked and integrated by the author.