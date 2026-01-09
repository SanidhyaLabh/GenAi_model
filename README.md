# KDSH 2026 – Track A Solution (Backstory Consistency Classifier)

This project classifies whether a given character backstory is logically and causally consistent with a full novel (100k+ words, plain text). It outputs a binary label and an optional 1–2 line rationale, with a focus on evidence-grounded reasoning and robustness over long contexts.

Key characteristics:
- Uses Pathway for data ingestion/orchestration.
- Handles long documents via semantic chunking without global summarization.
- Hybrid retrieval (vector + keyword/temporal filtering).
- NLI-based claim–evidence comparison (LLM usage limited to comparison).
- Aggregated scoring for final classification.

## Project Structure
- `main.py` – Entry point CLI.
- `pathway_pipeline.py` – Pathway ingestion pipeline for novels and metadata.
- `retrieval.py` – Chunking and hybrid retrieval.
- `reasoning.py` – Claim–evidence comparison via NLI or OpenAI (optional).
- `classifier.py` – Evidence aggregation and final label.
- `utils.py` – Utilities: claim extraction, tokenization, IO helpers.
- `requirements.txt` – Python dependencies.
- `results.csv` – Example output format.

## Installation
1. Python 3.10+
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. (Optional) NLTK data (for sentence tokenization):
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```
4. (Optional) OpenAI:
- Set `OPENAI_API_KEY` env var to enable GPT-based comparison as a fallback.

## Input Format
- Novels: place `.txt` files in a directory, e.g., `data/novels/`. Filename (without extension) is used as `story_id`.
- Metadata CSV (optional): columns `story_id,character_name`. Use to bind backstories to stories.
- Backstories CSV: columns `story_id,character_name,backstory`.

## Running
Example:
```bash
python main.py \
  --novels_dir data/novels \
  --backstories_csv data/backstories.csv \
  --metadata_csv data/metadata.csv \
  --out_csv results.csv
```

Notes:
- Pathway runs in `static` mode to ingest text files and join on metadata (if provided). It writes normalized JSON to a temporary folder which the rest of the pipeline consumes.
- Retrieval uses Sentence-Transformers for embeddings with semantic-windowed chunks and hybrid filters.
- Reasoning defaults to local NLI (`roberta-large-mnli`) for entailment/contradiction; if OpenAI key is set, you can enable GPT comparison via CLI flag.

## Output
- `results.csv` with columns: `story_id,prediction,rationale`.
  - `prediction`: `1` if backstory is consistent, else `0`.

## Design Choices
- Pathway is used for robust ingestion of large files and metadata orchestration, enabling reproducible, streaming-capable ETL. We use `plaintext_by_file` to avoid line-splitting and preserve full text per novel.
- Chunking avoids global summarization and preserves local semantics with overlap for cross-chunk consistency.
- Hybrid retrieval integrates vector similarity with keyword/temporal filters to minimize false matches.
- Reasoning relies on NLI to judge claim–evidence relations, minimizing prompt fragility.

## Reproducibility
- All components are modular.
- Set seeds via `PYTHONHASHSEED` if needed.

## Disclaimer
- Large models (NLI and embedding) may download weights (~hundreds of MB). Ensure internet access or pre-cache models.
