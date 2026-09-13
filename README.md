# An AI-Powered Multilingual Analytical Assistant for the Humanitarian Sector in Afghanistan

A grounded, source-cited, multilingual (English / Dari / Pashto) assistant that answers
questions over Afghanistan's fragmented humanitarian data. It combines **semantic retrieval**
with **computational analytics** so that every figure it reports is either retrieved from a
cited source or computed directly from the data, and it refuses to answer when the data is
insufficient.

MSc Applied Artificial Intelligence dissertation, London South Bank University, in partnership
with **Data for Afghanistan**.

## What it does

- **LOOKUP (RAG):** narrative / PDF questions are answered by retrieval + reranking with a
  strictly grounded generation step.
- **ANALYTICAL (Text-to-Pandas):** tabular questions are answered by generating and running
  pandas code inside an agentic *explore → generate → verify* loop.
- **REPORT:** briefings are produced by planning sub-questions, computing every figure, writing
  the narrative, then automatically verifying that every number is traceable.
- **Multilingual boundary translation:** questions are translated to English for processing and
  answers are translated back to Dari / Pashto, with deterministic localisation of units,
  currencies and digits.

## Grounding safeguards

Scope gate · source-first routing · P-code place resolver · schema-aware prompting
(dataset cards + column guides) · absent-year guard · agentic self-verification · figure verifier.

## Repository structure

```
app/         Deployed web application
  app.py         Flask app + UI
  pipeline.py    Core pipeline: routing, retrieval, analytical + report paths, safeguards
  Dockerfile     Container definition (Hugging Face Spaces)
  requirements.txt
notebooks/   Data pipeline, embedding, and evaluation notebook
scripts/     Supporting utilities (place resolver, regression tests)
```

> **Note:** the raw datasets and precomputed embeddings are not included in this repository
> (see `.gitignore`). The system reads them from `DATA_ROOT` and `EMB_DIR` at runtime.

## Running the app

The app expects the following environment variables (API keys are never hard-coded):

```
OPENROUTER_API_KEY   # Llama 3.3 (analytical) + DeepSeek (lookup / reports)
VOYAGE_API_KEY       # voyage-3-large embeddings + rerank-2
GOOGLE_API_KEY       # Gemma (Dari / Pashto)
QDRANT_URL, QDRANT_API_KEY   # vector store
DATA_ROOT, EMB_DIR   # paths to datasets and embeddings
```

```bash
cd app
pip install -r requirements.txt
python app.py
```

## Evaluation (summary)

- **RAGAS (lookup path):** faithfulness 0.86, answer relevance 0.88, context recall 0.92,
  context precision 0.75.
- **Analytical execution accuracy:** 57.5% → 96% after grounding safeguards.
- **Scope detection:** 99% on a balanced 100-question set with hard negatives.
- **Multilingual (native-speaker ratings /10):** Dari 9.25, Pashto 8.1.

## Author

Ahmad Wasim Wardak — MSc Applied Artificial Intelligence, London South Bank University.

## APP Screenshot

<img width="2000" height="1026" alt="image" src="https://github.com/user-attachments/assets/d0b31469-bbe8-471e-8f9f-82ff74dfd156" />

