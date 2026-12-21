# Week 3 RAG Assistant

This adds a retrieval-augmented question-answering assistant to the existing
Data Science Job Market Analysis repository.

## Files
- `rag_assistant.py`: merges postings and skills, embeds records, builds a FAISS
  inner-product index, retrieves relevant postings, and generates cited answers.
- `rag_app.py`: Streamlit user interface.
- `run_evaluation.py`: runs the 15 test questions and records answers, sources,
  citation checks, and fields for manual failure analysis.
- `evaluation/test_questions.csv`: evaluation set.

## Install
Use the repository root (where `job_postings (1).csv` and `job_skills (1).csv` live):

```bash
pip install -r requirements-rag.txt
```

Set your Gemini API key as an environment variable. Do not put it in source code,
notebooks, GitHub commits, or screenshots.

PowerShell:
```powershell
$env:GEMINI_API_KEY="YOUR_KEY"
```

Run the assistant:
```bash
streamlit run rag_app.py
```

Run evaluation:
```bash
python run_evaluation.py
```

The first run downloads the Sentence Transformers embedding model. FAISS builds
an in-memory index from the CSV files. The Gemini API key is used only for answer
generation.

## Evaluation protocol
The script creates `evaluation/rag_test_results.csv`. Review each answer against
its source postings. The automatic citation check only checks whether citations
refer to retrieved labels; it does not prove factual correctness or relevance.
Record observed failures in `failure_notes`, implement a correction, rerun the
affected test(s), and document before/after evidence in the Week 3 write-up.

## Known limitations
- Similarity retrieval is not a substitute for exact database aggregation.
- A top-k sample cannot support whole-dataset counts.
- The assistant depends on the quality and coverage of the supplied postings.
- LLM answers require an Gemini API key and may incur API charges.
- The FAISS index is rebuilt at app startup and is not persisted to disk.
