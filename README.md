# RAG Testing Dashboard

A beginner-friendly Streamlit dashboard for testing a PDF-based retrieval-
augmented generation (RAG) workflow. It extracts page-labeled text, creates
overlapping chunks, stores embeddings in a document-specific ChromaDB collection,
generates a reusable evaluation dataset, and evaluates Gemini answers against
the PDF.

## Requirements

- Python 3.11 or 3.12 (recommended for PyTorch and Sentence Transformers)
- A Google Gemini API key from Google AI Studio
- Internet access for Gemini and the first Sentence Transformers model download

The app uses PyMuPDF, `all-MiniLM-L6-v2`, ChromaDB, Google Gemini via
`google-genai`, Pandas, Plotly, and Streamlit. Official RAGAS metrics are
available as an optional evaluation step.

## Setup

1. Create and activate a virtual environment with Python 3.11 or 3.12.
2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and replace `your-gemini-api-key` with your key.
   Keep `.env` private; it is excluded by `.gitignore`. The default model is
   `gemini-3.5-flash-lite`; set `GEMINI_MODEL` if your Gemini account uses a
   different available model.
4. Start the app:

   ```powershell
   streamlit run app.py
   ```

The app does not render or send the API key to the browser. PDF text is embedded
locally. Gemini receives the selected excerpts when it generates questions,
answers, and LLM-judged scores.

## Use the dashboard

1. Upload a text-based PDF. Scanned/image-only PDFs need OCR before upload.
2. Choose a chunk size and overlap in the sidebar.
3. Select **Prepare document**. The app extracts page numbers, creates chunks,
   builds the persistent Chroma index, and generates six grounded test
   questions on the first run.
4. Review the question, reference answer, and expected page numbers.
5. Select **Run evaluation**. Each question retrieves up to five passages,
   generates an answer, and receives quality scores.
6. Expand a test case to inspect its answer, passages, page labels, similarity
   scores, and any claims the evaluator considers unsupported.
7. Download the results as CSV.

### Dataset reuse

Generated evaluation questions are saved in `test_questions.json`. The app
stores the PDF's SHA-256 fingerprint with them and reuses the questions only
when the uploaded PDF matches. Preparing a different PDF replaces this
single-project dataset file. Keep a copy if you need to preserve multiple PDF
datasets.

Chroma data is stored in `chroma_db/` by default. Collections are unique to a
PDF, chunk size, chunk overlap, and embedding model. Override the storage path
with `CHROMA_PERSIST_DIRECTORY`.

## How to interpret metrics

The dashboard intentionally distinguishes the built-in approximations from
official RAGAS metrics:

- **Retrieval hit rate**: fraction of test questions with at least one retrieved
  passage from an expected page.
- **Context precision***: fraction of retrieved passages whose page is annotated
  as relevant.
- **Context recall***: fraction of expected pages represented in the retrieved
  passages.
- **Faithfulness†** and **answer relevance†**: Gemini's 0–1 judgments based on
  the question, answer, and retrieved passages. These are LLM-judged
  approximations, not official RAGAS metrics.
- **Official RAGAS metrics**: when selected, the app reports the installed
  RAGAS metrics separately. The supported RAGAS version range is `0.2.x`, and
  LangChain's Gemini LLM and Hugging Face embedding adapters are supplied
  explicitly. Official metrics require a Gemini API key and the optional
  adapter dependencies in `requirements.txt`.

The asterisk scores are page-annotation proxies rather than token-level RAGAS
context precision/recall. Missing expected-page annotations yield no page-based
score. A case is marked failed if retrieval misses all expected pages or either
Gemini judgment is below 0.5; the threshold is a simple default, not a quality
certification.

## Rate limits and errors

Gemini 429 rate-limit responses are retried up to three times with a short
exponential delay. If the limit persists, completed test results are retained
and the dashboard asks you to wait before retrying. Other PDF, index, model, and
Gemini errors are surfaced in the app.

The Sentence Transformers model is downloaded the first time the index is
built. Chroma storage and the generated question dataset stay local unless you
choose to distribute them.
