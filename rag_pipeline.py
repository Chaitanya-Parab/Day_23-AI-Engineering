"""PDF ingestion, chunking, Chroma retrieval, and Gemini generation helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


class GeminiRateLimitError(RuntimeError):
    """Raised after the Gemini API has rejected all retry attempts."""


def extract_pdf_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Extract non-empty text by one-based PDF page number."""
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is not installed. Install requirements.txt.") from exc

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError(f"Could not read the uploaded PDF: {exc}") from exc

    with document:
        pages = [
            {"page_number": index, "text": page.get_text("text").strip()}
            for index, page in enumerate(document, start=1)
        ]

    pages = [page for page in pages if page["text"]]
    if not pages:
        raise ValueError(
            "No selectable text was found in this PDF. Scanned PDFs need OCR "
            "before they can be evaluated."
        )
    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split each page into character-sized chunks without losing page labels."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    step = chunk_size - chunk_overlap
    chunks: list[dict[str, Any]] = []
    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        page_number = int(page["page_number"])
        for start in range(0, len(text), step):
            excerpt = text[start : start + chunk_size].strip()
            if excerpt:
                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "page_number": page_number,
                        "text": excerpt,
                    }
                )
            if start + chunk_size >= len(text):
                break

    if not chunks:
        raise ValueError("There is no text to index.")
    return chunks


@lru_cache(maxsize=1)
def _embedding_model() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Install requirements.txt."
        ) from exc
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _persist_directory() -> Path:
    path = Path(os.getenv("CHROMA_PERSIST_DIRECTORY", "chroma_db")).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _collection_name(source_hash: str, chunk_size: int, chunk_overlap: int) -> str:
    config = f"{source_hash}:{chunk_size}:{chunk_overlap}:{EMBEDDING_MODEL_NAME}"
    config_hash = hashlib.sha256(config.encode("utf-8")).hexdigest()[:32]
    return f"rag_{config_hash}"


def build_chroma_index(
    chunks: list[dict[str, Any]],
    source_hash: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Create or reuse a persistent, document-and-chunk-specific collection."""
    if not chunks:
        raise ValueError("Cannot index an empty chunk list.")
    try:
        import chromadb
    except ModuleNotFoundError as exc:
        if exc.name != "chromadb":
            raise
        raise RuntimeError("ChromaDB is not installed. Install requirements.txt.") from exc

    client = chromadb.PersistentClient(path=str(_persist_directory()))
    name = _collection_name(source_hash, chunk_size, chunk_overlap)
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == len(chunks):
        return name
    if collection.count():
        client.delete_collection(name=name)
        collection = client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    model = _embedding_model()
    batch_size = 128
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset : offset + batch_size]
        texts = [chunk["text"] for chunk in batch]
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        collection.add(
            ids=[f"chunk-{chunk['chunk_id']}" for chunk in batch],
            documents=texts,
            metadatas=[
                {
                    "page_number": int(chunk["page_number"]),
                    "chunk_id": int(chunk["chunk_id"]),
                }
                for chunk in batch
            ],
            embeddings=vectors,
        )
    return name


def retrieve_passages(
    question: str,
    collection_name: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return the nearest text chunks and cosine similarities for a question."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    try:
        import chromadb
    except ModuleNotFoundError as exc:
        if exc.name != "chromadb":
            raise
        raise RuntimeError("ChromaDB is not installed. Install requirements.txt.") from exc

    try:
        from chromadb.errors import NotFoundError as MissingCollectionError
    except ImportError:
        from chromadb.errors import InvalidCollectionException as MissingCollectionError

    client = chromadb.PersistentClient(path=str(_persist_directory()))
    try:
        collection = client.get_collection(name=collection_name)
    except MissingCollectionError as exc:
        raise RuntimeError(
            "The document index is missing. Prepare the PDF again before evaluation."
        ) from exc

    query_vector = _embedding_model().encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    count = collection.count()
    if count == 0:
        raise RuntimeError("The document index contains no passages.")
    found = collection.query(
        query_embeddings=query_vector,
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    documents = found.get("documents", [[]])[0]
    metadatas = found.get("metadatas", [[]])[0]
    distances = found.get("distances", [[]])[0]
    return [
        {
            "text": text,
            "page_number": int(metadata["page_number"]),
            "similarity_score": 1.0 - float(distance),
        }
        for text, metadata, distance in zip(documents, metadatas, distances)
    ]


def _gemini_client() -> Any:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in your local .env file."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed. Install requirements.txt.") from exc
    return genai.Client(api_key=api_key)


def generate_text(
    prompt: str,
    model_name: str | None = None,
    json_response: bool = False,
) -> str:
    """Call Gemini with bounded retries for HTTP 429 rate-limit responses."""
    client = _gemini_client()
    try:
        from google.genai.errors import APIError
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed. Install requirements.txt.") from exc
    model = model_name or DEFAULT_GEMINI_MODEL
    config = {"response_mime_type": "application/json"} if json_response else None

    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            text = response.text
            if not text:
                raise RuntimeError("Gemini returned an empty response.")
            return text.strip()
        except APIError as exc:
            code = getattr(exc, "code", None)
            if (
                code != 429
                and str(code) != "429"
                and "429" not in str(exc).lower()
                and "rate limit" not in str(exc).lower()
            ):
                raise RuntimeError(
                    f"Gemini API request failed (code {code or 'unknown'}): {exc}"
                ) from exc
            if attempt == 3:
                raise GeminiRateLimitError(
                    "Gemini rate limit persisted after four attempts. Wait briefly "
                    "before retrying."
                ) from exc
            time.sleep(2**attempt)

    raise RuntimeError("Gemini generation ended without a response.")


def generate_answer(
    question: str,
    passages: list[dict[str, Any]],
    model_name: str | None = None,
) -> str:
    """Generate a context-grounded answer and ask Gemini to cite page numbers."""
    context = "\n\n".join(
        f"[Page {passage['page_number']}]\n{passage['text']}" for passage in passages
    )
    prompt = f"""You are answering a question using only the provided PDF passages.
If the passages do not contain enough information, say so plainly. Do not add
outside facts. Cite supporting page numbers in square brackets.

PDF passages:
{context or "(No passages were retrieved.)"}

Question: {question}

Answer:"""
    return generate_text(prompt, model_name=model_name)


def _question_source(
    pages: list[dict[str, Any]],
    max_chars: int = 36_000,
) -> tuple[str, set[int]]:
    """Sample page excerpts across long PDFs to keep dataset prompts bounded."""
    nonempty_pages = [page for page in pages if page.get("text")]
    if not nonempty_pages:
        raise ValueError("No page text is available to build questions.")
    sample_count = min(len(nonempty_pages), 30)
    if sample_count == len(nonempty_pages):
        selected = nonempty_pages
    else:
        positions = {
            round(index * (len(nonempty_pages) - 1) / (sample_count - 1))
            for index in range(sample_count)
        }
        selected = [nonempty_pages[index] for index in sorted(positions)]
    per_page_limit = max(500, max_chars // len(selected))
    source = "\n\n".join(
        f"[Page {page['page_number']}]\n{page['text'][:per_page_limit]}" for page in selected
    )
    return source, {int(page["page_number"]) for page in selected}


def _parse_json_object(response: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", response.strip(), flags=re.I)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Gemini did not return a JSON object.")
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Gemini returned invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Gemini's JSON response must be an object.")
    return payload


def generate_evaluation_questions(
    pages: list[dict[str, Any]],
    count: int = 6,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Generate and validate a fixed set of grounded questions for one PDF."""
    if not 5 <= count <= 10:
        raise ValueError("The evaluation dataset must contain 5 to 10 questions.")
    source, allowed_pages = _question_source(pages)
    prompt = f"""Create exactly {count} diverse evaluation questions from the PDF
excerpts below. Every answer must be directly supported by the excerpts. Do not
use outside knowledge. For each question, provide a concise expected_answer and
expected_pages as a list of one-based page numbers containing evidence.
Return only JSON in this shape:
{{"questions":[{{"question":"...","expected_answer":"...","expected_pages":[1]}}]}}

PDF excerpts:
{source}"""
    payload = _parse_json_object(
        generate_text(prompt, model_name=model_name, json_response=True)
    )
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or not 5 <= len(raw_questions) <= 10:
        raise ValueError("Gemini must return between 5 and 10 evaluation questions.")

    questions = []
    for index, item in enumerate(raw_questions, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question {index} is not a JSON object.")
        question = str(item.get("question", "")).strip()
        expected_answer = str(item.get("expected_answer", "")).strip()
        raw_pages = item.get("expected_pages", [])
        if not question or not expected_answer or not isinstance(raw_pages, list):
            raise ValueError(
                f"Question {index} needs a question, expected answer, and page list."
            )
        try:
            expected_pages = sorted({int(page) for page in raw_pages})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Question {index} contains an invalid page number.") from exc
        if not expected_pages or not set(expected_pages).issubset(allowed_pages):
            raise ValueError(
                f"Question {index} refers to pages not present in the supplied excerpts."
            )
        questions.append(
            {
                "question": question,
                "expected_answer": expected_answer,
                "expected_pages": expected_pages,
            }
        )
    return questions
