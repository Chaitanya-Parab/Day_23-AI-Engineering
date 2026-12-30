"""Streamlit UI for preparing and evaluating a PDF-based RAG system."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from evaluator import evaluate_case, run_ragas_evaluation
from rag_pipeline import (
    GeminiRateLimitError,
    build_chroma_index,
    chunk_pages,
    extract_pdf_pages,
    generate_answer,
    generate_evaluation_questions,
    generate_text,
    retrieve_passages,
)

load_dotenv()

DATASET_PATH = Path(__file__).with_name("test_questions.json")
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(
    page_title="RAG Testing Dashboard",
    page_icon=":material/analytics:",
    layout="wide",
)


def _source_hash(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def _read_saved_questions(source_hash: str) -> list[dict[str, Any]] | None:
    """Return saved questions only when they belong to this exact PDF."""
    if not DATASET_PATH.exists():
        return None

    try:
        payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        st.warning(
            f"{DATASET_PATH.name} is not valid JSON and will be regenerated "
            f"({exc.msg})."
        )
        return None

    if not isinstance(payload, dict):
        st.warning(f"{DATASET_PATH.name} must contain a JSON object and will be regenerated.")
        return None
    if payload.get("source_pdf_sha256") != source_hash:
        return None

    questions = payload.get("questions")
    if not isinstance(questions, list) or not 5 <= len(questions) <= 10:
        st.warning("The saved dataset is incomplete and will be regenerated.")
        return None
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("question"), str)
        or not item.get("question", "").strip()
        or not isinstance(item.get("expected_answer"), str)
        or not item.get("expected_answer", "").strip()
        or not isinstance(item.get("expected_pages"), list)
        for item in questions
    ):
        st.warning("The saved dataset has invalid question entries and will be regenerated.")
        return None
    return questions


def _save_questions(
    pdf_bytes: bytes,
    source_name: str,
    questions: list[dict[str, Any]],
) -> None:
    payload = {
        "version": 1,
        "source_pdf_name": source_name,
        "source_pdf_sha256": _source_hash(pdf_bytes),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "questions": questions,
    }
    temporary_path = DATASET_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(DATASET_PATH)


def _average(results: list[dict[str, Any]], field: str) -> float | None:
    values = [result[field] for result in results if result.get(field) is not None]
    return sum(values) / len(values) if values else None


def _csv_for_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    flat_rows = []
    for result in results:
        row = {
            key: value
            for key, value in result.items()
            if key not in {"retrieved_passages", "unsupported_claims"}
        }
        row["unsupported_claims"] = " | ".join(result.get("unsupported_claims", []))
        row["retrieved_passages"] = "\n\n".join(
            (
                f"Page {passage['page_number']} "
                f"(cosine similarity {passage['similarity_score']:.3f}): "
                f"{passage['text']}"
            )
            for passage in result.get("retrieved_passages", [])
        )
        flat_rows.append(row)
    return pd.DataFrame(flat_rows)


st.title("RAG Testing Dashboard", anchor=False)
st.caption(
    "Evaluate retrieval and answer quality against a reusable, PDF-grounded test set."
)

with st.sidebar:
    st.header("Document setup")
    uploaded_pdf = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="The PDF is processed locally; only evaluation prompts are sent to Gemini.",
    )
    chunk_size = st.slider(
        "Chunk size (characters)",
        min_value=300,
        max_value=3000,
        value=1000,
        step=100,
    )
    chunk_overlap = st.slider(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=900,
        value=150,
        step=25,
        help="Overlap must be smaller than the chunk size.",
    )
    st.divider()
    st.subheader("Evaluation settings")
    run_official_ragas = st.checkbox(
        "Also run official RAGAS metrics",
        value=False,
        help=(
            "Optional and more expensive. Uses the RAGAS metrics with Gemini and "
            "the same Sentence Transformers embedding model."
        ),
    )
    if os.getenv("GEMINI_API_KEY"):
        st.success("Gemini API key is configured.")
    else:
        st.warning("Set GEMINI_API_KEY in .env to prepare questions and evaluate.")

pdf_bytes = uploaded_pdf.getvalue() if uploaded_pdf is not None else None
current_hash = _source_hash(pdf_bytes) if pdf_bytes else None
prepared = st.session_state.get("prepared_document")
is_prepared = bool(
    prepared
    and current_hash
    and prepared.get("source_pdf_sha256") == current_hash
    and prepared.get("chunk_size") == chunk_size
    and prepared.get("chunk_overlap") == chunk_overlap
    and prepared.get("questions")
)

setup_col, details_col = st.columns([1, 2], vertical_alignment="bottom")
with setup_col:
    prepare_clicked = st.button(
        "Prepare document",
        type="primary",
        width="stretch",
        disabled=pdf_bytes is None or chunk_overlap >= chunk_size,
    )
with details_col:
    if pdf_bytes is None:
        st.info("Upload a PDF to begin.")
    elif chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")
    elif is_prepared:
        st.success(
            f"Ready: {prepared['source_pdf_name']} · "
            f"{len(prepared['chunks']):,} chunks · "
            f"{len(prepared['questions'])} evaluation questions"
        )
    else:
        st.info("Prepare this PDF to extract, index, and create its evaluation set.")

if prepare_clicked and pdf_bytes is not None:
    if not os.getenv("GEMINI_API_KEY"):
        st.error(
            "GEMINI_API_KEY is not configured. Add it to a local .env file and "
            "restart the app; the key is never shown in the dashboard."
        )
    else:
        try:
            with st.spinner("Extracting pages and building the document index..."):
                pages = extract_pdf_pages(pdf_bytes)
                chunks = chunk_pages(
                    pages,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                collection_name = build_chroma_index(
                    chunks,
                    source_hash=current_hash,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                saved_questions = _read_saved_questions(current_hash)
                questions = saved_questions or generate_evaluation_questions(pages)
                if saved_questions is None:
                    _save_questions(pdf_bytes, uploaded_pdf.name, questions)

            st.session_state.prepared_document = {
                "source_pdf_name": uploaded_pdf.name,
                "source_pdf_sha256": current_hash,
                "pages": pages,
                "chunks": chunks,
                "collection_name": collection_name,
                "questions": questions,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            }
            st.session_state.evaluation_results = []
            st.session_state.ragas_scores = None
            st.success(
                f"Prepared {uploaded_pdf.name}: {len(pages)} pages, "
                f"{len(chunks)} chunks, and {len(questions)} questions."
            )
            st.rerun()
        except GeminiRateLimitError as exc:
            st.error(str(exc))
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Could not prepare this PDF: {exc}")

prepared = st.session_state.get("prepared_document")
is_prepared = bool(
    prepared
    and current_hash
    and prepared.get("source_pdf_sha256") == current_hash
    and prepared.get("chunk_size") == chunk_size
    and prepared.get("chunk_overlap") == chunk_overlap
    and prepared.get("questions")
)

if (
    prepared
    and pdf_bytes
    and (
        prepared.get("source_pdf_sha256") != current_hash
        or prepared.get("chunk_size") != chunk_size
        or prepared.get("chunk_overlap") != chunk_overlap
    )
):
    st.warning(
        "The uploaded PDF or chunk settings have changed. Prepare the current PDF "
        "before running an evaluation."
    )

if is_prepared:
    st.subheader("Evaluation dataset")
    dataset_preview = pd.DataFrame(
        [
            {
                "Question": item["question"],
                "Expected answer": item["expected_answer"],
                "Expected pages": ", ".join(
                    str(page) for page in item["expected_pages"]
                ),
            }
            for item in prepared["questions"]
        ]
    )
    st.dataframe(
        dataset_preview,
        hide_index=True,
        width="stretch",
        alt="The fixed PDF-grounded questions, expected answers, and reference pages",
    )
    st.caption(
        f"Saved to `{DATASET_PATH.name}`. The dataset is reused only when its "
        "SHA-256 fingerprint matches the uploaded PDF."
    )

    run_clicked = st.button(
        "Run evaluation",
        type="primary",
        width="stretch",
        key="run_evaluation",
        disabled=not bool(os.getenv("GEMINI_API_KEY")),
    )
    if run_clicked:
        results: list[dict[str, Any]] = []
        st.session_state.evaluation_results = results
        st.session_state.ragas_scores = None
        progress = st.progress(0, text="Starting evaluation...")
        rate_limited = False
        try:
            for index, item in enumerate(prepared["questions"], start=1):
                progress.progress(
                    (index - 1) / len(prepared["questions"]),
                    text=f"Evaluating question {index} of {len(prepared['questions'])}",
                )
                try:
                    passages = retrieve_passages(
                        item["question"],
                        collection_name=prepared["collection_name"],
                        top_k=5,
                    )
                    answer = generate_answer(
                        item["question"],
                        passages,
                        model_name=DEFAULT_MODEL,
                    )
                    case_metrics = evaluate_case(
                        question=item["question"],
                        answer=answer,
                        expected_answer=item["expected_answer"],
                        expected_pages=item.get("expected_pages", []),
                        retrieved_passages=passages,
                        llm_call=lambda prompt: generate_text(
                            prompt,
                            model_name=DEFAULT_MODEL,
                            json_response=True,
                        ),
                    )
                    failed = (
                        case_metrics["retrieval_hit"] == 0
                        or case_metrics["faithfulness_score"] < 0.5
                        or case_metrics["answer_relevance_score"] < 0.5
                    )
                    results.append(
                        {
                            "question": item["question"],
                            "expected_answer": item["expected_answer"],
                            "expected_pages": item.get("expected_pages", []),
                            "generated_answer": answer,
                            "retrieved_passages": passages,
                            **case_metrics,
                            "status": "FAIL" if failed else "PASS",
                            "error": "",
                        }
                    )
                    st.session_state.evaluation_results = results
                except GeminiRateLimitError as exc:
                    rate_limited = True
                    results.append(
                        {
                            "question": item["question"],
                            "expected_answer": item["expected_answer"],
                            "expected_pages": item.get("expected_pages", []),
                            "generated_answer": "",
                            "retrieved_passages": [],
                            "retrieval_hit": None,
                            "context_precision": None,
                            "context_recall": None,
                            "faithfulness_score": None,
                            "answer_relevance_score": None,
                            "unsupported_claims": [],
                            "evaluator_reasoning": "",
                            "status": "ERROR",
                            "error": str(exc),
                        }
                    )
                    st.session_state.evaluation_results = results
                    break

            progress.progress(1.0, text="Evaluation finished.")
            if rate_limited:
                st.error(
                    "Gemini rate limit reached. Completed results are retained; "
                    "wait before retrying the remaining questions."
                )
            elif run_official_ragas:
                with st.spinner("Calculating official RAGAS metrics..."):
                    successful_results = [
                        row for row in results if row.get("generated_answer")
                    ]
                    if successful_results:
                        st.session_state.ragas_scores = run_ragas_evaluation(
                            successful_results,
                            model_name=DEFAULT_MODEL,
                        )
            st.rerun()
        except ImportError as exc:
            st.error(
                "Official RAGAS dependencies are unavailable. Install the packages "
                "from requirements.txt and try again. "
                f"Details: {exc}"
            )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Evaluation failed: {exc}")

results = st.session_state.get("evaluation_results", [])
if results:
    st.divider()
    st.header("Evaluation results")

    metric_specs = [
        ("Retrieval hit rate", "retrieval_hit"),
        ("Context precision*", "context_precision"),
        ("Context recall*", "context_recall"),
        ("Faithfulness†", "faithfulness_score"),
        ("Answer relevance†", "answer_relevance_score"),
    ]
    metric_columns = st.columns(len(metric_specs))
    for column, (label, field) in zip(metric_columns, metric_specs):
        score = _average(results, field)
        with column:
            st.metric(
                label,
                f"{score:.1%}" if score is not None else "—",
                border=True,
            )
    st.caption(
        "* Simplified page-annotation proxies: precision is the fraction of "
        "retrieved passages on expected pages; recall is the fraction of expected "
        "pages retrieved. † Gemini-judged scores, not official RAGAS metrics."
    )

    score_rows = [
        {
            "Question": f"Q{index}",
            "Retrieval hit rate": result["retrieval_hit"],
            "Faithfulness": result["faithfulness_score"],
            "Answer relevance": result["answer_relevance_score"],
        }
        for index, result in enumerate(results, start=1)
        if result.get("retrieval_hit") is not None
    ]
    if score_rows:
        score_frame = pd.DataFrame(score_rows).melt(
            id_vars="Question",
            var_name="Metric",
            value_name="Score",
        )
        score_chart = px.bar(
            score_frame,
            x="Question",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1],
            title="Per-question retrieval and answer scores",
        )
        score_chart.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(
            score_chart,
            width="stretch",
            config={"displayModeBar": False},
        )

    ragas_scores = st.session_state.get("ragas_scores")
    if ragas_scores:
        st.subheader("Official RAGAS metrics")
        ragas_columns = st.columns(max(1, len(ragas_scores)))
        for column, (name, value) in zip(ragas_columns, ragas_scores.items()):
            with column:
                st.metric(name.replace("_", " ").title(), f"{value:.1%}", border=True)
        ragas_chart = px.bar(
            pd.DataFrame(
                [{"Metric": name.replace("_", " ").title(), "Score": value}
                 for name, value in ragas_scores.items()]
            ),
            x="Metric",
            y="Score",
            range_y=[0, 1],
            title="Average official RAGAS scores",
        )
        ragas_chart.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(
            ragas_chart,
            width="stretch",
            config={"displayModeBar": False},
        )

    for index, result in enumerate(results, start=1):
        title = f"Q{index}: {result['question']}"
        with st.expander(f"{result['status']} — {title}", expanded=result["status"] != "PASS"):
            if result["status"] == "FAIL":
                st.warning(
                    "This test case failed at least one quality threshold. "
                    "Review the retrieval pages and unsupported claims below."
                )
            elif result["status"] == "ERROR":
                st.error(result.get("error") or "This question was not evaluated.")

            st.markdown("**Expected answer**")
            st.write(result["expected_answer"])
            if result.get("expected_pages"):
                st.caption(
                    "Expected page(s): "
                    + ", ".join(str(page) for page in result["expected_pages"])
                )
            st.markdown("**Generated answer**")
            st.write(result.get("generated_answer") or "No answer was generated.")

            if result.get("unsupported_claims"):
                st.warning(
                    "Potentially unsupported claims: "
                    + " | ".join(result["unsupported_claims"])
                )
            if result.get("evaluator_reasoning"):
                st.caption("Gemini evaluator: " + result["evaluator_reasoning"])

            passages = result.get("retrieved_passages", [])
            if passages:
                st.markdown("**Retrieved passages**")
                for passage_index, passage in enumerate(passages, start=1):
                    st.markdown(
                        f"**Passage {passage_index} · page {passage['page_number']} · "
                        f"cosine similarity {passage['similarity_score']:.3f}**"
                    )
                    st.write(passage["text"])
            else:
                st.info("No passages were retrieved for this test case.")

    csv_data = _csv_for_results(results).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download evaluation results as CSV",
        data=csv_data,
        file_name="rag_evaluation_results.csv",
        mime="text/csv",
        width="stretch",
    )
