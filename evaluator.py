"""Simplified, page-annotated metrics and optional official RAGAS evaluation."""

from __future__ import annotations

import json
import os
import re
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable

from rag_pipeline import generate_text


def _parse_json_object(response: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", response.strip(), flags=re.I)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The Gemini evaluator did not return a JSON object.")
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"The Gemini evaluator returned invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("The Gemini evaluator's response must be a JSON object.")
    return payload


def page_annotation_metrics(
    expected_pages: list[int],
    retrieved_passages: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Calculate simplified page-label proxies, not official RAGAS metrics."""
    if not expected_pages:
        return {
            "retrieval_hit": None,
            "context_precision": None,
            "context_recall": None,
        }
    expected = {int(page) for page in expected_pages}
    retrieved_pages = [
        int(passage["page_number"]) for passage in retrieved_passages
    ]
    matching_passages = sum(page in expected for page in retrieved_pages)
    matched_pages = expected.intersection(retrieved_pages)
    return {
        "retrieval_hit": float(bool(matched_pages)),
        "context_precision": (
            matching_passages / len(retrieved_pages) if retrieved_pages else 0.0
        ),
        "context_recall": len(matched_pages) / len(expected),
    }


def llm_judgement(
    question: str,
    answer: str,
    expected_answer: str,
    retrieved_passages: list[dict[str, Any]],
    llm_call: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Ask Gemini to score support and relevance; these are heuristic scores."""
    contexts = "\n\n".join(
        f"[Page {passage['page_number']}]\n{passage['text']}"
        for passage in retrieved_passages
    )
    prompt = f"""Evaluate this RAG answer using only the information below.
Return JSON only with:
- faithfulness_score: number from 0 to 1 measuring whether factual claims in the
  answer are supported by the retrieved passages
- answer_relevance_score: number from 0 to 1 measuring whether the answer
  directly addresses the question
- unsupported_claims: a list of short claims in the answer not supported by the
  retrieved passages (empty if none)
- reasoning: one concise sentence

Question: {question}
Expected answer (reference only): {expected_answer}
Retrieved passages:
{contexts or "(No passages retrieved.)"}
Generated answer:
{answer}"""
    response = (llm_call or (lambda value: generate_text(value, json_response=True)))(
        prompt
    )
    payload = _parse_json_object(response)

    scores = {}
    for name in ("faithfulness_score", "answer_relevance_score"):
        try:
            score = float(payload[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Gemini evaluator omitted a valid {name}.") from exc
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Gemini evaluator returned an invalid {name}.")
        scores[name] = score

    claims = payload.get("unsupported_claims", [])
    if not isinstance(claims, list):
        raise ValueError("Gemini evaluator's unsupported_claims must be a list.")
    return {
        **scores,
        "unsupported_claims": [str(claim).strip() for claim in claims if str(claim).strip()],
        "evaluator_reasoning": str(payload.get("reasoning", "")).strip(),
    }


def evaluate_case(
    question: str,
    answer: str,
    expected_answer: str,
    expected_pages: list[int],
    retrieved_passages: list[dict[str, Any]],
    llm_call: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Combine page annotation metrics with Gemini's approximate judgments."""
    return {
        **page_annotation_metrics(expected_pages, retrieved_passages),
        **llm_judgement(
            question=question,
            answer=answer,
            expected_answer=expected_answer,
            retrieved_passages=retrieved_passages,
            llm_call=llm_call,
        ),
    }


def _require_supported_ragas_version() -> None:
    try:
        installed = version("ragas")
    except PackageNotFoundError as exc:
        raise ImportError(
            "RAGAS is optional. Install the RAGAS and adapter dependencies in "
            "requirements.txt to enable official metrics."
        ) from exc
    try:
        from packaging.version import Version
    except ImportError as exc:
        raise ImportError("The packaging dependency is required for RAGAS version checks.") from exc

    if not Version("0.2.0") <= Version(installed) < Version("0.3.0"):
        raise RuntimeError(
            f"Installed RAGAS {installed} is outside the supported range "
            "0.2.x. Install a compatible version with requirements.txt."
        )


def _official_metrics() -> list[Any]:
    """Resolve RAGAS 0.2 metric classes, with its 0.2 singleton API fallback."""
    try:
        from ragas.metrics import (
            AnswerRelevancy,
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
        )

        return [
            Faithfulness(),
            AnswerRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ]
    except ImportError:
        try:
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )
        except ImportError as exc:
            raise RuntimeError(
                "RAGAS 0.2 does not expose the expected metric API. "
                "Install a compatible version from requirements.txt."
            ) from exc
        return [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]


def run_ragas_evaluation(
    results: list[dict[str, Any]],
    model_name: str,
) -> dict[str, float]:
    """Run official RAGAS metrics with explicit LangChain LLM/embedding adapters."""
    _require_supported_ragas_version()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for official RAGAS metrics.")

    try:
        from datasets import Dataset
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from google.api_core.exceptions import ResourceExhausted
    except ImportError as exc:
        raise ImportError(
            "Official RAGAS evaluation needs ragas, datasets, "
            "langchain-google-genai, and langchain-huggingface. Install "
            "requirements.txt."
        ) from exc

    llm_adapter = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0,
        )
    )
    embedding_adapter = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
    )
    evaluation_rows = [
        {
            "question": result["question"],
            "answer": result["generated_answer"],
            "contexts": [
                passage["text"] for passage in result.get("retrieved_passages", [])
            ],
            "ground_truth": result["expected_answer"],
        }
        for result in results
        if result.get("generated_answer")
    ]
    if not evaluation_rows:
        raise ValueError("There are no completed answers to send to RAGAS.")

    dataset = Dataset.from_list(evaluation_rows)
    try:
        score_result = evaluate(
            dataset,
            metrics=_official_metrics(),
            llm=llm_adapter,
            embeddings=embedding_adapter,
            raise_exceptions=True,
        )
    except ResourceExhausted as exc:
        from rag_pipeline import GeminiRateLimitError

        raise GeminiRateLimitError(
            "Gemini rate limit reached during official RAGAS evaluation. "
            "Wait briefly before retrying."
        ) from exc
    score_frame = score_result.to_pandas()
    return {
        str(column): float(score_frame[column].dropna().mean())
        for column in score_frame.select_dtypes(include="number").columns
        if not score_frame[column].dropna().empty
    }
