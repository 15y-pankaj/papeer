import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import BaseModel

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase

from backend.paper_loader import load_document
from backend.rag_graph import build_graph, llm as rag_llm
from backend.vector_store import add_paper

load_dotenv()

PDF_PATH            = "documents/Openclaw_Research_Report.pdf"
GOLDENS_FILE        = Path("goldens.json")
RESULTS_FILE        = Path("eval_results.json")
EVAL_SESSION_ID     = f"evaluation_session_{uuid4()}"
MAX_CONTEXTS        = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD    = 0.6
REQUEST_INTERVAL_SECONDS = 10


class LangChainEvaluationModel(DeepEvalBaseLLM):
    def __init__(self, chat_model: BaseChatModel, model_name: str) -> None:
        self.chat_model = chat_model
        super().__init__(model=model_name)

    def load_model(self) -> BaseChatModel:
        return self.chat_model

    def generate(
        self, prompt: str, schema: type[BaseModel] | None = None
    ) -> Any:
        model = self.model.with_structured_output(schema) if schema else self.model
        response = model.invoke(prompt)
        return response if schema else response.content

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None
    ) -> Any:
        model = self.model.with_structured_output(schema) if schema else self.model
        response = await model.ainvoke(prompt)
        return response if schema else response.content

    def get_model_name(self) -> str:
        return f"{self.name} (LangChain)"


evaluation_model = LangChainEvaluationModel(
    rag_llm,
    model_name="gemini-3.5-flash-lite",
)


def generate_goldens() -> list[dict]:
    synthesizer = Synthesizer(model=evaluation_model)
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[PDF_PATH],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
        ),
    )
    pairs = [
        {"input": g.input, "expected_output": g.expected_output}
        for g in goldens
        if g.input and g.expected_output
    ]
    GOLDENS_FILE.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    return pairs


def load_goldens() -> list[dict]:
    return json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))


def run_rag_query(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    config = {"configurable": {"thread_id": f"eval_{uuid.uuid4().hex}"}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "query": query,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "rewrite_count": 0,
        },
        config=config,
    )
    raw_answer = final_state.get("answer")
    if isinstance(raw_answer, str):
        answer = raw_answer
    elif isinstance(raw_answer, list):
        text_blocks = [
            block["text"]
            for block in raw_answer
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if not text_blocks:
            raise TypeError("RAG graph returned no text blocks for the answer.")
        answer = "\n".join(text_blocks)
    else:
        raise TypeError(
            f"RAG graph returned an unsupported answer type: {type(raw_answer).__name__}."
        )
    retrieval_context = [doc.page_content for doc in (final_state.get("retrieved_docs") or [])]
    return answer, retrieval_context


def main() -> None:
    evaluation_started = time.perf_counter()
    rag_llm.timeout = 60
    rag_llm.max_retries = 2
    rag_llm.rate_limiter = InMemoryRateLimiter(
        requests_per_second=1 / REQUEST_INTERVAL_SECONDS,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )

    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens()
    if not pairs:
        raise ValueError(f"No valid evaluation questions found in {GOLDENS_FILE}.")
    saved_results = (
        json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        if RESULTS_FILE.exists()
        else []
    )
    completed_inputs = {result["input"] for result in saved_results}
    remaining_pairs = [
        pair
        for pair in pairs
        if f"{pair['input']} as per the report in knowledge base" not in completed_inputs
    ]
    if not remaining_pairs:
        print(f"All {len(pairs)} questions already have results in {RESULTS_FILE}.")
        return
    pair = remaining_pairs[0]
    query = f"{pair['input']} as per the report in knowledge base"
    question_number = next(
        index
        for index, candidate in enumerate(pairs, start=1)
        if candidate["input"] == pair["input"]
    )

    docs = load_document(PDF_PATH)
    add_paper(docs, EVAL_SESSION_ID)

    graph = build_graph(db_path="eval_checkpoints.db")

    metrics = [
        ContextualPrecisionMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
        ContextualRecallMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
        ContextualRelevancyMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
        AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
        FaithfulnessMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
    ]

    print(
        f"Evaluating question {question_number}/{len(pairs)} sequentially "
        f"(one Gemini request every {REQUEST_INTERVAL_SECONDS} seconds).",
        flush=True,
    )
    rag_started = time.perf_counter()
    print(f"Running RAG query {question_number}/{len(pairs)}...", flush=True)
    answer, retrieval_context = run_rag_query(graph, query, EVAL_SESSION_ID)
    test_case = LLMTestCase(
        input=query,
        actual_output=answer,
        expected_output=pair["expected_output"],
        retrieval_context=retrieval_context,
    )
    rag_elapsed = time.perf_counter() - rag_started
    print(f"RAG answer completed in {rag_elapsed:.1f} seconds.", flush=True)

    print("Scoring test cases sequentially...", flush=True)
    scoring_started = time.perf_counter()
    os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"
    results = evaluate(
        [test_case],
        metrics,
        async_config=AsyncConfig(run_async=False, max_concurrent=1),
        cache_config=CacheConfig(write_cache=False, use_cache=False),
    )
    scoring_elapsed = time.perf_counter() - scoring_started

    new_summaries = []
    for test_result in results.test_results:
        new_summaries.append({
            "input": test_result.input,
            "actual_output": test_result.actual_output,
            "success": test_result.success,
            "metrics": [
                {
                    "name": m.name,
                    "score": m.score,
                    "passed": m.success,
                    "reason": m.reason,
                }
                for m in test_result.metrics_data
            ],
        })

    saved_results.extend(new_summaries)
    RESULTS_FILE.write_text(
        json.dumps(saved_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to {RESULTS_FILE} ({len(saved_results)}/{len(pairs)} complete).")
    print(f"RAG answer time: {rag_elapsed:.1f} seconds.")
    print(f"Metric scoring time: {scoring_elapsed:.1f} seconds.")
    print(f"Total time including setup: {time.perf_counter() - evaluation_started:.1f} seconds.")


if __name__ == "__main__":
    main()