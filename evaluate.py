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
# from deepeval.models import LiteLLMModel
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError

from backend.paper_loader import load_document
import backend.rag_graph as rag_graph
from backend.models import ClaimVerificationResult, RelevancyDecision, RouterDecision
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
REQUEST_INTERVAL_SECONDS = 4.1
EVALUATION_MODEL_NAME = "gemini-3.1-flash-lite"
RAG_QUERY_ATTEMPTS = 2
RAG_RETRY_BACKOFF_SECONDS = 3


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
    model_name="gemini-3.8-flash",
)
# evaluation_model = LiteLLMModel(
#     model="openrouter/nvidia/nemotron-3.5-super-vl:free",
#     api_key=os.getenv("OPENROUTER_API_KEY"),
#     temperature=0,
# )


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


def run_rag_query_with_retry(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    for attempt in range(1, RAG_QUERY_ATTEMPTS + 1):
        try:
            return run_rag_query(graph, query, session_id)
        except GoogleAPIError as exc:
            if exc.code != 504 or attempt == RAG_QUERY_ATTEMPTS:
                raise
            delay = RAG_RETRY_BACKOFF_SECONDS * attempt
            print(
                f"Gemini timed out; retrying query in {delay} seconds "
                f"(attempt {attempt + 1}/{RAG_QUERY_ATTEMPTS}).",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("RAG query retry loop ended unexpectedly.")


def generate_output_from_context(query: str, retrieval_context: list[str]) -> str:
    if not retrieval_context:
        raise ValueError("Cannot generate an output without retrieved context.")
    context = "\n\n---\n\n".join(retrieval_context)
    prompt = f"Answer the question using this context:\n\n{context}\n\nQuestion: {query}"
    response = rag_llm.invoke([{"role": "user", "content": prompt}])
    if isinstance(response.content, str):
        generated_output = response.content
    elif isinstance(response.content, list):
        generated_output = "\n".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    else:
        generated_output = ""
    if not generated_output.strip():
        raise ValueError("The model returned no generated output.")
    return generated_output.strip()


def configure_evaluation_model() -> None:
    global evaluation_model, rag_llm

    rag_llm = ChatGoogleGenerativeAI(
        model=EVALUATION_MODEL_NAME,
        timeout=120,
        max_retries=4,
    )
    rag_graph.llm = rag_llm
    rag_graph.router_chain = (
        rag_graph.ROUTER_PROMPT
        | rag_llm.with_structured_output(RouterDecision)
    )
    rag_graph.retrieval_llm = rag_llm.bind_tools(rag_graph.RETRIEVAL_TOOLS)
    rag_graph.relevancy_llm = rag_llm.with_structured_output(RelevancyDecision)
    rag_graph.verification_llm = rag_llm.with_structured_output(ClaimVerificationResult)
    evaluation_model = LangChainEvaluationModel(
        rag_llm,
        model_name=EVALUATION_MODEL_NAME,
    )


def main() -> None:
    evaluation_started = time.perf_counter()
    configure_evaluation_model()
    rag_llm.rate_limiter = InMemoryRateLimiter(
        requests_per_second=1 / REQUEST_INTERVAL_SECONDS,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )

    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens()
    if not pairs:
        raise ValueError(f"No evaluation questions are available in {GOLDENS_FILE}.")
    selected_question = os.getenv("EVAL_QUESTION_NUMBER")
    if selected_question:
        try:
            question_number = int(selected_question)
        except ValueError as exc:
            raise ValueError("EVAL_QUESTION_NUMBER must be an integer.") from exc
        if question_number < 1 or question_number > len(pairs):
            raise ValueError(
                f"Question {question_number} is not available in {GOLDENS_FILE}."
            )
        questions = [(question_number, pairs[question_number - 1])]
    else:
        questions = list(enumerate(pairs, start=1))

    saved_results = (
        json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        if RESULTS_FILE.exists()
        else []
    )

    docs = load_document(PDF_PATH)
    add_paper(docs, EVAL_SESSION_ID)

    graph = build_graph(db_path="eval_checkpoints.db")
    os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "900"

    golden_query_order = {
        f"{pair['input']} as per the report in knowledge base": index
        for index, pair in enumerate(pairs)
    }

    def result_order(result: dict) -> int:
        result_input = result.get("input", "")
        return next(
            (
                index
                for query, index in golden_query_order.items()
                if result_input.startswith(query)
            ),
            len(pairs),
        )

    if selected_question:
        print(
            f"Evaluating only question {questions[0][0]}/{len(pairs)}.",
            flush=True,
        )
    else:
        print(f"Evaluating all {len(pairs)} questions sequentially.", flush=True)

    for question_number, pair in questions:
        query = f"{pair['input']} as per the report in knowledge base"
        metrics = [
            ContextualPrecisionMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
            ContextualRecallMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
            ContextualRelevancyMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
            AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
            FaithfulnessMetric(threshold=METRIC_THRESHOLD, model=evaluation_model),
        ]

        print(f"\nRunning RAG query {question_number}/{len(pairs)}...", flush=True)
        rag_started = time.perf_counter()
        answer, retrieval_context = run_rag_query_with_retry(
            graph,
            query,
            EVAL_SESSION_ID,
        )
        generated_output = (
            generate_output_from_context(query, retrieval_context)
            if retrieval_context
            else None
        )
        test_case = LLMTestCase(
            input=query,
            actual_output=answer,
            expected_output=pair["expected_output"],
            retrieval_context=retrieval_context,
        )
        rag_elapsed = time.perf_counter() - rag_started
        print(f"RAG answer completed in {rag_elapsed:.1f} seconds.", flush=True)

        print("Scoring test case...", flush=True)
        scoring_started = time.perf_counter()
        results = evaluate(
            [test_case],
            metrics,
            async_config=AsyncConfig(run_async=False, max_concurrent=1),
            cache_config=CacheConfig(write_cache=False, use_cache=False),
        )
        scoring_elapsed = time.perf_counter() - scoring_started

        new_summaries = [
            {
                "input": test_result.input,
                "actual_output": test_result.actual_output,
                "generated_output": generated_output,
                "success": test_result.success,
                "metrics": [
                    {
                        "name": metric.name,
                        "score": metric.score,
                        "passed": metric.success,
                        "reason": metric.reason,
                    }
                    for metric in test_result.metrics_data
                ],
            }
            for test_result in results.test_results
        ]
        if not new_summaries:
            raise RuntimeError(
                f"Evaluation returned no result for question {question_number}."
            )

        saved_results = [
            result
            for result in saved_results
            if not result.get("input", "").startswith(query)
        ]
        saved_results.extend(new_summaries)
        saved_results.sort(key=result_order)
        RESULTS_FILE.write_text(
            json.dumps(saved_results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"Results saved to {RESULTS_FILE} "
            f"({len(saved_results)}/{len(pairs)} complete)."
        )
        print(f"RAG answer time: {rag_elapsed:.1f} seconds.")
        print(f"Metric scoring time: {scoring_elapsed:.1f} seconds.")

    print(f"Total time including setup: {time.perf_counter() - evaluation_started:.1f} seconds.")


if __name__ == "__main__":
    main()