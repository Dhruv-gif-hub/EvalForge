from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..core.config import settings

logger = logging.getLogger(__name__)


class MetricUnavailableError(RuntimeError):
    """Raised when a metric cannot be evaluated with the supplied sample."""


def _normalise(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().casefold())


def _value_and_reason(result: Any) -> tuple[float | None, str | None]:
    value = getattr(result, "value", result)
    reason = getattr(result, "reason", None)
    try:
        return float(value), str(reason) if reason is not None else None
    except (TypeError, ValueError):
        return None, str(reason) if reason is not None else None


@dataclass(slots=True)
class RagasEvaluationContext:
    """Provider clients shared by all cases in one evaluation run."""

    evaluator_llm: Any | None = None
    evaluator_embeddings: Any | None = None
    openai_client: Any | None = None
    model_error: str | None = None

    async def aclose(self) -> None:
        if self.openai_client is not None:
            await self.openai_client.close()
            self.openai_client = None


def create_evaluation_context(requested_metrics: list[str]) -> RagasEvaluationContext:
    """Create modern Ragas provider adapters once per evaluation run."""
    llm_metrics = {
        "faithfulness", "answer_relevancy", "context_precision", "context_recall",
        "context_entity_recall", "noise_sensitivity", "factual_correctness",
        "agent_goal_accuracy", "topic_adherence",
    }
    embedding_metrics = {"answer_relevancy", "semantic_similarity"}
    need_llm = any(name in llm_metrics for name in requested_metrics)
    need_embeddings = any(name in embedding_metrics for name in requested_metrics)
    if not need_llm and not need_embeddings:
        return RagasEvaluationContext()

    if not settings.openai_api_key:
        return RagasEvaluationContext(
            model_error="OPENAI_API_KEY is required for the selected Ragas LLM/embedding metrics."
        )

    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        evaluator_llm = None
        evaluator_embeddings = None

        if need_llm:
            from ragas.llms.base import llm_factory

            evaluator_llm = llm_factory(settings.ragas_evaluator_model, client=client)

        if need_embeddings:
            from ragas.embeddings.base import embedding_factory

            evaluator_embeddings = embedding_factory(
                "openai",
                model=settings.ragas_embedding_model,
                client=client,
            )

        return RagasEvaluationContext(
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
            openai_client=client,
        )
    except Exception as exc:
        logger.exception("Could not initialize Ragas evaluator clients")
        return RagasEvaluationContext(model_error=str(exc))


def _require_sample_data(metric_name: str, case: dict[str, Any], output: dict[str, Any]) -> None:
    response = output.get("response")
    contexts = output.get("retrieved_contexts") or []
    reference = case.get("reference")
    user_input = case.get("user_input")

    requirements: dict[str, tuple[bool, str]] = {
        "faithfulness": (bool(response) and bool(contexts), "response and retrieved_contexts are required"),
        "answer_relevancy": (bool(user_input) and bool(response), "user_input and response are required"),
        "context_precision": (bool(user_input) and bool(reference) and bool(contexts), "user_input, reference and retrieved_contexts are required"),
        "context_recall": (bool(user_input) and bool(reference) and bool(contexts), "user_input, reference and retrieved_contexts are required"),
        "context_entity_recall": (bool(reference) and bool(contexts), "reference and retrieved_contexts are required"),
        "noise_sensitivity": (bool(user_input) and bool(response) and bool(reference) and bool(contexts), "user_input, response, reference and retrieved_contexts are required"),
        "factual_correctness": (bool(response) and bool(reference), "response and reference are required"),
        "semantic_similarity": (bool(response) and bool(reference), "response and reference are required"),
        "bleu_score": (bool(response) and bool(reference), "response and reference are required"),
        "rouge_score": (bool(response) and bool(reference), "response and reference are required"),
    }
    if metric_name in requirements:
        is_valid, reason = requirements[metric_name]
        if not is_valid:
            raise MetricUnavailableError(reason)


def _ragas_messages(
    raw_messages: list[dict[str, Any]],
    user_input: str,
    response: str,
    actual_tool_calls: list[dict[str, Any]] | None = None,
) -> list[Any]:
    from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

    def convert_calls(calls: list[dict[str, Any]]) -> list[Any]:
        converted = []
        for call in calls:
            name = call.get("name")
            if name:
                converted.append(ToolCall(name=str(name), args=dict(call.get("args") or {})))
        return converted

    if not raw_messages:
        messages: list[Any] = [HumanMessage(content=user_input)]
        calls = convert_calls(actual_tool_calls or [])
        messages.append(AIMessage(content=response, tool_calls=calls or None))
        return messages

    messages = []
    for item in raw_messages:
        role = str(item.get("role", "")).lower()
        content = str(item.get("content") or "")
        if role in {"user", "human"}:
            messages.append(HumanMessage(content=content))
        elif role in {"assistant", "ai"}:
            messages.append(
                AIMessage(content=content, tool_calls=convert_calls(item.get("tool_calls") or []) or None)
            )
        elif role == "tool":
            messages.append(ToolMessage(content=content))

    if not any(isinstance(message, HumanMessage) for message in messages):
        messages.insert(0, HumanMessage(content=user_input))

    actual_calls = convert_calls(actual_tool_calls or [])
    if actual_calls and not any(isinstance(message, AIMessage) and message.tool_calls for message in messages):
        messages.append(AIMessage(content="", tool_calls=actual_calls))

    if not any(isinstance(message, AIMessage) and message.content for message in messages):
        messages.append(AIMessage(content=response))
    return messages


def _score_id_metric(metric_name: str, case: dict[str, Any], output: dict[str, Any]) -> float:
    """Deterministic ID overlap metrics; no judge model or text embeddings required."""
    retrieved = set(output.get("retrieved_context_ids") or [])
    expected = set(case.get("reference_context_ids") or [])
    if not retrieved or not expected:
        raise MetricUnavailableError("retrieved_context_ids and reference_context_ids are required")
    overlap = len(retrieved & expected)
    if metric_name == "id_based_context_precision":
        return overlap / len(retrieved)
    return overlap / len(expected)


async def _score_ragas_collection_metric(
    metric_name: str,
    *,
    case: dict[str, Any],
    output: dict[str, Any],
    evaluator_llm: Any | None,
    evaluator_embeddings: Any | None,
) -> tuple[float | None, str | None]:
    """Score with the Ragas 0.4 collections API (the supported API for new projects)."""
    import ragas.metrics.collections as collections

    response = output.get("response") or ""
    contexts = output.get("retrieved_contexts") or []
    user_input = case.get("user_input") or ""
    reference = case.get("reference")

    metric_map = {
        "faithfulness": "Faithfulness",
        "answer_relevancy": "AnswerRelevancy",
        "context_precision": "ContextPrecision",
        "context_recall": "ContextRecall",
        "context_entity_recall": "ContextEntityRecall",
        "noise_sensitivity": "NoiseSensitivity",
        "factual_correctness": "FactualCorrectness",
        "semantic_similarity": "SemanticSimilarity",
        "bleu_score": "BleuScore",
        "rouge_score": "RougeScore",
        "tool_call_accuracy": "ToolCallAccuracy",
        "tool_call_f1": "ToolCallF1",
        "agent_goal_accuracy": "AgentGoalAccuracyWithReference",
        "topic_adherence": "TopicAdherence",
    }
    class_name = metric_map.get(metric_name)
    metric_class = getattr(collections, class_name, None) if class_name else None
    if metric_class is None:
        raise MetricUnavailableError(f"Ragas collections API does not expose '{metric_name}'.")

    kwargs: dict[str, Any] = {}
    if metric_name in {
        "faithfulness", "context_precision", "context_recall", "context_entity_recall",
        "noise_sensitivity", "factual_correctness", "agent_goal_accuracy", "topic_adherence",
    }:
        if evaluator_llm is None:
            raise MetricUnavailableError("An evaluator LLM is required for this metric.")
        kwargs["llm"] = evaluator_llm
    if metric_name in {"answer_relevancy", "semantic_similarity"}:
        if metric_name == "answer_relevancy" and evaluator_llm is None:
            raise MetricUnavailableError("An evaluator LLM is required for answer_relevancy.")
        if evaluator_embeddings is None:
            raise MetricUnavailableError("An evaluator embedding model is required for this metric.")
        kwargs["embeddings"] = evaluator_embeddings
        if metric_name == "answer_relevancy":
            kwargs["llm"] = evaluator_llm
    if metric_name == "rouge_score":
        kwargs.update({"rouge_type": "rougeL", "mode": "fmeasure"})
    if metric_name == "topic_adherence":
        kwargs["mode"] = "precision"

    metric = metric_class(**kwargs)

    if metric_name in {"tool_call_accuracy", "tool_call_f1", "agent_goal_accuracy", "topic_adherence"}:
        raw_messages = output.get("messages") or []
        messages = _ragas_messages(
            raw_messages,
            user_input,
            response,
            output.get("tool_calls") or [],
        )
        if metric_name in {"tool_call_accuracy", "tool_call_f1"}:
            from ragas.messages import ToolCall

            reference_calls = [
                ToolCall(name=str(call["name"]), args=dict(call.get("args") or {}))
                for call in (case.get("reference_tool_calls") or [])
                if call.get("name")
            ]
            if not reference_calls:
                raise MetricUnavailableError("reference_tool_calls is required for this agent metric.")
            result = await metric.ascore(user_input=messages, reference_tool_calls=reference_calls)
        elif metric_name == "agent_goal_accuracy":
            if not reference:
                raise MetricUnavailableError("reference is required for agent_goal_accuracy.")
            result = await metric.ascore(user_input=messages, reference=reference)
        else:
            reference_topics = case.get("reference_topics") or []
            if not reference_topics:
                raise MetricUnavailableError("reference_topics is required for topic_adherence.")
            result = await metric.ascore(user_input=messages, reference_topics=reference_topics)
    elif metric_name == "faithfulness":
        result = await metric.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=contexts,
        )
    elif metric_name == "answer_relevancy":
        result = await metric.ascore(user_input=user_input, response=response)
    elif metric_name in {"context_precision", "context_recall"}:
        result = await metric.ascore(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=contexts,
        )
    elif metric_name == "context_entity_recall":
        result = await metric.ascore(reference=reference, retrieved_contexts=contexts)
    elif metric_name == "noise_sensitivity":
        result = await metric.ascore(
            user_input=user_input,
            response=response,
            reference=reference,
            retrieved_contexts=contexts,
        )
    elif metric_name in {"factual_correctness", "semantic_similarity", "bleu_score", "rouge_score"}:
        result = await metric.ascore(response=response, reference=reference)
    else:
        raise MetricUnavailableError(f"Unsupported Ragas metric: {metric_name}")

    return _value_and_reason(result)


async def score_case(
    *,
    requested_metrics: list[str],
    case: dict[str, Any],
    output: dict[str, Any],
    evaluation_context: RagasEvaluationContext | None = None,
) -> dict[str, dict[str, Any]]:
    """Score one target response and isolate failures at metric level."""
    scores: dict[str, dict[str, Any]] = {}
    context = evaluation_context or create_evaluation_context(requested_metrics)
    evaluator_llm = context.evaluator_llm
    evaluator_embeddings = context.evaluator_embeddings

    for metric_name in requested_metrics:
        try:
            if metric_name == "exact_match":
                reference = case.get("reference")
                response = output.get("response")
                if reference is None or response is None:
                    raise MetricUnavailableError("reference and response are required")
                score = 1.0 if _normalise(response) == _normalise(reference) else 0.0
                reason = "Normalized exact-string comparison."
            elif metric_name in {"id_based_context_precision", "id_based_context_recall"}:
                score = _score_id_metric(metric_name, case, output)
                reason = "Deterministic overlap of retrieved and curated relevant context IDs."
            else:
                _require_sample_data(metric_name, case, output)
                needs_provider = metric_name in {
                    "faithfulness", "answer_relevancy", "context_precision", "context_recall",
                    "context_entity_recall", "noise_sensitivity", "factual_correctness",
                    "semantic_similarity", "agent_goal_accuracy", "topic_adherence",
                }
                if needs_provider and context.model_error:
                    raise RuntimeError(context.model_error)
                score, reason = await _score_ragas_collection_metric(
                    metric_name,
                    case=case,
                    output=output,
                    evaluator_llm=evaluator_llm,
                    evaluator_embeddings=evaluator_embeddings,
                )

            scores[metric_name] = {"score": score, "status": "completed", "reason": reason}
        except MetricUnavailableError as exc:
            scores[metric_name] = {"score": None, "status": "skipped", "reason": str(exc)}
        except Exception as exc:  # one metric failure must not discard the other metric scores
            logger.exception("Ragas metric %s failed", metric_name)
            scores[metric_name] = {"score": None, "status": "error", "reason": str(exc)}

    return scores
