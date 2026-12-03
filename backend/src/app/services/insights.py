from __future__ import annotations

from typing import Any

from ..services.metric_catalog import METRICS

DEFAULT_THRESHOLDS = {
    "faithfulness": 0.80,
    "answer_relevancy": 0.75,
    "context_precision": 0.75,
    "context_recall": 0.75,
    "context_entity_recall": 0.70,
    "id_based_context_precision": 0.75,
    "id_based_context_recall": 0.75,
    "factual_correctness": 0.75,
    "semantic_similarity": 0.80,
    "tool_call_accuracy": 0.85,
    "tool_call_f1": 0.80,
    "agent_goal_accuracy": 0.90,
    "topic_adherence": 0.90,
    "exact_match": 0.80,
    "noise_sensitivity": 0.20,
}


def aggregate_case_scores(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_values: dict[str, list[float]] = {}
    metric_errors: dict[str, int] = {}
    metric_skips: dict[str, int] = {}
    latencies: list[float] = []
    errored_cases = 0

    for result in case_results:
        if result.get("error_message"):
            errored_cases += 1
        latency = (result.get("operational") or {}).get("latency_ms")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))
        for name, item in (result.get("metrics") or {}).items():
            value = item.get("score") if isinstance(item, dict) else None
            if isinstance(value, (int, float)):
                metric_values.setdefault(name, []).append(float(value))
            elif isinstance(item, dict) and item.get("status") == "error":
                metric_errors[name] = metric_errors.get(name, 0) + 1
            elif isinstance(item, dict) and item.get("status") == "skipped":
                metric_skips[name] = metric_skips.get(name, 0) + 1

    metrics_summary = {
        name: {
            "mean": round(sum(values) / len(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "scored_cases": len(values),
            "error_cases": metric_errors.get(name, 0),
            "skipped_cases": metric_skips.get(name, 0),
        }
        for name, values in metric_values.items()
        if values
    }
    return {
        "total_cases": len(case_results),
        "errored_cases": errored_cases,
        "error_rate": round(errored_cases / len(case_results), 4) if case_results else 0.0,
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "metrics": metrics_summary,
        "metric_errors": metric_errors,
        "metric_skips": metric_skips,
    }


def build_insights(summary: dict[str, Any], thresholds: dict[str, float]) -> tuple[list[dict[str, Any]], bool]:
    insights: list[dict[str, Any]] = []
    passed = summary.get("errored_cases", 0) == 0

    if summary.get("errored_cases", 0):
        insights.append({
            "severity": "high",
            "area": "reliability",
            "metric": "target_error_rate",
            "message": f"{summary['errored_cases']} target calls failed; inspect target endpoint errors and timeouts.",
            "suggested_action": "Review the per-case error messages, app availability, and the evaluation adapter endpoint.",
        })

    for metric_name, threshold in thresholds.items():
        metric_result = summary.get("metrics", {}).get(metric_name)
        if metric_result is None or metric_result.get("scored_cases", 0) == 0:
            passed = False
            insights.append({
                "severity": "high",
                "area": METRICS.get(metric_name, {}).get("family", "quality"),
                "metric": metric_name,
                "threshold": threshold,
                "message": f"{metric_name} produced no usable scores; the quality gate cannot verify this metric.",
                "suggested_action": "Check dataset annotations, target evidence fields, OpenAI credentials, and the Ragas worker logs.",
            })
            continue
        error_count = metric_result.get("error_cases", 0)
        if error_count:
            passed = False
            insights.append({
                "severity": "high",
                "area": "evaluation",
                "metric": metric_name,
                "message": f"{metric_name} failed to score {error_count} case(s).",
                "suggested_action": "Inspect per-case metric errors and the installed Ragas metric compatibility.",
            })
        score = metric_result.get("mean")
        if score is None:
            continue
        metric_info = METRICS.get(metric_name, {})
        higher_is_better = metric_info.get("higher_is_better", True)
        failed = score < threshold if higher_is_better else score > threshold
        if failed:
            passed = False
            area = metric_info.get("family", "quality")
            suggestions = {
                "faithfulness": "Inspect unsupported claims, retrieval coverage, and answer prompts. Add citations or a grounded-answer constraint.",
                "answer_relevancy": "Inspect query rewriting, intent extraction, and answer focus. Check whether the model is answering the asked question.",
                "context_precision": "Inspect reranking, top-k, chunk overlap, metadata filters, and retrieval ranking.",
                "context_recall": "Inspect chunking, embedding model, index coverage, query expansion, and top-k.",
                "context_entity_recall": "Check entity extraction, chunk boundaries, and whether the source documents contain the expected entities.",
                "id_based_context_precision": "Inspect whether retrieved chunk IDs are relevant; review filters and ranking.",
                "id_based_context_recall": "Check whether the retriever is missing known relevant chunk IDs; inspect top-k and query expansion.",
                "noise_sensitivity": "Reduce irrelevant retrieved chunks and strengthen context selection / answer grounding.",
                "factual_correctness": "Inspect reference mismatches, source-of-truth coverage, and the generation prompt.",
                "semantic_similarity": "Compare answer completeness and phrasing against references; similarity is not a substitute for factual correctness.",
                "tool_call_accuracy": "Inspect LangGraph routing, tool descriptions, argument schemas, and expected tool order.",
                "tool_call_f1": "Inspect unnecessary tool calls and missing tools; compare tool selection precision and recall.",
                "agent_goal_accuracy": "Inspect planner decomposition, node transitions, tool results, and the writer's final report.",
                "topic_adherence": "Inspect agent system instructions, route constraints, and whether off-domain requests are rejected or redirected.",
                "bleu_score": "Inspect answer wording and completeness against the reference; n-gram overlap is not a factuality measure.",
                "rouge_score": "Inspect missing reference content; ROUGE-L is a lexical overlap signal, not a semantic or factuality judge.",
                "exact_match": "Check deterministic formatting or output normalization; exact match is usually too strict for prose.",
            }
            insights.append({
                "severity": "high" if (threshold - score if higher_is_better else score - threshold) >= 0.20 else "medium",
                "area": area,
                "metric": metric_name,
                "score": score,
                "threshold": threshold,
                "message": f"{metric_name} failed its quality gate ({score:.3f}; threshold {threshold:.3f}).",
                "suggested_action": suggestions.get(metric_name, "Inspect failed examples and refine the relevant component."),
            })
        else:
            insights.append({
                "severity": "info",
                "area": metric_info.get("family", "quality"),
                "metric": metric_name,
                "score": score,
                "threshold": threshold,
                "message": f"{metric_name} passed its quality gate.",
            })

    if summary.get("average_latency_ms") is not None:
        insights.append({
            "severity": "info",
            "area": "performance",
            "metric": "average_latency_ms",
            "score": summary["average_latency_ms"],
            "message": "Average target response latency across successful calls.",
        })

    return insights, passed


def compare_with_baseline(
    current_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    *,
    tolerance: float,
    metric_names: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Compare metric means with a prior successful run using direction-aware deltas."""
    comparisons: dict[str, Any] = {}
    insights: list[dict[str, Any]] = []
    passed = True

    current_metrics = current_summary.get("metrics", {})
    baseline_metrics = baseline_summary.get("metrics", {})

    names_to_compare = metric_names or list(current_metrics)
    for metric_name in names_to_compare:
        current_result = current_metrics.get(metric_name)
        baseline_result = baseline_metrics.get(metric_name)
        current_score = current_result.get("mean") if current_result else None
        baseline_score = baseline_result.get("mean") if baseline_result else None

        if current_score is None or baseline_score is None:
            comparisons[metric_name] = {
                "status": "not_comparable",
                "current_mean": current_score,
                "baseline_mean": baseline_score,
                "reason": "A score is missing from the current or baseline run.",
            }
            passed = False
            insights.append({
                "severity": "high",
                "area": "regression",
                "metric": metric_name,
                "message": f"{metric_name} could not be compared with the baseline.",
                "suggested_action": "Check that both runs used the same metric pack and that every case produced a valid score.",
            })
            continue

        higher_is_better = METRICS.get(metric_name, {}).get("higher_is_better", True)
        raw_delta = round(float(current_score) - float(baseline_score), 4)
        directional_delta = raw_delta if higher_is_better else -raw_delta
        regressed = directional_delta < -tolerance
        comparisons[metric_name] = {
            "status": "regressed" if regressed else "stable_or_improved",
            "current_mean": current_score,
            "baseline_mean": baseline_score,
            "delta": raw_delta,
            "directional_improvement": round(directional_delta, 4),
            "tolerance": tolerance,
            "higher_is_better": higher_is_better,
        }

        if regressed:
            passed = False
            insights.append({
                "severity": "high" if abs(directional_delta) >= 0.15 else "medium",
                "area": "regression",
                "metric": metric_name,
                "score": current_score,
                "baseline_score": baseline_score,
                "delta": raw_delta,
                "tolerance": tolerance,
                "message": (
                    f"{metric_name} regressed by {abs(directional_delta):.3f} "
                    f"relative to baseline (allowed tolerance {tolerance:.3f})."
                ),
                "suggested_action": "Inspect the newly failing dataset cases and compare their traces with the baseline run before promoting this change.",
            })

    result = {
        "tolerance": tolerance,
        "metrics": comparisons,
        "regressed_metrics": [name for name, item in comparisons.items() if item.get("status") == "regressed"],
        "not_comparable_metrics": [name for name, item in comparisons.items() if item.get("status") == "not_comparable"],
    }
    return result, insights, passed
