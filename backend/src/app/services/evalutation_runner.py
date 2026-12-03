from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ..core.config import settings
from ..db.models import (
    Dataset,
    EvaluationCaseResult,
    EvaluationRun,
    Project,
)
from ..db.session import AsyncSessionLocal
from ..services.insights import (
    DEFAULT_THRESHOLDS,
    aggregate_case_scores,
    build_insights,
    compare_with_baseline,
)
from ..services.langsmith_client import publish_metric_feedback
from ..services.ragas_evaluator import (
    create_evaluation_context,
    score_case,
)
from ..services.target_client import invoke_target

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def run_evaluation(run_id: str) -> None:
    async with AsyncSessionLocal() as session:
        result = await session.scalars(
            select(EvaluationRun)
            .where(EvaluationRun.id == run_id)
            .options(
                selectinload(EvaluationRun.project),
                selectinload(EvaluationRun.dataset).selectinload(Dataset.cases),
            )
        )
        run = result.first()
        if run is None:
            logger.error("Evaluation run %s does not exist", run_id)
            return
        if run.status in {"completed", "failed"}:
            return

        run.status = "running"
        run.started_at = utcnow()
        run.error_message = None
        await session.commit()

        project: Project = run.project
        dataset: Dataset = run.dataset
        case_results: list[dict[str, Any]] = []
        thresholds = {**DEFAULT_THRESHOLDS, **(run.thresholds or {})}
        evaluator_context = create_evaluation_context(run.metrics)

        semaphore = asyncio.Semaphore(settings.target_max_concurrency)

        async def process_case(case: Any) -> dict[str, Any]:
            async with semaphore:
                output: dict[str, Any] = {
                    "response": "", "retrieved_contexts": [], "retrieved_context_ids": [],
                    "tool_calls": [], "messages": [], "langsmith_run_id": None,
                }
                operational: dict[str, Any] = {}
                error_message = None
                try:
                    output, operational = await invoke_target(project, case)
                    case_data = {
                        "user_input": case.user_input,
                        "reference": case.reference,
                        "reference_contexts": case.reference_contexts,
                        "reference_context_ids": case.reference_context_ids,
                        "reference_topics": case.reference_topics,
                        "reference_tool_calls": case.reference_tool_calls,
                    }
                    metric_scores = await score_case(
                        requested_metrics=run.metrics,
                        case=case_data,
                        output=output,
                        evaluation_context=evaluator_context,
                    )
                    return {
                        "case_id": case.id,
                        "response": output["response"],
                        "retrieved_contexts": output["retrieved_contexts"],
                        "retrieved_context_ids": output["retrieved_context_ids"],
                        "tool_calls": output["tool_calls"],
                        "messages": output["messages"],
                        "metrics": metric_scores,
                        "operational": operational,
                        "langsmith_run_id": output.get("langsmith_run_id"),
                        "error_message": None,
                    }
                except Exception as exc:
                    logger.exception("Evaluation case %s failed", case.id)
                    error_message = str(exc)
                    return {
                        "case_id": case.id,
                        "response": output.get("response"),
                        "retrieved_contexts": output.get("retrieved_contexts", []),
                        "retrieved_context_ids": output.get("retrieved_context_ids", []),
                        "tool_calls": output.get("tool_calls", []),
                        "messages": output.get("messages", []),
                        "metrics": {},
                        "operational": operational,
                        "langsmith_run_id": output.get("langsmith_run_id"),
                        "error_message": error_message,
                    }

        try:
            processed = await asyncio.gather(*(process_case(case) for case in dataset.cases))
            case_results.extend(processed)
        finally:
            await evaluator_context.aclose()

        # Persist each test-case result independently for drill-down and debugging.
        for item in case_results:
            session.add(EvaluationCaseResult(
                run_id=run.id,
                case_id=item["case_id"],
                response=item["response"],
                retrieved_contexts=item["retrieved_contexts"],
                retrieved_context_ids=item["retrieved_context_ids"],
                tool_calls=item["tool_calls"],
                messages=item["messages"],
                metrics=item["metrics"],
                operational=item["operational"],
                langsmith_run_id=item["langsmith_run_id"],
                error_message=item["error_message"],
            ))

        summary = aggregate_case_scores(case_results)
        insights, passed = build_insights(summary, thresholds)

        if run.baseline_run_id:
            baseline_run = await session.get(EvaluationRun, run.baseline_run_id)
            if baseline_run is None or baseline_run.status != "completed":
                comparison = {
                    "tolerance": run.regression_tolerance,
                    "metrics": {},
                    "regressed_metrics": [],
                    "not_comparable_metrics": list(run.metrics),
                    "error": "The configured baseline run is missing or is no longer completed.",
                }
                baseline_insights = [{
                    "severity": "high",
                    "area": "regression",
                    "metric": "baseline_run",
                    "message": "The configured baseline run could not be loaded.",
                    "suggested_action": "Select a completed baseline run for the same project and dataset.",
                }]
                baseline_passed = False
            else:
                comparison, baseline_insights, baseline_passed = compare_with_baseline(
                    summary,
                    baseline_run.summary or {},
                    tolerance=run.regression_tolerance,
                    metric_names=run.metrics,
                )
            summary["baseline_comparison"] = {
                "baseline_run_id": run.baseline_run_id,
                **comparison,
            }
            insights.extend(baseline_insights)
            passed = passed and baseline_passed

        run.summary = summary
        run.insights = insights
        run.passed = passed
        run.status = "completed"
        run.completed_at = utcnow()
        await session.commit()

        # A returned root run ID lets us attach metric feedback to the matching LangSmith trace.
        if run.publish_to_langsmith:
            for item in case_results:
                if item.get("langsmith_run_id"):
                    publish_metric_feedback(item["langsmith_run_id"], item["metrics"])
