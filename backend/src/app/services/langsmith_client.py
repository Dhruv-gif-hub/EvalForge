from __future__ import annotations

import logging
from typing import Any

from langsmith import Client

from ..core.config import settings

logger = logging.getLogger(__name__)


def publish_metric_feedback(run_id: str | None, metrics: dict[str, Any]) -> list[str]:
    """Attach Ragas scores to an existing LangSmith run when the target returns its run ID."""
    if not settings.langsmith_api_key or not run_id:
        return []


    client = Client(api_key=settings.langsmith_api_key, api_url=settings.langsmith_endpoint)
    published: list[str] = []
    for metric_name, payload in metrics.items():
        score = payload.get("score") if isinstance(payload, dict) else None
        if not isinstance(score, (int, float)):
            continue
        try:
            client.create_feedback(
                run_id=run_id,
                key=f"ragas_{metric_name}",
                score=float(score),
                comment=payload.get("reason"),
            )
            published.append(metric_name)
        except Exception:
            logger.exception("Could not publish %s feedback to LangSmith run %s", metric_name, run_id)
    return published
