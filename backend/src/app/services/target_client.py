from __future__ import annotations

import time
from typing import Any

import httpx

from ..core.config import settings


async def invoke_target(project: Any, case: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call the target application's platform adapter endpoint and normalize its payload."""
    url = f"{project.base_url.rstrip('/')}{project.evaluation_path}"
    payload = {
        "case_id": case.id,
        "user_input": case.user_input,
        "input": {"query": case.user_input, **(case.metadata_json or {})},
        "metadata": case.metadata_json or {},
        "include_debug": True,
    }

    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=settings.target_http_timeout_seconds) as client:
        response = await client.post(url, json=payload)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, dict):
        raise ValueError("Target evaluation endpoint must return a JSON object.")

    retrieved_contexts = data.get("retrieved_contexts") or data.get("contexts") or []
    if retrieved_contexts and isinstance(retrieved_contexts[0], dict):
        retrieved_contexts = [
            str(item.get("page_content") or item.get("content") or item.get("text") or item)
            for item in retrieved_contexts
        ]

    output = {
        "response": data.get("response") or data.get("answer") or data.get("output") or "",
        "retrieved_contexts": [str(item) for item in retrieved_contexts],
        "retrieved_context_ids": data.get("retrieved_context_ids") or [],
        "tool_calls": data.get("tool_calls") or data.get("actual_tool_calls") or [],
        "messages": data.get("messages") or [],
        "langsmith_run_id": data.get("langsmith_run_id") or data.get("trace_id"),
    }
    operational = {
        "latency_ms": data.get("latency_ms", elapsed_ms),
        "http_status": response.status_code,
        "token_usage": data.get("token_usage") or {},
        "model": data.get("model"),
        "finish_reason": data.get("finish_reason"),
    }
    return output, operational
