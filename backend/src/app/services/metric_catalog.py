"""Metric names accepted by the platform and their sample-data requirements."""

METRICS: dict[str, dict] = {
    "faithfulness": {
        "family": "rag",
        "description": "Are response claims supported by the retrieved context?",
        "requires": ["response", "retrieved_contexts"],
        "higher_is_better": True,
    },
    "answer_relevancy": {
        "family": "rag",
        "description": "Does the answer address the user's question?",
        "requires": ["user_input", "response"],
        "higher_is_better": True,
    },
    "context_precision": {
        "family": "retrieval",
        "description": "Are useful chunks ranked above irrelevant retrieved chunks?",
        "requires": ["user_input", "retrieved_contexts", "reference"],
        "higher_is_better": True,
    },
    "context_recall": {
        "family": "retrieval",
        "description": "Does retrieved context contain the information needed by the reference answer?",
        "requires": ["user_input", "retrieved_contexts", "reference"],
        "higher_is_better": True,
    },
    "context_entity_recall": {
        "family": "retrieval",
        "description": "Are important entities from the reference represented in retrieved context?",
        "requires": ["reference", "retrieved_contexts"],
        "higher_is_better": True,
    },
    "id_based_context_precision": {
        "family": "retrieval",
        "description": "What share of retrieved chunk IDs are in the curated relevant chunk IDs?",
        "requires": ["retrieved_context_ids", "reference_context_ids"],
        "higher_is_better": True,
    },
    "id_based_context_recall": {
        "family": "retrieval",
        "description": "What share of curated relevant chunk IDs were retrieved?",
        "requires": ["retrieved_context_ids", "reference_context_ids"],
        "higher_is_better": True,
    },
    "noise_sensitivity": {
        "family": "retrieval",
        "description": "How much does irrelevant context distract or corrupt the answer?",
        "requires": ["user_input", "response", "retrieved_contexts", "reference"],
        "higher_is_better": False,
    },
    "factual_correctness": {
        "family": "answer",
        "description": "How factually correct is the answer compared with the reference?",
        "requires": ["response", "reference"],
        "higher_is_better": True,
    },
    "semantic_similarity": {
        "family": "answer",
        "description": "How semantically similar is the answer to the reference?",
        "requires": ["response", "reference"],
        "higher_is_better": True,
    },
    "bleu_score": {
        "family": "answer",
        "description": "N-gram precision overlap between the response and reference.",
        "requires": ["response", "reference"],
        "higher_is_better": True,
    },
    "rouge_score": {
        "family": "answer",
        "description": "ROUGE-L F-measure overlap between the response and reference.",
        "requires": ["response", "reference"],
        "higher_is_better": True,
    },
    "exact_match": {
        "family": "deterministic",
        "description": "Does the normalized response exactly match the reference?",
        "requires": ["response", "reference"],
        "higher_is_better": True,
    },
    "tool_call_accuracy": {
        "family": "agent",
        "description": "Did the agent select the expected tools with the expected arguments and order?",
        "requires": ["messages", "reference_tool_calls"],
        "higher_is_better": True,
    },
    "tool_call_f1": {
        "family": "agent",
        "description": "Precision/recall F1 of actual tool calls against expected tool calls.",
        "requires": ["messages", "reference_tool_calls"],
        "higher_is_better": True,
    },
    "agent_goal_accuracy": {
        "family": "agent",
        "description": "Did the agent achieve the expected user goal?",
        "requires": ["messages", "reference"],
        "higher_is_better": True,
    },
    "topic_adherence": {
        "family": "agent",
        "description": "Did the agent stay within the curated set of allowed topics?",
        "requires": ["messages", "reference_topics"],
        "higher_is_better": True,
    },
}


def get_metric_catalog() -> dict[str, dict]:
    return METRICS


def validate_metric_names(names: list[str]) -> list[str]:
    unknown = sorted(set(names) - METRICS.keys())
    if unknown:
        raise ValueError(f"Unknown metric(s): {', '.join(unknown)}")
    return names
