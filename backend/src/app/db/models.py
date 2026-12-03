from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..db.base import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = ({"schema": "EvalForge"})

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    app_type: Mapped[str] = mapped_column(String(20), default="hybrid", nullable=False)
    base_url: Mapped[str] = mapped_column(String(500), nullable=False)
    evaluation_path: Mapped[str] = mapped_column(String(200), default="/internal/evaluate", nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    datasets: Mapped[list[Dataset]] = relationship(back_populates="project", cascade="all, delete-orphan")
    runs: Mapped[list[EvaluationRun]] = relationship(back_populates="project", cascade="all, delete-orphan")


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_dataset_project_name"),
                      {"schema": "EvalForge"})

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    version: Mapped[str] = mapped_column(String(40), default="v1", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    project: Mapped[Project] = relationship(back_populates="datasets")
    cases: Mapped[list[DatasetCase]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    runs: Mapped[list[EvaluationRun]] = relationship(back_populates="dataset")


class DatasetCase(Base):
    __tablename__ = "dataset_cases"
    __table_args__ = ({"schema": "EvalForge"})

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    user_input: Mapped[str] = mapped_column(Text, nullable=False)
    reference: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_contexts: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    reference_context_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    reference_topics: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    reference_tool_calls: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)
    metadata_json: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped[Dataset] = relationship(back_populates="cases")
    results: Mapped[list[EvaluationCaseResult]] = relationship(back_populates="case")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = ({"schema": "EvalForge"})

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True, nullable=False)
    metrics: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    thresholds: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    baseline_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    regression_tolerance: Mapped[float] = mapped_column(Float, default=0.03, nullable=False)
    publish_to_langsmith: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    insights: Mapped[list[dict]] = mapped_column(JSON, default=list, nullable=False)
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project] = relationship(back_populates="runs")
    dataset: Mapped[Dataset] = relationship(back_populates="runs")
    case_results: Mapped[list[EvaluationCaseResult]] = relationship(back_populates="run", cascade="all, delete-orphan")


class EvaluationCaseResult(Base):
    __tablename__ = "evaluation_case_results"
    __table_args__ = ({"schema": "EvalForge"})

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("dataset_cases.id", ondelete="CASCADE"), index=True)
    response: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_contexts: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    retrieved_context_ids: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    tool_calls: Mapped[list[dict]] = mapped_column(JSON, default=list, nullable=False)
    messages: Mapped[list[dict]] = mapped_column(JSON, default=list, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    operational: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    langsmith_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    run: Mapped[EvaluationRun] = relationship(back_populates="case_results")
    case: Mapped[DatasetCase] = relationship(back_populates="results")
