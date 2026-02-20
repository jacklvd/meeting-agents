"""Domain models for Meeting Mind.

All runtime data structures are defined here as Pydantic v2 models so that
they can be serialised to/from JSON and validated at the boundary between
pipeline stages.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _uuid() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


class TimeRange(BaseModel):
    """A half-open time interval [start, end) in seconds."""

    start: float = Field(..., ge=0.0, description="Start time in seconds")
    end: float = Field(..., ge=0.0, description="End time in seconds")

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, other: "TimeRange") -> bool:
        return self.start < other.end and other.start < self.end

    def __str__(self) -> str:
        def fmt(t: float) -> str:
            h, rem = divmod(int(t), 3600)
            m, s = divmod(rem, 60)
            return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

        return f"[{fmt(self.start)} – {fmt(self.end)}]"


# ---------------------------------------------------------------------------
# Phase I — Multimodal Processing
# ---------------------------------------------------------------------------


class Segment(BaseModel):
    """A semantically coherent unit of video/audio/slide content.

    Produced by the segmentation step and progressively enriched by the
    ASR, visual captioning, and OCR steps before being converted into a
    MemoryUnit.
    """

    id: str = Field(default_factory=_uuid)
    time_range: TimeRange

    # Populated by ASR
    transcript: str = ""

    # Populated by visual processing
    keyframe_paths: list[Path] = Field(default_factory=list)
    visual_captions: list[str] = Field(default_factory=list)

    # Populated by slide/document processing
    slide_paths: list[Path] = Field(default_factory=list)
    ocr_texts: list[str] = Field(default_factory=list)

    # Optional metadata
    speaker_label: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Memory Bank
# ---------------------------------------------------------------------------


class MemoryUnit(BaseModel):
    """A single episodic memory derived from one Segment.

    The *content* field is a fused text representation used for embedding and
    retrieval.  Raw evidence (frames, audio clips) is accessed on demand via
    the segment_id → TimeRange link.
    """

    id: str = Field(default_factory=_uuid)
    segment_id: str
    time_range: TimeRange

    content: str  # fused text: transcript + captions + OCR
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_segment(cls, segment: Segment) -> "MemoryUnit":
        """Build a fused text memory from a fully-enriched Segment."""
        parts: list[str] = []
        if segment.transcript:
            parts.append(f"[Transcript] {segment.transcript}")
        for cap in segment.visual_captions:
            parts.append(f"[Visual] {cap}")
        for ocr in segment.ocr_texts:
            if ocr.strip():
                parts.append(f"[Slide/OCR] {ocr.strip()}")
        content = "\n".join(parts) or "(empty segment)"
        return cls(
            segment_id=segment.id,
            time_range=segment.time_range,
            content=content,
            metadata={"speaker": segment.speaker_label, **segment.metadata},
        )


class MemoryBank(BaseModel):
    """The full collection of MemoryUnits from one recording session."""

    units: list[MemoryUnit] = Field(default_factory=list)
    source_path: Path | None = None

    def by_id(self, unit_id: str) -> MemoryUnit | None:
        return next((u for u in self.units if u.id == unit_id), None)

    def time_ordered(self) -> list[MemoryUnit]:
        return sorted(self.units, key=lambda u: u.time_range.start)


# ---------------------------------------------------------------------------
# Phase II — Meeting Minutes
# ---------------------------------------------------------------------------


class ActionItem(BaseModel):
    description: str
    assignee: str | None = None
    due_date: str | None = None
    priority: str = "medium"  # low | medium | high


class MeetingMinutes(BaseModel):
    """Structured meeting minutes produced in Phase II."""

    title: str
    date: str
    duration_seconds: float | None = None
    participants: list[str] = Field(default_factory=list)
    executive_summary: str
    key_topics: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    raw_markdown: str = ""


# ---------------------------------------------------------------------------
# Phase III — Interactive QA
# ---------------------------------------------------------------------------


class RetrievedMemory(BaseModel):
    """A MemoryUnit together with its cosine similarity retrieval score."""

    unit: MemoryUnit
    score: float = Field(ge=0.0, le=1.0)


class GroundedAnswer(BaseModel):
    """An answer to a user question grounded in specific MemoryUnits."""

    question: str
    answer: str
    supporting_units: list[RetrievedMemory] = Field(default_factory=list)
    timestamps: list[TimeRange] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    sufficient_evidence: bool = True

    @property
    def citation_string(self) -> str:
        """Human-readable timestamp citations for the answer."""
        return "  ".join(str(ru.unit.time_range) for ru in self.supporting_units)
