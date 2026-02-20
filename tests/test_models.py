"""Tests for domain models."""

import pytest

from meeting_mind.models import (
    ActionItem,
    GroundedAnswer,
    MemoryBank,
    MemoryUnit,
    MeetingMinutes,
    RetrievedMemory,
    Segment,
    TimeRange,
)


class TestTimeRange:
    def test_duration(self) -> None:
        tr = TimeRange(start=10.0, end=70.0)
        assert tr.duration == 60.0

    def test_overlaps_true(self) -> None:
        a = TimeRange(start=0.0, end=60.0)
        b = TimeRange(start=30.0, end=90.0)
        assert a.overlaps(b)
        assert b.overlaps(a)

    def test_overlaps_false(self) -> None:
        a = TimeRange(start=0.0, end=30.0)
        b = TimeRange(start=30.0, end=60.0)
        assert not a.overlaps(b)

    def test_str_no_hours(self) -> None:
        tr = TimeRange(start=65.0, end=125.0)
        assert str(tr) == "[01:05 – 02:05]"

    def test_str_with_hours(self) -> None:
        tr = TimeRange(start=3700.0, end=7260.0)
        assert "01:01:40" in str(tr)


class TestSegment:
    def test_default_id_generated(self) -> None:
        s = Segment(time_range=TimeRange(start=0.0, end=60.0))
        assert len(s.id) == 36  # UUID4 format

    def test_fields_empty_by_default(self) -> None:
        s = Segment(time_range=TimeRange(start=0.0, end=60.0))
        assert s.transcript == ""
        assert s.keyframe_paths == []
        assert s.visual_captions == []
        assert s.ocr_texts == []


class TestMemoryUnit:
    def test_from_segment_transcript_only(self) -> None:
        seg = Segment(
            time_range=TimeRange(start=0.0, end=60.0),
            transcript="Hello world",
        )
        unit = MemoryUnit.from_segment(seg)
        assert "[Transcript] Hello world" in unit.content

    def test_from_segment_all_modalities(self) -> None:
        seg = Segment(
            time_range=TimeRange(start=0.0, end=60.0),
            transcript="Agenda item one",
            visual_captions=["Slide with title 'Q1 Results'"],
            ocr_texts=["Revenue: $1M"],
        )
        unit = MemoryUnit.from_segment(seg)
        assert "[Transcript]" in unit.content
        assert "[Visual]" in unit.content
        assert "[Slide/OCR]" in unit.content

    def test_from_segment_empty(self) -> None:
        seg = Segment(time_range=TimeRange(start=0.0, end=60.0))
        unit = MemoryUnit.from_segment(seg)
        assert unit.content == "(empty segment)"


class TestMemoryBank:
    def test_time_ordered(self) -> None:
        units = [
            MemoryUnit(
                segment_id="s2",
                time_range=TimeRange(start=60.0, end=120.0),
                content="second",
            ),
            MemoryUnit(
                segment_id="s1",
                time_range=TimeRange(start=0.0, end=60.0),
                content="first",
            ),
        ]
        bank = MemoryBank(units=units)
        ordered = bank.time_ordered()
        assert ordered[0].content == "first"
        assert ordered[1].content == "second"

    def test_by_id_found(self) -> None:
        unit = MemoryUnit(
            segment_id="s1",
            time_range=TimeRange(start=0.0, end=60.0),
            content="hello",
        )
        bank = MemoryBank(units=[unit])
        assert bank.by_id(unit.id) is unit

    def test_by_id_missing(self) -> None:
        bank = MemoryBank()
        assert bank.by_id("nonexistent") is None


class TestGroundedAnswer:
    def test_citation_string(self) -> None:
        unit = MemoryUnit(
            segment_id="s1",
            time_range=TimeRange(start=0.0, end=60.0),
            content="test",
        )
        answer = GroundedAnswer(
            question="q",
            answer="a",
            supporting_units=[RetrievedMemory(unit=unit, score=0.9)],
            timestamps=[unit.time_range],
        )
        assert "00:00" in answer.citation_string
