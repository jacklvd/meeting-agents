"""Tests for temporal segmentation helpers (no video file required)."""

import pytest

from meeting_mind.models import TimeRange
from meeting_mind.processing.segmentation import merge_boundaries


class TestMergeBoundaries:
    def test_no_boundaries_single_segment(self) -> None:
        ranges = merge_boundaries([], total_duration=120.0, min_duration=30.0, max_duration=300.0)
        assert len(ranges) == 1
        assert ranges[0].start == 0.0
        assert ranges[0].end == 120.0

    def test_boundaries_create_valid_segments(self) -> None:
        # boundaries at 60s and 120s in a 180s video
        ranges = merge_boundaries(
            [60.0, 120.0], total_duration=180.0, min_duration=30.0, max_duration=300.0
        )
        assert len(ranges) == 3
        assert ranges[0] == TimeRange(start=0.0, end=60.0)
        assert ranges[1] == TimeRange(start=60.0, end=120.0)
        assert ranges[2] == TimeRange(start=120.0, end=180.0)

    def test_short_segments_merged(self) -> None:
        # boundary at 10s would create a 10s segment — below min_duration=30s, so dropped
        ranges = merge_boundaries(
            [10.0, 90.0], total_duration=180.0, min_duration=30.0, max_duration=300.0
        )
        assert all(r.duration >= 30.0 for r in ranges)

    def test_long_segment_split(self) -> None:
        # 600s segment should be split (max_duration=300)
        ranges = merge_boundaries([], total_duration=600.0, min_duration=30.0, max_duration=300.0)
        assert len(ranges) == 2
        assert ranges[0].end == 300.0
        assert ranges[1].start == 300.0

    def test_coverage_is_complete(self) -> None:
        """All ranges together must cover [0, total_duration] without gaps."""
        boundaries = [45.0, 90.0, 135.0, 200.0]
        total = 250.0
        ranges = merge_boundaries(boundaries, total_duration=total, min_duration=20.0)
        assert ranges[0].start == 0.0
        assert ranges[-1].end == total
        for a, b in zip(ranges, ranges[1:]):
            assert a.end == b.start, "Gap detected between segments"

    def test_duplicate_boundaries_handled(self) -> None:
        ranges = merge_boundaries(
            [60.0, 60.0, 120.0], total_duration=180.0, min_duration=30.0
        )
        # Duplicates collapsed; expect 3 valid segments
        assert len(ranges) == 3
