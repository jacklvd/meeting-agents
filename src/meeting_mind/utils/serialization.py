"""JSON serialisation helpers for MemoryBank and MeetingMinutes.

Uses orjson for fast, correct serialisation of Pydantic models (handles
Path, datetime, and other non-JSON-native types automatically).
"""

from __future__ import annotations

from pathlib import Path

import orjson
from loguru import logger

from meeting_mind.models import MemoryBank, MeetingMinutes


# ---------------------------------------------------------------------------
# MemoryBank
# ---------------------------------------------------------------------------


def save_memory_bank(bank: MemoryBank, path: Path) -> None:
    """Serialise *bank* to a JSON file at *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = orjson.dumps(bank.model_dump(mode="json"), option=orjson.OPT_INDENT_2)
    path.write_bytes(data)
    logger.info(f"MemoryBank saved → {path}  ({len(bank.units)} units)")


def load_memory_bank(path: Path) -> MemoryBank:
    """Deserialise a MemoryBank from a JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"MemoryBank file not found: {path}")
    data = orjson.loads(path.read_bytes())
    bank = MemoryBank.model_validate(data)
    logger.info(f"MemoryBank loaded ← {path}  ({len(bank.units)} units)")
    return bank


# ---------------------------------------------------------------------------
# MeetingMinutes
# ---------------------------------------------------------------------------


def save_minutes(minutes: MeetingMinutes, path: Path) -> None:
    """Serialise *minutes* to a JSON file at *path*.

    Also writes a Markdown file alongside it (same stem, .md extension).
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # JSON
    data = orjson.dumps(minutes.model_dump(mode="json"), option=orjson.OPT_INDENT_2)
    path.write_bytes(data)
    logger.info(f"Minutes saved → {path}")

    # Markdown (if available)
    if minutes.raw_markdown:
        md_path = path.with_suffix(".md")
        md_path.write_text(minutes.raw_markdown, encoding="utf-8")
        logger.info(f"Minutes markdown → {md_path}")


def load_minutes(path: Path) -> MeetingMinutes:
    """Deserialise MeetingMinutes from a JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Minutes file not found: {path}")
    data = orjson.loads(path.read_bytes())
    minutes = MeetingMinutes.model_validate(data)
    logger.info(f"Minutes loaded ← {path}")
    return minutes
