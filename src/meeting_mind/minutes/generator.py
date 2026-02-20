"""Phase II — Meeting Minutes Generation.

Takes the full MemoryBank and generates structured MeetingMinutes via an LLM.

The LLM is given:
  - A chronological digest of all memory units (transcript + visual content).
  - A structured JSON output schema (enforced via response_format=json_object).

Output is parsed into a MeetingMinutes Pydantic model.
"""

from __future__ import annotations

import json
from datetime import date

from langchain_openai import ChatOpenAI
from loguru import logger

from meeting_mind.config import get_settings
from meeting_mind.models import ActionItem, MemoryBank, MeetingMinutes

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert meeting secretary. Given a chronological digest of a
meeting or lecture (transcripts, slide descriptions, and OCR text), produce
comprehensive structured meeting minutes.

Return ONLY valid JSON matching this schema exactly:
{
  "title": "<string>",
  "date": "<YYYY-MM-DD>",
  "participants": ["<name>", ...],
  "executive_summary": "<2-4 sentence overview>",
  "key_topics": ["<topic>", ...],
  "decisions": ["<decision>", ...],
  "action_items": [
    {"description": "<task>", "assignee": "<name or null>", "due_date": "<date or null>", "priority": "low|medium|high"},
    ...
  ],
  "raw_markdown": "<full markdown minutes>"
}
"""

_USER_TEMPLATE = """\
Recording date: {date}
Total duration: {duration}

--- MEETING DIGEST ---
{digest}
--- END DIGEST ---

Generate meeting minutes following the JSON schema in the system prompt.
"""


# ---------------------------------------------------------------------------
# Digest builder
# ---------------------------------------------------------------------------


def _build_digest(bank: MemoryBank, max_chars: int = 60_000) -> str:
    """Produce a chronological plain-text digest from the MemoryBank.

    Truncates at *max_chars* to stay within the LLM context window.
    """
    lines: list[str] = []
    for unit in bank.time_ordered():
        header = f"## {unit.time_range}"
        lines.append(header)
        lines.append(unit.content)
        lines.append("")

    digest = "\n".join(lines)
    if len(digest) > max_chars:
        logger.warning(
            f"Digest truncated from {len(digest):,} to {max_chars:,} chars to fit context."
        )
        digest = digest[:max_chars] + "\n… [truncated]"
    return digest


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_minutes(
    bank: MemoryBank,
    title: str = "Meeting Minutes",
    recording_date: str | None = None,
) -> MeetingMinutes:
    """Generate structured MeetingMinutes from a MemoryBank.

    Args:
        bank: The populated MemoryBank from Phase I.
        title: Title for the minutes document.
        recording_date: ISO date string; defaults to today.

    Returns:
        A MeetingMinutes instance with all fields populated.

    Raises:
        ValueError: If the LLM returns malformed JSON.
    """
    settings = get_settings()
    recording_date = recording_date or date.today().isoformat()

    # Build duration string
    if bank.units:
        total_secs = max(u.time_range.end for u in bank.units)
        h, rem = divmod(int(total_secs), 3600)
        m, s = divmod(rem, 60)
        duration_str = f"{h}h {m}m {s}s" if h else f"{m}m {s}s"
    else:
        total_secs = 0.0
        duration_str = "unknown"

    digest = _build_digest(bank)
    user_msg = _USER_TEMPLATE.format(
        date=recording_date,
        duration=duration_str,
        digest=digest,
    )

    logger.info("Generating meeting minutes …")
    llm = ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        temperature=0.2,
        response_format={"type": "json_object"},  # type: ignore[arg-type]
    )

    response = llm.invoke(
        [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
    )
    raw_json = response.content  # type: ignore[union-attr]

    try:
        data: dict = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON:\n{raw_json}") from exc

    action_items = [
        ActionItem(
            description=ai.get("description", ""),
            assignee=ai.get("assignee"),
            due_date=ai.get("due_date"),
            priority=ai.get("priority", "medium"),
        )
        for ai in data.get("action_items", [])
    ]

    logger.info("Meeting minutes generated.")
    return MeetingMinutes(
        title=data.get("title", title),
        date=data.get("date", recording_date),
        duration_seconds=total_secs,
        participants=data.get("participants", []),
        executive_summary=data.get("executive_summary", ""),
        key_topics=data.get("key_topics", []),
        decisions=data.get("decisions", []),
        action_items=action_items,
        raw_markdown=data.get("raw_markdown", ""),
    )
