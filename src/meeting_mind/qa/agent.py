"""Phase III — Interactive Question-Answering Agent.

Implements the iterative evidence-gathering loop from the proposal:

    repeat
        interpret query
        retrieve relevant memories
        check if evidence is sufficient
        if not sufficient:
            plan targeted evidence search
            retrieve additional evidence from raw video/audio
            update memory bank
    until sufficient

    generate grounded answer

The agent is stateful: it holds a reference to the MemoryStore and can be
reused across multiple questions in a chat session.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_openai import ChatOpenAI
from loguru import logger

from meeting_mind.config import Settings, get_settings
from meeting_mind.memory.store import MemoryStore
from meeting_mind.models import GroundedAnswer, RetrievedMemory

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_INTERPRET_PROMPT = """\
Rewrite the following user question as a concise retrieval query optimised
for semantic similarity search over meeting transcripts and slide content.
Return ONLY the query string, nothing else.

User question: {question}
"""

_EVIDENCE_CHECK_PROMPT = """\
You are evaluating whether the retrieved evidence is sufficient to answer a
question fully and accurately.

Question: {question}

Retrieved evidence:
{evidence}

Reply with exactly one word: SUFFICIENT or INSUFFICIENT.
"""

_SEARCH_PLAN_PROMPT = """\
The current evidence is insufficient to answer the question below.
Propose ONE alternative retrieval query that might surface the missing
information. Return ONLY the query string.

Question: {question}
Current evidence:
{evidence}
"""

_ANSWER_PROMPT = """\
You are a helpful meeting assistant. Answer the question based ONLY on the
evidence provided. Be specific and cite timestamps where relevant.
If you are uncertain, say so rather than guessing.

Question: {question}

Evidence:
{evidence}

Provide a clear, concise answer.
"""


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


@dataclass
class QAAgent:
    """Iterative QA agent with evidence-sufficiency checking.

    Args:
        store: Initialised MemoryStore to retrieve from.
        settings: Override the global Settings singleton.
    """

    store: MemoryStore
    settings: Settings = field(default_factory=get_settings)

    def __post_init__(self) -> None:
        self._llm = ChatOpenAI(
            model=self.settings.llm_model,
            openai_api_key=self.settings.openai_api_key,
            temperature=0.3,
        )
        self._max_iterations = self.settings.max_evidence_iterations

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(self, question: str) -> GroundedAnswer:
        """Answer *question* using the iterative evidence-gathering loop.

        Returns:
            A GroundedAnswer with citations and confidence score.
        """
        logger.info(f"QA: {question!r}")

        # Step 1 — Interpret the question into a retrieval query
        retrieval_query = self._interpret_query(question)
        logger.debug(f"Retrieval query: {retrieval_query!r}")

        # Step 2 — Iterative retrieval loop
        all_retrieved: list[RetrievedMemory] = []
        sufficient = False

        for iteration in range(self._max_iterations):
            newly_retrieved = self.store.retrieve(retrieval_query)
            # Merge, deduplicating by unit ID
            seen_ids = {r.unit.id for r in all_retrieved}
            all_retrieved.extend(r for r in newly_retrieved if r.unit.id not in seen_ids)

            sufficient = self._check_evidence_sufficiency(question, all_retrieved)
            logger.debug(
                f"  Iteration {iteration + 1}: {len(all_retrieved)} memories, "
                f"sufficient={sufficient}"
            )

            if sufficient:
                break

            if iteration < self._max_iterations - 1:
                retrieval_query = self._plan_evidence_search(question, all_retrieved)
                logger.debug(f"  New retrieval query: {retrieval_query!r}")

        # Step 3 — Generate grounded answer
        answer_text, confidence = self._generate_answer(question, all_retrieved)

        timestamps = [r.unit.time_range for r in all_retrieved]
        logger.info(f"Answer generated (confidence={confidence:.2f})")

        return GroundedAnswer(
            question=question,
            answer=answer_text,
            supporting_units=all_retrieved,
            timestamps=timestamps,
            confidence=confidence,
            sufficient_evidence=sufficient,
        )

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    def _interpret_query(self, question: str) -> str:
        prompt = _INTERPRET_PROMPT.format(question=question)
        response = self._llm.invoke([{"role": "user", "content": prompt}])
        return (response.content or question).strip()  # type: ignore[union-attr]

    def _format_evidence(self, retrieved: list[RetrievedMemory]) -> str:
        if not retrieved:
            return "(no evidence retrieved)"
        parts = []
        for i, rm in enumerate(retrieved, 1):
            parts.append(
                f"[{i}] {rm.unit.time_range}  (score={rm.score:.2f})\n{rm.unit.content}"
            )
        return "\n\n".join(parts)

    def _check_evidence_sufficiency(
        self, question: str, retrieved: list[RetrievedMemory]
    ) -> bool:
        if not retrieved:
            return False
        evidence_text = self._format_evidence(retrieved)
        prompt = _EVIDENCE_CHECK_PROMPT.format(
            question=question, evidence=evidence_text
        )
        response = self._llm.invoke([{"role": "user", "content": prompt}])
        verdict = (response.content or "").strip().upper()  # type: ignore[union-attr]
        return verdict == "SUFFICIENT"

    def _plan_evidence_search(
        self, question: str, retrieved: list[RetrievedMemory]
    ) -> str:
        evidence_text = self._format_evidence(retrieved)
        prompt = _SEARCH_PLAN_PROMPT.format(
            question=question, evidence=evidence_text
        )
        response = self._llm.invoke([{"role": "user", "content": prompt}])
        return (response.content or question).strip()  # type: ignore[union-attr]

    def _generate_answer(
        self, question: str, retrieved: list[RetrievedMemory]
    ) -> tuple[str, float]:
        """Return (answer_text, confidence_score)."""
        evidence_text = self._format_evidence(retrieved)
        prompt = _ANSWER_PROMPT.format(question=question, evidence=evidence_text)
        response = self._llm.invoke([{"role": "user", "content": prompt}])
        answer = (response.content or "I could not find a satisfactory answer.").strip()  # type: ignore[union-attr]

        # Heuristic confidence: average retrieval score of top-3 results
        top_scores = sorted([r.score for r in retrieved], reverse=True)[:3]
        confidence = sum(top_scores) / len(top_scores) if top_scores else 0.0

        return answer, confidence
