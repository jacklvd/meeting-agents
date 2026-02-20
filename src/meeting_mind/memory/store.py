"""ChromaDB-backed vector store for MemoryUnit retrieval.

Responsibilities:
  - Index a MemoryBank (embed + upsert all units).
  - Accept a text query and return the top-k most relevant MemoryUnits
    with their cosine-similarity scores.
  - Persist the collection to disk so it survives process restarts.
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb import Collection
from loguru import logger
from tqdm import tqdm

from meeting_mind.config import Settings, get_settings
from meeting_mind.memory.embeddings import Embedder, get_embedder
from meeting_mind.models import MemoryBank, MemoryUnit, RetrievedMemory, TimeRange


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------


class MemoryStore:
    """Persistent vector store for a single MemoryBank.

    Args:
        settings: Override the global Settings singleton (useful in tests).
        embedder: Override the embedding provider.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._embedder: Embedder = embedder or get_embedder()
        self._top_k = cfg.retrieval_top_k
        self._min_score = cfg.retrieval_min_score

        persist_path = str(cfg.chroma_persist_dir)
        Path(persist_path).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=persist_path)
        self._collection: Collection = self._client.get_or_create_collection(
            name=cfg.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug(
            f"ChromaDB collection '{cfg.chroma_collection_name}' "
            f"at {persist_path}  ({self._collection.count()} items)"
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index(self, bank: MemoryBank, batch_size: int = 32) -> None:
        """Embed and upsert all MemoryUnits from *bank* into the collection.

        Units that are already present (same ID) are updated.
        """
        units = bank.units
        if not units:
            logger.warning("MemoryBank is empty — nothing to index.")
            return

        logger.info(f"Indexing {len(units)} memory units …")
        for i in tqdm(range(0, len(units), batch_size), desc="Indexing", unit="batch"):
            batch = units[i : i + batch_size]
            texts = [u.content for u in batch]
            embeddings = self._embedder.embed(texts)
            self._collection.upsert(
                ids=[u.id for u in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[_unit_to_meta(u) for u in batch],
            )
        logger.info("Indexing complete.")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedMemory]:
        """Retrieve the most relevant MemoryUnits for a natural-language query.

        Args:
            query: Natural-language question or search string.
            top_k: Override the default retrieval_top_k setting.
            min_score: Override the default retrieval_min_score threshold.

        Returns:
            List of RetrievedMemory objects sorted by score (descending).
        """
        k = top_k or self._top_k
        threshold = min_score if min_score is not None else self._min_score

        query_embedding = self._embedder.embed_one(query)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedMemory] = []
        ids = (results["ids"] or [[]])[0]
        distances = (results["distances"] or [[]])[0]
        metadatas = (results["metadatas"] or [[]])[0]
        documents = (results["documents"] or [[]])[0]

        for uid, dist, meta, doc in zip(ids, distances, metadatas, documents):
            # ChromaDB cosine distance is in [0, 2]; convert to similarity in [0, 1]
            score = max(0.0, 1.0 - dist / 2.0)
            if score < threshold:
                continue
            unit = _meta_to_unit(uid, doc, meta)
            retrieved.append(RetrievedMemory(unit=unit, score=score))

        retrieved.sort(key=lambda r: r.score, reverse=True)
        return retrieved

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the number of indexed memory units."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete all items from the collection (irreversible)."""
        self._collection.delete(where={"segment_id": {"$ne": ""}})
        logger.warning("MemoryStore cleared.")


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _unit_to_meta(unit: MemoryUnit) -> dict:
    """Flatten a MemoryUnit into a Chroma-compatible metadata dict."""
    return {
        "segment_id": unit.segment_id,
        "start": unit.time_range.start,
        "end": unit.time_range.end,
        "speaker": unit.metadata.get("speaker") or "",
        "extra": json.dumps(unit.metadata),
    }


def _meta_to_unit(uid: str, document: str, meta: dict) -> MemoryUnit:
    """Reconstruct a lightweight MemoryUnit from Chroma metadata."""
    extra = json.loads(meta.get("extra", "{}"))
    return MemoryUnit(
        id=uid,
        segment_id=meta.get("segment_id", ""),
        time_range=TimeRange(start=float(meta["start"]), end=float(meta["end"])),
        content=document,
        metadata=extra,
    )
