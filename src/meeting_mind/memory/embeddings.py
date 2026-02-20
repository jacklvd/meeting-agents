"""Embedding providers.

Two implementations are available:

  OpenAIEmbedder   — uses text-embedding-3-small (or any OpenAI model).
  LocalEmbedder    — uses sentence-transformers (runs fully offline).

Both implement the Embedder protocol so they are interchangeable.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from loguru import logger

from meeting_mind.config import get_settings


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    """Duck-typed interface for embedding providers."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        ...

    def embed_one(self, text: str) -> list[float]:
        """Convenience wrapper for a single text."""
        return self.embed([text])[0]


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------


class OpenAIEmbedder:
    """Embeddings via the OpenAI Embeddings API."""

    def __init__(self, batch_size: int = 64) -> None:
        from openai import OpenAI  # noqa: PLC0415

        settings = get_settings()
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_embedding_model
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            logger.debug(f"Embedding batch {i // self._batch_size + 1} ({len(batch)} texts)")
            response = self._client.embeddings.create(model=self._model, input=batch)
            results.extend(item.embedding for item in response.data)
        return results

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class LocalEmbedder:
    """Embeddings via a local sentence-transformers model."""

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        settings = get_settings()
        model_name = settings.local_embedding_model
        logger.info(f"Loading local embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_embedder() -> Embedder:
    """Return the embedding provider specified in settings."""
    settings = get_settings()
    if settings.embedding_provider == "local":
        return LocalEmbedder()
    return OpenAIEmbedder()
