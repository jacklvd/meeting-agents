"""Runtime configuration.

Two-layer config:
  1. Environment variables / .env file  (API keys, paths, secrets)
  2. configs/default.yaml               (processing parameters)

Usage:
    from meeting_mind.config import get_settings
    settings = get_settings()
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API keys ---
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")

    # --- LLM ---
    llm_model: str = Field("gpt-4.1-mini", alias="LLM_MODEL")
    vision_model: str = Field("gpt-4o", alias="VISION_MODEL")

    # --- Embeddings ---
    embedding_provider: Literal["openai", "local"] = Field(
        "openai", alias="EMBEDDING_PROVIDER"
    )
    openai_embedding_model: str = Field(
        "text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
    )
    local_embedding_model: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2", alias="LOCAL_EMBEDDING_MODEL"
    )

    # --- ASR ---
    asr_provider: Literal["openai", "local"] = Field("openai", alias="ASR_PROVIDER")
    openai_whisper_model: str = Field("whisper-1", alias="OPENAI_WHISPER_MODEL")
    local_whisper_model: str = Field("base", alias="LOCAL_WHISPER_MODEL")

    # --- Segmentation ---
    segment_min_duration: float = Field(30.0, alias="SEGMENT_MIN_DURATION")
    segment_max_duration: float = Field(300.0, alias="SEGMENT_MAX_DURATION")
    slide_change_threshold: float = Field(30.0, alias="SLIDE_CHANGE_THRESHOLD")

    # --- Visual processing ---
    keyframe_interval: float = Field(5.0, alias="KEYFRAME_INTERVAL")
    max_keyframes_per_segment: int = Field(5, alias="MAX_KEYFRAMES_PER_SEGMENT")
    enable_visual_captioning: bool = Field(True, alias="ENABLE_VISUAL_CAPTIONING")
    enable_ocr: bool = Field(True, alias="ENABLE_OCR")

    # --- Vector store ---
    chroma_persist_dir: Path = Field(
        Path("./data/chroma"), alias="CHROMA_PERSIST_DIR"
    )
    chroma_collection_name: str = Field(
        "meeting_mind", alias="CHROMA_COLLECTION_NAME"
    )
    retrieval_top_k: int = Field(8, alias="RETRIEVAL_TOP_K")
    retrieval_min_score: float = Field(0.4, alias="RETRIEVAL_MIN_SCORE")

    # --- QA ---
    max_evidence_iterations: int = Field(3, alias="MAX_EVIDENCE_ITERATIONS")
    evidence_threshold: float = Field(0.7, alias="EVIDENCE_THRESHOLD")

    # --- Output ---
    output_dir: Path = Field(Path("./data/outputs"), alias="OUTPUT_DIR")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance (cached after first call)."""
    return Settings()  # type: ignore[call-arg]
