"""Automatic Speech Recognition (ASR) wrappers.

Two providers are supported:

  openai  — OpenAI Whisper API (default; no local GPU required).
  local   — openai-whisper package installed locally
            (requires: poetry install --extras local-whisper).

Select the provider via the ASR_PROVIDER environment variable.
"""

from __future__ import annotations

import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from loguru import logger
from openai import OpenAI

from meeting_mind.config import get_settings
from meeting_mind.models import Segment


# ---------------------------------------------------------------------------
# Audio extraction helper
# ---------------------------------------------------------------------------


def extract_audio_segment(
    source: Path,
    start: float,
    end: float,
    output: Path,
) -> None:
    """Extract [start, end) seconds of audio from *source* to *output* (WAV).

    Requires ffmpeg to be installed and available on PATH.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", str(source),
        "-ss", str(start),
        "-to", str(end),
        "-vn",                   # drop video
        "-acodec", "pcm_s16le",  # 16-bit PCM
        "-ar", "16000",          # 16 kHz (Whisper preferred)
        "-ac", "1",              # mono
        str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------


class ASRProvider(ABC):
    """Abstract base class for speech-to-text providers."""

    @abstractmethod
    def transcribe(self, audio_path: Path) -> str:
        """Transcribe audio from *audio_path* and return plain text."""

    def transcribe_segment(self, video_path: Path, segment: Segment) -> str:
        """Extract the segment's audio slice and transcribe it."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_path = Path(tmp.name)
        try:
            extract_audio_segment(
                video_path,
                segment.time_range.start,
                segment.time_range.end,
                audio_path,
            )
            return self.transcribe(audio_path)
        finally:
            audio_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------


class OpenAIWhisperAPI(ASRProvider):
    """Transcription via the OpenAI Whisper API."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_whisper_model

    def transcribe(self, audio_path: Path) -> str:
        logger.debug(f"ASR (OpenAI API): {audio_path.name}")
        with audio_path.open("rb") as f:
            response = self._client.audio.transcriptions.create(
                model=self._model,
                file=f,
                response_format="text",
            )
        return str(response).strip()


class LocalWhisper(ASRProvider):
    """Transcription using a local Whisper model.

    Requires the ``local-whisper`` Poetry extra:
        poetry install --extras local-whisper
    """

    def __init__(self, model_name: str = "base") -> None:
        try:
            import whisper  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "Local Whisper requires the 'local-whisper' extra.\n"
                "Run:  poetry install --extras local-whisper"
            ) from exc
        logger.info(f"Loading local Whisper model: {model_name}")
        self._model = whisper.load_model(model_name)

    def transcribe(self, audio_path: Path) -> str:
        logger.debug(f"ASR (local Whisper): {audio_path.name}")
        result = self._model.transcribe(str(audio_path))
        return str(result["text"]).strip()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_asr_provider() -> ASRProvider:
    """Return the ASR provider specified in settings."""
    settings = get_settings()
    if settings.asr_provider == "local":
        return LocalWhisper(model_name=settings.local_whisper_model)
    return OpenAIWhisperAPI()
