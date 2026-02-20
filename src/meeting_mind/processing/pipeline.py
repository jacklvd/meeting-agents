"""Phase I pipeline orchestrator.

Runs all multimodal processing steps in sequence for a single recording:

    1. Temporal segmentation (slide-change detection)
    2. ASR transcription (per segment)
    3. Keyframe extraction + visual captioning + OCR (per segment)
    4. Memory unit construction (fuse all modalities)

Returns a fully populated MemoryBank ready for indexing.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger
from tqdm import tqdm

from meeting_mind.config import Settings, get_settings
from meeting_mind.models import MemoryBank, MemoryUnit, Segment
from meeting_mind.processing.asr import ASRProvider, get_asr_provider
from meeting_mind.processing.segmentation import segment_video
from meeting_mind.processing.visual import enrich_segment_visually


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_phase1(
    video_path: Path,
    slides_path: Path | None = None,
    output_dir: Path | None = None,
    settings: Settings | None = None,
) -> MemoryBank:
    """Execute Phase I: multimodal processing → MemoryBank.

    Args:
        video_path: Path to the source video file (.mp4, .mkv, etc.).
        slides_path: Optional path to a PDF or directory of slide images.
        output_dir: Directory for keyframe images and intermediate outputs.
        settings: Override the global Settings singleton (useful for testing).

    Returns:
        A MemoryBank containing one MemoryUnit per segment.
    """
    cfg = settings or get_settings()
    out_dir = output_dir or cfg.output_dir
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Phase I  —  Multimodal Processing")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 1 — Temporal segmentation
    # ------------------------------------------------------------------
    logger.info("Step 1/3: Segmenting video …")
    segments: list[Segment] = segment_video(
        video_path,
        slide_change_threshold=cfg.slide_change_threshold,
        min_duration=cfg.segment_min_duration,
        max_duration=cfg.segment_max_duration,
    )
    logger.info(f"  → {len(segments)} segments")

    # Attach slide paths if a slide source is provided
    if slides_path is not None:
        _attach_slide_paths(segments, slides_path)

    # ------------------------------------------------------------------
    # Step 2 — ASR transcription
    # ------------------------------------------------------------------
    logger.info("Step 2/3: Transcribing audio …")
    asr: ASRProvider = get_asr_provider()
    for seg in tqdm(segments, desc="ASR", unit="seg"):
        try:
            seg.transcript = asr.transcribe_segment(video_path, seg)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"  ASR failed for segment {seg.time_range}: {exc}")
            seg.transcript = ""

    # ------------------------------------------------------------------
    # Step 3 — Visual enrichment (keyframes, captioning, OCR)
    # ------------------------------------------------------------------
    logger.info("Step 3/3: Extracting keyframes and running vision …")
    for seg in tqdm(segments, desc="Vision", unit="seg"):
        try:
            enrich_segment_visually(
                seg,
                video_path=video_path,
                output_dir=frames_dir / seg.id,
                interval=cfg.keyframe_interval,
                max_frames=cfg.max_keyframes_per_segment,
                enable_captioning=cfg.enable_visual_captioning,
                enable_ocr=cfg.enable_ocr,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"  Vision failed for segment {seg.time_range}: {exc}")

    # ------------------------------------------------------------------
    # Build MemoryBank
    # ------------------------------------------------------------------
    units = [MemoryUnit.from_segment(seg) for seg in segments]
    bank = MemoryBank(units=units, source_path=video_path)

    logger.info(f"Phase I complete — {len(bank.units)} memory units created")
    return bank


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_slide_paths(segments: list[Segment], slides_path: Path) -> None:
    """Distribute slide images/PDFs across segments.

    Supports:
      - A directory of image files (sorted, distributed evenly).
      - A single PDF (each page → one slide path placeholder).

    This is a simple heuristic; a more sophisticated approach would align
    slide transitions with the segmentation boundaries.
    """
    if slides_path.is_dir():
        slide_files = sorted(
            p for p in slides_path.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
    elif slides_path.suffix.lower() == ".pdf":
        # Store the PDF path on every segment; OCR will extract per-page text
        for seg in segments:
            seg.slide_paths = [slides_path]
        return
    else:
        logger.warning(f"Unrecognised slide source: {slides_path}. Skipping.")
        return

    if not slide_files:
        return

    # Distribute slides across segments as evenly as possible
    n = len(segments)
    chunk = max(1, len(slide_files) // n)
    for i, seg in enumerate(segments):
        start = i * chunk
        end = start + chunk if i < n - 1 else len(slide_files)
        seg.slide_paths = slide_files[start:end]
