"""Visual processing: keyframe extraction, GPT-4o captioning, OCR.

Pipeline per segment:
  1. extract_keyframes  — sample frames from the video at fixed intervals.
  2. caption_frames     — ask GPT-4o Vision to describe each frame.
  3. ocr_slide          — run Tesseract OCR on slide images/PDFs.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import pytesseract
from loguru import logger
from openai import OpenAI
from PIL import Image

from meeting_mind.config import get_settings
from meeting_mind.models import Segment, TimeRange


# ---------------------------------------------------------------------------
# Keyframe extraction
# ---------------------------------------------------------------------------


def extract_keyframes(
    video_path: Path,
    time_range: TimeRange,
    output_dir: Path,
    interval: float = 5.0,
    max_frames: int = 5,
) -> list[Path]:
    """Extract up to *max_frames* keyframes from a time slice of the video.

    Frames are saved as JPEG files inside *output_dir*.

    Args:
        video_path: Source video file.
        time_range: Time slice to sample from.
        output_dir: Directory where frames are saved.
        interval: Sampling interval in seconds.
        max_frames: Upper bound on the number of frames extracted.

    Returns:
        List of paths to the saved keyframe images.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start_frame = int(time_range.start * fps)
    end_frame = int(time_range.end * fps)
    step = max(1, int(fps * interval))

    saved: list[Path] = []
    frame_indices = range(start_frame, end_frame, step)[:max_frames]

    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        ts = frame_idx / fps
        out_path = output_dir / f"frame_{ts:.1f}s.jpg"
        cv2.imwrite(str(out_path), frame)
        saved.append(out_path)
        logger.debug(f"Saved keyframe: {out_path.name}")

    cap.release()
    return saved


# ---------------------------------------------------------------------------
# GPT-4o Vision captioning
# ---------------------------------------------------------------------------


def _encode_image(image_path: Path) -> str:
    """Return base64-encoded JPEG string for an image file."""
    with Image.open(image_path) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode()


def caption_frames(
    image_paths: list[Path],
    context: str = "",
) -> list[str]:
    """Generate captions for a list of keyframe images using GPT-4o Vision.

    Args:
        image_paths: Paths to JPEG keyframe images.
        context: Optional preceding transcript text as context hint.

    Returns:
        List of caption strings, one per image.
    """
    if not image_paths:
        return []

    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)

    captions: list[str] = []
    for img_path in image_paths:
        logger.debug(f"Captioning frame: {img_path.name}")
        b64 = _encode_image(img_path)
        messages: list[dict] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe the content of this video frame concisely "
                            "(1–2 sentences). Focus on slide text, diagrams, or "
                            "speaker actions. "
                            + (f"Context: {context}" if context else "")
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ]
        response = client.chat.completions.create(
            model=settings.vision_model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=200,
        )
        caption = (response.choices[0].message.content or "").strip()
        captions.append(caption)

    return captions


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------


def ocr_image(image_path: Path) -> str:
    """Run Tesseract OCR on a single image and return extracted text."""
    logger.debug(f"OCR: {image_path.name}")
    img = Image.open(image_path)
    text: str = pytesseract.image_to_string(img)
    return text.strip()


def ocr_slide_paths(slide_paths: list[Path]) -> list[str]:
    """OCR all slide images; return one string per slide."""
    return [ocr_image(p) for p in slide_paths]


# ---------------------------------------------------------------------------
# Segment enrichment
# ---------------------------------------------------------------------------


def enrich_segment_visually(
    segment: Segment,
    video_path: Path,
    output_dir: Path,
    interval: float = 5.0,
    max_frames: int = 5,
    enable_captioning: bool = True,
    enable_ocr: bool = True,
) -> Segment:
    """Populate *segment.keyframe_paths*, *visual_captions*, and *ocr_texts*.

    Mutates and returns the segment in-place.
    """
    frames = extract_keyframes(
        video_path, segment.time_range, output_dir, interval=interval, max_frames=max_frames
    )
    segment.keyframe_paths = frames

    if enable_captioning and frames:
        segment.visual_captions = caption_frames(frames, context=segment.transcript)

    if enable_ocr and segment.slide_paths:
        segment.ocr_texts = ocr_slide_paths(segment.slide_paths)

    return segment
