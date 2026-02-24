# Meeting Mind

**A Memory-Centric Multimodal Agent for Meeting & Lecture Understanding**

Meeting Mind transforms long-form meeting and lecture recordings into a persistent, queryable memory bank — paired with structured meeting minutes — enabling faithful and efficient post-hoc interaction.

## Architecture

The system operates in three phases, mapping directly to the proposal's algorithm:

```
┌─────────────────────────────────────────────────────────┐
│  Phase I: Offline Multimodal Processing                 │
│  Video/Audio/Slides → Segments → ASR + Vision → Memory  │
├─────────────────────────────────────────────────────────┤
│  Phase II: Meeting Minutes Construction                 │
│  Memory Bank → LLM → Structured Minutes (JSON/MD)       │
├─────────────────────────────────────────────────────────┤
│  Phase III: Interactive Question Answering              │
│  Query → Interpret → Retrieve → Evidence Check → Answer  │
│  (iterative loop until evidence is sufficient)           │
└─────────────────────────────────────────────────────────┘
```

## Project Structure

```bash
meeting-mind-agent/
├── pyproject.toml              # Poetry config & dependencies
├── configs/
│   └── default.yaml            # Default runtime configuration
├── src/meeting_mind/
│   ├── models.py               # Pydantic domain models (Segment, MemoryUnit, Minutes, etc.)
│   ├── config.py               # Settings from env vars + YAML config
│   ├── cli.py                  # Typer CLI (process, ask, chat)
│   ├── processing/
│   │   ├── segmentation.py     # Temporal segmentation (slide change, speaker turn)
│   │   ├── asr.py              # Whisper ASR wrapper
│   │   ├── visual.py           # Keyframe extraction, captioning, OCR
│   │   └── pipeline.py         # Phase I orchestrator
│   ├── memory/
│   │   ├── embeddings.py       # OpenAI / local embedding providers
│   │   └── store.py            # ChromaDB vector store for retrieval
│   ├── minutes/
│   │   └── generator.py        # Phase II: LLM-based minutes generation
│   ├── qa/
│   │   └── agent.py            # Phase III: iterative QA with evidence checking
│   └── utils/
│       ├── logging.py          # loguru configuration
│       └── serialization.py    # Save/load MemoryBank and Minutes as JSON
├── tests/
│   ├── test_models.py
│   └── test_segmentation.py
├── scripts/                    # Ad-hoc scripts (evaluation, data prep)
├── docs/                       # Documentation
├── .env.example
├── .gitignore
└── .pre-commit-config.yaml
```

## Quick Start

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (for slide OCR)
- FFmpeg (for audio extraction)

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd meeting-mind-agent

# Install dependencies with Poetry
poetry install

# (Optional) Install with evaluation dependencies
poetry install --with eval

# Copy and fill in environment variables
cp .env.example .env
# Edit .env with your OPENAI_API_KEY, etc.
```

### Usage

#### Process a recording (Phase I + II)

```bash
poetry run meeting-mind process ./path/to/video.mp4 \
    --slides ./path/to/slides.pdf \
    --output ./data/outputs
```

This will:

1. Segment the video into semantic units
2. Transcribe audio with Whisper
3. Extract keyframes and run OCR
4. Build a memory bank and index it in ChromaDB
5. Generate structured meeting minutes

#### Ask a question (Phase III)

```bash
poetry run meeting-mind ask "What was the main decision about the budget?"
```

#### Interactive chat session

```bash
poetry run meeting-mind chat
```

### Running Tests

```bash
poetry run pytest
poetry run pytest --cov=meeting_mind
```

### Linting & Type Checking

```bash
poetry run ruff check src/ tests/
poetry run mypy src/
```

## Configuration

Runtime behavior is controlled by two layers:

1. **Environment variables** (`.env`) — API keys, paths, model names
2. **YAML config** (`configs/default.yaml`) — processing parameters, retrieval settings, evaluation metrics

See `.env.example` and `configs/default.yaml` for all available options.

## Extending the System

Key extension points:

- **New segmentation strategies**: Add to `processing/segmentation.py` (e.g., speaker diarisation with pyannote)
- **Alternative ASR**: Swap `WhisperASR` for an API-based provider in `processing/asr.py`
- **Different LLM backends**: The `OpenAI` client can be pointed at any OpenAI-compatible API
- **Custom embedding models**: Implement the `Embedder` protocol in `memory/embeddings.py`
- **Evaluation scripts**: Add to `scripts/` using the `eval` dependency group

## License

MIT
