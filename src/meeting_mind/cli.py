"""Meeting Mind CLI.

Commands:
  process  — run Phase I + II on a video file.
  ask      — answer a single question against an indexed MemoryBank.
  chat     — interactive multi-turn chat session.

Usage:
    poetry run meeting-mind process ./lecture.mp4 --slides ./slides.pdf
    poetry run meeting-mind ask "What was decided about the timeline?"
    poetry run meeting-mind chat
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from meeting_mind.utils.logging import setup_logging

app = typer.Typer(
    name="meeting-mind",
    help="A Memory-Centric Multimodal Agent for Meeting & Lecture Understanding.",
    add_completion=False,
)
console = Console()


# ---------------------------------------------------------------------------
# process
# ---------------------------------------------------------------------------


@app.command()
def process(
    video: Annotated[Path, typer.Argument(help="Path to the video file.")],
    slides: Annotated[
        Optional[Path], typer.Option("--slides", "-s", help="Path to slides PDF or image folder.")
    ] = None,
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Output directory.")
    ] = None,
    log_level: Annotated[str, typer.Option("--log-level", help="Logging level.")] = "INFO",
) -> None:
    """Process a recording: run Phase I (multimodal extraction) + Phase II (minutes)."""
    setup_logging(level=log_level)

    # Lazy imports to keep CLI startup fast
    from meeting_mind.config import get_settings
    from meeting_mind.memory.store import MemoryStore
    from meeting_mind.minutes.generator import generate_minutes
    from meeting_mind.processing.pipeline import run_phase1
    from meeting_mind.utils.serialization import save_memory_bank, save_minutes

    settings = get_settings()
    out_dir = output or settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video.exists():
        console.print(f"[red]Error:[/red] Video file not found: {video}")
        raise typer.Exit(1)

    # --- Phase I ---
    console.rule("[bold blue]Phase I — Multimodal Processing")
    bank = run_phase1(video_path=video, slides_path=slides, output_dir=out_dir)
    bank_path = out_dir / "memory_bank.json"
    save_memory_bank(bank, bank_path)
    console.print(f"[green]✓[/green] MemoryBank saved to {bank_path}")

    # --- Index ---
    console.rule("[bold blue]Indexing Memory Bank")
    store = MemoryStore()
    store.index(bank)
    console.print(f"[green]✓[/green] {store.count()} units indexed in ChromaDB")

    # --- Phase II ---
    console.rule("[bold blue]Phase II — Meeting Minutes")
    minutes = generate_minutes(bank, title=video.stem)
    minutes_path = out_dir / "minutes.json"
    save_minutes(minutes, minutes_path)
    console.print(f"[green]✓[/green] Minutes saved to {minutes_path}")

    # Print summary table
    table = Table(title="Meeting Minutes Summary", show_lines=True)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Title", minutes.title)
    table.add_row("Date", minutes.date)
    table.add_row("Key Topics", "\n".join(f"• {t}" for t in minutes.key_topics))
    table.add_row("Decisions", "\n".join(f"• {d}" for d in minutes.decisions))
    table.add_row(
        "Action Items",
        "\n".join(f"• [{ai.priority}] {ai.description}" for ai in minutes.action_items),
    )
    console.print(table)


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to ask about the meeting.")],
    log_level: Annotated[str, typer.Option("--log-level")] = "WARNING",
) -> None:
    """Ask a single question about the most recently processed meeting."""
    setup_logging(level=log_level)

    from meeting_mind.memory.store import MemoryStore
    from meeting_mind.qa.agent import QAAgent

    store = MemoryStore()
    if store.count() == 0:
        console.print("[red]No indexed memories found.[/red] Run `process` first.")
        raise typer.Exit(1)

    agent = QAAgent(store=store)
    result = agent.answer(question)

    console.print(Panel(result.answer, title="[bold]Answer[/bold]", border_style="green"))
    console.print(f"[dim]Confidence: {result.confidence:.0%}  |  Citations: {result.citation_string}[/dim]")


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


@app.command()
def chat(
    log_level: Annotated[str, typer.Option("--log-level")] = "WARNING",
) -> None:
    """Start an interactive multi-turn chat session about the meeting."""
    setup_logging(level=log_level)

    from meeting_mind.memory.store import MemoryStore
    from meeting_mind.qa.agent import QAAgent

    store = MemoryStore()
    if store.count() == 0:
        console.print("[red]No indexed memories found.[/red] Run `process` first.")
        raise typer.Exit(1)

    agent = QAAgent(store=store)

    console.print(Panel(
        "Ask questions about the meeting. Type [bold]exit[/bold] or press Ctrl+C to quit.",
        title="[bold blue]Meeting Mind Chat[/bold blue]",
    ))

    while True:
        try:
            question = console.input("[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye.[/dim]")
            break

        if not question:
            continue

        result = agent.answer(question)
        console.print()
        console.print(Panel(result.answer, title="[bold green]Answer[/bold green]"))
        console.print(f"[dim]Confidence: {result.confidence:.0%}  |  {result.citation_string}[/dim]")
        console.print()


if __name__ == "__main__":
    app()
