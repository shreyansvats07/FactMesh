import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from factmesh.chains.extractor import ingest_runnable

app = typer.Typer(help="FactMesh: Automated Fact-Checking & Research Pipeline")
console = Console()

def _load_input(source: Optional[Path], text: Optional[str]) -> tuple[str, str]:
    """Read raw text from --text, stdin ('-'), or a file path."""

    if text is not None:
        return text, "inline-text"

    if source is None:
        console.print("[red]Error: Provide a file path, '-' for stdin, or --text.[/red]")
        raise typer.Exit(code=1)

    if str(source) == "-":
        stdin_text = sys.stdin.read()
        if not stdin_text.strip():
            console.print("[red]Error: No input received from stdin.[/red]")
            raise typer.Exit(code=1)
        return stdin_text, "stdin"

    if not source.exists():
        console.print(f"[red]Error: File not found: {source}[/red]")
        raise typer.Exit(code=1)

    return source.read_text(encoding="utf-8"), source.name


@app.command()
def check(
    source: Optional[Path] = typer.Argument(None, help="Path to .md/.txt file, or '-' for stdin."),
    text: Optional[str] = typer.Option(None, "--text", "-t", help="Inline text to fact-check."),
    chunk_size: int = typer.Option(1500, help="Max characters per chunk."),
    chunk_overlap: int = typer.Option(200, help="Overlap characters between chunks."),
) -> None:
    """Run FactMesh Stage 1 (Ingestion & Chunking) on a draft."""
    raw_text, source_name = _load_input(source, text)

    result = ingest_runnable.invoke({
        "text": raw_text,
        "source": source_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    })

    console.print(f"[bold green]Loaded:[/bold green] {result['source']}")
    console.print(f"[bold green]Sentences tagged:[/bold green] {len(result['sentence_map'])}")
    console.print(f"[bold green]Chunks created:[/bold green] {len(result['documents'])}\n")

    for doc in result["documents"]:
        console.print(Panel(doc.page_content, title=f"Chunk {doc.metadata['chunk_id']}"))

@app.callback()
def main() -> None:
    """FactMesh CLI."""

if __name__ == "__main__":
    app()