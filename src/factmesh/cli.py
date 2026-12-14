import sys
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from factmesh.chains.extractor import extracted_claims, ingest_runnable
from factmesh.chains.researcher import research_claims
from factmesh.config import get_llm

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

    llm = get_llm()
    with console.status("[bold cyan]Extracting verifiable claims...[/bold cyan]"):
        claims = extracted_claims(result["documents"], llm)

    table = Table(title=f"Extracted Claims ({len(claims)})")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Sent", style="magenta", no_wrap=True)
    table.add_column("Standalone Claim", style="white")
    table.add_column("Search Query", style="green")

    for c in claims:
        table.add_row(c.claim_id, c.sentence_id, c.standalone_claim, c.search_query)

    console.print(table)

    with console.status("[bold cyan]Researching claims on the web...[/bold cyan]"):
        bundles = research_claims(claims, llm)

    ev_table = Table(title="Research Evidence Summary")
    ev_table.add_column("ID", style="cyan", no_wrap=True)
    ev_table.add_column("Claim", style="white")
    ev_table.add_column("Stances", style="yellow")
    ev_table.add_column("Top Source", style="blue")

    for b in bundles:
        stances = ", ".join(e.stance for e in b.evidence) or "none"
        top_url = b.evidence[0].url if b.evidence else "-"
        ev_table.add_row(b.claim.claim_id, b.claim.standalone_claim, stances, top_url)

    console.print(ev_table)
    # console.print(f"[bold green]Loaded:[/bold green] {result['source']}")
    # console.print(f"[bold green]Sentences tagged:[/bold green] {len(result['sentence_map'])}")
    # console.print(f"[bold green]Chunks created:[/bold green] {len(result['documents'])}\n")

    # for doc in result["documents"]:
    #     console.print(Panel(doc.page_content, title=f"Chunk {doc.metadata['chunk_id']}"))

@app.callback()
def main() -> None:
    """FactMesh CLI."""



if __name__ == "__main__":
    app()