"""
Graph-RLM Main Entry Point.

This module provides CLI commands for ingesting documents and
starting the chatbot interface.
"""

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from graph_rlm.ingestion.pipeline import IngestionPipeline
from graph_rlm.retrieval.chatbot import Chatbot
from graph_rlm.storage.vector_store import VectorStore
from graph_rlm.storage.graph_store import GraphStore
from graph_rlm.config.settings import settings
from graph_rlm.utils.helpers import ensure_directory

console = Console()


def print_banner() -> None:
    """Print the application banner."""
    banner = """
 ██████╗ ██████╗  █████╗ ██████╗ ██╗  ██╗      ██████╗ ██╗     ███╗   ███╗
██╔════╝ ██╔══██╗██╔══██╗██╔══██╗██║  ██║      ██╔══██╗██║     ████╗ ████║
██║  ███╗██████╔╝███████║██████╔╝███████║█████╗██████╔╝██║     ██╔████╔██║
██║   ██║██╔══██╗██╔══██║██╔═══╝ ██╔══██║╚════╝██╔══██╗██║     ██║╚██╔╝██║
╚██████╔╝██║  ██║██║  ██║██║     ██║  ██║      ██║  ██║███████╗██║ ╚═╝ ██║
 ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝  ╚═╝      ╚═╝  ╚═╝╚══════╝╚═╝     ╚═╝
    """
    console.print(Panel(banner, title="Graph-RLM", subtitle="v0.1.0"))


def cmd_ingest(args: argparse.Namespace) -> None:
    """
    Ingest a PDF document.
    
    Args:
        args: Command line arguments with 'pdf' path.
    """
    pdf_path = Path(args.pdf)
    
    if not pdf_path.exists():
        console.print(f"[red]Error:[/red] File not found: {pdf_path}")
        return
    
    # Ensure data directory exists
    ensure_directory(settings.data_dir)
    
    # Run ingestion pipeline
    pipeline = IngestionPipeline()
    result = pipeline.ingest(pdf_path)
    
    console.print(f"\n[bold]Document ID:[/bold] {result.document_id}")


def cmd_chat(args: argparse.Namespace) -> None:
    """
    Start interactive chat session.
    
    Args:
        args: Command line arguments.
    """
    # Check if data exists
    if not settings.graph_persist_path.exists():
        console.print(
            "[yellow]⚠[/yellow] No documents ingested yet. "
            "Run 'python -m graph_rlm.main ingest --pdf <path>' first."
        )
        return
    
    # Initialize stores
    vector_store = VectorStore()
    graph_store = GraphStore()
    
    console.print(
        f"[green]✓[/green] Loaded {vector_store.count} chunks, "
        f"{graph_store.node_count} nodes"
    )
    
    # Create chatbot
    chatbot = Chatbot.from_stores(vector_store, graph_store)
    
    console.print("\n[bold]Interactive Chat[/bold] (type 'quit' to exit)\n")
    
    while True:
        try:
            question = console.input("[bold cyan]You:[/bold cyan] ")
            
            if question.lower() in ("quit", "exit", "q"):
                console.print("[dim]Goodbye![/dim]")
                break
            
            if not question.strip():
                continue
            
            chatbot.ask(question)
            print()  # Spacing
            
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Goodbye![/dim]")
            break


def cmd_info(args: argparse.Namespace) -> None:
    """
    Show system information.
    
    Args:
        args: Command line arguments.
    """
    console.print("\n[bold]System Information[/bold]\n")
    
    console.print(f"Data Directory: {settings.data_dir}")
    console.print(f"LLM Provider:   {settings.llm_provider}")
    console.print(f"Chunk Size:     {settings.chunk_size}")
    console.print(f"Chunk Overlap:  {settings.chunk_overlap}")
    
    if settings.graph_persist_path.exists():
        graph_store = GraphStore()
        vector_store = VectorStore()
        console.print(f"\nVectors:        {vector_store.count}")
        console.print(f"Graph Nodes:    {graph_store.node_count}")
        console.print(f"Graph Edges:    {graph_store.edge_count}")
    else:
        console.print("\n[dim]No data ingested yet.[/dim]")


def main() -> None:
    """Main entry point with CLI argument parsing."""
    print_banner()
    
    parser = argparse.ArgumentParser(
        description="Graph-RLM: Recursive Knowledge Distillation System"
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest a PDF document"
    )
    ingest_parser.add_argument(
        "--pdf", "-p", required=True, help="Path to PDF file"
    )
    
    # Chat command
    subparsers.add_parser("chat", help="Start interactive chat")
    
    # Info command
    subparsers.add_parser("info", help="Show system information")
    
    args = parser.parse_args()
    
    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "info":
        cmd_info(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
