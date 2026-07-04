"""
Ingestion Pipeline for Graph-RLM.

This module orchestrates the full ingestion workflow:
PDF -> Text -> Chunks -> Vector Store + Graph Store.

Single Responsibility: Coordinate ingestion sub-systems.
"""

from pathlib import Path
from dataclasses import dataclass

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from graph_rlm.ingestion.pdf_parser import PDFParser, DocumentContent
from graph_rlm.ingestion.chunker import TextChunker, Chunk
from graph_rlm.storage.vector_store import VectorStore
from graph_rlm.storage.graph_store import GraphStore
from graph_rlm.utils.helpers import timer, generate_uuid

console = Console()


@dataclass
class IngestionResult:
    """
    Result of a document ingestion.
    
    Attributes:
        document_id: Unique identifier for the ingested document.
        source_path: Original file path.
        total_chunks: Number of chunks created.
        total_nodes: Number of nodes in the graph.
        total_edges: Number of edges in the graph.
    """
    document_id: str
    source_path: str
    total_chunks: int
    total_nodes: int
    total_edges: int


class IngestionPipeline:
    """
    Orchestrates the document ingestion process.
    
    Coordinates PDF parsing, chunking, vector storage, and graph
    construction into a unified pipeline.
    
    Example:
        pipeline = IngestionPipeline()
        result = pipeline.ingest("document.pdf")
        print(f"Ingested {result.total_chunks} chunks")
    """
    
    def __init__(
        self,
        pdf_parser: PDFParser | None = None,
        chunker: TextChunker | None = None,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
    ) -> None:
        """
        Initialize the pipeline with optional custom components.
        
        Args:
            pdf_parser: Custom PDF parser (uses default if None).
            chunker: Custom chunker (uses default if None).
            vector_store: Custom vector store (uses default if None).
            graph_store: Custom graph store (uses default if None).
        """
        self.pdf_parser = pdf_parser or PDFParser()
        self.chunker = chunker or TextChunker()
        self.vector_store = vector_store or VectorStore()
        self.graph_store = graph_store or GraphStore()
    
    @timer
    def ingest(self, file_path: str | Path) -> IngestionResult:
        """
        Ingest a document into the system.
        
        Args:
            file_path: Path to the PDF document.
            
        Returns:
            IngestionResult with statistics.
        """
        document_id = generate_uuid()
        path = Path(file_path)
        
        console.print(f"\n[bold blue]🚀 Starting Ingestion[/bold blue]")
        console.print(f"   Document ID: {document_id[:8]}...")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            # Step 1: Parse PDF
            task = progress.add_task("Parsing PDF...", total=None)
            doc = self.pdf_parser.parse(path)
            progress.update(task, completed=True)
            
            # Step 2: Chunk text
            task = progress.add_task("Chunking text...", total=None)
            chunks = self._chunk_document(doc, document_id)
            progress.update(task, completed=True)
            
            # Step 3: Store in vector DB
            task = progress.add_task("Storing vectors...", total=None)
            self._store_vectors(chunks)
            progress.update(task, completed=True)
            
            # Step 4: Build graph
            task = progress.add_task("Building graph...", total=None)
            self._build_graph(chunks, document_id, doc.source_path)
            progress.update(task, completed=True)
            
            # Step 5: Persist
            task = progress.add_task("Saving to disk...", total=None)
            self.graph_store.save()
            progress.update(task, completed=True)
        
        result = IngestionResult(
            document_id=document_id,
            source_path=str(path),
            total_chunks=len(chunks),
            total_nodes=self.graph_store.node_count,
            total_edges=self.graph_store.edge_count,
        )
        
        console.print(f"\n[bold green]✓ Ingestion Complete[/bold green]")
        console.print(f"   Chunks: {result.total_chunks}")
        console.print(f"   Nodes:  {result.total_nodes}")
        console.print(f"   Edges:  {result.total_edges}")
        
        return result
    
    def _chunk_document(
        self, doc: DocumentContent, document_id: str
    ) -> list[Chunk]:
        """
        Chunk the document content.
        
        Args:
            doc: Parsed document content.
            document_id: Unique document identifier.
            
        Returns:
            List of chunks.
        """
        return self.chunker.chunk(
            text=doc.full_text,
            source_id=document_id,
            metadata={"source_path": doc.source_path},
        )
    
    def _store_vectors(self, chunks: list[Chunk]) -> None:
        """
        Store chunks in the vector database.
        
        Args:
            chunks: List of chunks to store.
        """
        texts = [c.text for c in chunks]
        ids = [c.id for c in chunks]
        metadatas = [c.metadata for c in chunks]
        
        self.vector_store.add(texts=texts, ids=ids, metadatas=metadatas)
    
    def _build_graph(
        self,
        chunks: list[Chunk],
        document_id: str,
        source_path: str,
    ) -> None:
        """
        Build a knowledge graph from chunks.
        
        Phase 1: Linear graph (Chunk_i -> Chunk_{i+1}).
        Phase 2: Will add entity extraction and semantic edges.
        
        Args:
            chunks: List of chunks.
            document_id: Document identifier.
            source_path: Original file path.
        """
        # Add document node
        self.graph_store.add_node(
            node_id=document_id,
            node_type="document",
            content=source_path,
            metadata={"total_chunks": len(chunks)},
        )
        
        prev_chunk_id = None
        
        for chunk in chunks:
            # Add chunk node
            self.graph_store.add_node(
                node_id=chunk.id,
                node_type="chunk",
                content=chunk.text,
                metadata=chunk.metadata,
            )
            
            # Edge: Document -> Chunk
            self.graph_store.add_edge(
                source_id=document_id,
                target_id=chunk.id,
                edge_type="contains",
            )
            
            # Edge: Chunk_i -> Chunk_{i+1} (linear order)
            if prev_chunk_id:
                self.graph_store.add_edge(
                    source_id=prev_chunk_id,
                    target_id=chunk.id,
                    edge_type="next",
                )
            
            prev_chunk_id = chunk.id
