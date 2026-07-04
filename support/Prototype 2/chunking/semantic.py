"""
Semantic Chunker - Main Chunking Logic.

Slim main class that orchestrates chunking using modular components.
"""

import re
from typing import Optional, Tuple

from memory.models import OCRBlock, Chunk
from utils.logging import get_logger
from utils.ids import generate_chunk_id, hash_text

from .config import ChunkingConfig, TextSegment, ChunkQuality
from .embeddings import EmbeddingManager, compute_chunk_embedding
from .boundaries import BoundaryDetector

logger = get_logger("SemanticChunker")


class SemanticChunker:
    """
    Semantic chunker with modular architecture.
    
    Orchestrates:
    - Section grouping
    - Sentence segmentation
    - Embedding computation
    - Boundary detection
    - Chunk creation
    """
    
    def __init__(
        self,
        config: Optional[ChunkingConfig] = None,
        # Legacy parameters for backward compatibility
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        min_chunk_size: int = 200,
        max_chunk_size: int = 1000,
        similarity_threshold: float = 0.65,
        batch_size: int = 32,
    ):
        if config:
            self.config = config
        else:
            self.config = ChunkingConfig(
                model_name=model_name,
                min_chunk_size=min_chunk_size,
                max_chunk_size=max_chunk_size,
                similarity_threshold=similarity_threshold,
                batch_size=batch_size,
            )
        
        self.embedding_manager = EmbeddingManager(
            model_name=self.config.model_name,
            batch_size=self.config.batch_size,
        )
        self.boundary_detector = BoundaryDetector(self.config)
        
        logger.info(f"SemanticChunker initialized (min={self.config.min_chunk_size}, "
                   f"max={self.config.max_chunk_size})")
    
    def chunk(
        self,
        doc_id: str,
        blocks: list[OCRBlock],
        parent_id: Optional[str] = None,
    ) -> list[Chunk]:
        """
        Create semantic chunks from OCR blocks.
        
        Pipeline:
        1. Group blocks by sections
        2. For each section:
           a. Extract sentences
           b. Compute embeddings
           c. Detect boundaries
           d. Create chunks
        3. Compute cross-chunk contrastive signals
        """
        if not blocks:
            return []
        
        # Step 1: Group by sections
        sections = self._group_by_sections(blocks)
        logger.info(f"Grouped into {len(sections)} sections")
        
        # Step 2: Chunk each section
        all_chunks = []
        chunk_seq = 0
        
        for section_title, section_blocks in sections:
            section_chunks = self._chunk_section(
                doc_id=doc_id,
                section_title=section_title,
                blocks=section_blocks,
                parent_id=parent_id,
                start_sequence=chunk_seq,
            )
            all_chunks.extend(section_chunks)
            chunk_seq += len(section_chunks)
        
        # Step 3: Cross-chunk contrastive signals
        if self.config.use_cross_chunk_contrastive and len(all_chunks) > 1:
            self._add_contrastive_signals(all_chunks)
        
        logger.info(f"Created {len(all_chunks)} semantic chunks")
        return all_chunks
    
    def _group_by_sections(
        self, 
        blocks: list[OCRBlock],
    ) -> list[Tuple[str, list[OCRBlock]]]:
        """Group blocks by section (split on title blocks)."""
        sections = []
        current_title = "Introduction"
        current_blocks = []
        
        for block in blocks:
            if block.block_type == "title":
                if current_blocks:
                    sections.append((current_title, current_blocks))
                    current_blocks = []
                current_title = block.text[:80].strip()
            else:
                current_blocks.append(block)
        
        if current_blocks:
            sections.append((current_title, current_blocks))
        
        return sections
    
    def _chunk_section(
        self,
        doc_id: str,
        section_title: str,
        blocks: list[OCRBlock],
        parent_id: Optional[str],
        start_sequence: int,
    ) -> list[Chunk]:
        """Chunk a single section."""
        if not blocks:
            return []
        
        # Build full text and track confidence
        full_text = " ".join(b.text for b in blocks if b.text)
        confidences = [getattr(b, 'ocr_confidence', 1.0) for b in blocks]
        pages = [b.page for b in blocks]
        
        if not full_text.strip():
            return []
        
        # Small sections → single chunk
        if len(full_text) <= self.config.max_chunk_size:
            return [self._create_single_chunk(
                doc_id, section_title, full_text, pages,
                parent_id, start_sequence, confidences,
            )]
        
        # Split into sentences
        sentences, sent_confidences = self._split_sentences(full_text, confidences)
        if not sentences:
            return []
        
        # Get embeddings
        embeddings = self.embedding_manager.get_embeddings(sentences)
        
        # Apply confidence weighting
        if self.config.use_confidence_weighting and sent_confidences:
            embeddings = self.embedding_manager.apply_confidence_weighting(
                embeddings, sent_confidences
            )
        
        # Find boundaries
        boundary_result = self.boundary_detector.find_boundaries(embeddings, sentences)
        
        # Create chunks
        return self._create_chunks_from_boundaries(
            doc_id=doc_id,
            section_title=section_title,
            sentences=sentences,
            embeddings=embeddings,
            boundaries=boundary_result.selected_positions,
            pages=pages,
            parent_id=parent_id,
            start_sequence=start_sequence,
            confidences=sent_confidences,
        )
    
    def _split_sentences(
        self,
        text: str,
        block_confidences: list[float],
    ) -> Tuple[list[str], list[float]]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
        
        if not sentences:
            return [], []
        
        # Approximate confidence per sentence
        avg_conf = sum(block_confidences) / len(block_confidences) if block_confidences else 1.0
        confidences = [avg_conf] * len(sentences)
        
        return sentences, confidences
    
    def _create_chunks_from_boundaries(
        self,
        doc_id: str,
        section_title: str,
        sentences: list[str],
        embeddings,
        boundaries: list[int],
        pages: list[int],
        parent_id: Optional[str],
        start_sequence: int,
        confidences: list[float],
    ) -> list[Chunk]:
        """Create chunks at boundary positions."""
        chunks = []
        split_indices = boundaries + [len(sentences) - 1]
        start_idx = 0
        
        for end_idx in split_indices:
            chunk_sentences = sentences[start_idx:end_idx + 1]
            chunk_text = " ".join(chunk_sentences)
            
            # Skip if too small (merge with previous)
            if len(chunk_text) < self.config.min_chunk_size and chunks:
                prev = chunks[-1]
                chunks[-1] = Chunk(
                    chunk_id=prev.chunk_id,
                    parent_id=prev.parent_id,
                    title=prev.title,
                    text=prev.text + " " + chunk_text,
                    embedding=prev.embedding,
                    page_range=prev.page_range,
                    confidence=prev.confidence,
                    metadata=prev.metadata,
                )
                start_idx = end_idx + 1
                continue
            
            # Compute embedding
            chunk_embs = embeddings[start_idx:end_idx + 1]
            chunk_confs = confidences[start_idx:end_idx + 1] if confidences else None
            avg_emb = compute_chunk_embedding(chunk_embs, chunk_confs)
            
            # Compute quality
            quality = self._compute_quality(chunk_embs, chunk_confs)
            
            # FORCE SPLIT if chunk is too large
            if len(chunk_text) > self.config.max_chunk_size:
                sub_chunks = self._force_split_large(
                    doc_id=doc_id,
                    section_title=section_title,
                    text=chunk_text,
                    sentences=chunk_sentences,
                    pages=pages,
                    parent_id=parent_id,
                    start_sequence=start_sequence + len(chunks),
                )
                chunks.extend(sub_chunks)
                start_idx = end_idx + 1
                continue
            
            # Create chunk
            title = f"{section_title}: {chunk_sentences[0][:40]}..."
            chunk = Chunk(
                chunk_id=generate_chunk_id(
                    doc_id, parent_id, hash_text(chunk_text), start_sequence + len(chunks)
                ),
                parent_id=parent_id,
                title=title[:80],
                text=chunk_text,
                embedding=avg_emb.tolist(),
                page_range=(min(pages), max(pages)),
                confidence=quality.coherence_score,
                metadata={
                    "quality": quality.to_dict(),
                    "sentence_count": len(chunk_sentences),
                    "creation_method": "semantic_split",
                },
            )
            chunks.append(chunk)
            start_idx = end_idx + 1
        
        return chunks
    
    def _force_split_large(
        self,
        doc_id: str,
        section_title: str,
        text: str,
        sentences: list[str],
        pages: list[int],
        parent_id: Optional[str],
        start_sequence: int,
    ) -> list[Chunk]:
        """Force split a chunk that exceeds max size."""
        target = self.config.target_chunk_size
        max_size = self.config.max_chunk_size
        
        sub_chunks = []
        current_text = ""
        current_sents = []
        
        for sent in sentences:
            test_text = (current_text + " " + sent).strip()
            
            # If adding this sentence exceeds target, create chunk
            if len(test_text) >= target and len(current_text) >= self.config.min_chunk_size:
                chunk_title = f"{section_title}: {current_text[:35]}..."
                sub_chunks.append(self._create_single_chunk(
                    doc_id=doc_id,
                    title=chunk_title,
                    text=current_text,
                    pages=pages,
                    parent_id=parent_id,
                    sequence=start_sequence + len(sub_chunks),
                    confidences=[0.85],
                ))
                current_text = sent
                current_sents = [sent]
            else:
                current_text = test_text
                current_sents.append(sent)
        
        # Add remaining
        if current_text.strip():
            chunk_title = f"{section_title}: {current_text[:35]}..."
            sub_chunks.append(self._create_single_chunk(
                doc_id=doc_id,
                title=chunk_title,
                text=current_text,
                pages=pages,
                parent_id=parent_id,
                sequence=start_sequence + len(sub_chunks),
                confidences=[0.85],
            ))
        
        return sub_chunks
    
    def _compute_quality(self, embeddings, confidences) -> ChunkQuality:
        """Compute quality metrics for a chunk."""
        import numpy as np
        
        if len(embeddings) < 2:
            return ChunkQuality(
                coherence_score=1.0,
                weighted_confidence=np.mean(confidences) if confidences else 1.0,
            )
        
        # Pairwise similarities
        sims = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                sims.append(sim)
        
        return ChunkQuality(
            coherence_score=float(np.mean(sims)) if sims else 1.0,
            avg_sentence_similarity=float(np.mean(sims)) if sims else 1.0,
            boundary_confidence=min(1.0, float(np.mean(sims)) + 0.2),
            weighted_confidence=float(np.mean(confidences)) if confidences else 1.0,
        )
    
    def _create_single_chunk(
        self,
        doc_id: str,
        title: str,
        text: str,
        pages: list[int],
        parent_id: Optional[str],
        sequence: int,
        confidences: list[float],
    ) -> Chunk:
        """Create a single chunk from a small section."""
        import numpy as np
        embedding = self.get_embedding(text)
        
        return Chunk(
            chunk_id=generate_chunk_id(doc_id, parent_id, hash_text(text), sequence),
            parent_id=parent_id,
            title=title[:80],
            text=text,
            embedding=embedding,
            page_range=(min(pages), max(pages)),
            confidence=1.0,
            metadata={
                "quality": {"coherence_score": 1.0},
                "creation_method": "section_chunk",
            },
        )
    
    def _add_contrastive_signals(self, chunks: list[Chunk]) -> None:
        """Add cross-chunk contrastive scores to metadata."""
        import numpy as np
        
        for i, chunk in enumerate(chunks):
            neighbor_sims = []
            if i > 0:
                sim = np.dot(chunk.embedding, chunks[i - 1].embedding)
                neighbor_sims.append(sim)
            if i < len(chunks) - 1:
                sim = np.dot(chunk.embedding, chunks[i + 1].embedding)
                neighbor_sims.append(sim)
            
            if neighbor_sims and chunk.metadata:
                chunk.metadata["contrastive_score"] = round(
                    float(1.0 - np.mean(neighbor_sims)), 4
                )
    
    def get_embedding(self, text: str) -> list[float]:
        """Get embedding for a single text."""
        emb = self.embedding_manager.get_embedding(text)
        return emb.tolist()
