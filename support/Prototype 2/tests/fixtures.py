"""
Test Fixtures and Sample Data.

Provides reusable test data and fixtures for testing.
"""

from memory.models import Chunk, OCRBlock


def create_sample_chunks(n: int = 5) -> list[Chunk]:
    """Create sample chunks for testing."""
    import numpy as np
    
    texts = [
        "Machine learning is a subset of artificial intelligence that enables systems to learn from data. Deep learning uses neural networks with multiple layers to process complex patterns.",
        "Natural language processing focuses on the interaction between computers and human language. It enables applications like translation, sentiment analysis, and chatbots.",
        "Computer vision enables machines to interpret and understand visual information from the world. Applications include image recognition, autonomous vehicles, and medical imaging.",
        "Reinforcement learning involves training agents to make decisions by rewarding desired behaviors. It is used in robotics, game playing, and autonomous systems.",
        "Transfer learning allows models trained on one task to be applied to related tasks. This approach reduces training time and data requirements significantly.",
    ]
    
    chunks = []
    for i in range(min(n, len(texts))):
        embedding = np.random.randn(384).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        
        chunks.append(Chunk(
            chunk_id=f"chunk_{i}",
            parent_id=f"section_{i // 2}",
            title=f"Chunk {i}: {texts[i][:30]}...",
            text=texts[i],
            embedding=embedding.tolist(),
            page_range=(1, 1),
            confidence=0.85,
            metadata={"quality": {"coherence_score": 0.75}},
        ))
    
    return chunks


def create_sample_blocks(n: int = 10) -> list[OCRBlock]:
    """Create sample OCR blocks for testing."""
    texts = [
        "Introduction to Machine Learning",
        "Machine learning is a field of study that gives computers the ability to learn without being explicitly programmed.",
        "This approach has revolutionized many industries by enabling automated decision-making.",
        "Deep Learning",
        "Deep learning is a type of machine learning that uses neural networks with many layers.",
        "These networks can learn hierarchical representations of data.",
        "Applications",
        "Machine learning has numerous applications in healthcare, finance, and technology.",
        "Examples include disease diagnosis, fraud detection, and recommendation systems.",
        "Conclusion: The future of AI depends on continued research in machine learning.",
    ]
    
    blocks = []
    for i in range(min(n, len(texts))):
        block_type = "title" if i in [0, 3, 6] else "text"
        
        blocks.append(OCRBlock(
            block_id=f"block_{i}",
            page=1,
            text=texts[i],
            block_type=block_type,
            ocr_confidence=0.9,
        ))
    
    return blocks


def create_similar_chunks() -> list[Chunk]:
    """Create chunks with high similarity (for merge testing)."""
    import numpy as np
    
    base_embedding = np.random.randn(384).astype(np.float32)
    base_embedding = base_embedding / np.linalg.norm(base_embedding)
    
    chunks = []
    for i in range(3):
        noise = np.random.randn(384).astype(np.float32) * 0.1
        embedding = base_embedding + noise
        embedding = embedding / np.linalg.norm(embedding)
        
        chunks.append(Chunk(
            chunk_id=f"similar_{i}",
            parent_id="section_0",
            title=f"Similar Chunk {i}",
            text=f"This is chunk {i} about machine learning and AI systems.",
            embedding=embedding.tolist(),
            page_range=(1, 1),
            confidence=0.8,
            metadata={},
        ))
    
    return chunks


def create_large_chunk() -> Chunk:
    """Create a chunk that is too large (for split testing)."""
    import numpy as np
    
    text = " ".join([
        "Machine learning is transforming industries.",
        "Deep learning enables complex pattern recognition.",
        "Neural networks consist of interconnected nodes.",
        "Training requires large amounts of data.",
        "Optimization algorithms minimize loss functions.",
        "Regularization prevents overfitting.",
        "Transfer learning leverages pre-trained models.",
        "Natural language processing handles text data.",
        "Computer vision processes image data.",
        "Reinforcement learning trains through rewards.",
    ] * 5)  # Repeat to make it large
    
    embedding = np.random.randn(384).astype(np.float32)
    embedding = embedding / np.linalg.norm(embedding)
    
    return Chunk(
        chunk_id="large_chunk",
        parent_id="section_0",
        title="Large Chunk for Testing",
        text=text,
        embedding=embedding.tolist(),
        page_range=(1, 2),
        confidence=0.7,
        metadata={"quality": {"coherence_score": 0.5}},
    )


# Sample text for coherence testing
SAMPLE_LONG_TEXT = """
Introduction to Artificial Intelligence

Artificial intelligence (AI) is the simulation of human intelligence processes by machines. These processes include learning, reasoning, and self-correction. AI has become increasingly important in modern technology.

Machine Learning Fundamentals

Machine learning is a subset of AI that enables systems to learn from data. It involves algorithms that improve through experience. The field has grown rapidly in recent years.

Deep Learning and Neural Networks

Deep learning uses neural networks with multiple layers. These networks can learn complex patterns in data. Applications include image recognition and natural language processing.

Conclusion

AI continues to advance at a rapid pace. New applications emerge regularly. The future holds great promise for AI technology.
"""
