# Graph-RLM: Recursive Knowledge Distillation System

A novel RAG system for educational content generation using the "One Write, Many Reads" paradigm.

## Quick Start
```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Setup local LLM (Ollama)
# Download from: https://ollama.com
ollama pull llama3

# 4. Run the system
python -m graph_rlm.main --pdf your_document.pdf
```

## Project Structure
```
graph_rlm/
├── config/         # Settings and constants
├── ingestion/      # PDF parsing, chunking, pipeline
├── storage/        # Vector store, Graph store wrappers
├── retrieval/      # RAG retrieval, Chatbot
├── llm/            # LLM client abstraction
├── utils/          # Helper functions
└── main.py         # Entry point
```

## Features
- **Phase 1**: Core RAG with Graph-aware retrieval.
- **Phase 2**: Recursive Knowledge Distillation (RLM).
