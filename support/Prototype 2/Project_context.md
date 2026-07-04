# Project Context — LMS Document Intelligence System

## Overview

This project implements a local, CPU-only document intelligence backend for an LMS (Learning Management System).

Teachers upload notes and book PDFs.
The system ingests each document once.
Students later reuse the processed knowledge to generate:

- summaries
- flashcards
- quizzes / questionnaires
- chatbot answers for exam preparation

This is NOT a UI project.
This is NOT SaaS plumbing.
Multi-tenant auth, RBAC, and frontend are explicitly out of scope.

This repository focuses only on:

- document ingestion
- layout-aware OCR
- hierarchical semantic chunking
- multi-representation memory
- LLM-derived auxiliary views
- RLM-style recursive refinement
- downstream task readiness

The system is designed as a final-year research project with an IEEE paper target.

---

## Core Goals

1. Parse arbitrary PDFs (digital + scanned).
2. Perform OCR when required.
3. Detect layout (titles, text, lists, tables, figures).
4. Build hierarchical semantic structure (chapter → section → topic → chunks).
5. Store content in multiple representations simultaneously.
6. Apply an RLM-style controller for recursive refinement.
7. Precompute LLM-derived JSON views at ingestion time.
8. Support reuse across multiple students and tasks without reprocessing PDFs.

This is not a simple RAG system.

---

## Target Environment

- CPU only
- Python 3.10+
- Low-tier machines (8–16 GB RAM)
- No cloud APIs
- Open-source libraries only

---

## High-Level Lifecycle

### Phase A — Ingestion (one-time per document)

Teacher uploads PDF.

Pipeline:

PDF
→ page rendering
→ layout detection
→ OCR per region
→ block normalization
→ hierarchy construction
→ semantic chunking
→ embeddings
→ persistence
→ LLM JSON augmentation
→ initial RLM refinement

This happens once.

All future tasks reuse stored memory.

---

### Phase B — Persistent Document Memory

Each document is converted into a reusable knowledge asset:

- OCR blocks
- hierarchical tree
- semantic chunks
- embeddings
- metadata (page, bbox)
- version history
- auxiliary LLM JSON views

Raw PDFs are never reprocessed for downstream tasks.

---

### Phase C — Consumption

Students request:

- summaries
- flashcards
- quizzes
- chatbot answers

All operations pull from stored memory:

- hierarchy
- chunks
- vectors
- LLM views

Not from PDFs.

---

## Step 1 — Layout-Aware OCR

Libraries:

- PyMuPDF (PDF → images)
- LayoutParser + Detectron2 PubLayNet (layout detection)
- PaddleOCR (OCR)

Detected block types:

- title
- text
- list
- table
- figure

Normalized OCR block schema:

```python
@dataclass
class OCRBlock:
    block_id: str
    page: int
    block_type: str
    text: str
    bbox: tuple[int, int, int, int]
    ocr_confidence: float
Output of ingestion is:

List[OCRBlock]

Step 2 — Hierarchical Structure

Using layout + OCR:

headings detected via:

layout type == title

vertical spacing

blocks assigned to nearest heading

tree built using NetworkX

Result:

Document
└── Sections
└── Subsections
└── Content blocks

Never chunk by page.
Continuity across pages is allowed.

Step 3 — Semantic Chunking

Using sentence-transformers MiniLM:

sliding semantic window

cosine similarity variance

split when topic drift exceeds threshold

Chunk schema:

@dataclass
class Chunk:
    chunk_id: str
    parent_id: str | None
    title: str
    text: str
    embedding: list[float]
    page_range: tuple[int, int]
    confidence: float
    versions: list
    llm_views: dict | None

Step 4 — Multi-Representation Memory

Each chunk is stored simultaneously as:

Raw text (SQLite)

Embedding (FAISS)

Structural node (NetworkX)

Metadata (page, bbox)

Version history

Auxiliary LLM JSON views

Deterministic memory (core):

OCR text

hierarchy

chunks

embeddings

LLM-derived memory (auxiliary):

summary

keywords

topics

predefined questions

LLM views are disposable and regeneratable.

They must NOT replace deterministic memory.

Step 5 — LLM JSON Augmentation (Auxiliary Layer)

A small local LLM (7B class via transformers) is used at ingestion time.

For each chunk, generate:

{
  "summary": "...",
  "keywords": ["..."],
  "topics": ["..."],
  "predefined_questions": ["..."]
}


Stored as:

chunk.llm_views = {...}


Purpose:

accelerate downstream tasks

provide weak supervision for RLM

improve routing and UI previews

Not ground truth.

Step 6 — RLM Controller (Recursive Refinement)

RLM is used as a controller, not as a generator.

It operates on document memory.

State

OCR confidence

semantic variance

hierarchy depth

chunk overlap

Actions

split_chunk

merge_chunks

reembed_chunk

relabel_block (future)

Loss (heuristic)

L =
OCR_uncertainty

semantic_variance

hierarchy_penalty

chunk_overlap

Loop

Parse → Store → Evaluate → Refine → Store

Runs at ingestion and optionally during usage.

This is not reinforcement learning.
It is recursive control + feedback.

Secondary RLM usage:

At query time, decompose user questions into sub-queries and answer iteratively (based on Recursive Language Model ideas).

Primary RLM usage:

Improve chunk quality and structure over time.

Downstream LMS Tasks (Out of Scope for UI)

The backend prepares data for:

hierarchical summaries

flashcard generation

quiz generation

chatbot QA

These consume:

chunks

hierarchy

vectors

LLM views

Folder Structure Contract

The generated project must follow:

project/
  main.py
  requirements.txt
  config.yaml

  ingestion/
    pdf_loader.py
    layout.py
    ocr.py
    pipeline.py

  chunking/
    hierarchy.py
    semantic.py

  memory/
    models.py
    store.py
    vector.py

  llm/
    local_llm.py
    json_views.py

  rlm/
    controller.py
    losses.py

  utils/
    logging.py
    ids.py

Libraries (CPU Safe)

Required:

PyMuPDF

PaddleOCR

layoutparser

sentence-transformers

faiss-cpu

networkx

transformers

numpy

opencv-python

pyyaml

Explicitly forbidden:

LangChain

agent frameworks

cloud APIs

Main Entry Point

main.py must:

Load config.yaml

Run ingestion on a PDF

Build hierarchy

Chunk semantically

Store chunks + vectors

Generate LLM JSON views

Run one RLM refinement pass

Print statistics:

pages processed

chunks created

average confidence

Research Positioning (IEEE)

Claimed contributions:

Layout-aware semantic chunking for LMS documents.

Multi-representation document memory.

Recursive controller for chunk refinement.

Reusable ingestion for multi-user educational workflows.

Avoid claiming:

“state of the art LLMs”

full reinforcement learning

autonomous agents

Coding Rules

Clean modular Python

Typed dataclasses

Logging

Deterministic behavior

CPU compatible

No monolithic scripts

No placeholders

This document is the single source of truth.
All generated code must strictly follow it.