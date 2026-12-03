# Enterprise Document Intelligence & AI Research Agent

An AI-powered research assistant for business documents. Upload, search, compare, extract information, and generate reports with page-level citations.

**Project status:** Phase 2 — Environment and project structure.

## Core capabilities

- Search and understand business documents using RAG.
- Extract structured information from PDFs, contracts, and invoices.
- Compare multiple documents.
- Generate evidence-based answers with page-level citations.
- Support local Ollama models and cloud LLM providers such as Groq.

## Technology roadmap

- Backend: Python, FastAPI, Pydantic
- Document processing: PyMuPDF, pdfplumber
- RAG: embeddings, Qdrant, hybrid retrieval
- Agents: LangGraph
- Database: PostgreSQL
- Frontend: React, TypeScript
- LLMs: Ollama and Groq

## Setup — Windows PowerShell

### 1. Create and activate the virtual environment

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1

### 2. Install dependencies

    python -m pip install -r backend\requirements.txt

### 3. Configure environment variables

    Copy-Item .env.example .env

Add your configuration to `.env` when required. Never commit this file.

### 4. Verify the environment

    python scripts\verify_env.py

## Dataset

The project will use the CUAD contract dataset by The Atticus Project.

Dataset: https://www.atticusprojectai.org/cuad/

Dataset license: CC BY 4.0. Include appropriate attribution when using or redistributing the dataset.

## Development approach

The project is developed phase by phase. Each phase is tested before moving to the next.
