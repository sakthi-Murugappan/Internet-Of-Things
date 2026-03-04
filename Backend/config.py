"""
Configuration module for FastAPI AI Backend.
Central place for all constants and environment configs.
"""

import os
from pathlib import Path

# =============================================================================
# Storage Configuration
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_FOLDER = BASE_DIR / "uploads"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = STORAGE_DIR / "faiss_index.bin"
CHUNKS_PATH = STORAGE_DIR / "chunks.pkl"

# =============================================================================
# Model Configuration
# =============================================================================

# Ollama API
OLLAMA_BASE_URL = "http://localhost:11434"

# LLM model for generation
LLM_MODEL = "phi3:latest"

# Embedding model
EMBEDDING_MODEL = "nomic-embed-text:latest"

# Embedding dimension
EMBEDDING_DIMENSION = 768

# =============================================================================
# Application Settings
# =============================================================================

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

APP_NAME = "Knowledge Synthesizer API"
APP_VERSION = "1.0.0"