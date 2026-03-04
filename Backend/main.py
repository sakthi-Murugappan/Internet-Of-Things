"""
FastAPI AI Backend Application Entry Point.
Initializes the application, configures middleware, and registers routers.
"""

import logging
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Import routers
from routers import upload, ask

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# Startup / Shutdown Events
# ============================================================================

def _initialize_services() -> bool:
    """
    Initialize required services on application startup.
    
    Initializes:
    - Vector store (FAISS index)
    - Embedding model validation
    - LLM model validation
    
    Returns:
        True if initialization successful, False otherwise
    """
    logger.info("Initializing services...")
    
    try:
        # Initialize vector store
        from service.vector_service import VectorStore
        from config import EMBEDDING_DIMENSION
        
        logger.info("Loading FAISS vector store...")
        vs = VectorStore(dimension=EMBEDDING_DIMENSION)
        logger.info(f"Vector store loaded. Current size: {vs.get_size()} vectors")
        
        # Test Ollama connection for embeddings
        from service.embedding_service import test_ollama_connection
        if not test_ollama_connection():
            logger.warning("Ollama embedding service not accessible. Upload will fail.")
        
        # Test Ollama model availability for LLM
        from service.llm_service import validate_ollama_model
        if not validate_ollama_model():
            logger.warning("Configured Ollama LLM model not found. Questions may fail.")
        
        logger.info("Services initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}", exc_info=True)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifespan events (startup and shutdown).
    
    Args:
        app: FastAPI application instance
    """
    # Startup
    logger.info("Starting FastAPI AI Backend...")
    services_ready = _initialize_services()
    
    if not services_ready:
        logger.error("Failed to initialize services. Some features may not work.")
    
    yield
    
    # Shutdown
    logger.info("Shutting down FastAPI AI Backend...")
    # Add cleanup logic here if needed


# ============================================================================
# Create FastAPI Application
# ============================================================================

app = FastAPI(
    title="Knowledge Synthesizer API",
    description="FastAPI AI RAG (Retrieval-Augmented Generation) Backend",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)


# ============================================================================
# Configure CORS
# ============================================================================

# CORS configuration
ALLOWED_ORIGINS = [
    "http://localhost:3000",      # Local React dev server
    "http://localhost:8000",      # Local API
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
]

# Allow all origins in development (change for production)
ALLOW_ALL_ORIGINS = True

if ALLOW_ALL_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.warning("CORS configured to allow all origins. Change this in production!")
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
    logger.info(f"CORS configured for origins: {ALLOWED_ORIGINS}")


# ============================================================================
# Register Routers
# ============================================================================

app.include_router(upload.router)
app.include_router(ask.router)

logger.info("Routers registered: /api/upload, /api/ask")


# ============================================================================
# Root Endpoints
# ============================================================================

@app.get(
    "/",
    tags=["info"],
    summary="API Information",
    description="Get information about the API"
)
async def root() -> dict:
    """
    Root endpoint providing API information.
    
    Returns:
        API metadata and available endpoints
    """
    return {
        "app": "Knowledge Synthesizer API",
        "version": "1.0.0",
        "description": "FastAPI AI RAG Backend for document analysis and question answering",
        "docs": "/docs",
        "endpoints": {
            "upload": {
                "method": "POST",
                "path": "/api/upload",
                "description": "Upload and process PDF documents"
            },
            "ask": {
                "method": "POST",
                "path": "/api/ask",
                "description": "Ask questions about uploaded documents"
            },
            "status": {
                "method": "GET",
                "path": "/api/upload/status",
                "description": "Check vector store status"
            },
            "health": {
                "method": "GET",
                "path": "/api/ask/health",
                "description": "Check if system is ready for questions"
            }
        }
    }


@app.get(
    "/health",
    tags=["health"],
    summary="Health Check",
    description="Check if the API is running and healthy"
)
async def health() -> dict:
    """
    Health check endpoint.
    
    Returns:
        Health status of the API
    """
    return {
        "status": "healthy",
        "message": "API is running",
        "version": "1.0.0"
    }


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Global exception handler for unhandled exceptions.
    
    Args:
        request: Request object
        exc: Exception that was raised
        
    Returns:
        JSON response with error details
    """
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred"
        }
    )


# ============================================================================
# Application Info
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting FastAPI AI Backend server...")
    logger.info("Available at: http://localhost:8000")
    logger.info("API Docs at: http://localhost:8000/docs")
    
    uvicorn.run(
        "Backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )