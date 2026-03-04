"""
Upload Router for FastAPI AI RAG Backend.
Handles PDF file uploads, text extraction, chunking, and embedding storage.
"""

import logging
from typing import Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel

from service.pdf_service import extract_text_from_pdf, validate_pdf
from utils.text_utils import chunk_text
from service.embedding_service import batch_generate_embeddings
from service.vector_service import VectorStore
from config import EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(
    prefix="/api/upload",
    tags=["upload"],
    responses={400: {"description": "Bad request"}, 500: {"description": "Internal server error"}}
)

# Global vector store instance (initialized lazily)
vector_store: Optional[VectorStore] = None

# Constants
MAX_FILE_SIZE_MB = 50  # Maximum PDF file size
CHUNK_SIZE = 512  # Characters per chunk
CHUNK_OVERLAP = 100  # Overlap between chunks


# ============================================================================
# Response Models
# ============================================================================

class UploadResponse(BaseModel):
    """Response after successful file upload and processing."""
    filename: str
    total_chunks: int
    total_characters: int
    vector_store_size: int
    message: str


# ============================================================================
# Helper Functions
# ============================================================================

def _get_vector_store() -> VectorStore:
    """
    Get or initialize the global vector store instance.
    
    Returns:
        VectorStore instance
    """
    global vector_store
    
    if vector_store is None:
        logger.info("Initializing VectorStore with dimension: %d", EMBEDDING_DIMENSION)
        vector_store = VectorStore(dimension=EMBEDDING_DIMENSION)
    
    return vector_store


async def _process_pdf_upload(file: UploadFile) -> UploadResponse:
    """
    Process uploaded PDF file through the complete RAG pipeline.
    
    Pipeline:
    1. Validate PDF format
    2. Extract text from PDF
    3. Chunk text into overlapping segments
    4. Generate embeddings for chunks
    5. Store in FAISS vector store
    
    Args:
        file: Uploaded PDF file
        
    Returns:
        UploadResponse with processing results
        
    Raises:
        ValueError: If any step in the pipeline fails
    """
    filename = file.filename
    logger.info(f"Processing file: {filename}")
    
    # Step 1: Validate PDF
    validation_error = validate_pdf(file)
    if validation_error:
        logger.error(f"PDF validation failed: {validation_error}")
        raise ValueError(validation_error)
    
    # Step 2: Extract text from PDF
    logger.debug(f"Extracting text from {filename}...")
    text = await extract_text_from_pdf(file)
    
    if not text:
        logger.error(f"Failed to extract text from {filename}")
        raise ValueError("Unable to extract text from PDF")
    
    total_characters = len(text)
    logger.info(f"Extracted {total_characters} characters from {filename}")
    
    # Step 3: Chunk text
    logger.debug(f"Chunking text with size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}...")
    chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    
    if not chunks:
        logger.error("Text chunking resulted in empty chunks")
        raise ValueError("Unable to chunk text from PDF")
    
    logger.info(f"Created {len(chunks)} chunks from {filename}")
    
    # Step 4: Generate embeddings
    logger.debug(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = await batch_generate_embeddings(chunks)
    
    # Filter out empty embeddings
    valid_pairs = [
        (emb, chunk) for emb, chunk in zip(embeddings, chunks)
        if emb and len(emb) > 0
    ]
    
    if not valid_pairs:
        logger.error("No valid embeddings generated")
        raise ValueError("Failed to generate embeddings for chunks")
    
    valid_embeddings = [pair[0] for pair in valid_pairs]
    valid_chunks = [pair[1] for pair in valid_pairs]
    
    logger.info(f"Generated {len(valid_embeddings)} valid embeddings")
    
    # Step 5: Store in vector store
    logger.debug("Storing embeddings in FAISS vector store...")
    vs = _get_vector_store()
    vs.add(valid_embeddings, valid_chunks)
    
    vector_store_size = vs.get_size()
    logger.info(
        f"Successfully processed {filename}: "
        f"{len(valid_embeddings)} chunks stored. "
        f"Total vectors: {vector_store_size}"
    )
    
    return UploadResponse(
        filename=filename,
        total_chunks=len(valid_chunks),
        total_characters=total_characters,
        vector_store_size=vector_store_size,
        message=f"Successfully processed {filename} with {len(valid_chunks)} chunks"
    )


# ============================================================================
# Endpoints
# ============================================================================

@router.post(
    "/",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and process PDF file",
    description="Upload a PDF file for text extraction, chunking, and vector storage"
)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    """
    Upload a PDF file and process it through the RAG pipeline.
    
    The pipeline:
    1. Validates the PDF format
    2. Extracts text content
    3. Chunks text into overlapping segments
    4. Generates embeddings using Ollama
    5. Stores vectors in FAISS index
    
    Args:
        file: PDF file to upload
        
    Returns:
        UploadResponse with metadata about the processed file
        
    Raises:
        HTTPException: If validation or processing fails
    """
    if not file:
        logger.error("No file provided in upload request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file provided"
        )
    
    try:
        response = await _process_pdf_upload(file)
        return response
        
    except ValueError as e:
        logger.error(f"Validation error during upload: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.error(f"Unexpected error processing file {file.filename}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process file. Please try again."
        )
    
    finally:
        # Clean up: close file
        await file.close()


@router.get(
    "/status",
    summary="Get vector store status",
    description="Check the current size of the vector store"
)
async def get_status() -> dict:
    """
    Get current status of the vector store.
    
    Returns:
        Dictionary with vector store statistics
    """
    try:
        vs = _get_vector_store()
        return {
            "status": "ok",
            "vector_store_size": vs.get_size(),
            "message": f"Vector store contains {vs.get_size()} vectors"
        }
    except Exception as e:
        logger.error(f"Error getting status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get vector store status"
        )
