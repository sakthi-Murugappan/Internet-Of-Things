"""
Ask Router for FastAPI AI RAG Backend.
Handles question answering using retrieved context from the vector store.
"""

import logging
from typing import List, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from service.embedding_service import generate_embedding
from service.vector_service import VectorStore
from service.llm_service import generate_answer
from config import EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(
    prefix="/api/ask",
    tags=["ask"],
    responses={400: {"description": "Bad request"}, 500: {"description": "Internal server error"}}
)

# Global vector store instance (should be shared with upload router)
vector_store: Optional[VectorStore] = None

# Constants
TOP_K_CHUNKS = 7  # Number of chunks to retrieve


# ============================================================================
# Request/Response Models
# ============================================================================

class AskRequest(BaseModel):
    """Request body for asking a question."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The question to answer"
    )


class ChunkInfo(BaseModel):
    """Information about retrieved chunk."""
    content: str
    relevance: Optional[float] = None


class AskResponse(BaseModel):
    """Response after answering a question."""
    question: str
    answer: str
    used_chunks: List[str]
    chunk_count: int
    message: str


# ============================================================================
# Helper Functions
# ============================================================================

def _get_vector_store() -> VectorStore:
    """
    Get or initialize the global vector store instance.
    
    Returns:
        VectorStore instance
        
    Raises:
        HTTPException: If vector store cannot be initialized
    """
    global vector_store
    
    if vector_store is None:
        logger.info("Initializing VectorStore with dimension: %d", EMBEDDING_DIMENSION)
        try:
            vector_store = VectorStore(dimension=EMBEDDING_DIMENSION)
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to initialize vector store"
            )
    
    return vector_store


def _retrieve_context(question: str, top_k: int = TOP_K_CHUNKS) -> tuple[List[str], bool]:
    """
    Retrieve relevant context chunks for a question.
    
    Process:
    1. Generate embedding for the question
    2. Search vector store for top_k similar chunks
    3. Combine chunks into context string
    
    Args:
        question: User's question
        top_k: Number of top chunks to retrieve
        
    Returns:
        Tuple of (context_string, has_results). 
        If no documents found, context is empty and has_results is False.
    """
    logger.debug(f"Retrieving context for question: {question[:100]}...")
    
    # Generate embedding for question
    try:
        question_embedding = generate_embedding(question)
        
        if not question_embedding:
            logger.error("Failed to generate embedding for question")
            return "", False
            
    except Exception as e:
        logger.error(f"Error generating question embedding: {e}")
        return "", False
    
    # Search vector store
    try:
        vs = _get_vector_store()
        
        # Check if vector store is empty
        if vs.get_size() == 0:
            logger.warning("Vector store is empty")
            return "", False
        
        # Retrieve top_k chunks
        chunks = vs.search(question_embedding, top_k=top_k)
        
        if not chunks:
            logger.warning("No chunks retrieved from vector store")
            return "", False
        
        logger.info(f"Retrieved {len(chunks)} chunks from vector store")
        
        # Build context by combining chunks
        context = "\n\n".join(chunks)
        return context, True
        
    except Exception as e:
        logger.error(f"Error retrieving context from vector store: {e}")
        return "", False


async def _process_question(request: AskRequest) -> AskResponse:
    """
    Process a question through the question-answering pipeline.
    
    Pipeline:
    1. Retrieve relevant context from vector store
    2. Generate answer using LLM with context
    3. Return answer with metadata
    
    Args:
        request: AskRequest with the question
        
    Returns:
        AskResponse with question, answer, and used chunks
        
    Raises:
        ValueError: If no documents found or processing fails
    """
    question = request.question.strip()
    logger.info(f"Processing question: {question}")
    
    # Retrieve context
    context, has_results = _retrieve_context(question, top_k=TOP_K_CHUNKS)
    
    if not has_results:
        logger.warning("No relevant documents found in vector store")
        raise ValueError(
            "No documents have been uploaded yet. "
            "Please upload a PDF file first using the /api/upload endpoint."
        )
    
    if not context:
        logger.error("Failed to retrieve context")
        raise ValueError("Failed to retrieve context from documents")
    
    # Get the chunks that were used
    vs = _get_vector_store()
    question_embedding = generate_embedding(question)
    used_chunks = vs.search(question_embedding, top_k=TOP_K_CHUNKS)
    
    # Generate answer
    logger.debug("Generating answer from context...")
    try:
        answer = generate_answer(context, question)
        
        if not answer:
            logger.error("LLM returned empty answer")
            raise ValueError("Failed to generate answer")
        
        logger.info(f"Successfully generated answer ({len(answer)} characters)")
        
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        raise ValueError("Failed to generate answer from context")
    
    return AskResponse(
        question=question,
        answer=answer,
        used_chunks=used_chunks,
        chunk_count=len(used_chunks),
        message=f"Answer generated using {len(used_chunks)} retrieved documents"
    )


# ============================================================================
# Endpoints
# ============================================================================

@router.post(
    "/",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question",
    description="Ask a question and get answers based on uploaded documents"
)
async def ask_question(request: AskRequest) -> AskResponse:
    """
    Ask a question and receive an answer based on uploaded documents.
    
    The RAG pipeline:
    1. Generates an embedding for the question
    2. Searches the vector store for top 3 most relevant chunks
    3. Combines the chunks into context
    4. Passes context and question to the LLM for answer generation
    5. Returns the answer along with the used chunks
    
    Args:
        request: AskRequest containing the question
        
    Returns:
        AskResponse with the question, generated answer, and used chunks
        
    Raises:
        HTTPException: If no documents uploaded or processing fails
    """
    if not request.question or not request.question.strip():
        logger.error("Empty question provided")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty"
        )
    
    try:
        response = await _process_question(request)
        return response
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.error(f"Unexpected error processing question: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process question. Please try again."
        )


@router.get(
    "/health",
    summary="Check ask endpoint health",
    description="Verify that the vector store is initialized and ready"
)
async def health_check() -> dict:
    """
    Health check for the ask endpoint.
    
    Returns:
        Dictionary with health status and vector store information
    """
    try:
        vs = _get_vector_store()
        vector_count = vs.get_size()
        
        has_documents = vector_count > 0
        
        return {
            "status": "ok",
            "vector_store_initialized": True,
            "vector_store_size": vector_count,
            "has_documents": has_documents,
            "ready_for_questions": has_documents,
            "message": (
                f"Vector store ready with {vector_count} vectors" 
                if has_documents 
                else "Vector store is empty. Upload documents first."
            )
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "error",
            "vector_store_initialized": False,
            "message": str(e)
        }

@router.post("/summarize")
async def summarize_document():
    """Generate a summary of the uploaded document."""
    vs = _get_vector_store()

    if vs.get_size() == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No document uploaded yet."
        )

    try:
        # Get all chunks for summary context
        chunks = vs.get_all_chunks()
        
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No content available to summarize."
            )

        # Use first 10 chunks for context
        context = "\n\n".join(chunks[:10])

        prompt = f"""Summarize the following document content clearly and concisely in 3-4 sentences:

Content:
{context}

Summary:"""

        from service.llm_service import generate_answer
        summary = generate_answer(context, "Summarize this:", temperature=0.7)

        if not summary:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate summary."
            )

        return {"summary": summary}

    except Exception as e:
        logger.error(f"Error summarizing document: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@router.post("/quiz")
async def generate_quiz():
    """Generate quiz questions from the uploaded document."""
    import json
    import re
    
    vs = _get_vector_store()

    if vs.get_size() == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No document uploaded yet."
        )

    try:
        # Get all chunks for quiz context
        chunks = vs.get_all_chunks()
        
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No content available to generate quiz."
            )

        # Use first 10 chunks for context
        context = "\n\n".join(chunks[:10])

        prompt = f"""You are an exam generator. From the following content, generate EXACTLY 3 multiple choice questions in JSON format.

Rules:
- Return ONLY valid JSON array.
- No explanations or extra text.
- Each question must have exactly 4 options.
- Include the correct answer as one of the options.

JSON Format:
[
  {{
    "question": "Question text?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "answer": "Option A"
  }}
]

Content:
{context}"""

        from service.llm_service import generate_answer
        raw_response = generate_answer(context, prompt)

        if not raw_response:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate quiz."
            )

        # Extract JSON from response
        match = re.search(r"\[.*\]", raw_response, re.DOTALL)

        if not match:
            logger.warning(f"No JSON found in response: {raw_response}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Model did not return valid JSON format."
            )

        try:
            questions = json.loads(match.group())
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Invalid JSON from model."
            )

        return {"questions": questions}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating quiz: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )