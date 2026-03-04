"""
Embedding Service for FastAPI backend.
Generates text embeddings using Ollama local API.
"""

import logging
import json
from typing import List
import requests
from requests.exceptions import RequestException, ConnectionError, Timeout

from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Ollama API configuration
OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
CONNECTION_TIMEOUT = 10  # seconds
READ_TIMEOUT = 30  # seconds


def generate_embedding(text: str) -> List[float]:
    """
    Generate embedding for input text using Ollama.
    
    Calls the local Ollama embedding API with the configured model.
    Handles network errors and timeouts gracefully.
    
    Args:
        text: Input text to embed
        
    Returns:
        List of floats representing the embedding vector.
        Returns empty list on error.
        
    Raises:
        ValueError: If text is empty or model is not configured
    """
    if not text or not isinstance(text, str):
        logger.warning("Invalid text input for embedding")
        return []
    
    text = text.strip()
    if not text:
        logger.warning("Empty text provided for embedding")
        return []
    
    if not EMBEDDING_MODEL:
        logger.error("EMBEDDING_MODEL not configured in config")
        return []
    
    try:
        logger.debug(f"Generating embedding for text: {text[:100]}...")
        
        embedding = _call_ollama_api(text)
        
        if embedding:
            logger.debug(f"Successfully generated embedding ({len(embedding)} dimensions)")
        else:
            logger.warning("Empty embedding returned from Ollama")
        
        return embedding
        
    except ConnectionError:
        logger.error(
            f"Failed to connect to Ollama at {OLLAMA_API_URL}. "
            "Ensure Ollama is running: ollama serve"
        )
        return []
    
    except Timeout:
        logger.error(f"Ollama embedding request timed out after {READ_TIMEOUT}s")
        return []
    
    except Exception as e:
        logger.error(f"Error generating embedding: {e}", exc_info=True)
        return []


def _call_ollama_api(text: str) -> List[float]:
    """
    Call Ollama embedding API and return embedding vector.
    
    Args:
        text: Text to embed
        
    Returns:
        Embedding vector as list of floats
        
    Raises:
        RequestException: If API call fails
    """
    payload = {
        "model": EMBEDDING_MODEL,
        "prompt": text
    }
    
    try:
        logger.debug(f"Calling Ollama API with model: {EMBEDDING_MODEL}")
        
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=(CONNECTION_TIMEOUT, READ_TIMEOUT)
        )
        
        response.raise_for_status()
        
        # Parse response
        result = response.json()
        
        if "embedding" not in result:
            logger.error(f"Unexpected Ollama response format: {result}")
            return []
        
        embedding = result["embedding"]
        
        if not isinstance(embedding, list) or not embedding:
            logger.error(f"Invalid embedding format from Ollama: {type(embedding)}")
            return []
        
        return embedding
        
    except RequestException as e:
        logger.error(f"Ollama API request failed: {e}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Ollama response: {e}")
        return []
    except KeyError as e:
        logger.error(f"Missing expected field in Ollama response: {e}")
        return []


def test_ollama_connection() -> bool:
    """
    Test if Ollama is running and accessible.
    
    Returns:
        True if Ollama is running, False otherwise
    """
    try:
        # Try a simple health check endpoint
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=(CONNECTION_TIMEOUT, READ_TIMEOUT)
        )
        response.raise_for_status()
        
        logger.info("Successfully connected to Ollama")
        return True
        
    except Exception as e:
        logger.error(f"Ollama connection test failed: {e}")
        return False


async def batch_generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for multiple texts.
    
    Args:
        texts: List of text strings to embed
        
    Returns:
        List of embedding vectors (same order as input)
        Empty vectors returned for failed items.
    """
    if not isinstance(texts, list):
        logger.warning("Input must be a list of strings")
        return []
    
    embeddings = []
    for text in texts:
        embedding = generate_embedding(text)
        embeddings.append(embedding)
    
    logger.debug(f"Generated {len(embeddings)} embeddings from {len(texts)} texts")
    return embeddings
