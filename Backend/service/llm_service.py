"""
LLM Service for FastAPI backend.
Handles text generation using Ollama with RAG (Retrieval-Augmented Generation).
"""

import logging
import requests
from typing import Optional
from requests.exceptions import RequestException, ConnectionError, Timeout

from config import LLM_MODEL, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)

# Ollama API configuration
OLLAMA_API_URL = "http://localhost:11434/api/generate"
CONNECTION_TIMEOUT = 10  # seconds
READ_TIMEOUT = 60  # seconds for generation

# RAG Prompt Template
RAG_PROMPT_TEMPLATE = """You are a helpful assistant. Use the provided context to answer the question accurately and concisely.

Context:
{context}

Question:
{question}

Answer:"""


def generate_answer(context: str, question: str) -> str:
    """
    Generate an answer to a question using provided context via Ollama.
    
    Implements RAG (Retrieval-Augmented Generation) pattern:
    1. Constructs prompt with context and question
    2. Calls Ollama local LLM
    3. Returns generated answer
    
    Args:
        context: Retrieved context/documents to use for answering
        question: User's question
        
    Returns:
        Generated answer as string. Returns empty string on error.
        
    Raises:
        ValueError: If inputs are invalid
    """
    if not context or not isinstance(context, str):
        logger.warning("Invalid context provided")
        return ""
    
    if not question or not isinstance(question, str):
        logger.warning("Invalid question provided")
        return ""
    
    # Validate configuration
    if not LLM_MODEL:
        logger.error("LLM_MODEL not configured")
        return ""
    
    context = context.strip()
    question = question.strip()
    
    if not context:
        logger.warning("Empty context provided")
        return ""
    
    if not question:
        logger.warning("Empty question provided")
        return ""
    
    try:
        # Construct RAG prompt
        prompt = _construct_prompt(context, question)
        logger.debug(f"Generating answer for question: {question[:100]}...")
        
        # Call Ollama API
        answer = _call_ollama_generate(prompt)
        
        if answer:
            logger.debug(f"Successfully generated answer ({len(answer)} characters)")
        else:
            logger.warning("Empty answer returned from Ollama")
        
        return answer
        
    except ConnectionError:
        logger.error(
            f"Failed to connect to Ollama at {OLLAMA_API_URL}. "
            "Ensure Ollama is running: ollama serve"
        )
        return ""
    
    except Timeout:
        logger.error(f"Ollama generation request timed out after {READ_TIMEOUT}s")
        return ""
    
    except Exception as e:
        logger.error(f"Error generating answer: {e}", exc_info=True)
        return ""


def _construct_prompt(context: str, question: str) -> str:
    """
    Construct RAG prompt from context and question.
    
    Args:
        context: Retrieved context/documents
        question: User's question
        
    Returns:
        Formatted RAG prompt
    """
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    logger.debug(f"Constructed prompt ({len(prompt)} characters)")
    return prompt


def _call_ollama_generate(prompt: str) -> str:
    """
    Call Ollama generation API and return generated text.
    
    Args:
        prompt: Input prompt for the model
        
    Returns:
        Generated text as string
        
    Raises:
        RequestException: If API call fails
    """
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False  # Request full response, not streaming
    }
    
    try:
        logger.debug(f"Calling Ollama API with model: {LLM_MODEL}")
        
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=(CONNECTION_TIMEOUT, READ_TIMEOUT)
        )
        
        response.raise_for_status()
        
        # Parse response
        result = response.json()
        
        if "response" not in result:
            logger.error(f"Unexpected Ollama response format: {result}")
            return ""
        
        generated_text = result["response"]
        
        if not isinstance(generated_text, str):
            logger.error(f"Invalid response format from Ollama: {type(generated_text)}")
            return ""
        
        return generated_text.strip()
        
    except RequestException as e:
        logger.error(f"Ollama API request failed: {e}")
        raise
    except ValueError as e:
        logger.error(f"Failed to parse Ollama response: {e}")
        return ""
    except KeyError as e:
        logger.error(f"Missing expected field in Ollama response: {e}")
        return ""


def generate_answer_with_params(
    context: str,
    question: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40
) -> str:
    """
    Generate answer with advanced LLM parameters.
    
    Args:
        context: Retrieved context
        question: User's question
        temperature: Controls randomness (0.0-1.0). Lower = more deterministic
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        
    Returns:
        Generated answer as string
    """
    if not context or not question:
        return ""
    
    try:
        prompt = _construct_prompt(context, question)
        
        payload = {
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k
            }
        }
        
        logger.debug(
            f"Calling Ollama with params: temp={temperature}, "
            f"top_p={top_p}, top_k={top_k}"
        )
        
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=(CONNECTION_TIMEOUT, READ_TIMEOUT)
        )
        
        response.raise_for_status()
        result = response.json()
        
        return result.get("response", "").strip()
        
    except Exception as e:
        logger.error(f"Error in generate_answer_with_params: {e}")
        return ""


def validate_ollama_model() -> bool:
    """
    Validate if configured Ollama model is available.
    
    Returns:
        True if model is available, False otherwise
    """
    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=(CONNECTION_TIMEOUT, READ_TIMEOUT)
        )
        response.raise_for_status()
        
        models = response.json().get("models", [])
        model_names = [m.get("name", "") for m in models]
        
        if LLM_MODEL in model_names:
            logger.info(f"Model '{LLM_MODEL}' is available")
            return True
        else:
            logger.warning(
                f"Model '{LLM_MODEL}' not found. "
                f"Available models: {model_names}"
            )
            return False
            
    except Exception as e:
        logger.error(f"Failed to validate Ollama model: {e}")
        return False

def generate_response(prompt: str) -> str:
    """
    Generate response from configured Ollama LLM model.
    """
    import requests
    from config import OLLAMA_BASE_URL, LLM_MODEL

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    response.raise_for_status()
    return response.json().get("response", "")
