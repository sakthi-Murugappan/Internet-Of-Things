"""
PDF Processing Service for FastAPI backend.
Handles text extraction from PDF files with error handling.
"""

import logging
import io
from typing import Optional
from fastapi import UploadFile

try:
    import pdfplumber
    PDF_LIBRARY = "pdfplumber"
except ImportError:
    try:
        import PyPDF2
        PDF_LIBRARY = "PyPDF2"
    except ImportError:
        PDF_LIBRARY = None
        
logger = logging.getLogger(__name__)


async def extract_text_from_pdf(file: UploadFile) -> str:
    """
    Extract text content from an uploaded PDF file.
    
    Supports pdfplumber (preferred) or PyPDF2 for text extraction.
    Handles errors gracefully and returns empty string on failure.
    
    Args:
        file: FastAPI UploadFile object containing PDF data
        
    Returns:
        Extracted text as a string. Returns empty string if extraction fails.
        
    Raises:
        ValueError: If PDF library is not available
    """
    if PDF_LIBRARY is None:
        raise ValueError(
            "No PDF library available. Install pdfplumber or PyPDF2: "
            "pip install pdfplumber or pip install PyPDF2"
        )
    
    if not file.filename:
        logger.warning("Missing filename in upload")
        return ""
    
    if not file.filename.lower().endswith(".pdf"):
        logger.warning(f"File is not a PDF: {file.filename}")
        return ""
    
    try:
        # Read file content into memory
        content = await file.read()
        
        if not content:
            logger.warning("Uploaded file is empty")
            return ""
        
        logger.debug(f"Processing PDF: {file.filename} ({len(content)} bytes)")
        
        # Extract using appropriate library
        if PDF_LIBRARY == "pdfplumber":
            text = _extract_with_pdfplumber(content, file.filename)
        else:  # PyPDF2
            text = _extract_with_pypdf2(content, file.filename)
        
        if text.strip():
            logger.info(f"Successfully extracted {len(text)} characters from {file.filename}")
        else:
            logger.warning(f"Extracted text is empty for {file.filename}")
        
        return text
        
    except Exception as e:
        logger.error(f"Error extracting text from {file.filename}: {e}", exc_info=True)
        return ""


def _extract_with_pdfplumber(content: bytes, filename: str) -> str:
    """
    Extract text using pdfplumber library.
    
    Args:
        content: PDF file content as bytes
        filename: Original filename for logging
        
    Returns:
        Extracted text as string
        
    Raises:
        Exception: If PDF parsing fails
    """
    try:
        text_parts = []
        
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            total_pages = len(pdf.pages)
            logger.debug(f"{filename}: Found {total_pages} pages")
            
            for page_num, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
                else:
                    logger.debug(f"{filename}: Page {page_num} has no extractable text")
        
        return "\n".join(text_parts)
        
    except Exception as e:
        logger.error(f"pdfplumber extraction failed for {filename}: {e}")
        raise


def _extract_with_pypdf2(content: bytes, filename: str) -> str:
    """
    Extract text using PyPDF2 library.
    
    Args:
        content: PDF file content as bytes
        filename: Original filename for logging
        
    Returns:
        Extracted text as string
        
    Raises:
        Exception: If PDF parsing fails
    """
    try:
        text_parts = []
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        
        total_pages = len(pdf_reader.pages)
        logger.debug(f"{filename}: Found {total_pages} pages")
        
        for page_num, page in enumerate(pdf_reader.pages, 1):
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
                else:
                    logger.debug(f"{filename}: Page {page_num} has no extractable text")
            except Exception as e:
                logger.warning(f"{filename}: Error extracting page {page_num}: {e}")
                continue
        
        return "\n".join(text_parts)
        
    except Exception as e:
        logger.error(f"PyPDF2 extraction failed for {filename}: {e}")
        raise


def validate_pdf(file: UploadFile) -> Optional[str]:
    """
    Validate if uploaded file is a valid PDF.
    
    Args:
        file: FastAPI UploadFile object
        
    Returns:
        Error message if invalid, None if valid
    """
    if not file.filename:
        return "Missing filename"
    
    if not file.filename.lower().endswith(".pdf"):
        return f"File must be PDF format, got: {file.filename}"
    
    if not file.content_type or "pdf" not in file.content_type.lower():
        return f"Invalid content type: {file.content_type}"
    
    return None
