"""
Vector Store Service for RAG (Retrieval-Augmented Generation).
Handles FAISS index persistence and chunk management with error recovery.
"""

import faiss
import numpy as np
import os
import pickle
import logging
from typing import List
from pathlib import Path

from config import FAISS_INDEX_PATH, CHUNKS_PATH

# Configure logging
logger = logging.getLogger(__name__)


class VectorStore:
    """
    Production-ready vector store using FAISS for similarity search.
    
    Handles:
    - Persistent storage of FAISS index and text chunks
    - Safe loading with corruption recovery
    - Index-chunk consistency validation
    - Type validation for inputs
    """

    def __init__(self, dimension: int):
        """
        Initialize VectorStore with FAISS index.
        
        Args:
            dimension: Embedding vector dimension (e.g., 384 or 768)
            
        Safe initialization: creates new index if files are missing or corrupted.
        """
        self.dimension = dimension
        self.index_path = FAISS_INDEX_PATH
        self.chunks_path = CHUNKS_PATH
        self.chunks = []  # Initialize empty chunks
        
        # Create storage directory if needed
        storage_dir = Path(self.index_path).parent
        storage_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize with safe loading
        self._load_or_initialize()

    def _load_or_initialize(self) -> None:
        """
        Safely load existing index and chunks, or initialize new ones.
        Handles corruption, missing files, and index-chunk mismatch.
        """
        try:
            if self._files_exist():
                logger.info("Loading existing FAISS index and chunks...")
                self.index = faiss.read_index(str(self.index_path))
                self.chunks = self._load_chunks()
                
                # Validate consistency between index and chunks
                if self.index.ntotal != len(self.chunks):
                    logger.warning(
                        f"Index-chunk mismatch: index has {self.index.ntotal} vectors "
                        f"but {len(self.chunks)} chunks exist. Rebuilding..."
                    )
                    self._reinitialize()
                else:
                    logger.info(f"Successfully loaded index with {self.index.ntotal} vectors")
            else:
                logger.info("No existing index found. Creating new FAISS index...")
                self._reinitialize()
                
        except Exception as e:
            logger.error(f"Error loading index: {e}. Creating new index...")
            self._reinitialize()

    def _files_exist(self) -> bool:
        """Check if both index and chunk files exist."""
        return (
            os.path.exists(self.index_path) and 
            os.path.getsize(self.index_path) > 0 and
            os.path.exists(self.chunks_path) and 
            os.path.getsize(self.chunks_path) > 0
        )

    def _reinitialize(self) -> None:
        """Reinitialize with fresh index and empty chunks."""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.chunks = []
        logger.info("Reinitialized with fresh FAISS index")

    def _load_chunks(self) -> List[str]:
        """
        Safely load chunks from pickle file.
        
        Returns:
            List of text chunks, or empty list if loading fails.
        """
        try:
            with open(self.chunks_path, "rb") as f:
                chunks = pickle.load(f)
                if not isinstance(chunks, list):
                    logger.warning("Chunks file format invalid. Returning empty list.")
                    return []
                return chunks
        except Exception as e:
            logger.error(f"Error loading chunks: {e}")
            return []

    def add(self, embeddings: List[List[float]], chunks: List[str]) -> None:
        """
        Add embeddings and their corresponding text chunks to the store.
        
        Args:
            embeddings: List of embedding vectors (each should be float list)
            chunks: List of text chunks corresponding to embeddings
            
        Raises:
            ValueError: If embeddings and chunks have different lengths
            TypeError: If inputs are not list type
        """
        if not isinstance(embeddings, list) or not isinstance(chunks, list):
            raise TypeError("embeddings and chunks must be lists")
        
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Mismatch: {len(embeddings)} embeddings but {len(chunks)} chunks"
            )
        
        if len(embeddings) == 0:
            logger.warning("No embeddings provided to add()")
            return
        
        try:
            # Convert to numpy and ensure float32
            vectors = np.array(embeddings, dtype="float32")
            
            # Validate dimension
            if vectors.shape[1] != self.dimension:
                raise ValueError(
                    f"Embedding dimension {vectors.shape[1]} != "
                    f"expected {self.dimension}"
                )
            
            # Add to index
            self.index.add(vectors)
            self.chunks.extend(chunks)
            
            # Persist to disk
            self._save_to_disk()
            logger.info(f"Added {len(embeddings)} vectors. Total: {self.index.ntotal}")
            
        except Exception as e:
            logger.error(f"Error adding embeddings: {e}")
            raise

    def search(self, query_embedding: List[float], top_k: int = 7) -> List[str]:
        """
        Search for most similar chunks to the query embedding.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return (default: 3)
            
        Returns:
            List of most similar text chunks (up to top_k results)
            
        Raises:
            ValueError: If query embedding dimension is incorrect
        """
        if not isinstance(query_embedding, (list, np.ndarray)):
            raise TypeError("query_embedding must be a list or numpy array")
        
        if self.index.ntotal == 0:
            logger.warning("Index is empty. Returning empty results.")
            return []
        
        try:
            # Prepare query vector
            query_vector = np.array([query_embedding], dtype="float32")
            
            # Validate dimension
            if query_vector.shape[1] != self.dimension:
                raise ValueError(
                    f"Query embedding dimension {query_vector.shape[1]} != "
                    f"expected {self.dimension}"
                )
            
            # Search
            distances, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
            
            # Collect results with safety checks
            results = []
            for idx in indices[0]:
                if idx != -1 and idx < len(self.chunks):  # -1 indicates invalid
                    results.append(self.chunks[idx])
            
            logger.debug(f"Search returned {len(results)} results for top_k={top_k}")
            return results
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return []

    def get_all_chunks(self) -> List[str]:
        """
        Get all chunks stored in the vector store.
        
        Returns:
            List of all text chunks in memory
        """
        return self.chunks

    def _save_to_disk(self) -> None:
        """
        Persist index and chunks to disk.
        
        Raises:
            IOError: If save operation fails
        """
        try:
            faiss.write_index(self.index, str(self.index_path))
            with open(self.chunks_path, "wb") as f:
                pickle.dump(self.chunks, f)
            logger.debug("Index and chunks saved to disk")
        except Exception as e:
            logger.error(f"Error saving to disk: {e}")
            raise

    def get_size(self) -> int:
        """Get current number of vectors in the index."""
        return self.index.ntotal
