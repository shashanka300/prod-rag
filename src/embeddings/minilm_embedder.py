"""
all-MiniLM-L6-v2 embedding service for generating vector embeddings.
Lightweight model: 384 dimensions, only 22MB, perfect for memory-constrained environments.
"""

from typing import List, Union
import torch
from sentence_transformers import SentenceTransformer
from src.monitoring.langfuse_client import trace_function
import time


class MiniLMEmbedder:
    """Embedding service using sentence-transformers/all-MiniLM-L6-v2 model"""
    
    def __init__(self):
        """Initialize all-MiniLM-L6-v2 model"""
        self.model_name = 'sentence-transformers/all-MiniLM-L6-v2'
        self.embedding_dim = 384  # Fixed dimension for this model
        self.batch_size = 32  # Can handle larger batches due to small size
        
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load model (very lightweight - only 22MB!)
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        print(f"✓ MiniLM embedder initialized (dim={self.embedding_dim}, device={self.device})")
    
    @trace_function(name="embed_documents")
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of documents
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        start_time = time.time()
        
        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        elapsed = time.time() - start_time
        print(f"  Generated {len(embeddings)} embeddings in {elapsed:.2f}s")
        
        # Convert to list of lists
        return [emb.tolist() for emb in embeddings]
    
    @trace_function(name="embed_query")
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query
        
        Args:
            text: Query text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        embedding = self.model.encode(
            text,
            convert_to_numpy=True
        )
        
        return embedding.tolist()
    
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim


# Global instance
_embedder = None

def get_embedder() -> MiniLMEmbedder:
    """Get or create global embedder instance"""
    global _embedder
    if _embedder is None:
        _embedder = MiniLMEmbedder()
    return _embedder

# Made with Bob
