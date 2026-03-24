"""
Document embedding module.
Uses Sentence Transformers to convert text documents into vector representations.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL


class DocumentEmbedder:
    """Handles document vectorization using Sentence Transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """
        Initialize the embedder with a pre-trained model.

        Args:
            model_name: Name of the Sentence Transformer model to use.
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts into vector embeddings.

        Args:
            texts: List of text strings to encode.

        Returns:
            NumPy array of shape (num_texts, embedding_dim).
        """
        return self.model.encode(texts)

    def encode_query(self, query: str) -> list[float]:
        """
        Encode a single query string into a vector.

        Args:
            query: Query text to encode.

        Returns:
            List of floats representing the query embedding.
        """
        return self.model.encode([query])[0].tolist()
