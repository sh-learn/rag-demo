"""
Vector retrieval module.
Uses ChromaDB as the vector database for document storage and similarity search.
"""

import chromadb

from .config import COLLECTION_NAME, DEFAULT_TOP_K
from .embeddings import DocumentEmbedder


class VectorRetriever:
    """Manages document storage and retrieval using ChromaDB."""

    def __init__(self, embedder: DocumentEmbedder, collection_name: str = COLLECTION_NAME):
        """
        Initialize the retriever with an embedder and ChromaDB collection.

        Args:
            embedder: DocumentEmbedder instance for vectorizing documents and queries.
            collection_name: Name of the ChromaDB collection.
        """
        self.embedder = embedder
        self.client = chromadb.Client()  # In-memory client
        self.collection = self.client.create_collection(collection_name)

    def add_documents(self, documents: list[str]) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of document strings to store.
        """
        embeddings = self.embedder.encode(documents)

        self.collection.add(
            documents=documents,
            embeddings=embeddings.tolist(),
            ids=[f"doc_{i}" for i in range(len(documents))],
        )
        print(f"Added {len(documents)} documents to vector database ✅")
        print(f"Embedding dimension: {embeddings.shape[1]}")

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[str]:
        """
        Retrieve the most relevant documents for a given query.

        Args:
            query: The user's question or search query.
            top_k: Number of top results to return.

        Returns:
            List of the most relevant document strings.
        """
        query_embedding = self.embedder.encode_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        return results["documents"][0]
