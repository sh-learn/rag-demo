"""
RAG (Retrieval-Augmented Generation) Demo
==========================================
A complete RAG pipeline demonstrating:
1. Document vectorization using Sentence Transformers
2. Vector storage and retrieval using ChromaDB
3. Answer generation using Anthropic Claude

Usage:
    python main.py
"""

from src.embeddings import DocumentEmbedder
from src.retriever import VectorRetriever
from src.generator import RAGGenerator

# ============================================================
# Sample knowledge base documents (replace with your own data)
# ============================================================
SAMPLE_DOCUMENTS = [
    "Q3财报显示公司净利润为2.3亿元，同比增长15%",
    "公司主要产品包括云计算服务和AI解决方案",
    "CEO张三于2020年创立公司，总部位于北京",
    "Q3营收为8.5亿元，其中云服务占比60%",
    "公司员工总数为3000人，研发团队占40%",
    "2024年计划在上海和深圳开设新办公室",
    "公司使用的主要技术栈包括Python、PyTorch和Kubernetes",
]

# ============================================================
# Demo questions (includes one question with no matching docs)
# ============================================================
DEMO_QUESTIONS = [
    "Q3的净利润是多少？",
    "公司有多少员工？",
    "公司的股价是多少？",  # This question has no answer in the knowledge base
]


def main():
    """Run the complete RAG pipeline demo."""

    print("=" * 60)
    print("RAG (Retrieval-Augmented Generation) Demo")
    print("=" * 60)

    # Step 1: Initialize the embedding model
    print("\n📌 Step 1: Loading embedding model...")
    embedder = DocumentEmbedder()

    # Step 2: Store documents in vector database
    print("\n📌 Step 2: Indexing documents into vector database...")
    retriever = VectorRetriever(embedder)
    retriever.add_documents(SAMPLE_DOCUMENTS)

    # Step 3: Initialize the LLM generator
    print("\n📌 Step 3: Initializing LLM generator...")
    generator = RAGGenerator()

    # Step 4: Run RAG queries
    print("\n📌 Step 4: Running RAG queries...")
    print("-" * 60)

    for question in DEMO_QUESTIONS:
        print(f"\n❓ Question: {question}")

        # Retrieve relevant documents
        retrieved_docs = retriever.retrieve(question, top_k=3)
        print(f"📄 Retrieved {len(retrieved_docs)} documents:")
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"   [{i}] {doc}")

        # Generate answer
        answer = generator.generate(question, retrieved_docs)
        print(f"💡 Answer: {answer}")
        print("-" * 60)


if __name__ == "__main__":
    main()
