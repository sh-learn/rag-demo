"""
LLM generation module.
Uses Anthropic Claude to generate answers based on retrieved context.
"""

import anthropic

from .config import get_anthropic_api_key, get_anthropic_base_url, get_model_name

SYSTEM_PROMPT = """你是一个公司知识库助手。请根据以下参考文档回答用户问题。
如果文档中没有相关信息，请直接说"文档中没有相关信息"，不要编造。"""


class RAGGenerator:
    """Generates answers using LLM with retrieved context (RAG pattern)."""

    def __init__(self):
        """Initialize the Anthropic client using environment variable configuration."""
        self.client = anthropic.Anthropic(
            base_url=get_anthropic_base_url(),
            api_key=get_anthropic_api_key(),
        )
        self.model = get_model_name()

    def generate(self, query: str, context_docs: list[str], max_tokens: int = 500) -> str:
        """
        Generate an answer based on the query and retrieved context documents.

        Args:
            query: The user's question.
            context_docs: List of relevant documents retrieved from the vector database.
            max_tokens: Maximum number of tokens in the response.

        Returns:
            The generated answer string.
        """
        context = "\n".join([f"- {doc}" for doc in context_docs])

        prompt = f"""参考文档：
{context}

用户问题：{query}

请基于以上文档回答："""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
