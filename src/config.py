"""
Configuration management module.
Loads sensitive configuration from environment variables to avoid hardcoding secrets.
"""

import os
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()


def get_anthropic_api_key() -> str:
    """Get the Anthropic API key from environment variables."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "ANTHROPIC_API_KEY is not set. "
            "Please copy .env.example to .env and fill in your API key:\n"
            "  cp .env.example .env"
        )
    return api_key


def get_anthropic_base_url() -> str:
    """Get the Anthropic API base URL from environment variables."""
    return os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")


def get_model_name() -> str:
    """Get the model name from environment variables."""
    return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")


# Embedding model configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "company_kb"
DEFAULT_TOP_K = 3
