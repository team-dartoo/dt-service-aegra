"""LLM provider adapter for Aegra chat models.

This module centralizes provider-specific model construction behind a single
``create_model()`` factory.  Model references use ``provider:model`` format and
currently support Ollama and OpenAI.  References without a provider default to
Ollama so local model usage remains the primary path while OpenAI stays
available for backward compatibility.
"""

from __future__ import annotations

import logging
from importlib import import_module

from langchain_core.language_models.chat_models import BaseChatModel

# Provider classes are resolved at module load time so tests can patch this
# adapter boundary directly and fail fast if optional provider packages drift.
ChatOllama = import_module("langchain_ollama").ChatOllama
ChatOpenAI = import_module("langchain_openai").ChatOpenAI

from react_agent.context import Context

logger = logging.getLogger(__name__)


def _split_model_ref(model_ref: str) -> tuple[str, str]:
    """Split a ``provider:model`` reference into provider and model name."""
    if ":" not in model_ref:
        return "ollama", model_ref

    provider, model_name = model_ref.split(":", 1)
    return provider, model_name


def _create_ollama_model(model_name: str, context: Context) -> BaseChatModel:
    """Create an Ollama chat model with reasoning disabled."""
    logger.info("Creating Ollama chat model: %s", model_name)
    return ChatOllama(
        model=model_name,
        base_url=context.ollama_base_url,
        temperature=0.0,
        reasoning=False,
    )


def _create_openai_model(model_name: str, context: Context) -> BaseChatModel:
    """Create an OpenAI-compatible chat model."""
    logger.info("Creating OpenAI chat model: %s", model_name)
    kwargs = {
        "model": model_name,
        "temperature": 0.0,
    }

    if context.openai_api_key:
        kwargs["api_key"] = context.openai_api_key
    if context.openai_base_url:
        kwargs["base_url"] = context.openai_base_url

    return ChatOpenAI(**kwargs)


def create_model(context: Context) -> BaseChatModel:
    """Create a chat model for the provider configured in ``context``."""
    provider, model_name = _split_model_ref(context.model)
    provider = provider.lower()

    if provider == "ollama":
        return _create_ollama_model(model_name, context)
    if provider == "openai":
        return _create_openai_model(model_name, context)

    raise ValueError(f"Unsupported LLM provider: {provider}")
