"""Tests for the model adapter factory."""

from unittest.mock import MagicMock, patch

from react_agent.context import Context
from react_agent.model_adapter import _split_model_ref, create_model


class TestSplitModelRef:
    def test_splits_provider_and_model(self):
        provider, model = _split_model_ref("ollama:supergemma4-26b")
        assert provider == "ollama"
        assert model == "supergemma4-26b"

    def test_defaults_to_ollama_without_prefix(self):
        provider, model = _split_model_ref("supergemma4-26b")
        assert provider == "ollama"
        assert model == "supergemma4-26b"

    def test_splits_openai_provider(self):
        provider, model = _split_model_ref("openai:gpt-4o")
        assert provider == "openai"
        assert model == "gpt-4o"


class TestCreateModel:
    @patch("react_agent.model_adapter.ChatOllama")
    def test_creates_ollama_with_reasoning_false(self, mock_chat_ollama):
        mock_instance = MagicMock()
        mock_chat_ollama.return_value = mock_instance

        context = Context(
            model="ollama:supergemma4-26b",
            ollama_base_url="http://test:11434",
        )
        result = create_model(context)

        mock_chat_ollama.assert_called_once_with(
            model="supergemma4-26b",
            base_url="http://test:11434",
            temperature=0.0,
            reasoning=False,
        )
        assert result == mock_instance

    @patch("react_agent.model_adapter.ChatOpenAI")
    def test_creates_openai_model(self, mock_chat_openai):
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance

        context = Context(
            model="openai:gpt-4o",
            openai_api_key="test-key",
        )
        result = create_model(context)

        mock_chat_openai.assert_called_once()
        call_kwargs = mock_chat_openai.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["api_key"] == "test-key"
        assert result == mock_instance

    def test_raises_for_unsupported_provider(self):
        context = Context(model="unsupported:model-x")
        try:
            create_model(context)
        except ValueError as exc:
            assert "Unsupported LLM provider" in str(exc)
        else:
            raise AssertionError("Expected ValueError for unsupported provider")
