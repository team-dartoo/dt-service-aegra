"""Tests for the deterministic disclosure Q&A graph."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from react_agent.context import Context
from react_agent.graph import (
    answer_with_disclosure_context,
    graph,
    load_disclosure_context_if_missing,
)
from react_agent.prompts import (
    DISCLOSURE_CONTEXT_UNAVAILABLE_PROMPT,
    DISCLOSURE_GROUNDING_PROMPT,
    GENERIC_CHAT_PROMPT,
    format_disclosure_prompt,
)
from react_agent.state import DisclosureContext, State


# ---------------------------------------------------------------------------
# Graph structure tests
# ---------------------------------------------------------------------------


class TestGraphStructure:
    def test_graph_compiles(self):
        assert graph is not None

    def test_graph_has_no_tool_node(self):
        """Compiled graph must not contain a ToolNode."""
        node_names = set(graph.get_graph().nodes.keys())
        assert "tools" not in node_names
        assert "ToolNode" not in node_names

    def test_graph_has_deterministic_nodes(self):
        """Graph must contain exactly the two deterministic nodes."""
        node_names = set(graph.get_graph().nodes.keys())
        # LangGraph adds __start__ and __end__ internal nodes
        assert "load_disclosure_context_if_missing" in node_names
        assert "answer_with_disclosure_context" in node_names

    def test_graph_edges(self):
        """Graph edges: START -> load -> answer -> END."""
        g = graph.get_graph()
        edges = [(e.source, e.target) for e in g.edges]
        assert ("__start__", "load_disclosure_context_if_missing") in edges
        assert ("load_disclosure_context_if_missing", "answer_with_disclosure_context") in edges
        assert ("answer_with_disclosure_context", "__end__") in edges


# ---------------------------------------------------------------------------
# load_disclosure_context_if_missing node tests
# ---------------------------------------------------------------------------

SAMPLE_DISCLOSURE_CTX: DisclosureContext = {
    "_id": "abc123",
    "disclosure_id": "20250925800487",
    "company": "삼성전자",
    "reportName": "반기보고서",
    "summary": "매출 증가",
    "sentimentTag": "positive",
    "tags": ["반기보고서"],
    "textExcerpt": "삼성전자 반기보고서 본문 발췌...",
    "textExcerptMaxLength": 12000,
    "truncated": False,
    "originalDocumentUrl": "https://dart.fss.or.kr/example",
}


def _make_runtime(context: Context | None = None) -> MagicMock:
    """Create a mock Runtime with a Context."""
    runtime = MagicMock()
    runtime.context = context or Context()
    return runtime


class TestLoadDisclosureContext:
    @pytest.mark.asyncio
    async def test_skips_when_context_already_loaded(self):
        """If disclosure_context already exists, load node returns empty dict."""
        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
            "disclosure_context": SAMPLE_DISCLOSURE_CTX,
        }
        runtime = _make_runtime()
        result = await load_disclosure_context_if_missing(state, runtime)
        assert result == {}

    @pytest.mark.asyncio
    async def test_fetches_when_id_present_and_context_missing(self):
        """If disclosure_id exists but context is missing, fetch via client."""
        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        ctx = Context(
            disclosure_service_base_url="http://disclosure:8000",
            minio_endpoint="minio:9000",
            minio_access_key="minioadmin",
            minio_secret_key="minioadmin123",
            minio_bucket="dart-disclosures",
        )
        runtime = _make_runtime(ctx)

        with patch(
            "react_agent.graph.fetch_disclosure_context",
            new_callable=AsyncMock,
            return_value=SAMPLE_DISCLOSURE_CTX,
        ) as mock_fetch:
            result = await load_disclosure_context_if_missing(state, runtime)

        mock_fetch.assert_called_once()
        assert result["disclosure_context"]["company"] == "삼성전자"

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_disclosure_id(self):
        """No disclosure_id means nothing to fetch."""
        state: State = {"messages": []}
        runtime = _make_runtime()
        result = await load_disclosure_context_if_missing(state, runtime)
        assert result == {}

    @pytest.mark.asyncio
    async def test_returns_empty_on_config_error(self):
        """Config error (missing service base_url) results in safe empty return."""
        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        # Context with no disclosure_service_base_url → config error
        runtime = _make_runtime(Context())
        result = await load_disclosure_context_if_missing(state, runtime)
        assert result == {}

    @pytest.mark.asyncio
    async def test_returns_empty_on_fetch_error(self):
        """Fetch errors (not found, unavailable) result in safe empty return."""
        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        ctx = Context(
            disclosure_service_base_url="http://disclosure:8000",
        )
        runtime = _make_runtime(ctx)

        from react_agent.disclosure_context import DisclosureNotFoundError

        with patch(
            "react_agent.graph.fetch_disclosure_context",
            new_callable=AsyncMock,
            side_effect=DisclosureNotFoundError("not found"),
        ):
            result = await load_disclosure_context_if_missing(state, runtime)

        assert result == {}

    @pytest.mark.asyncio
    async def test_returns_empty_when_context_is_none(self):
        """fetch returns None (missing minioObjectName/MinIO failure) → empty return."""
        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        ctx = Context(
            disclosure_service_base_url="http://disclosure:8000",
        )
        runtime = _make_runtime(ctx)

        with patch(
            "react_agent.graph.fetch_disclosure_context",
            new_callable=AsyncMock,
            return_value=None,
        ):
            result = await load_disclosure_context_if_missing(state, runtime)

        assert result == {}

    @pytest.mark.asyncio
    async def test_env_fallback_when_runtime_context_lacks_disclosure_fields(
        self, monkeypatch
    ):
        """Runtime context with empty disclosure fields falls back to env vars."""
        monkeypatch.setenv("DISCLOSURE_SERVICE_BASE_URL", "http://disclosure:8000")
        monkeypatch.setenv("MINIO_ENDPOINT", "minio:9000")

        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        # Runtime context exists but has empty disclosure fields
        runtime_ctx = Context(
            system_prompt="Runtime prompt",
            model="ollama:custom",
        )
        runtime = _make_runtime(runtime_ctx)

        with patch(
            "react_agent.graph.fetch_disclosure_context",
            new_callable=AsyncMock,
            return_value=SAMPLE_DISCLOSURE_CTX,
        ) as mock_fetch:
            result = await load_disclosure_context_if_missing(state, runtime)

        mock_fetch.assert_called_once()
        called_ctx = mock_fetch.call_args[0][1]
        assert called_ctx.disclosure_service_base_url == "http://disclosure:8000"
        assert result["disclosure_context"]["company"] == "삼성전자"

    @pytest.mark.asyncio
    async def test_runtime_context_disclosure_fields_take_precedence(
        self, monkeypatch
    ):
        """Non-empty runtime disclosure fields are NOT overridden by env."""
        monkeypatch.setenv("DISCLOSURE_SERVICE_BASE_URL", "http://env-url")

        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        runtime_ctx = Context(
            disclosure_service_base_url="http://runtime-url",
        )
        runtime = _make_runtime(runtime_ctx)

        with patch(
            "react_agent.graph.fetch_disclosure_context",
            new_callable=AsyncMock,
            return_value=SAMPLE_DISCLOSURE_CTX,
        ) as mock_fetch:
            result = await load_disclosure_context_if_missing(state, runtime)

        called_ctx = mock_fetch.call_args[0][1]
        assert called_ctx.disclosure_service_base_url == "http://runtime-url"


# ---------------------------------------------------------------------------
# answer_with_disclosure_context node tests
# ---------------------------------------------------------------------------


class TestAnswerWithDisclosureContext:
    @pytest.mark.asyncio
    async def test_returns_exactly_one_ai_message(self):
        """Answer node must return exactly one AI message."""
        state: State = {
            "messages": [HumanMessage(content="요약해줘")],
            "disclosure_context": SAMPLE_DISCLOSURE_CTX,
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="삼성전자 반기보고서 요약입니다.")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            result = await answer_with_disclosure_context(state, runtime)

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], AIMessage)

    @pytest.mark.asyncio
    async def test_model_invoked_without_tools(self):
        """Model must be invoked via plain ainvoke, not bind_tools."""
        state: State = {
            "messages": [HumanMessage(content="요약해줘")],
            "disclosure_context": SAMPLE_DISCLOSURE_CTX,
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="요약입니다.")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            await answer_with_disclosure_context(state, runtime)

        # bind_tools should NOT have been called
        mock_model.bind_tools.assert_not_called()
        mock_model.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_uses_grounding_prompt_with_context(self):
        """When disclosure_context exists, prompt must include company, summary, etc."""
        state: State = {
            "messages": [HumanMessage(content="무슨 내용이야?")],
            "disclosure_context": SAMPLE_DISCLOSURE_CTX,
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="삼성전자 반기보고서입니다.")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            await answer_with_disclosure_context(state, runtime)

        call_args = mock_model.ainvoke.call_args[0][0]
        system_msg = call_args[0]
        assert "삼성전자" in system_msg.content
        assert "매출 증가" in system_msg.content
        assert "반기보고서" in system_msg.content

    @pytest.mark.asyncio
    async def test_uses_generic_prompt_without_disclosure_id(self):
        """When no disclosure_id and no disclosure_context, must use generic chat prompt."""
        state: State = {
            "messages": [HumanMessage(content="야")],
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="안녕하세요! 무엇을 도와드릴까요?")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            await answer_with_disclosure_context(state, runtime)

        call_args = mock_model.ainvoke.call_args[0][0]
        system_msg = call_args[0]
        # Must contain DARTOO identity, not context-unavailable wording
        assert "DARTOO" in system_msg.content
        assert "could not be loaded" not in system_msg.content
        assert "starter" not in system_msg.content.lower()
        assert "LangGraph" not in system_msg.content
        assert "Aegra" not in system_msg.content

    @pytest.mark.asyncio
    async def test_uses_context_unavailable_prompt_with_disclosure_id_but_no_ctx(self):
        """When disclosure_id exists but context failed to load, use context-unavailable fallback."""
        state: State = {
            "messages": [HumanMessage(content="이 공시에 대해 알려줘")],
            "disclosure_id": "20250925800487",
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="공시 정보를 현재 확인할 수 없습니다.")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            await answer_with_disclosure_context(state, runtime)

        call_args = mock_model.ainvoke.call_args[0][0]
        system_msg = call_args[0]
        assert "could not be loaded" in system_msg.content
        assert "DART" in system_msg.content
        # Must NOT use generic prompt wording
        assert "DARTOO" not in system_msg.content

    @pytest.mark.asyncio
    async def test_truncated_warning_in_prompt(self):
        """When truncated=True, prompt must include truncation warning."""
        truncated_ctx: DisclosureContext = {
            **SAMPLE_DISCLOSURE_CTX,
            "truncated": True,
            "textExcerptMaxLength": 12000,
        }
        state: State = {
            "messages": [HumanMessage(content="자세히 알려줘")],
            "disclosure_context": truncated_ctx,
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="일부 내용이 생략되었습니다.")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            await answer_with_disclosure_context(state, runtime)

        call_args = mock_model.ainvoke.call_args[0][0]
        system_msg = call_args[0]
        assert "truncated" in system_msg.content.lower() or "생략" in system_msg.content
        assert "12,000" in system_msg.content

    @pytest.mark.asyncio
    async def test_no_truncated_warning_when_not_truncated(self):
        """When truncated=False, no truncation warning in prompt."""
        state: State = {
            "messages": [HumanMessage(content="알려줘")],
            "disclosure_context": SAMPLE_DISCLOSURE_CTX,  # truncated=False
        }
        ctx = Context()
        runtime = _make_runtime(ctx)

        mock_model = AsyncMock()
        mock_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="요약입니다.")
        )

        with patch("react_agent.graph.get_model", return_value=mock_model):
            await answer_with_disclosure_context(state, runtime)

        call_args = mock_model.ainvoke.call_args[0][0]
        system_msg = call_args[0]
        assert "12,000" not in system_msg.content
        assert "생략" not in system_msg.content


# ---------------------------------------------------------------------------
# Prompt safety policy tests
# ---------------------------------------------------------------------------


class TestPromptSafetyPolicy:
    """Assert that prompt constants contain required safety phrases."""

    # -- Generic chat prompt --------------------------------------------------

    def test_generic_prompt_investment_advice_policy(self):
        prompt = GENERIC_CHAT_PROMPT
        assert "You are not an investment advisor." in prompt
        assert "Do not recommend buying, selling, or holding any stock." in prompt
        assert (
            "Do not predict stock prices, returns, target prices, or market reactions."
            in prompt
        )
        assert "호재/악재" in prompt
        assert "매수/매도/보유" in prompt

    # -- Disclosure-grounded prompt -------------------------------------------

    def test_disclosure_grounding_prompt_safety_phrases(self):
        prompt = format_disclosure_prompt(SAMPLE_DISCLOSURE_CTX)
        assert (
            "For disclosure-specific facts, use ONLY the information explicitly present "
            in prompt
        )
        assert "in the Summary and Excerpt" in prompt
        assert "Treat the Sentiment field as a rough reference only" in prompt
        assert "do not answer with a simple yes/no" in prompt
        assert "positive factors, negative factors, and unknown factors" in prompt
        assert "forward-looking statements" in prompt
        assert "호재/악재" in prompt
        assert "목표가" in prompt
        assert "주가 전망" in prompt

    # -- Context-unavailable prompt -------------------------------------------

    def test_context_unavailable_prompt_safety(self):
        prompt = DISCLOSURE_CONTEXT_UNAVAILABLE_PROMPT
        assert "Do NOT attempt to answer disclosure-specific questions without the context." in prompt
        assert "Do NOT fabricate, guess, or infer any details about the specific disclosure." in prompt
        assert "general questions about disclosure terminology" in prompt
        assert "financial concepts" in prompt
