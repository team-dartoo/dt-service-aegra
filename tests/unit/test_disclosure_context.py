"""Tests for disclosure state schema, context assembly, and env parsing."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from react_agent.context import Context
from react_agent.disclosure_context import (
    DisclosureContextConfigError,
    DisclosureContextUnavailableError,
    DisclosureNotFoundError,
    _extract_company_name,
    _extract_sentiment_tag,
    _extract_summary_text,
    fetch_disclosure_context,
)
from react_agent.state import DisclosureContext, InputState, State


# ---------------------------------------------------------------------------
# State schema tests
# ---------------------------------------------------------------------------


class TestStateSchema:
    def test_input_state_accepts_messages_only(self):
        """InputState with only messages (backward compatible)."""
        state: InputState = {"messages": []}
        assert state["messages"] == []
        assert "disclosure_id" not in state

    def test_input_state_accepts_disclosure_id(self):
        """InputState accepts optional disclosure_id."""
        state: InputState = {
            "messages": [],
            "disclosure_id": "20250925800487",
        }
        assert state["disclosure_id"] == "20250925800487"

    def test_state_accepts_disclosure_context(self):
        """State accepts optional disclosure_context."""
        ctx: DisclosureContext = {
            "_id": "abc123",
            "company": "삼성전자",
            "reportName": "반기보고서",
            "summary": "테스트 요약",
            "textExcerpt": "발췌 텍스트",
            "truncated": False,
        }
        state: State = {
            "messages": [],
            "disclosure_id": "20250925800487",
            "disclosure_context": ctx,
        }
        assert state["disclosure_context"]["company"] == "삼성전자"
        assert state["disclosure_context"]["truncated"] is False

    def test_state_without_disclosure_fields(self):
        """State works without any disclosure fields (generic chat)."""
        state: State = {"messages": []}
        assert state["messages"] == []
        assert "disclosure_id" not in state
        assert "disclosure_context" not in state

    def test_disclosure_context_typed_dict_all_fields(self):
        """DisclosureContext can hold all fields from QA context response."""
        ctx: DisclosureContext = {
            "_id": "abc123",
            "disclosure_id": "20250925800487",
            "company": "삼성전자",
            "reportName": "반기보고서",
            "summary": "테스트 요약",
            "sentimentTag": "positive",
            "tags": ["반기보고서", "전자"],
            "textExcerpt": "긴 텍스트 발췌...",
            "textExcerptMaxLength": 12000,
            "truncated": True,
            "originalDocumentUrl": "https://dart.fss.or.kr/example",
        }
        assert ctx["_id"] == "abc123"
        assert ctx["textExcerptMaxLength"] == 12000
        assert ctx["truncated"] is True

# ---------------------------------------------------------------------------
# Legacy config tests removed (Task 8): DisclosureContextClientConfig and
# dead env vars (DISCLOSURE_QA_CONTEXT_BASE_URL, DISCLOSURE_WORKER_API_KEY)
# are no longer in production code.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Detail response field extraction helpers
# ---------------------------------------------------------------------------


SAMPLE_DETAIL_RESPONSE = {
    "_id": "20250925800487",
    "reportName": "반기보고서",
    "company": {
        "corpCode": "00126380",
        "corpName": "삼성전자",
        "stockCode": "005930",
        "corpCls": "Y",
    },
    "summary": {
        "data": ["매출 증가", "영업이익 개선", "부채비율 안정"],
        "workerVersion": "1.0",
        "sentimentTag": "호재",
    },
    "tags": ["반기보고서", "전자"],
    "originalDocumentUrl": "https://dart.fss.or.kr/example",
    "minioObjectName": "20250925/20250925800487.html",
}


class TestExtractCompanyName:
    def test_extracts_from_nested_object(self):
        assert _extract_company_name(SAMPLE_DETAIL_RESPONSE) == "삼성전자"

    def test_extracts_from_string(self):
        assert _extract_company_name({"company": "LG전자"}) == "LG전자"

    def test_returns_na_when_missing(self):
        assert _extract_company_name({}) == "N/A"

    def test_returns_na_when_none(self):
        assert _extract_company_name({"company": None}) == "N/A"


class TestExtractSummaryText:
    def test_extracts_from_nested_data_list(self):
        result = _extract_summary_text(SAMPLE_DETAIL_RESPONSE)
        assert "매출 증가" in result
        assert "영업이익 개선" in result

    def test_extracts_from_string_data(self):
        result = _extract_summary_text({"summary": {"data": "단일 요약"}})
        assert result == "단일 요약"

    def test_extracts_from_plain_string_summary(self):
        result = _extract_summary_text({"summary": "문자열 요약"})
        assert result == "문자열 요약"

    def test_returns_na_when_missing(self):
        assert _extract_summary_text({}) == "N/A"

    def test_returns_na_when_none(self):
        assert _extract_summary_text({"summary": None}) == "N/A"

    def test_returns_na_when_empty_data_list(self):
        assert _extract_summary_text({"summary": {"data": []}}) == "N/A"

    def test_filters_empty_strings_in_list(self):
        result = _extract_summary_text({"summary": {"data": ["A", "", "C"]}})
        assert result == "A\nC"


class TestExtractSentimentTag:
    def test_extracts_from_nested_summary(self):
        assert _extract_sentiment_tag(SAMPLE_DETAIL_RESPONSE) == "호재"

    def test_returns_na_when_summary_missing(self):
        assert _extract_sentiment_tag({}) == "N/A"

    def test_returns_na_when_sentiment_tag_missing(self):
        assert _extract_sentiment_tag({"summary": {"data": ["text"]}}) == "N/A"

    def test_returns_na_when_summary_none(self):
        assert _extract_sentiment_tag({"summary": None}) == "N/A"


# ---------------------------------------------------------------------------
# fetch_disclosure_context tests (detail + MinIO assembly)
# ---------------------------------------------------------------------------


def _ctx(
    disclosure_service_base_url: str = "http://disclosure:8000",
    minio_endpoint: str = "minio:9000",
    disclosure_text_max_chars: int = 12000,
) -> Context:
    """Create a Context with disclosure-service and MinIO config."""
    return Context(
        disclosure_service_base_url=disclosure_service_base_url,
        minio_endpoint=minio_endpoint,
        minio_access_key="minioadmin",
        minio_secret_key="minioadmin123",
        minio_bucket="dart-disclosures",
        disclosure_text_max_chars=disclosure_text_max_chars,
    )


class TestFetchDisclosureContext:
    @pytest.mark.asyncio
    async def test_happy_path_assembles_context(self):
        """Successful detail fetch + MinIO read assembles full DisclosureContext."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = SAMPLE_DETAIL_RESPONSE

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("삼성전자 본문 텍스트...", False),
            ) as mock_minio,
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is not None
        assert result["company"] == "삼성전자"
        assert result["reportName"] == "반기보고서"
        assert "매출 증가" in result["summary"]
        assert result["sentimentTag"] == "호재"
        assert result["tags"] == ["반기보고서", "전자"]
        assert result["textExcerpt"] == "삼성전자 본문 텍스트..."
        assert result["textExcerptMaxLength"] == 12000
        assert result["truncated"] is False
        assert result["originalDocumentUrl"] == "https://dart.fss.or.kr/example"

        # Verify MinIO reader was called with minioObjectName from detail
        mock_minio.assert_called_once_with(
            "20250925/20250925800487.html", ctx, max_chars=12000
        )

    @pytest.mark.asyncio
    async def test_calls_detail_endpoint_not_qa_context(self):
        """Production path calls /api/disclosures/{id}, NOT /qa-context."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            **SAMPLE_DETAIL_RESPONSE,
            "minioObjectName": "path/to/file.html",
        }

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("text", False),
            ),
        ):
            await fetch_disclosure_context("20250925800487", ctx)

        # Verify the URL used is the detail endpoint, not /qa-context
        mock_client.get.assert_called_once_with(
            "http://disclosure:8000/api/disclosures/20250925800487"
        )
        called_url = mock_client.get.call_args[0][0]
        assert "/qa-context" not in called_url

    @pytest.mark.asyncio
    async def test_uses_minio_object_name_not_original_document_url(self):
        """MinIO reader receives minioObjectName, NOT parsed from originalDocumentUrl."""
        ctx = _ctx()

        # Misleading originalDocumentUrl that might tempt URL parsing
        detail = {
            **SAMPLE_DETAIL_RESPONSE,
            "originalDocumentUrl": "https://minio.example.com/bucket/wrong/path/file.html",
            "minioObjectName": "correct/path/document.html",
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = detail

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("text from correct object", False),
            ) as mock_minio,
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is not None
        # MinIO reader must receive minioObjectName, not anything derived from URL
        mock_minio.assert_called_once_with("correct/path/document.html", ctx, max_chars=12000)

    @pytest.mark.asyncio
    async def test_404_raises_not_found(self):
        """404 from detail endpoint raises DisclosureNotFoundError."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "Not found"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "react_agent.disclosure_context.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(DisclosureNotFoundError, match="not found"):
                await fetch_disclosure_context("99999999999999", ctx)

    @pytest.mark.asyncio
    async def test_500_raises_unavailable(self):
        """500 from detail endpoint raises DisclosureContextUnavailableError."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "react_agent.disclosure_context.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(DisclosureContextUnavailableError, match="500"):
                await fetch_disclosure_context("20250925800487", ctx)

    @pytest.mark.asyncio
    async def test_timeout_raises_unavailable(self):
        """Timeout raises DisclosureContextUnavailableError."""
        ctx = _ctx()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.side_effect = httpx.TimeoutException("timed out")
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "react_agent.disclosure_context.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(DisclosureContextUnavailableError, match="Timeout"):
                await fetch_disclosure_context("20250925800487", ctx)

    @pytest.mark.asyncio
    async def test_generic_http_error_raises_unavailable(self):
        """Generic HTTP error raises DisclosureContextUnavailableError."""
        ctx = _ctx()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.side_effect = httpx.ConnectError("connection refused")
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "react_agent.disclosure_context.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(DisclosureContextUnavailableError, match="HTTP error"):
                await fetch_disclosure_context("20250925800487", ctx)

    @pytest.mark.asyncio
    async def test_returns_none_when_minio_object_name_missing(self):
        """Detail fetch succeeds but minioObjectName is null → returns None."""
        ctx = _ctx()

        detail_no_minio = {
            **SAMPLE_DETAIL_RESPONSE,
            "minioObjectName": None,
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = detail_no_minio

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "react_agent.disclosure_context.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_minio_object_name_absent(self):
        """Detail fetch succeeds but minioObjectName key is absent → returns None."""
        ctx = _ctx()

        detail_no_key = {k: v for k, v in SAMPLE_DETAIL_RESPONSE.items()
                         if k != "minioObjectName"}

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = detail_no_key

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "react_agent.disclosure_context.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_minio_read_fails(self):
        """Detail succeeds, minioObjectName present, but MinIO read fails → None."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = SAMPLE_DETAIL_RESPONSE

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=(None, False),
            ),
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is None

    @pytest.mark.asyncio
    async def test_missing_service_base_url_raises_config_error(self):
        """Missing DISCLOSURE_SERVICE_BASE_URL raises DisclosureContextConfigError."""
        ctx = Context(disclosure_service_base_url="")

        with pytest.raises(DisclosureContextConfigError, match="SERVICE_BASE_URL"):
            await fetch_disclosure_context("20250925800487", ctx)

    @pytest.mark.asyncio
    async def test_assembled_context_compatible_with_prompt(self):
        """Assembled context has all fields needed by format_disclosure_prompt."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = SAMPLE_DETAIL_RESPONSE

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("본문 발췌 텍스트", True),
            ),
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is not None
        # All fields needed by format_disclosure_prompt in prompts.py
        assert "company" in result
        assert "reportName" in result
        assert "summary" in result
        assert "sentimentTag" in result
        assert "tags" in result
        assert "textExcerpt" in result
        assert "textExcerptMaxLength" in result
        assert "truncated" in result
        assert "originalDocumentUrl" in result
        # Verify truncation is passed through
        assert result["truncated"] is True

    @pytest.mark.asyncio
    async def test_configurable_max_chars_passed_to_minio_reader(self):
        """fetch_disclosure_context passes ctx.disclosure_text_max_chars to read_disclosure_text."""
        ctx = _ctx(disclosure_text_max_chars=5000)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = SAMPLE_DETAIL_RESPONSE

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("text", False),
            ) as mock_minio,
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is not None
        # read_disclosure_text receives configured max_chars
        mock_minio.assert_called_once_with(
            "20250925/20250925800487.html", ctx, max_chars=5000
        )
        # textExcerptMaxLength reflects the configured value
        assert result["textExcerptMaxLength"] == 5000

    @pytest.mark.asyncio
    async def test_default_max_chars_12000(self):
        """Default ctx.disclosure_text_max_chars=12000 is passed through."""
        ctx = _ctx()  # default disclosure_text_max_chars=12000

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = SAMPLE_DETAIL_RESPONSE

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("text", False),
            ) as mock_minio,
        ):
            result = await fetch_disclosure_context("20250925800487", ctx)

        assert result is not None
        assert result["textExcerptMaxLength"] == 12000
        mock_minio.assert_called_once_with(
            "20250925/20250925800487.html", ctx, max_chars=12000
        )

    @pytest.mark.asyncio
    async def test_no_api_key_header_sent(self):
        """Detail endpoint is public; no X-Worker-API-Key header is sent."""
        ctx = _ctx()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = SAMPLE_DETAIL_RESPONSE

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "react_agent.disclosure_context.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch(
                "react_agent.disclosure_context.read_disclosure_text",
                return_value=("text", False),
            ),
        ):
            await fetch_disclosure_context("20250925800487", ctx)

        # GET called with URL only (no headers kwarg)
        call_kwargs = mock_client.get.call_args
        assert "headers" not in call_kwargs.kwargs
        assert len(call_kwargs.args) <= 1  # URL only
