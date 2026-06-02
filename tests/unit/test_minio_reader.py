"""Tests for react_agent.minio_reader.

Covers: text extraction, truncation, MinIO read, config validation,
error handling, and combined read_disclosure_text.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from react_agent.context import Context
from react_agent.minio_reader import (
    DEFAULT_MAX_CHARS,
    extract_text_from_bytes,
    read_disclosure_text,
    read_object_bytes,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ctx(**overrides) -> Context:
    """Build a Context with valid MinIO config for testing."""
    defaults = dict(
        minio_endpoint="minio:9000",
        minio_access_key="test-ak",
        minio_secret_key="test-sk",
        minio_bucket="test-bucket",
        minio_secure=False,
    )
    defaults.update(overrides)
    return Context(**defaults)


# ---------------------------------------------------------------------------
# extract_text_from_bytes
# ---------------------------------------------------------------------------


class TestExtractTextFromBytes:
    def test_utf8_text(self):
        """Plain UTF-8 bytes decode correctly."""
        content = "공시 내용입니다".encode("utf-8")
        text, truncated = extract_text_from_bytes(content)
        assert text == "공시 내용입니다"
        assert truncated is False

    def test_truncation(self):
        """Text exceeding max_length is truncated."""
        content = "A" * 500
        text, truncated = extract_text_from_bytes(content.encode(), max_length=100)
        assert len(text) == 100
        assert truncated is True
        assert text == "A" * 100

    def test_no_truncation_when_equal(self):
        """Text exactly at max_length is not truncated."""
        content = "B" * 200
        text, truncated = extract_text_from_bytes(content.encode(), max_length=200)
        assert len(text) == 200
        assert truncated is False

    def test_empty_bytes(self):
        """Empty bytes returns empty string, not truncated."""
        text, truncated = extract_text_from_bytes(b"")
        assert text == ""
        assert truncated is False

    def test_korean_euc_kr_bytes(self):
        """Korean EUC-KR bytes decode via chardet detection."""
        original = "삼성전자 반기보고서"
        content = original.encode("euc-kr")
        text, truncated = extract_text_from_bytes(content)
        assert "삼성전자" in text
        assert truncated is False

    def test_default_max_chars(self):
        """DEFAULT_MAX_CHARS is 12000."""
        assert DEFAULT_MAX_CHARS == 12000

    def test_invalid_bytes_decode_ignored(self):
        """Bytes that fail to decode produce partial text via errors='ignore'."""
        # Start with valid UTF-8, then append invalid continuation bytes
        content = "hello".encode("utf-8") + b"\xff\xfe"
        text, truncated = extract_text_from_bytes(content, max_length=10000)
        assert "hello" in text
        assert truncated is False

    def test_truncation_at_default_max(self):
        """Text longer than DEFAULT_MAX_CHARS is truncated at that boundary."""
        content = "X" * 15000
        text, truncated = extract_text_from_bytes(content.encode())
        assert len(text) == DEFAULT_MAX_CHARS
        assert truncated is True


# ---------------------------------------------------------------------------
# read_object_bytes
# ---------------------------------------------------------------------------


class TestReadObjectBytes:
    @patch("react_agent.minio_reader._build_client")
    def test_successful_read(self, mock_build):
        """Returns bytes when MinIO get_object succeeds."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.read.return_value = b"<html>data</html>"
        mock_client.get_object.return_value = mock_response
        mock_build.return_value = mock_client

        ctx = _ctx()
        result = read_object_bytes("20260528/20260528800926.html", ctx)

        assert result == b"<html>data</html>"
        mock_client.get_object.assert_called_once_with(
            "test-bucket", "20260528/20260528800926.html"
        )
        mock_response.close.assert_called_once()
        mock_response.release_conn.assert_called_once()

    @patch("react_agent.minio_reader._build_client")
    def test_minio_error_returns_none(self, mock_build):
        """MinIO exception returns None, not uncaught exception."""
        mock_client = MagicMock()
        mock_client.get_object.side_effect = Exception("NoSuchKey")
        mock_build.return_value = mock_client

        result = read_object_bytes("missing/file.html", _ctx())
        assert result is None

    def test_missing_endpoint_returns_none(self):
        """Missing endpoint config returns None without calling MinIO."""
        ctx = _ctx(minio_endpoint="")
        result = read_object_bytes("any/path", ctx)
        assert result is None

    def test_missing_access_key_returns_none(self):
        """Missing access_key returns None."""
        ctx = _ctx(minio_access_key="")
        result = read_object_bytes("any/path", ctx)
        assert result is None

    def test_missing_secret_key_returns_none(self):
        """Missing secret_key returns None."""
        ctx = _ctx(minio_secret_key="")
        result = read_object_bytes("any/path", ctx)
        assert result is None

    def test_missing_bucket_returns_none(self):
        """Missing bucket returns None."""
        ctx = _ctx(minio_bucket="")
        result = read_object_bytes("any/path", ctx)
        assert result is None

    @patch("react_agent.minio_reader._build_client")
    def test_response_closed_on_read_error(self, mock_build):
        """Response is closed+released even when response.read() fails."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.read.side_effect = RuntimeError("read failed")
        mock_client.get_object.return_value = mock_response
        mock_build.return_value = mock_client

        result = read_object_bytes("path", _ctx())
        assert result is None
        mock_response.close.assert_called_once()
        mock_response.release_conn.assert_called_once()


# ---------------------------------------------------------------------------
# read_disclosure_text
# ---------------------------------------------------------------------------


class TestReadDisclosureText:
    @patch("react_agent.minio_reader.read_object_bytes")
    def test_successful_text_extraction(self, mock_read):
        """Full happy path: bytes read → text extracted."""
        mock_read.return_value = "공시 본문".encode("utf-8")

        text, truncated = read_disclosure_text("20260528/obj.html", _ctx())

        assert text == "공시 본문"
        assert truncated is False

    @patch("react_agent.minio_reader.read_object_bytes")
    def test_truncation(self, mock_read):
        """Text is truncated when exceeding max_chars."""
        mock_read.return_value = ("A" * 15000).encode("utf-8")

        text, truncated = read_disclosure_text("obj", _ctx(), max_chars=5000)

        assert len(text) == 5000
        assert truncated is True

    @patch("react_agent.minio_reader.read_object_bytes")
    def test_empty_bytes(self, mock_read):
        """Empty object bytes returns ('', False)."""
        mock_read.return_value = b""

        text, truncated = read_disclosure_text("obj", _ctx())

        assert text == ""
        assert truncated is False

    @patch("react_agent.minio_reader.read_object_bytes")
    def test_read_failure_returns_none(self, mock_read):
        """MinIO read failure returns (None, False)."""
        mock_read.return_value = None

        text, truncated = read_disclosure_text("obj", _ctx())

        assert text is None
        assert truncated is False

    def test_missing_config_returns_none(self):
        """Missing MinIO config returns (None, False) without exception."""
        ctx = Context()  # all MinIO fields empty

        text, truncated = read_disclosure_text("obj", ctx)

        assert text is None
        assert truncated is False

    @patch("react_agent.minio_reader.read_object_bytes")
    def test_custom_max_chars(self, mock_read):
        """Custom max_chars is respected."""
        mock_read.return_value = ("B" * 200).encode("utf-8")

        text, truncated = read_disclosure_text("obj", _ctx(), max_chars=50)

        assert len(text) == 50
        assert truncated is True
