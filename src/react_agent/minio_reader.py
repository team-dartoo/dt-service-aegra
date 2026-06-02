"""MinIO document reader and text extraction for Aegra.

Reads disclosure documents stored in MinIO, decodes bytes to text using
chardet-based encoding detection, and truncates to a configurable max length.
Semantics preserved from dt-disclosure-service minio_reader.py.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import chardet

from react_agent.context import Context

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 12000


# ---------------------------------------------------------------------------
# Text extraction (pure function, no I/O)
# ---------------------------------------------------------------------------


def extract_text_from_bytes(
    content: bytes,
    max_length: int = DEFAULT_MAX_CHARS,
) -> Tuple[str, bool]:
    """Decode bytes to text with chardet detection and truncate if needed.

    Mirrors dt-disclosure-service/app/services/minio_reader.py semantics:
    - Detect encoding via chardet, fall back to utf-8.
    - Decode with errors='ignore'.
    - Truncate to *max_length* characters when exceeded.

    Args:
        content: Raw bytes read from MinIO.
        max_length: Maximum character count. ``DEFAULT_MAX_CHARS`` (12 000)
            when omitted.

    Returns:
        ``(text, truncated)`` tuple.  *truncated* is ``True`` when the text
        exceeded *max_length* and was cut.
    """
    result = chardet.detect(content)
    encoding = result.get("encoding") or "utf-8"

    text = content.decode(encoding, errors="ignore")

    if len(text) > max_length:
        text = text[:max_length]
        logger.warning("Text truncated to %d characters", max_length)
        return text, True

    return text, False


# ---------------------------------------------------------------------------
# MinIO object reading
# ---------------------------------------------------------------------------


def _build_client(ctx: Context) -> Optional["Minio"]:  # noqa: F821
    """Create a Minio client from *ctx*, or return None if config is missing."""
    if not ctx.minio_endpoint:
        logger.warning("MinIO endpoint not configured; cannot read object")
        return None
    if not ctx.minio_access_key or not ctx.minio_secret_key:
        logger.warning("MinIO credentials not configured; cannot read object")
        return None
    if not ctx.minio_bucket:
        logger.warning("MinIO bucket not configured; cannot read object")
        return None

    from minio import Minio

    return Minio(
        ctx.minio_endpoint,
        access_key=ctx.minio_access_key,
        secret_key=ctx.minio_secret_key,
        secure=ctx.minio_secure,
    )


def read_object_bytes(object_name: str, ctx: Context) -> Optional[bytes]:
    """Read raw bytes of a MinIO object.

    Uses Aegra ``Context`` for endpoint, credentials, and bucket name.

    Args:
        object_name: MinIO object path (e.g. ``"20260528/20260528800926.html"``).
        ctx: Aegra runtime context with MinIO configuration.

    Returns:
        File content bytes, or ``None`` on any failure (missing config,
        network error, object not found, etc.).
    """
    client = _build_client(ctx)
    if client is None:
        return None

    try:
        response = client.get_object(ctx.minio_bucket, object_name)
        try:
            content = response.read()
        finally:
            response.close()
            response.release_conn()

        logger.info(
            "Read %s from MinIO (%d bytes)",
            object_name,
            len(content),
        )
        return content

    except Exception as exc:
        logger.error("Failed to read %s from MinIO: %s", object_name, exc)
        return None


# ---------------------------------------------------------------------------
# Combined reader (bytes → text)
# ---------------------------------------------------------------------------


def read_disclosure_text(
    object_name: str,
    ctx: Context,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Tuple[Optional[str], bool]:
    """Read a disclosure document from MinIO and extract text.

    Combines :func:`read_object_bytes` and :func:`extract_text_from_bytes`
    into a single call suitable for graph-node consumption.

    Args:
        object_name: MinIO object path.
        ctx: Aegra runtime context with MinIO configuration.
        max_chars: Maximum text length (default 12 000).

    Returns:
        ``(text, truncated)`` on success, ``(None, False)`` when the object
        could not be read.
    """
    content = read_object_bytes(object_name, ctx)
    if content is None:
        return None, False

    if not content:
        return "", False

    text, truncated = extract_text_from_bytes(content, max_length=max_chars)
    return text, truncated
