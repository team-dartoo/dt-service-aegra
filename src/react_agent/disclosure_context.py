"""Async client for assembling disclosure context from detail metadata + MinIO text.

Fetches disclosure metadata from ``GET /api/disclosures/{id}`` (detail endpoint),
then reads the raw document text from MinIO using ``minioObjectName`` from the
detail response.  Assembles a :class:`DisclosureContext` compatible with the
existing grounding prompt.

Previous implementation called the legacy disclosure QA endpoint which mixed
metadata and pre-extracted text in a single endpoint.  The new approach gives
Aegra direct control over text extraction via its own MinIO reader module.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx

from react_agent.context import Context
from react_agent.minio_reader import read_disclosure_text
from react_agent.state import DisclosureContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error hierarchy (preserved for graph-node exception handling)
# ---------------------------------------------------------------------------


class DisclosureContextError(Exception):
    """Base error for disclosure context fetching."""


class DisclosureNotFoundError(DisclosureContextError):
    """Raised when the disclosure is not found (HTTP 404)."""


class DisclosureContextUnavailableError(DisclosureContextError):
    """Raised when the detail endpoint returns a server error or times out."""


class DisclosureContextConfigError(DisclosureContextError):
    """Raised when required configuration is missing."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_config(ctx: Context) -> None:
    """Validate that required config is present for detail + MinIO context assembly."""
    if not ctx.disclosure_service_base_url:
        raise DisclosureContextConfigError(
            "DISCLOSURE_SERVICE_BASE_URL is not configured"
        )


def _extract_company_name(detail: dict) -> str:
    """Extract company display name from detail response.

    The detail endpoint returns ``company`` as a nested object
    ``{"corpCode": "...", "corpName": "삼성전자", ...}``.
    """
    company = detail.get("company")
    if isinstance(company, dict):
        return company.get("corpName", "N/A")
    return str(company) if company else "N/A"


def _extract_summary_text(detail: dict) -> str:
    """Extract summary display text from detail response.

    The detail endpoint returns ``summary`` as a nested object
    ``{"data": ["line1", "line2", "line3"], ...}`` or ``None``.
    """
    summary = detail.get("summary")
    if isinstance(summary, dict):
        data = summary.get("data")
        if isinstance(data, list):
            joined = "\n".join(s for s in data if s)
            return joined or "N/A"
        if isinstance(data, str):
            return data
    if isinstance(summary, str):
        return summary
    return "N/A"


def _extract_sentiment_tag(detail: dict) -> str:
    """Extract sentiment tag from detail response.

    Lives inside ``summary.sentimentTag`` on the detail endpoint.
    """
    summary = detail.get("summary")
    if isinstance(summary, dict):
        tag = summary.get("sentimentTag")
        if tag:
            return tag
    return "N/A"


# ---------------------------------------------------------------------------
# Detail metadata fetch (async HTTP)
# ---------------------------------------------------------------------------


async def _fetch_detail(
    disclosure_id: str,
    base_url: str,
    timeout_seconds: float = 15.0,
) -> dict:
    """Fetch disclosure detail metadata from disclosure-service.

    Args:
        disclosure_id: The disclosure identifier (14-digit rcept_no).
        base_url: Base URL of the disclosure service.
        timeout_seconds: HTTP request timeout.

    Returns:
        Parsed JSON dict from the detail response.

    Raises:
        DisclosureNotFoundError: When the disclosure does not exist (404).
        DisclosureContextUnavailableError: On server errors (5xx) or timeouts.
    """
    url = f"{base_url.rstrip('/')}/api/disclosures/{disclosure_id}"

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.get(url)
    except httpx.TimeoutException as exc:
        raise DisclosureContextUnavailableError(
            f"Timeout fetching disclosure detail for {disclosure_id}: {exc}"
        ) from exc
    except httpx.HTTPError as exc:
        raise DisclosureContextUnavailableError(
            f"HTTP error fetching disclosure detail for {disclosure_id}: {exc}"
        ) from exc

    if response.status_code == 404:
        raise DisclosureNotFoundError(
            f"Disclosure not found: {disclosure_id}"
        )

    if response.status_code >= 400:
        raise DisclosureContextUnavailableError(
            f"Unexpected status {response.status_code} fetching disclosure "
            f"detail for {disclosure_id}: {response.text[:200]}"
        )

    return response.json()


# ---------------------------------------------------------------------------
# Public API — context assembly
# ---------------------------------------------------------------------------


async def fetch_disclosure_context(
    disclosure_id: str,
    ctx: Context,
) -> Optional[DisclosureContext]:
    """Fetch and assemble disclosure context from detail metadata + MinIO text.

    Production path (no legacy QA endpoint call):

    1. Fetches disclosure detail from ``GET /api/disclosures/{id}``.
    2. Reads ``minioObjectName`` from the detail response.
    3. Reads raw text from MinIO via :func:`read_disclosure_text`.
    4. Assembles a :class:`DisclosureContext` compatible with the grounding prompt.

    Args:
        disclosure_id: The disclosure identifier (14-digit rcept_no).
        ctx: Aegra runtime context with disclosure-service and MinIO configuration.

    Returns:
        Assembled DisclosureContext on success, or ``None`` when
        ``minioObjectName`` is absent or the MinIO read fails.  The caller
        (graph load node) should treat ``None`` as "disclosure_id present but
        context unavailable" so the answer node uses the unavailable prompt.

    Raises:
        DisclosureNotFoundError: When the disclosure does not exist (404).
        DisclosureContextUnavailableError: On server errors (5xx) or timeouts.
        DisclosureContextConfigError: When ``DISCLOSURE_SERVICE_BASE_URL`` is missing.
    """
    _validate_config(ctx)

    # Step 1: fetch detail metadata
    detail = await _fetch_detail(
        disclosure_id,
        ctx.disclosure_service_base_url,
        ctx.disclosure_context_timeout_seconds,
    )

    # Step 2: extract minioObjectName — required for text reading
    minio_object_name = detail.get("minioObjectName")
    if not minio_object_name:
        logger.warning(
            "Disclosure %s has no minioObjectName; cannot read text from MinIO",
            disclosure_id,
        )
        return None

    # Step 3: read text from MinIO
    max_chars = ctx.disclosure_text_max_chars
    text_excerpt, truncated = read_disclosure_text(minio_object_name, ctx, max_chars=max_chars)
    if text_excerpt is None:
        logger.warning(
            "Failed to read MinIO object %s for disclosure %s",
            minio_object_name,
            disclosure_id,
        )
        return None

    # Step 4: assemble DisclosureContext with prompt-compatible fields
    return DisclosureContext(
        _id=detail.get("_id", disclosure_id),
        disclosure_id=disclosure_id,
        company=_extract_company_name(detail),
        reportName=detail.get("reportName", "N/A"),
        summary=_extract_summary_text(detail),
        sentimentTag=_extract_sentiment_tag(detail),
        tags=detail.get("tags", []),
        textExcerpt=text_excerpt,
        textExcerptMaxLength=max_chars,
        truncated=truncated,
        originalDocumentUrl=detail.get("originalDocumentUrl", ""),
    )
