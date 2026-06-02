from __future__ import annotations

from typing import Annotated, NotRequired

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class DisclosureContext(TypedDict, total=False):
    """Typed structure matching the QA context response from disclosure-service."""

    _id: str
    disclosure_id: str
    company: str
    reportName: str
    summary: str
    sentimentTag: str
    tags: list[str]
    textExcerpt: str
    textExcerptMaxLength: int
    truncated: bool
    originalDocumentUrl: str


class InputState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    disclosure_id: NotRequired[str]


class State(InputState):
    disclosure_context: NotRequired[DisclosureContext | None]
