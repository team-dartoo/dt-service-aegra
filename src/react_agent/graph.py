"""Deterministic disclosure Q&A graph.

Replaces the former ReAct tool-loop with a two-node linear graph:

    START -> load_disclosure_context_if_missing -> answer_with_disclosure_context -> END

The load node fetches disclosure context when ``disclosure_id`` is present and
context is not yet loaded.  The answer node invokes the model adapter without
binding tools, using a grounding prompt that prevents hallucinated disclosure
facts.
"""

from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from react_agent.context import Context
from react_agent.disclosure_context import (
    DisclosureContextError,
    fetch_disclosure_context,
)
from react_agent.prompts import (
    DISCLOSURE_CONTEXT_UNAVAILABLE_PROMPT,
    GENERIC_CHAT_PROMPT,
    format_disclosure_prompt,
)
from react_agent.state import State
from react_agent.utils import get_model

logger = logging.getLogger(__name__)


async def load_disclosure_context_if_missing(
    state: State, runtime: Runtime[Context]
) -> dict:
    """Fetch disclosure QA context when ``disclosure_id`` is set but context is missing.

    - If ``disclosure_context`` already exists, skip fetching entirely.
    - If ``disclosure_id`` is present and context is missing, fetch via the
      disclosure-service client.
    - If neither ``disclosure_id`` nor ``disclosure_context`` is available, or
      if fetching fails, return state without context (answer node will use
      safe fallback).
    """
    # Skip if context already loaded
    if state.get("disclosure_context") is not None:
        return {}

    disclosure_id = state.get("disclosure_id")
    if not disclosure_id:
        return {}

    if runtime.context is not None:
        context = runtime.context.with_disclosure_env_fallback()
    else:
        context = Context.from_env()

    try:
        disclosure_ctx = await fetch_disclosure_context(disclosure_id, context)
    except DisclosureContextError:
        logger.warning(
            "Failed to fetch disclosure context for %s", disclosure_id, exc_info=True
        )
        return {}

    if disclosure_ctx is None:
        logger.warning(
            "No usable disclosure context for %s "
            "(missing minioObjectName or MinIO read failure)",
            disclosure_id,
        )
        return {}

    return {"disclosure_context": disclosure_ctx}


async def answer_with_disclosure_context(
    state: State, runtime: Runtime[Context]
) -> dict:
    """Answer the user's question using disclosure context when available.

    - If ``disclosure_context`` is present, build a grounding prompt from it.
    - If not, use the context-unavailable fallback prompt to prevent
      hallucinated disclosure answers.
    - Invokes the model adapter **without** binding tools.
    - Returns exactly one ``AIMessage``.
    """
    context = runtime.context if runtime.context is not None else Context.from_env()
    model = get_model(context)

    disclosure_ctx = state.get("disclosure_context")
    if disclosure_ctx is not None:
        system_content = format_disclosure_prompt(disclosure_ctx)
    elif state.get("disclosure_id"):
        system_content = DISCLOSURE_CONTEXT_UNAVAILABLE_PROMPT
    else:
        system_content = GENERIC_CHAT_PROMPT

    response = await model.ainvoke(
        [SystemMessage(content=system_content), *state["messages"]]
    )
    return {"messages": [response]}


builder = StateGraph(State, input_schema=None, context_schema=Context)
builder.add_node("load_disclosure_context_if_missing", load_disclosure_context_if_missing)
builder.add_node("answer_with_disclosure_context", answer_with_disclosure_context)
builder.add_edge(START, "load_disclosure_context_if_missing")
builder.add_edge("load_disclosure_context_if_missing", "answer_with_disclosure_context")
builder.add_edge("answer_with_disclosure_context", END)

graph = builder.compile(name="Aegra Disclosure Q&A Agent")
