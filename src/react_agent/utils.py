from __future__ import annotations

from react_agent.context import Context
from react_agent.model_adapter import create_model


def get_model(context: Context):
    return create_model(context)
