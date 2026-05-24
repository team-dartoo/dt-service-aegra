from __future__ import annotations

import os
from dataclasses import dataclass

from react_agent.prompts import DEFAULT_SYSTEM_PROMPT


@dataclass
class Context:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    model: str = "ollama:supergemma4-26b"
    project_name: str = "Forkable Aegra Starter"
    ollama_base_url: str = "http://100.64.0.8:11434"
    openai_api_key: str = ""
    openai_base_url: str = ""

    @classmethod
    def from_env(cls) -> "Context":
        return cls(
            system_prompt=os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            model=os.getenv("MODEL_REF", "ollama:supergemma4-26b"),
            project_name=os.getenv("PROJECT_NAME", "Forkable Aegra Starter"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://100.64.0.8:11434"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", ""),
        )
