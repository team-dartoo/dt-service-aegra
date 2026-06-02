from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

from react_agent.prompts import DEFAULT_SYSTEM_PROMPT


@dataclass
class Context:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    model: str = "ollama:supergemma4-26b"
    project_name: str = "Forkable Aegra Starter"
    ollama_base_url: str = "http://100.64.0.8:11434"
    openai_api_key: str = dataclasses.field(default="", repr=False)
    openai_base_url: str = ""
    disclosure_context_timeout_seconds: float = 15.0
    disclosure_service_base_url: str = ""
    minio_endpoint: str = ""
    minio_access_key: str = dataclasses.field(default="", repr=False)
    minio_secret_key: str = dataclasses.field(default="", repr=False)
    minio_bucket: str = ""
    minio_secure: bool = False
    disclosure_text_max_chars: int = 12000

    @classmethod
    def from_env(cls) -> "Context":
        return cls(
            system_prompt=os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            model=os.getenv("MODEL_REF", "ollama:supergemma4-26b"),
            project_name=os.getenv("PROJECT_NAME", "Forkable Aegra Starter"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://100.64.0.8:11434"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", ""),
            disclosure_context_timeout_seconds=float(
                os.getenv("DISCLOSURE_CONTEXT_TIMEOUT_SECONDS", "15.0")
            ),
            disclosure_service_base_url=os.getenv("DISCLOSURE_SERVICE_BASE_URL", ""),
            minio_endpoint=os.getenv("MINIO_ENDPOINT", ""),
            minio_access_key=os.getenv("MINIO_ACCESS_KEY", ""),
            minio_secret_key=os.getenv("MINIO_SECRET_KEY", ""),
            minio_bucket=os.getenv("MINIO_BUCKET", ""),
            minio_secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
            disclosure_text_max_chars=int(
                os.getenv("DISCLOSURE_TEXT_MAX_CHARS", "12000")
            ),
        )

    def with_disclosure_env_fallback(self) -> "Context":
        """Return a copy with empty disclosure fields filled from env vars.

        When runtime context lacks disclosure config (empty base_url),
        fall back to environment variable values so disclosure fetching can
        proceed even when the caller-provided context omits those fields.
        """
        env = self.__class__.from_env()
        return dataclasses.replace(
            self,
            disclosure_service_base_url=(
                self.disclosure_service_base_url
                or env.disclosure_service_base_url
            ),
            minio_endpoint=self.minio_endpoint or env.minio_endpoint,
            minio_access_key=self.minio_access_key or env.minio_access_key,
            minio_secret_key=self.minio_secret_key or env.minio_secret_key,
            minio_bucket=self.minio_bucket or env.minio_bucket,
            minio_secure=self.minio_secure or env.minio_secure,
            disclosure_text_max_chars=(
                self.disclosure_text_max_chars
                if self.disclosure_text_max_chars != 12000
                else env.disclosure_text_max_chars
            ),
        )
