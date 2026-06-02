from react_agent.context import Context


def test_context_reads_environment(monkeypatch):
    monkeypatch.setenv("SYSTEM_PROMPT", "Prompt from env")
    monkeypatch.setenv("MODEL_REF", "ollama:test-model")
    monkeypatch.setenv("PROJECT_NAME", "Demo Project")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://test-host:11434")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    context = Context.from_env()

    assert context.system_prompt == "Prompt from env"
    assert context.model == "ollama:test-model"
    assert context.project_name == "Demo Project"
    assert context.ollama_base_url == "http://test-host:11434"
    assert context.openai_api_key == "test-key"


def test_context_disclosure_defaults():
    context = Context.from_env()
    assert context.disclosure_service_base_url == ""
    assert context.disclosure_context_timeout_seconds == 15.0


# ---------------------------------------------------------------------------
# with_disclosure_env_fallback tests
# ---------------------------------------------------------------------------


class TestWithDisclosureEnvFallback:
    def test_fills_empty_fields_from_env(self, monkeypatch):
        """Empty disclosure fields are filled from env vars."""
        monkeypatch.setenv("DISCLOSURE_SERVICE_BASE_URL", "http://disclosure:8000")

        ctx = Context()  # all disclosure fields default to empty
        merged = ctx.with_disclosure_env_fallback()

        assert merged.disclosure_service_base_url == "http://disclosure:8000"

    def test_preserves_non_empty_fields(self, monkeypatch):
        """Non-empty disclosure fields are NOT overridden by env."""
        monkeypatch.setenv("DISCLOSURE_SERVICE_BASE_URL", "http://env-url")

        ctx = Context(
            disclosure_service_base_url="http://runtime-url",
        )
        merged = ctx.with_disclosure_env_fallback()

        assert merged.disclosure_service_base_url == "http://runtime-url"

    def test_preserves_non_disclosure_fields(self, monkeypatch):
        """Non-disclosure fields (model, system_prompt, etc.) are unchanged."""
        monkeypatch.setenv("DISCLOSURE_SERVICE_BASE_URL", "http://fallback")

        ctx = Context(
            system_prompt="Runtime prompt",
            model="ollama:custom",
            openai_api_key="rt-key",
        )
        merged = ctx.with_disclosure_env_fallback()

        assert merged.system_prompt == "Runtime prompt"
        assert merged.model == "ollama:custom"
        assert merged.openai_api_key == "rt-key"


# ---------------------------------------------------------------------------
# MinIO env loading tests
# ---------------------------------------------------------------------------


class TestMinioEnvLoading:
    def test_from_env_parses_minio_secure_true(self, monkeypatch):
        """from_env() parses MINIO_SECURE=true as True."""
        monkeypatch.setenv("MINIO_SECURE", "true")
        ctx = Context.from_env()
        assert ctx.minio_secure is True

    def test_from_env_parses_minio_secure_false_default(self, monkeypatch):
        """from_env() defaults MINIO_SECURE to False when unset or 'false'."""
        monkeypatch.delenv("MINIO_SECURE", raising=False)
        ctx = Context.from_env()
        assert ctx.minio_secure is False

        monkeypatch.setenv("MINIO_SECURE", "false")
        ctx2 = Context.from_env()
        assert ctx2.minio_secure is False

    def test_from_env_minio_string_fields(self, monkeypatch):
        """from_env() loads all MinIO string fields from env."""
        monkeypatch.setenv("MINIO_ENDPOINT", "minio:9000")
        monkeypatch.setenv("MINIO_ACCESS_KEY", "ak")
        monkeypatch.setenv("MINIO_SECRET_KEY", "sk")
        monkeypatch.setenv("MINIO_BUCKET", "test-bucket")
        monkeypatch.setenv("MINIO_SECURE", "false")

        ctx = Context.from_env()
        assert ctx.minio_endpoint == "minio:9000"
        assert ctx.minio_access_key == "ak"
        assert ctx.minio_secret_key == "sk"
        assert ctx.minio_bucket == "test-bucket"
        assert ctx.minio_secure is False

    def test_from_env_minio_defaults(self, monkeypatch):
        """from_env() returns empty-string defaults when MinIO env not set."""
        for key in ["MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY", "MINIO_BUCKET"]:
            monkeypatch.delenv(key, raising=False)

        ctx = Context.from_env()
        assert ctx.minio_endpoint == ""
        assert ctx.minio_access_key == ""
        assert ctx.minio_secret_key == ""
        assert ctx.minio_bucket == ""

    def test_from_env_disclosure_service_base_url(self, monkeypatch):
        """from_env() loads DISCLOSURE_SERVICE_BASE_URL."""
        monkeypatch.setenv("DISCLOSURE_SERVICE_BASE_URL", "http://disclosure:8000")
        ctx = Context.from_env()
        assert ctx.disclosure_service_base_url == "http://disclosure:8000"


class TestMinioSecureFallback:
    def test_fallback_uses_env_true_when_default(self, monkeypatch):
        """with_disclosure_env_fallback() uses env MINIO_SECURE=true
        when runtime context has default False."""
        monkeypatch.setenv("MINIO_SECURE", "true")

        ctx = Context()  # minio_secure defaults to False
        merged = ctx.with_disclosure_env_fallback()

        assert merged.minio_secure is True

    def test_fallback_preserves_runtime_true_over_env_false(self, monkeypatch):
        """Explicit runtime minio_secure=True is preserved even if env is false."""
        monkeypatch.setenv("MINIO_SECURE", "false")

        ctx = Context(minio_secure=True)
        merged = ctx.with_disclosure_env_fallback()

        assert merged.minio_secure is True

    def test_fallback_stays_false_when_both_false(self, monkeypatch):
        """minio_secure stays False when both runtime default and env are false."""
        monkeypatch.setenv("MINIO_SECURE", "false")

        ctx = Context()
        merged = ctx.with_disclosure_env_fallback()

        assert merged.minio_secure is False

    def test_fallback_minio_string_fields_from_env(self, monkeypatch):
        """with_disclosure_env_fallback() fills empty MinIO string fields from env."""
        monkeypatch.setenv("MINIO_ENDPOINT", "env-minio:9000")
        monkeypatch.setenv("MINIO_BUCKET", "env-bucket")
        monkeypatch.setenv("MINIO_ACCESS_KEY", "env-ak")
        monkeypatch.setenv("MINIO_SECRET_KEY", "env-sk")

        ctx = Context()
        merged = ctx.with_disclosure_env_fallback()

        assert merged.minio_endpoint == "env-minio:9000"
        assert merged.minio_bucket == "env-bucket"
        assert merged.minio_access_key == "env-ak"
        assert merged.minio_secret_key == "env-sk"

    def test_fallback_minio_string_fields_preserve_runtime(self, monkeypatch):
        """Non-empty runtime MinIO fields are preserved over env values."""
        monkeypatch.setenv("MINIO_ENDPOINT", "env-minio:9000")
        monkeypatch.setenv("MINIO_BUCKET", "env-bucket")

        ctx = Context(minio_endpoint="rt-minio:9000", minio_bucket="rt-bucket")
        merged = ctx.with_disclosure_env_fallback()

        assert merged.minio_endpoint == "rt-minio:9000"
        assert merged.minio_bucket == "rt-bucket"

    def test_repr_masks_minio_secrets(self):
        """Secret fields (access_key, secret_key) are excluded from repr."""
        ctx = Context(minio_access_key="AK_SECRET", minio_secret_key="SK_SECRET")
        r = repr(ctx)
        assert "AK_SECRET" not in r
        assert "SK_SECRET" not in r


# ---------------------------------------------------------------------------
# disclosure_text_max_chars tests
# ---------------------------------------------------------------------------


class TestDisclosureTextMaxChars:
    def test_default_is_12000(self):
        """Default disclosure_text_max_chars is 12000."""
        ctx = Context()
        assert ctx.disclosure_text_max_chars == 12000

    def test_from_env_default_when_unset(self, monkeypatch):
        """from_env() returns 12000 when DISCLOSURE_TEXT_MAX_CHARS is not set."""
        monkeypatch.delenv("DISCLOSURE_TEXT_MAX_CHARS", raising=False)
        ctx = Context.from_env()
        assert ctx.disclosure_text_max_chars == 12000

    def test_from_env_parses_env_override(self, monkeypatch):
        """from_env() parses DISCLOSURE_TEXT_MAX_CHARS as integer."""
        monkeypatch.setenv("DISCLOSURE_TEXT_MAX_CHARS", "20000")
        ctx = Context.from_env()
        assert ctx.disclosure_text_max_chars == 20000

    def test_with_disclosure_env_fallback_inherits_env(self, monkeypatch):
        """with_disclosure_env_fallback() uses env value when runtime has default."""
        monkeypatch.setenv("DISCLOSURE_TEXT_MAX_CHARS", "50000")
        ctx = Context()
        merged = ctx.with_disclosure_env_fallback()
        assert merged.disclosure_text_max_chars == 50000

    def test_with_disclosure_env_fallback_preserves_explicit(self, monkeypatch):
        """with_disclosure_env_fallback() preserves runtime value when explicitly set."""
        monkeypatch.setenv("DISCLOSURE_TEXT_MAX_CHARS", "20000")
        ctx = Context(disclosure_text_max_chars=8000)
        merged = ctx.with_disclosure_env_fallback()
        assert merged.disclosure_text_max_chars == 8000
