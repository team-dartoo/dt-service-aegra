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
