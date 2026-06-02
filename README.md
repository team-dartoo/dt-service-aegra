# Aegra Service

This service runs the internal LangGraph agent runtime.

## Role In The Starter

- receives chat execution requests from `chat-service`
- serves the compiled LangGraph graph registered in `aegra.json`
- stores Aegra protocol state in its own Postgres database (`aegradb`)

The browser should not call this service directly in the default starter topology.

## Local Configuration

```bash
cp .env.example .env
```

Required values:

- `OPENAI_API_KEY`

Common values are already documented in `.env.example`.

### Disclosure Q&A (optional)

To enable disclosure-aware conversations, configure:

- `DISCLOSURE_SERVICE_BASE_URL` - disclosure-service URL (e.g. `http://dt-disclosure-service:8000`)
- `DISCLOSURE_CONTEXT_TIMEOUT_SECONDS` - HTTP timeout in seconds (default `15.0`)
- MinIO credentials for direct document text reading (see `.env.example`)

When `DISCLOSURE_SERVICE_BASE_URL` is empty or unset, the graph cannot load disclosure context and uses a context-unavailable fallback prompt that directs the user to try again later or check DART directly.

### Local service URLs

| Service | Docker network | Local dev |
|---------|---------------|-----------|
| disclosure-service | `http://dt-disclosure-service:8000` | `http://localhost:9801` |
| chat-service | `http://dt-service-chat:8000` | `http://localhost:9805` |
| aegra-service | `http://aegra-service:2026` | `http://localhost:2026` |

For local Docker Compose, use Docker network URLs. For bare-metal development, use `localhost` URLs.

## Runtime Notes

- Graph entrypoint: `src/react_agent/graph.py`
- Assistant id: `agent`
- Prompt/tool defaults are intentionally starter-oriented and should be replaced when the repo is forked for a real domain
