"""FastAPI application serving the Studio API and the built frontend."""

# Studio uses its own logs and status counters. Keep FastAPI's native
# instrumentation disabled even if its automatic setup is enabled externally.
NO_FASTAPI_TELEMETRY = {"tracing": False, "metrics": False, "logs": False, "auto_configure": False}
