"""
Optional tracing to Arize (cloud) via OpenTelemetry.

Auto-enables when ARIZE_SPACE_ID + ARIZE_API_KEY are present in the environment
(loaded from .env). No-op otherwise, so the app always runs. Tracing never
raises — a bad endpoint just prints a note and the agent continues.

Every LLM call in the graph shows up as a span in your Arize space (the
"evals-driven design" story for the demo).

Env vars used:
    ARIZE_SPACE_ID
    ARIZE_API_KEY
    ARIZE_COLLECTOR_ENDPOINT   (default: otlp.arize.com:443)
"""

from __future__ import annotations

import os

_STARTED = False


def maybe_start_tracing() -> None:
    global _STARTED
    if _STARTED:
        return
    space_id = os.environ.get("ARIZE_SPACE_ID")
    api_key = os.environ.get("ARIZE_API_KEY")
    if not (space_id and api_key):
        return  # tracing not configured — silently skip

    endpoint = os.environ.get("ARIZE_COLLECTOR_ENDPOINT", "otlp.arize.com:443")
    # OTLP gRPC wants host:port, not a URL scheme — strip if present.
    endpoint = endpoint.replace("https://", "").replace("http://", "").rstrip("/")

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )
        from openinference.instrumentation.langchain import LangChainInstrumentor

        resource = Resource.create(
            {"model_id": "eventlens", "model_version": "1.0"}
        )
        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(
            endpoint=endpoint,
            headers={"space_id": space_id, "api_key": api_key},
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        LangChainInstrumentor().instrument(tracer_provider=provider)

        _STARTED = True
        print(f"[tracing] Arize tracing enabled -> {endpoint} (model_id=eventlens)")
    except Exception as e:  # never let tracing break the demo
        print(f"[tracing] disabled ({type(e).__name__}: {e})")


def log_evals(evals: dict) -> None:
    """
    Emit the three eval scores as their own span so they show up in Arize
    alongside the LLM/tool spans (the visible "evals-driven design" proof).
    No-op if tracing was never started. Never raises.
    """
    if not _STARTED:
        return
    try:
        from opentelemetry import trace

        tracer = trace.get_tracer("eventlens.evals")
        with tracer.start_as_current_span("evaluation") as span:
            span.set_attribute("eval.passed_all", bool(evals.get("passed_all")))
            span.set_attribute("eval.score", float(evals.get("score", 0.0)))
            for c in evals.get("checks", []):
                span.set_attribute(f"eval.{c['name']}.passed", bool(c["passed"]))
                span.set_attribute(f"eval.{c['name']}.detail", str(c["detail"])[:300])
    except Exception as e:  # tracing must never break the run
        print(f"[tracing] eval log skipped ({type(e).__name__})")
