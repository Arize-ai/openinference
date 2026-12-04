"""
Records a reasoning model's thinking as `reasoning` content items on the LLM span.

Uses a local Ollama thinking model by default (`ollama pull qwen3`). Set
`ANTHROPIC_API_KEY` to use Claude extended thinking instead.
"""

import os

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.semconv.resource import ResourceAttributes

endpoint = "http://127.0.0.1:6006/v1/traces"
project = os.environ.get("PHOENIX_PROJECT_NAME", "langchain-chat-with-reasoning")
tracer_provider = trace_sdk.TracerProvider(
    resource=Resource({ResourceAttributes.PROJECT_NAME: project})
)
tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint)))

LangChainInstrumentor().instrument(tracer_provider=tracer_provider)


def get_model():  # type: ignore[no-untyped-def]
    if os.environ.get("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(model=os.environ.get("OLLAMA_MODEL", "qwen3"), reasoning=True)


if __name__ == "__main__":
    message = get_model().invoke("Why is the sky blue? Answer in one sentence.")
    print(message.content)
