"""Chat with a thinking model (e.g. `ollama pull qwen3:0.6b`) and trace its reasoning."""

import os

from llama_index.core.llms import ChatMessage
from llama_index.llms.ollama import Ollama
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from openinference.semconv.resource import ResourceAttributes

endpoint = "http://127.0.0.1:6006/v1/traces"
project = os.environ.get("PHOENIX_PROJECT_NAME", "llama-index-chat-with-thinking")
tracer_provider = trace_sdk.TracerProvider(
    resource=Resource.create({ResourceAttributes.PROJECT_NAME: project})
)
tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint)))
LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:0.6b")
MESSAGES = [ChatMessage(role="user", content="Why is the sky blue? Answer in one sentence.")]

if __name__ == "__main__":
    llm = Ollama(model=MODEL, thinking=True, request_timeout=120)

    response = llm.chat(MESSAGES)
    print("answer:", response.message.content)

    for chunk in llm.stream_chat(MESSAGES):
        print(chunk.delta or "", end="", flush=True)
    print()
