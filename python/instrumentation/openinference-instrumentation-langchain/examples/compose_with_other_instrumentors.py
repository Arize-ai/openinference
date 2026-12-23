"""
Shows the LangChain instrumentor composing with other instrumentors. A LangGraph agent calls
`ChatOpenAI` and a tool that makes an HTTP request, with three instrumentors active: this one,
the OpenInference OpenAI instrumentor, and the OpenTelemetry httpx instrumentor. Spans from
the other two are children of the LangChain span they were created in:

    LangGraph [CHAIN]
    ├── model [CHAIN]
    │   └── ChatOpenAI [LLM]              <- LangChain
    │       └── ChatCompletion [LLM]      <- OpenAI instrumentor
    │           └── POST                  <- httpx instrumentor
    ├── tools [CHAIN]
    │   └── get_weather [TOOL]            <- LangChain
    │       └── GET                       <- httpx instrumentor
    └── model [CHAIN]
        └── ChatOpenAI [LLM]
            └── ChatCompletion [LLM]
                └── POST

It needs no API key: a local server stands in for both the OpenAI API and the weather service.

1. Run a local OTLP collector such as Phoenix: `uvx arize-phoenix serve`
2. Install dependencies: `pip install -r requirements.txt`
3. Run this example: `python compose_with_other_instrumentors.py`
4. View the traces at http://localhost:6006 under the
   `langchain-compose-with-other-instrumentors` project.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any, Dict

import httpx
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.resource import ResourceAttributes

project_name = sys.argv[1] if len(sys.argv) > 1 else "langchain-compose-with-other-instrumentors"
endpoint = "http://localhost:6006/v1/traces"
tracer_provider = trace_sdk.TracerProvider(
    resource=Resource({ResourceAttributes.PROJECT_NAME: project_name})
)
tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint)))

LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
HTTPXClientInstrumentor().instrument(tracer_provider=tracer_provider)


def _completion(message: Dict[str, Any], finish_reason: str) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class _LocalServices(BaseHTTPRequestHandler):
    """Stands in for the OpenAI API (POST) and for a weather service (GET)."""

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if request["messages"][-1]["role"] == "tool":
            weather = request["messages"][-1]["content"]
            message = {"role": "assistant", "content": f"The weather in Paris is {weather}."}
            self._reply(_completion(message, "stop"))
        else:
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            self._reply(_completion(message, "tool_calls"))

    def do_GET(self) -> None:
        self._reply({"conditions": "sunny"})

    def _reply(self, body: Dict[str, Any]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalServices)
    Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather in a city."""
        response = httpx.get(f"{base_url}/weather", params={"city": city})
        return str(response.json()["conditions"])

    model = ChatOpenAI(
        model="gpt-4o-mini",
        base_url=f"{base_url}/v1",
        api_key="not-needed",
        # From openai 3 the SDK sends through `httpx2` by default, which the httpx
        # instrumentor does not patch. Passing an `httpx` client keeps the POST span.
        http_client=httpx.Client(),
    )
    agent = create_agent(model, tools=[get_weather])
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "How is the weather in Paris?"}]}
    )
    print(result["messages"][-1].content)
    server.shutdown()


if __name__ == "__main__":
    main()
