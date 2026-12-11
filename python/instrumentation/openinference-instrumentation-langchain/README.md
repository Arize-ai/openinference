# OpenInference LangChain Instrumentation

Python auto-instrumentation library for LangChain.

These traces are fully OpenTelemetry compatible and can be sent to an OpenTelemetry collector for viewing, such as [Arize Phoenix](https://github.com/Arize-ai/phoenix) or [Arize AX](https://arize.com/products/ax?utm_source=docs&utm_medium=web&utm_content=openinference).

[![pypi](https://badge.fury.io/py/openinference-instrumentation-langchain.svg)](https://pypi.org/project/openinference-instrumentation-langchain/)

## Compatibility

This instrumentation works with:
- **LangChain 1.x** (`langchain>=1.0.0`): Modern agent framework built on LangGraph
- **LangChain Classic** (`langchain-classic>=1.0.0`): Legacy chains and tools (formerly `langchain 0.x`)
- All LangChain partner packages (`langchain-openai`, `langchain-anthropic`, `langchain-google-vertexai`, etc.)

The instrumentation hooks into `langchain-core`, which is the shared foundation used by all LangChain packages.

## Installation

### For LangChain 1.x (Recommended for New Projects)

```shell
pip install openinference-instrumentation-langchain langchain langchain-openai
```

### For LangChain Classic (Legacy Applications)

```shell
pip install openinference-instrumentation-langchain langchain-classic langchain-openai
```

### For Both (Migration Scenarios)

```shell
pip install openinference-instrumentation-langchain langchain langchain-classic langchain-openai
```

## Quickstart

### Example with LangChain 1.x (New Agent Framework)

Install packages needed for this demonstration.

```shell
pip install openinference-instrumentation-langchain langchain langchain-openai arize-phoenix opentelemetry-sdk opentelemetry-exporter-otlp
```

Start the Phoenix app in the background as a collector. By default, it listens on `http://localhost:6006`. You can visit the app via a browser at the same address.

The Phoenix app does not send data over the internet. It only operates locally on your machine.

```shell
python -m phoenix.server.main serve
```

The following Python code sets up the `LangChainInstrumentor` to trace `langchain` and send the traces to Phoenix at the endpoint shown below.

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace as trace_api
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

endpoint = "http://127.0.0.1:6006/v1/traces"
tracer_provider = trace_sdk.TracerProvider()
trace_api.set_tracer_provider(tracer_provider)
tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint)))
tracer_provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

LangChainInstrumentor().instrument()
```

To demonstrate tracing, we'll create a simple agent. First, configure your OpenAI credentials.

```python
import os

os.environ["OPENAI_API_KEY"] = "<your openai key>"
```

Now we can create an agent and run it.

```python
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"The weather in {city} is sunny!"

model = ChatOpenAI(model="gpt-4")
agent = create_agent(model, tools=[get_weather])
result = agent.invoke({"messages": [{"role": "user", "content": "What's the weather in Paris?"}]})
print(result)
```

### Example with LangChain Classic (Legacy Chains)

For legacy applications using LangChain Classic:

```python
from langchain_classic.chains import LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAI

# ... (same instrumentation setup as above)

prompt_template = "Tell me a {adjective} joke"
prompt = PromptTemplate(input_variables=["adjective"], template=prompt_template)
llm = LLMChain(llm=OpenAI(), prompt=prompt, metadata={"category": "jokes"})
completion = llm.predict(adjective="funny", metadata={"variant": "funny"})
print(completion)
```

Visit the Phoenix app at `http://localhost:6006` to see the traces.

## Composing with Other Instrumentation

While the body of a LangChain run executes (a tool, a chat model or LLM call, a retriever, a `RunnableLambda`, a LangGraph node), the span of that run is the current OpenTelemetry span. Spans created inside it, whether by another instrumentor (e.g. `httpx`, `requests`, an LLM SDK) or by your own `tracer.start_as_current_span(...)`, are therefore children of the LangChain span:

```
fetch (TOOL)
└── GET (httpx)
```

LangChain reports runs through callbacks, which may start and end a run in different threads or tasks, so the context is not attached there. Instead the instrumentor wraps the LangChain functions that execute a run, and attaches and detaches the context around that execution. This relies on LangChain internals; where one of them is missing in the installed version, that boundary is skipped and spans created inside it fall back to the enclosing span.

[`examples/compose_with_other_instrumentors.py`](examples/compose_with_other_instrumentors.py) runs an agent with this instrumentor, the OpenInference OpenAI instrumentor and the OpenTelemetry httpx instrumentor together. It needs no API key.

### Token counts when an LLM SDK instrumentor is also active

If the instrumentor of the model's SDK is active too (e.g. `openinference-instrumentation-openai`; `phoenix.otel.register(auto_instrument=True)` enables every installed instrumentor), its LLM span is a child of the LangChain LLM span, and both record the token counts of the same call. Each span's own counts are correct, but a backend that sums token counts over a span's descendants, as Phoenix does for cumulative token counts, reports twice the real usage on the LangChain LLM span and its ancestors. To avoid this, instrument either LangChain or the SDK, not both.

### HTTP spans under a model call

The OpenTelemetry httpx instrumentor only patches `httpx`, so it sees no requests from SDKs built on `httpx2`: `openai` 3 by default, and `anthropic` 2 always. For OpenAI, give the model an `httpx` client to get the HTTP span: `ChatOpenAI(..., http_client=httpx.Client())`. The Anthropic SDK rejects `httpx` clients, so there is no equivalent for it.

Before Python 3.11, asyncio tasks cannot be given a context, so coroutines that LangChain or LangGraph schedule as tasks (e.g. async LangGraph nodes) do not see the span, just as they do not see LangChain's own config.

## More Info

* [More info on OpenInference and Phoenix](https://docs.arize.com/phoenix)
* [More info on OpenInference and Arize AX](https://arize.com/products/ax?utm_source=docs&utm_medium=web&utm_content=openinference)
* [How to customize spans to track sessions, metadata, etc.](https://github.com/Arize-ai/openinference/tree/main/python/openinference-instrumentation#customizing-spans)
* [How to account for private information and span payload customization](https://github.com/Arize-ai/openinference/tree/main/python/openinference-instrumentation#tracing-configuration)