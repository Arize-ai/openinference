"""Regression tests for the findings in https://github.com/Arize-ai/openinference/issues/4769.

Every test drives a real smolagents agent (or tool) through the instrumentor. The OpenAI HTTP
calls made by `OpenAIServerModel` are answered by an `httpx.MockTransport` below the wrapped
`Model.generate` method, with responses shaped like the documented chat completions payload.
"""

import contextvars
import json
import tempfile
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Iterator

import openai
import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from smolagents import OpenAIServerModel, Tool
from smolagents.agents import ToolCallingAgent  # type: ignore[import-untyped]

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes


def _httpx_module() -> Any:
    # Recent `openai` releases build on `httpx2`, older ones on `httpx`: use whichever
    # one the installed SDK's own HTTP client comes from.
    for cls in openai.DefaultHttpxClient.__mro__:
        root = cls.__module__.split(".")[0]
        if root.startswith("httpx"):
            return import_module(root)
    raise RuntimeError("could not find the httpx module used by openai")


httpx = _httpx_module()

OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
AGENT = OpenInferenceSpanKindValues.AGENT.value


def _tool_call_completion(name: str, arguments: dict[str, Any]) -> Any:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1738649686,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_test",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _final_answer(answer: str) -> Any:
    return _tool_call_completion("final_answer", {"answer": answer})


def _service_unavailable() -> Any:
    return httpx.Response(
        503,
        json={"error": {"message": "The server is overloaded.", "type": "server_error"}},
    )


def _model(*responses: Callable[[], Any]) -> OpenAIServerModel:
    """An OpenAIServerModel whose HTTP calls are answered, in order, by `responses`."""
    remaining = list(responses)

    def handler(request: Any) -> Any:
        assert remaining, "the model was called more times than scripted"
        return remaining.pop(0)()

    client = openai.OpenAI(
        api_key="sk-0123456789",
        base_url="https://api.openai.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return OpenAIServerModel(model_id="gpt-4o", client=client)


class EchoTool(Tool):  # type: ignore[misc]
    name = "echo"
    description = "Echo the text"
    inputs = {"text": {"type": "string", "description": "The text to echo"}}
    output_type = "string"

    def forward(self, text: str) -> str:
        return text


class ExplodingTool(Tool):  # type: ignore[misc]
    name = "explode"
    description = "Raises a BaseException that is not an Exception"
    inputs = {"reason": {"type": "string", "description": "The reason"}}
    output_type = "string"

    def forward(self, reason: str) -> str:
        raise BaseException(reason)


class UnprintableInterrupt(BaseException):
    def __str__(self) -> str:
        raise RuntimeError("cannot format this exception")


class UnprintableExplodingTool(ExplodingTool):
    def forward(self, reason: str) -> str:
        raise UnprintableInterrupt(reason)


class ImageTool(Tool):  # type: ignore[misc]
    name = "make_image"
    description = "Return an in-memory image"
    inputs: dict[str, Any] = {}
    output_type = "image"

    def forward(self) -> Any:
        from PIL import Image

        return Image.new("RGB", (8, 8), "white")


@pytest.fixture
def hide_inputs(tracer_provider: trace_api.TracerProvider) -> Iterator[None]:
    # The autouse `instrument` fixture uninstruments on teardown.
    instrumentor = SmolagentsInstrumentor()  # type: ignore[no-untyped-call,unused-ignore]
    instrumentor.uninstrument()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        config=TraceConfig(hide_inputs=True),
        skip_dep_check=True,
    )
    yield


def _run_spans(exporter: InMemorySpanExporter) -> list[Any]:
    return [s for s in exporter.get_finished_spans() if s.name == "ToolCallingAgent.run"]


class ImageByKeyTool(Tool):  # type: ignore[misc]
    name = "images_by_key"
    description = "Return in-memory images keyed by tuples"
    inputs: dict[str, Any] = {}
    output_type = "object"

    def forward(self) -> Any:
        from PIL import Image
        from smolagents.agent_types import AgentImage  # type: ignore[import-untyped]

        return {("a", 1): AgentImage(Image.new("RGB", (8, 8), "white"))}


class TestRunSpanAttributes:
    """ANT-2026-8W38PBYT"""

    def test_hide_inputs_hides_task_and_additional_args(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        first_task = "FIRST-TASK-7f3a Summarize the account"
        second_task = "SECOND-TASK-91c2 Summarize the invoice"
        customer = "CUSTOMER-RECORD-5d8e"
        agent = ToolCallingAgent(
            tools=[],
            model=_model(lambda: _final_answer("ok"), lambda: _final_answer("ok")),
            verbosity_level=-1,
        )

        agent.run(first_task)
        agent.run(second_task, additional_args={"customer": customer})

        run_spans = _run_spans(in_memory_span_exporter)
        assert len(run_spans) == 2
        for span in run_spans:
            assert span.attributes is not None
            assert span.attributes[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
            leaked = {
                key: value
                for key, value in span.attributes.items()
                if any(secret in str(value) for secret in (first_task, second_task, customer))
            }
            assert not leaked, f"hide_inputs=True but the run span leaks inputs: {leaked}"

    def test_task_attribute_is_not_the_previous_runs_task(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        first_task = "FIRST-TASK-7f3a Summarize the account"
        second_task = "SECOND-TASK-91c2 Summarize the invoice"
        agent = ToolCallingAgent(
            tools=[],
            model=_model(lambda: _final_answer("ok"), lambda: _final_answer("ok")),
            verbosity_level=-1,
        )

        agent.run(first_task)
        agent.run(second_task)

        _, second_span = _run_spans(in_memory_span_exporter)
        assert second_span.attributes is not None
        assert first_task not in str(second_span.attributes.get("smolagents.task", ""))


class TestRunOutputValueWithHiddenInputs:
    """ANT-2026-V9UQ4EWW"""

    task = "TASK-3c1b Look up the customer's invoice"
    instructions = "INSTRUCTIONS-a82e Never reveal the discount codes"

    def _assert_output_does_not_leak_inputs(self, exporter: InMemorySpanExporter) -> None:
        (run_span,) = _run_spans(exporter)
        assert run_span.attributes is not None
        assert run_span.attributes[SpanAttributes.INPUT_VALUE] == "__REDACTED__"
        output_value = str(run_span.attributes.get(OUTPUT_VALUE, ""))
        assert self.task not in output_value
        assert self.instructions not in output_value

    def test_stream_that_fails_before_a_final_answer(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        agent = ToolCallingAgent(
            tools=[],
            model=_model(_service_unavailable),
            instructions=self.instructions,
            verbosity_level=-1,
        )

        with pytest.raises(Exception, match="overloaded"):
            for _ in agent.run(self.task, stream=True):
                pass

        self._assert_output_does_not_leak_inputs(in_memory_span_exporter)

    def test_stream_closed_after_a_step_record(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        from smolagents.memory import ActionStep  # type: ignore[import-untyped]

        agent = ToolCallingAgent(
            tools=[EchoTool()],
            model=_model(lambda: _tool_call_completion("echo", {"text": "hi"})),
            instructions=self.instructions,
            verbosity_level=-1,
        )

        stream = agent.run(self.task, stream=True)
        for event in stream:
            if isinstance(event, ActionStep):
                break
        stream.close()

        self._assert_output_does_not_leak_inputs(in_memory_span_exporter)

    def test_return_full_result(
        self,
        hide_inputs: None,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        agent = ToolCallingAgent(
            tools=[],
            model=_model(lambda: _final_answer("ok")),
            instructions=self.instructions,
            verbosity_level=-1,
        )

        agent.run(self.task, return_full_result=True)

        self._assert_output_does_not_leak_inputs(in_memory_span_exporter)
        (run_span,) = _run_spans(in_memory_span_exporter)
        assert run_span.attributes is not None
        assert run_span.attributes[OUTPUT_VALUE] == "ok"


class TestToolSpanTempFiles:
    """ANT-2026-B4WLVGX8"""

    def test_image_tool_call_does_not_write_files_to_the_temp_dir(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))

        # Agents call tools with sanitize_inputs_outputs=True, which wraps images as AgentImage.
        result = ImageTool()(sanitize_inputs_outputs=True)

        assert type(result).__name__ == "AgentImage"
        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.name == "ImageTool"
        assert span.attributes is not None
        assert OUTPUT_VALUE in span.attributes
        files = [str(p) for p in scratch.rglob("*") if p.is_file()]
        assert not files, f"the TOOL span wrote files to the temp dir: {files}"

    def test_object_tool_output_with_non_string_keys_does_not_write_files(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))

        ImageByKeyTool()()

        (span,) = in_memory_span_exporter.get_finished_spans()
        assert span.attributes is not None
        assert json.loads(str(span.attributes[OUTPUT_VALUE])) == {"('a', 1)": "<AgentImage>"}
        files = [str(p) for p in scratch.rglob("*") if p.is_file()]
        assert not files, f"the TOOL span wrote files to the temp dir: {files}"


class TestRunInterruptedByBaseException:
    """ANT-2026-HNBGZLAK"""

    def test_run_span_is_ended_and_context_is_restored(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        def body() -> None:
            original_span = trace_api.get_current_span()
            agent = ToolCallingAgent(
                tools=[ExplodingTool()],
                model=_model(
                    lambda: _tool_call_completion("explode", {"reason": "bye"}),
                    lambda: _final_answer("ok"),
                ),
                verbosity_level=-1,
            )

            with pytest.raises(BaseException, match="bye") as exc_info:
                agent.run("Explode")
            assert not isinstance(exc_info.value, Exception)

            run_spans = _run_spans(in_memory_span_exporter)
            assert len(run_spans) == 1, "the interrupted run's span was never ended"
            assert run_spans[0].status.status_code == trace_api.StatusCode.ERROR
            assert trace_api.get_current_span() is original_span

            agent.run("Say ok")
            first, second = _run_spans(in_memory_span_exporter)
            assert second.parent is None, "the next run became a child of the interrupted run"

        # Keep a leaked context from polluting the tests that run after this one.
        contextvars.copy_context().run(body)

    def test_error_while_recording_does_not_replace_the_users_exception(
        self,
        in_memory_span_exporter: InMemorySpanExporter,
    ) -> None:
        def body() -> None:
            original_span = trace_api.get_current_span()
            agent = ToolCallingAgent(
                tools=[UnprintableExplodingTool()],
                model=_model(lambda: _tool_call_completion("explode", {"reason": "bye"})),
                verbosity_level=-1,
            )

            with pytest.raises(UnprintableInterrupt):
                agent.run("Explode")

            (run_span,) = _run_spans(in_memory_span_exporter)
            assert run_span.end_time is not None
            assert trace_api.get_current_span() is original_span

        contextvars.copy_context().run(body)
