from typing import Any

from google.adk.models.llm_request import LlmRequest
from google.genai import types

from openinference.instrumentation.google_adk._wrappers import _TraceCallLlm


class _Span:
    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


def test_parallel_function_responses_do_not_overwrite_the_next_message() -> None:
    llm_request = LlmRequest(
        contents=[
            types.Content(role="user", parts=[types.Part(text="q")]),
            types.Content(
                role="model",
                parts=[
                    types.Part(function_call=types.FunctionCall(id="a", name="tool_a", args={})),
                    types.Part(function_call=types.FunctionCall(id="b", name="tool_b", args={})),
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="a", name="tool_a", response={"result": "A"}
                        )
                    ),
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="b", name="tool_b", response={"result": "B"}
                        )
                    ),
                ],
            ),
            types.Content(role="model", parts=[types.Part(text="done")]),
        ]
    )
    span = _Span()

    _TraceCallLlm._derive_request_attributes(span, llm_request)

    attributes = span.attributes
    assert attributes["llm.input_messages.2.message.role"] == "tool"
    assert attributes["llm.input_messages.2.message.tool_call_id"] == "a"
    assert attributes["llm.input_messages.3.message.role"] == "tool"
    assert attributes["llm.input_messages.3.message.tool_call_id"] == "b"
    assert attributes["llm.input_messages.3.message.content"] == '{"result": "B"}'
    assert attributes["llm.input_messages.4.message.role"] == "model"
    assert attributes["llm.input_messages.4.message.contents.0.message_content.text"] == "done"
    assert not any(key.startswith("llm.input_messages.3.message.contents.") for key in attributes)


def test_text_after_a_function_response_does_not_overwrite_the_next_message() -> None:
    llm_request = LlmRequest(
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="a", name="tool_a", response={"result": "A"}
                        )
                    ),
                    types.Part(text="note"),
                ],
            ),
            types.Content(role="model", parts=[types.Part(text="done")]),
        ]
    )
    span = _Span()

    _TraceCallLlm._derive_request_attributes(span, llm_request)

    attributes = span.attributes
    assert attributes["llm.input_messages.0.message.role"] == "tool"
    assert attributes["llm.input_messages.1.message.role"] == "user"
    assert attributes["llm.input_messages.1.message.contents.0.message_content.text"] == "note"
    assert attributes["llm.input_messages.2.message.role"] == "model"
    assert attributes["llm.input_messages.2.message.contents.0.message_content.text"] == "done"


def test_text_before_and_between_function_responses_keeps_the_part_order() -> None:
    llm_request = LlmRequest(
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text="first"),
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="a", name="tool_a", response={"result": "A"}
                        )
                    ),
                    types.Part(text="middle"),
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="b", name="tool_b", response={"result": "B"}
                        )
                    ),
                ],
            ),
            types.Content(role="model", parts=[types.Part(text="done")]),
        ]
    )
    span = _Span()

    _TraceCallLlm._derive_request_attributes(span, llm_request)

    attributes = span.attributes
    assert attributes["llm.input_messages.0.message.role"] == "user"
    assert attributes["llm.input_messages.0.message.contents.0.message_content.text"] == "first"
    assert attributes["llm.input_messages.1.message.role"] == "tool"
    assert attributes["llm.input_messages.1.message.tool_call_id"] == "a"
    assert attributes["llm.input_messages.2.message.role"] == "user"
    assert attributes["llm.input_messages.2.message.contents.0.message_content.text"] == "middle"
    assert attributes["llm.input_messages.3.message.role"] == "tool"
    assert attributes["llm.input_messages.3.message.tool_call_id"] == "b"
    assert attributes["llm.input_messages.4.message.role"] == "model"
    assert attributes["llm.input_messages.4.message.contents.0.message_content.text"] == "done"


def test_image_passed_by_uri_is_recorded() -> None:
    llm_request = LlmRequest(
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text="What is this?"),
                    types.Part.from_uri(
                        file_uri="https://example.com/cat.png", mime_type="image/png"
                    ),
                ],
            ),
        ]
    )
    span = _Span()

    _TraceCallLlm._derive_request_attributes(span, llm_request)

    attributes = span.attributes
    prefix = "llm.input_messages.0.message.contents"
    assert attributes[f"{prefix}.0.message_content.text"] == "What is this?"
    assert attributes[f"{prefix}.1.message_content.type"] == "image"
    assert attributes[f"{prefix}.1.message_content.image.image.url"] == (
        "https://example.com/cat.png"
    )


def test_file_uri_that_is_not_an_image_is_not_recorded_as_one() -> None:
    llm_request = LlmRequest(
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_uri(
                        file_uri="https://example.com/report.pdf", mime_type="application/pdf"
                    ),
                ],
            ),
        ]
    )
    span = _Span()

    _TraceCallLlm._derive_request_attributes(span, llm_request)

    assert not any(".message.contents." in key for key in span.attributes)
