import math
from typing import Any

import pytest
from google.cloud import aiplatform_v1beta1 as v1beta1
from google.protobuf.struct_pb2 import Struct
from opentelemetry.sdk.trace import Tracer
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openinference.instrumentation.vertexai._wrapper import _Wrapper


def _make_struct(key: str, value: float) -> Struct:
    s = Struct()
    s.fields[key].number_value = value
    return s


def _make_request_with_non_finite(value: float) -> v1beta1.GenerateContentRequest:
    return v1beta1.GenerateContentRequest(
        model="projects/p/locations/l/publishers/google/models/gemini-1.5-pro",
        contents=[
            v1beta1.Content(
                role="user",
                parts=[
                    v1beta1.Part(
                        function_response=v1beta1.FunctionResponse(
                            name="get_price",
                            response=_make_struct("price", value),
                        )
                    )
                ],
            )
        ],
    )


def _make_response_with_non_finite(value: float) -> v1beta1.GenerateContentResponse:
    return v1beta1.GenerateContentResponse(
        candidates=[
            v1beta1.Candidate(
                index=0,
                content=v1beta1.Content(
                    role="model",
                    parts=[
                        v1beta1.Part(
                            function_call=v1beta1.FunctionCall(
                                name="record_price",
                                args=_make_struct("price", value),
                            )
                        )
                    ],
                ),
            )
        ]
    )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_sync_request_with_non_finite_struct_does_not_raise(
    tracer: Tracer,
    in_memory_span_exporter: InMemorySpanExporter,
    value: float,
) -> None:
    wrapper = _Wrapper(tracer=tracer)
    expected_response = v1beta1.GenerateContentResponse()

    @wrapper
    def generate_content(request: Any) -> Any:
        return expected_response

    request = _make_request_with_non_finite(value)
    result = generate_content(request)
    assert result is expected_response

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.OK


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_sync_response_with_non_finite_struct_does_not_raise(
    tracer: Tracer,
    in_memory_span_exporter: InMemorySpanExporter,
    value: float,
) -> None:
    wrapper = _Wrapper(tracer=tracer)
    expected_response = _make_response_with_non_finite(value)

    @wrapper
    def generate_content(request: Any) -> Any:
        return expected_response

    request = v1beta1.GenerateContentRequest(
        model="projects/p/locations/l/publishers/google/models/gemini-1.5-pro",
    )
    result = generate_content(request)
    assert result is expected_response

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.OK


async def test_async_non_finite_struct_ends_span(
    tracer: Tracer,
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    wrapper = _Wrapper(tracer=tracer)
    expected_response = _make_response_with_non_finite(math.inf)

    @wrapper
    async def generate_content(request: Any) -> Any:
        return expected_response

    request = _make_request_with_non_finite(math.nan)
    result = await generate_content(request)
    assert result is expected_response

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.OK
