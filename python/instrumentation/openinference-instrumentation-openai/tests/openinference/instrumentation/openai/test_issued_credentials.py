"""Credentials that the API issues in a response must not be exported in a span.

The instrumentor wraps `OpenAI.request`, so every endpoint gets a span, and `output.value` is the
whole response serialized. For the endpoints that mint a key, that puts a working secret in the
trace with the default configuration.
"""

import json
from importlib.util import find_spec
from typing import Any, Dict

import httpx
import openai
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes

_OPENINFERENCE_SCOPE = "openinference.instrumentation.openai"
_REALTIME_SECRET = "ek_SECRET-REALTIME-CLIENT-SECRET-91a7"
_CHATKIT_SECRET = "cksk_SECRET-CHATKIT-CLIENT-SECRET-5d3e"
_ADMIN_KEY = "sk-admin-SECRET-ADMIN-API-KEY-0b6c"
_SERVICE_ACCOUNT_KEY = "sk-svcacct-SECRET-SERVICE-ACCOUNT-KEY-7e21"
_SIGNING_SECRET = "whsec_SECRET-WEBHOOK-SIGNING-SECRET-3f88"

# The admin and webhook endpoints are only in newer SDKs (e.g. openai 3.69).
_requires_admin_api = pytest.mark.skipif(
    not hasattr(openai.OpenAI, "admin"), reason="The admin API requires a newer openai"
)
_requires_webhook_endpoints = pytest.mark.skipif(
    find_spec("openai.types.webhooks.webhook_endpoint_with_secret") is None,
    reason="Creating webhook endpoints requires a newer openai",
)


def _client(body: Dict[str, Any], **client_options: Any) -> openai.OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )

    return openai.OpenAI(
        api_key="sk-",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]  # httpx2 on openai>=3
        **client_options,
    )


def _openai_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name == _OPENINFERENCE_SCOPE
    ]
    assert len(spans) == 1
    return spans[0]


def _assert_secret_not_in_span(span: ReadableSpan, secret: str) -> None:
    attributes = dict(span.attributes or {})
    # The span is still there and still records the response.
    assert attributes.get(SpanAttributes.OUTPUT_VALUE)
    leaked = [key for key, value in attributes.items() if secret in str(value)]
    assert not leaked, f"{secret} leaked through {leaked}"


def test_realtime_client_secret_is_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = _client(
        {
            "value": _REALTIME_SECRET,
            "expires_at": 1893456000,
            "session": {"type": "realtime", "model": "gpt-realtime", "object": "realtime.session"},
        }
    )
    response = client.realtime.client_secrets.create(
        session={"type": "realtime", "model": "gpt-realtime"}
    )
    assert response.value == _REALTIME_SECRET
    _assert_secret_not_in_span(_openai_span(in_memory_span_exporter), _REALTIME_SECRET)


def test_chatkit_session_client_secret_is_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = _client(
        {
            "id": "cksess_1",
            "object": "chatkit.session",
            "client_secret": _CHATKIT_SECRET,
            "expires_at": 1893456000,
            "max_requests_per_1_minute": 10,
            "rate_limits": {"max_requests_per_1_minute": 10},
            "status": "active",
            "user": "user_1",
            "workflow": {
                "id": "wf_1",
                "version": "1",
                "state_variables": None,
                "tracing": {"enabled": True},
            },
            "chatkit_configuration": {
                "automatic_thread_titling": {"enabled": True},
                "file_upload": {"enabled": False},
                "history": {"enabled": True, "recent_threads": None},
            },
        }
    )
    response = client.beta.chatkit.sessions.create(user="user_1", workflow={"id": "wf_1"})
    assert response.client_secret == _CHATKIT_SECRET
    _assert_secret_not_in_span(_openai_span(in_memory_span_exporter), _CHATKIT_SECRET)


@_requires_admin_api
def test_admin_api_key_is_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client: Any = _client(
        {
            "id": "key_1",
            "created_at": 1,
            "object": "organization.admin_api_key",
            "owner": {"id": "user_1", "type": "user"},
            "redacted_value": "sk-admin...0b6c",
            "name": "ops",
            "value": _ADMIN_KEY,
        },
        admin_api_key="sk-admin-test",
    )
    response = client.admin.organization.admin_api_keys.create(name="ops")
    assert response.value == _ADMIN_KEY
    _assert_secret_not_in_span(_openai_span(in_memory_span_exporter), _ADMIN_KEY)


@_requires_admin_api
def test_service_account_api_key_is_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client: Any = _client(
        {
            "id": "svc_1",
            "created_at": 1,
            "name": "bot",
            "object": "organization.project.service_account",
            "role": "member",
            "api_key": {
                "id": "key_2",
                "created_at": 1,
                "name": "bot",
                "object": "organization.project.service_account.api_key",
                "value": _SERVICE_ACCOUNT_KEY,
            },
        },
        admin_api_key="sk-admin-test",
    )
    response = client.admin.organization.projects.service_accounts.create("proj_1", name="bot")
    assert response.api_key.value == _SERVICE_ACCOUNT_KEY
    _assert_secret_not_in_span(_openai_span(in_memory_span_exporter), _SERVICE_ACCOUNT_KEY)


@_requires_webhook_endpoints
def test_webhook_signing_secret_is_not_exported(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client: Any = _client(
        {
            "id": "we_1",
            "created_at": 1,
            "event_types": ["response.completed"],
            "name": "hook",
            "object": "webhook_endpoint",
            "signing_secret": _SIGNING_SECRET,
            "url": "https://example.com/hook",
        }
    )
    response = client.webhooks.create(
        event_types=["response.completed"], name="hook", url="https://example.com/hook"
    )
    assert response.signing_secret == _SIGNING_SECRET
    _assert_secret_not_in_span(_openai_span(in_memory_span_exporter), _SIGNING_SECRET)
