import logging
from typing import Any, Collection

from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.trace import get_tracer, get_tracer_provider
from wrapt import wrap_function_wrapper

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.google_genai.package import _instruments
from openinference.instrumentation.google_genai.version import __version__

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _import_interactions_resources() -> Any:
    """Resolve the google-genai interactions resource classes.

    google-genai relocated and renamed these private classes in 2.x: the resource
    classes moved from ``google.genai._interactions.resources`` (``InteractionsResource``
    and ``AsyncInteractionsResource``) to ``google.genai._gaos.google_genai``
    (``GeminiNextGenInteractions`` and ``AsyncGeminiNextGenInteractions``). Both still
    expose ``create``/``get`` and back ``client.interactions``.

    Returns a tuple of ``(sync_class, async_class, module_path, sync_name, async_name)``.
    """
    try:
        from google.genai._interactions.resources import (
            AsyncInteractionsResource,
            InteractionsResource,
        )

        return (
            InteractionsResource,
            AsyncInteractionsResource,
            "google.genai._interactions.resources",
            "InteractionsResource",
            "AsyncInteractionsResource",
        )
    except ModuleNotFoundError:
        from google.genai._gaos.google_genai import (
            AsyncGeminiNextGenInteractions,
            GeminiNextGenInteractions,
        )

        return (
            GeminiNextGenInteractions,
            AsyncGeminiNextGenInteractions,
            "google.genai._gaos.google_genai",
            "GeminiNextGenInteractions",
            "AsyncGeminiNextGenInteractions",
        )


def _import_decisions_resources() -> Any:
    """Resolve the google-genai decisions resource classes.

    The Gemini Decisions API (``client.decisions.create``) is served by Speakeasy-generated
    classes added in google-genai 3.2: ``GeminiNextGenDecisions`` and
    ``AsyncGeminiNextGenDecisions`` in ``google.genai._gaos.google_genai``. Both override
    ``create``. Older versions have no decisions resource, so the import fails and the caller
    skips decisions tracing.

    Returns a tuple of ``(sync_class, async_class, module_path, sync_name, async_name)``.
    """
    from google.genai._gaos.google_genai import (
        AsyncGeminiNextGenDecisions,
        GeminiNextGenDecisions,
    )

    return (
        GeminiNextGenDecisions,
        AsyncGeminiNextGenDecisions,
        "google.genai._gaos.google_genai",
        "GeminiNextGenDecisions",
        "AsyncGeminiNextGenDecisions",
    )


class GoogleGenAIInstrumentor(BaseInstrumentor):
    """
    An instrumentor for `google-genai`
    """

    __slots__ = (
        "_original_embed_content",
        "_original_async_embed_content",
        "_original_generate_content",
        "_original_async_generate_content",
        "_original_generate_content_stream",
        "_original_async_generate_content_stream",
        "_original_create_interactions_resource",
        "_original_get_interactions_resource",
        "_original_async_create_interactions_resource",
        "_original_async_get_interactions_resource",
        "_original_create_decisions_resource",
        "_original_async_create_decisions_resource",
        "_original_create_caches",
        "_original_async_create_caches",
        "_original_api_request",
        "_original_api_request_streamed",
        "_original_api_async_request",
        "_original_api_async_request_streamed",
        "_original_live_methods",
        "_tracer",
    )

    def __init__(self) -> None:
        # BaseInstrumentor.__new__ is unannotated, so without a typed __init__ mypy treats
        # GoogleGenAIInstrumentor() as an untyped call
        super().__init__()

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        if not (tracer_provider := kwargs.get("tracer_provider")):
            tracer_provider = get_tracer_provider()
        if not (config := kwargs.get("config")):
            config = TraceConfig()
        else:
            assert isinstance(config, TraceConfig)
        self._tracer = OITracer(
            get_tracer(__name__, __version__, tracer_provider),
            config=config,
        )

        try:
            from google.genai.caches import AsyncCaches, Caches
            from google.genai.models import AsyncModels, Models

            (
                InteractionsResource,
                AsyncInteractionsResource,
                interactions_module,
                interactions_sync_name,
                interactions_async_name,
            ) = _import_interactions_resources()
        except ImportError as err:
            raise Exception(
                "Could not import google-genai. Please install with `pip install google-genai`."
            ) from err
        from openinference.instrumentation.google_genai._wrappers import (
            _AsyncCreateCachesWrapper,
            _AsyncCreateInteractionWrapper,
            _AsyncEmbedContentWrapper,
            _AsyncGenerateContentStream,
            _AsyncGenerateContentWrapper,
            _AsyncGetInteractionWrapper,
            _SyncCreateCachesWrapper,
            _SyncCreateInteractionWrapper,
            _SyncEmbedContentWrapper,
            _SyncGenerateContent,
            _SyncGenerateContentStream,
            _SyncGetInteractionWrapper,
        )

        self._original_create_interactions_resource = InteractionsResource.create
        wrap_function_wrapper(
            interactions_module,
            f"{interactions_sync_name}.create",
            _SyncCreateInteractionWrapper(tracer=self._tracer),
        )
        self._original_get_interactions_resource = InteractionsResource.get
        wrap_function_wrapper(
            interactions_module,
            f"{interactions_sync_name}.get",
            _SyncGetInteractionWrapper(tracer=self._tracer),
        )

        self._original_create_caches = Caches.create
        wrap_function_wrapper(
            "google.genai.caches",
            "Caches.create",
            _SyncCreateCachesWrapper(tracer=self._tracer),
        )

        self._original_async_create_caches = AsyncCaches.create
        wrap_function_wrapper(
            "google.genai.caches",
            "AsyncCaches.create",
            _AsyncCreateCachesWrapper(tracer=self._tracer),
        )

        self._original_embed_content = Models.embed_content
        wrap_function_wrapper(
            "google.genai.models",
            "Models.embed_content",
            _SyncEmbedContentWrapper(tracer=self._tracer),
        )

        self._original_async_embed_content = AsyncModels.embed_content
        wrap_function_wrapper(
            "google.genai.models",
            "AsyncModels.embed_content",
            _AsyncEmbedContentWrapper(tracer=self._tracer),
        )

        self._original_generate_content = Models.generate_content
        wrap_function_wrapper(
            "google.genai.models",
            "Models.generate_content",
            _SyncGenerateContent(tracer=self._tracer),
        )

        self._original_async_generate_content = AsyncModels.generate_content
        wrap_function_wrapper(
            "google.genai.models",
            "AsyncModels.generate_content",
            _AsyncGenerateContentWrapper(tracer=self._tracer),
        )

        self._original_generate_content_stream = Models.generate_content_stream
        wrap_function_wrapper(
            "google.genai.models",
            "Models.generate_content_stream",
            _SyncGenerateContentStream(tracer=self._tracer),
        )

        self._original_async_generate_content_stream = AsyncModels.generate_content_stream
        wrap_function_wrapper(
            "google.genai.models",
            "AsyncModels.generate_content_stream",
            _AsyncGenerateContentStream(tracer=self._tracer),
        )
        self._original_async_create_interactions_resource = AsyncInteractionsResource.create
        wrap_function_wrapper(
            interactions_module,
            f"{interactions_async_name}.create",
            _AsyncCreateInteractionWrapper(tracer=self._tracer),
        )
        self._original_async_get_interactions_resource = AsyncInteractionsResource.get
        wrap_function_wrapper(
            interactions_module,
            f"{interactions_async_name}.get",
            _AsyncGetInteractionWrapper(tracer=self._tracer),
        )

        from google.genai._api_client import BaseApiClient

        from openinference.instrumentation.google_genai._context import (
            _CapturedRequestWrapper,
        )

        self._original_api_request = BaseApiClient.request
        wrap_function_wrapper(
            "google.genai._api_client",
            "BaseApiClient.request",
            _CapturedRequestWrapper(),
        )

        self._original_api_request_streamed = BaseApiClient.request_streamed
        wrap_function_wrapper(
            "google.genai._api_client",
            "BaseApiClient.request_streamed",
            _CapturedRequestWrapper(),
        )

        self._original_api_async_request = BaseApiClient.async_request
        wrap_function_wrapper(
            "google.genai._api_client",
            "BaseApiClient.async_request",
            _CapturedRequestWrapper(),
        )

        self._original_api_async_request_streamed = BaseApiClient.async_request_streamed
        wrap_function_wrapper(
            "google.genai._api_client",
            "BaseApiClient.async_request_streamed",
            _CapturedRequestWrapper(),
        )

        # Decisions (client.decisions.create) only exists in google-genai >= 3.2. The package
        # floor is >= 2.0.0, so guard the setup and leave the slots unset-to-None when the
        # resource is absent
        self._original_create_decisions_resource: Any = None
        self._original_async_create_decisions_resource: Any = None
        try:
            self._instrument_decisions()
        except (ImportError, AttributeError):
            logger.debug(
                "google-genai decisions resource not found; decisions.create tracing is "
                "disabled (requires google-genai >= 3.2)"
            )

        self._original_live_methods: list[tuple[Any, str, Any]] = []
        try:
            self._instrument_live()
        except Exception:
            logger.exception("Failed to instrument Live sessions")

    def _instrument_decisions(self) -> None:
        (
            DecisionsResource,
            AsyncDecisionsResource,
            decisions_module,
            decisions_sync_name,
            decisions_async_name,
        ) = _import_decisions_resources()

        from openinference.instrumentation.google_genai._wrappers import (
            _AsyncCreateDecisionWrapper,
            _SyncCreateDecisionWrapper,
        )

        self._original_create_decisions_resource = DecisionsResource.create
        wrap_function_wrapper(
            decisions_module,
            f"{decisions_sync_name}.create",
            _SyncCreateDecisionWrapper(tracer=self._tracer),
        )

        self._original_async_create_decisions_resource = AsyncDecisionsResource.create
        wrap_function_wrapper(
            decisions_module,
            f"{decisions_async_name}.create",
            _AsyncCreateDecisionWrapper(tracer=self._tracer),
        )

    def _instrument_live(self) -> None:
        from google.genai import live
        from google.genai.live import AsyncLive, AsyncSession

        from openinference.instrumentation.google_genai._live import (
            SEND_WRAPPERS,
            _AsyncLiveConnectWrapper,
            _AsyncSessionCloseWrapper,
            _AsyncSessionContextUpdateWrapper,
            _AsyncSessionReceiveWrapper,
            _AsyncSessionSendWrapper,
            _ConnectConfigWrapper,
        )

        # (owner, attribute, path in google.genai.live, wrapper)
        wrappers: list[tuple[Any, str, str, Any]] = [
            (AsyncLive, "connect", "AsyncLive.connect", _AsyncLiveConnectWrapper(self._tracer)),
            (live, "_t_live_connect_config", "_t_live_connect_config", _ConnectConfigWrapper()),
            (AsyncSession, "_receive", "AsyncSession._receive", _AsyncSessionReceiveWrapper()),
            (AsyncSession, "close", "AsyncSession.close", _AsyncSessionCloseWrapper()),
            (
                AsyncSession,
                "send_context_update",
                "AsyncSession.send_context_update",
                _AsyncSessionContextUpdateWrapper(),
            ),
            *(
                (AsyncSession, name, f"AsyncSession.{name}", _AsyncSessionSendWrapper(record))
                for name, record in SEND_WRAPPERS.items()
            ),
        ]
        for owner, name, path, wrapper in wrappers:
            if not callable(original := vars(owner).get(name)):
                # send_context_update does not exist in older versions of google-genai
                if name != "send_context_update":
                    logger.warning(f"Live session tracing skips missing google.genai.live.{path}")
                continue
            self._original_live_methods.append((owner, name, original))
            wrap_function_wrapper("google.genai.live", path, wrapper)

    def _uninstrument(self, **kwargs: Any) -> None:
        from google.genai.caches import AsyncCaches, Caches
        from google.genai.models import AsyncModels, Models

        InteractionsResource, AsyncInteractionsResource = _import_interactions_resources()[:2]

        if self._original_embed_content is not None:
            setattr(Models, "embed_content", self._original_embed_content)

        if self._original_async_embed_content is not None:
            setattr(AsyncModels, "embed_content", self._original_async_embed_content)

        if self._original_generate_content is not None:
            setattr(Models, "generate_content", self._original_generate_content)

        if self._original_async_generate_content is not None:
            setattr(AsyncModels, "generate_content", self._original_async_generate_content)

        if self._original_generate_content_stream is not None:
            setattr(Models, "generate_content_stream", self._original_generate_content_stream)

        if self._original_create_caches is not None:
            setattr(Caches, "create", self._original_create_caches)

        if self._original_async_create_caches is not None:
            setattr(AsyncCaches, "create", self._original_async_create_caches)

        if self._original_async_generate_content_stream is not None:
            setattr(
                AsyncModels, "generate_content_stream", self._original_async_generate_content_stream
            )

        if self._original_async_create_interactions_resource is not None:
            setattr(
                AsyncInteractionsResource,
                "create",
                self._original_async_create_interactions_resource,
            )

        if self._original_async_get_interactions_resource is not None:
            setattr(
                AsyncInteractionsResource,
                "get",
                self._original_async_get_interactions_resource,
            )

        if self._original_create_interactions_resource is not None:
            setattr(InteractionsResource, "create", self._original_create_interactions_resource)

        if self._original_get_interactions_resource is not None:
            setattr(InteractionsResource, "get", self._original_get_interactions_resource)

        if (
            self._original_create_decisions_resource is not None
            or self._original_async_create_decisions_resource is not None
        ):
            try:
                DecisionsResource, AsyncDecisionsResource = _import_decisions_resources()[:2]
            except (ImportError, AttributeError):
                DecisionsResource = AsyncDecisionsResource = None
            if (
                DecisionsResource is not None
                and self._original_create_decisions_resource is not None
            ):
                setattr(DecisionsResource, "create", self._original_create_decisions_resource)
            if (
                AsyncDecisionsResource is not None
                and self._original_async_create_decisions_resource is not None
            ):
                setattr(
                    AsyncDecisionsResource,
                    "create",
                    self._original_async_create_decisions_resource,
                )

        from google.genai._api_client import BaseApiClient

        if self._original_api_request is not None:
            setattr(BaseApiClient, "request", self._original_api_request)

        if self._original_api_request_streamed is not None:
            setattr(BaseApiClient, "request_streamed", self._original_api_request_streamed)

        if self._original_api_async_request is not None:
            setattr(BaseApiClient, "async_request", self._original_api_async_request)

        if self._original_api_async_request_streamed is not None:
            setattr(
                BaseApiClient, "async_request_streamed", self._original_api_async_request_streamed
            )

        for cls, name, original in getattr(self, "_original_live_methods", None) or ():
            setattr(cls, name, original)
        self._original_live_methods = []
