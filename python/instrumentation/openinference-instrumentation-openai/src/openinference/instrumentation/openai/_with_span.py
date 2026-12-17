import logging
import re
import traceback
from typing import Optional

from opentelemetry import trace as trace_api
from opentelemetry.semconv.attributes.exception_attributes import EXCEPTION_STACKTRACE
from opentelemetry.util.types import Attributes

from openinference.instrumentation import REDACTED_VALUE

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# h11 rejects a header value that has, e.g., a trailing newline and quotes the whole value, as a
# bytes repr on one line, in its error, which the SDK chains to the error it raises. For the
# Authorization header, that value is the API key. The rest of the line is redacted: matching the
# quoted value exactly would let a crafted message (e.g. an error body from the endpoint, which is
# quoted in the stacktrace too) make the match backtrack for a long time.
_ILLEGAL_HEADER_VALUE = re.compile(r"(Illegal header value )[^\r\n]*")


def _redact_header_values(text: str) -> str:
    return _ILLEGAL_HEADER_VALUE.sub(rf"\g<1>{REDACTED_VALUE}", text)


def _redacted_exception_attributes(exception: BaseException) -> Optional[Attributes]:
    """
    The exception event attributes to override, with any rejected header values in the exception
    chain redacted, or None if the chain quotes none.
    """
    stacktrace = "".join(
        traceback.format_exception(type(exception), exception, exception.__traceback__)
    )
    if (redacted_stacktrace := _redact_header_values(stacktrace)) == stacktrace:
        return None
    return {EXCEPTION_STACKTRACE: redacted_stacktrace}


class _WithSpan:
    __slots__ = (
        "_span",
        "_context_attributes",
        "_extra_attributes",
        "_is_finished",
    )

    def __init__(
        self,
        span: trace_api.Span,
        context_attributes: Attributes = None,
        extra_attributes: Attributes = None,
    ) -> None:
        self._span = span
        self._context_attributes = context_attributes
        self._extra_attributes = extra_attributes
        try:
            self._is_finished = not self._span.is_recording()
        except Exception:
            logger.exception("Failed to check if span is recording")
            self._is_finished = True

    @property
    def is_finished(self) -> bool:
        return self._is_finished

    def record_exception(self, exception: BaseException) -> None:
        if self._is_finished:
            return
        try:
            self._span.record_exception(
                exception, attributes=_redacted_exception_attributes(exception)
            )
        except Exception:
            logger.exception("Failed to record exception on span")

    def add_event(self, name: str) -> None:
        if self._is_finished:
            return
        try:
            self._span.add_event(name)
        except Exception:
            logger.exception("Failed to add event to span")

    def finish_tracing(
        self,
        status: Optional[trace_api.Status] = None,
        attributes: Attributes = None,
        extra_attributes: Attributes = None,
    ) -> None:
        if self._is_finished:
            return
        for mapping in (
            attributes,
            self._context_attributes,
            self._extra_attributes,
            extra_attributes,
        ):
            if not mapping:
                continue
            for key, value in mapping.items():
                if value is None:
                    continue
                try:
                    self._span.set_attribute(key, value)
                except Exception:
                    logger.exception("Failed to set attribute on span")
        if status is not None:
            try:
                self._span.set_status(status=status)
            except Exception:
                logger.exception("Failed to set status code on span")
        try:
            self._span.end()
        except Exception:
            logger.exception("Failed to end span")
        self._is_finished = True
