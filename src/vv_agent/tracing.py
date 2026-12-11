from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vv_agent.run_config import RunConfig

import json
import math
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar, Protocol


@dataclass(frozen=True, slots=True)
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: f"span_{uuid.uuid4().hex}")
    parent_id: str | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def finish(self, metadata: dict[str, Any] | None = None) -> Span:
        merged = dict(self.metadata)
        if metadata:
            merged.update(metadata)
        return replace(self, ended_at=time.time(), metadata=merged)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "started_at": self.started_at,
            "metadata": dict(self.metadata),
        }
        if self.parent_id is not None:
            payload["parent_id"] = self.parent_id
        if self.ended_at is not None:
            payload["ended_at"] = self.ended_at
        return payload


class TraceProcessor(Protocol):
    def on_span_start(self, span: Span) -> None: ...

    def on_span_end(self, span: Span) -> None: ...


class TraceSink(TraceProcessor, Protocol):
    def flush(self) -> None: ...


def _otel_dependency_error() -> RuntimeError:
    return RuntimeError("OpenTelemetry support requires the optional vv-agent[otel] extra")


class OpenTelemetryTraceProcessor:
    """Project structural :class:`Span` values into OpenTelemetry spans.

    The session projection deliberately contains no body or prompt fields.  This
    adapter preserves that boundary by forwarding only structural timing,
    parent relationship and fixed ``gen_ai.*`` semantic attributes. Arbitrary
    ``Span.metadata`` is never copied to OpenTelemetry attributes.
    """

    def __init__(self, tracer: Any | None = None, *, tracer_provider: Any | None = None, name: str = "vv-agent") -> None:
        self._trace_api = None
        if tracer is None or tracer_provider is not None:
            try:
                from opentelemetry import trace
            except ModuleNotFoundError as exc:
                raise _otel_dependency_error() from exc
            self._trace_api = trace
        if tracer is None:
            if tracer_provider is not None:
                tracer = tracer_provider.get_tracer(name)
            else:
                trace_api = self._trace_api
                assert trace_api is not None
                tracer = trace_api.get_tracer(name)
        self._tracer = tracer
        self._tracer_provider = tracer_provider
        self._spans: dict[str, Any] = {}

    @staticmethod
    def _timestamp(value: float | None) -> int | None:
        return None if value is None else int(value * 1_000_000_000)

    @staticmethod
    def _operation_name(span_name: str) -> str:
        return {"run": "invoke_agent", "agent": "invoke_agent", "tool": "execute_tool"}.get(span_name, span_name)

    def on_span_start(self, span: Span) -> None:
        context = None
        if span.parent_id is not None:
            parent = self._spans.get(span.parent_id)
            if parent is not None and self._trace_api is not None:
                context = self._trace_api.set_span_in_context(parent)
        kwargs: dict[str, Any] = {}
        started_at = self._timestamp(span.started_at)
        if started_at is not None:
            kwargs["start_time"] = started_at
        if context is not None:
            kwargs["context"] = context
        otel_span = self._tracer.start_span(span.name, **kwargs)
        set_attribute = getattr(otel_span, "set_attribute", None)
        if callable(set_attribute):
            set_attribute("gen_ai.operation.name", self._operation_name(span.name))
            set_attribute("gen_ai.system", "vv-agent")
        self._spans[span.span_id] = otel_span

    def on_span_end(self, span: Span) -> None:
        otel_span = self._spans.pop(span.span_id, None)
        if otel_span is None:
            return
        status = span.metadata.get("status")
        if status in {"failed", "error"} and self._trace_api is not None:
            with_status = getattr(otel_span, "set_status", None)
            if callable(with_status):
                with_status(self._trace_api.Status(self._trace_api.StatusCode.ERROR))
        elif status in {"completed", "ok"} and self._trace_api is not None:
            with_status = getattr(otel_span, "set_status", None)
            if callable(with_status):
                with_status(self._trace_api.Status(self._trace_api.StatusCode.OK))
        end_time = self._timestamp(span.ended_at)
        if end_time is None:
            otel_span.end()
        else:
            otel_span.end(end_time=end_time)

    def flush(self) -> None:
        force_flush = getattr(self._tracer_provider, "force_flush", None)
        if callable(force_flush):
            force_flush()


MetricAttributes = Mapping[str, str | int | float | bool]


class OpenTelemetryMetricRecorder:
    """Record W8 operational metrics through an OpenTelemetry ``Meter``.

    The meter is obtained lazily, so importing :mod:`vv_agent` never requires
    OpenTelemetry.  ``due_queue_depth`` is represented by an observable gauge
    where the API supports it and falls back to an up/down counter for older or
    minimal meter implementations.
    """

    _COUNTERS: ClassVar[dict[str, str]] = {
        "lease_lost": "vv_agent.lease_lost",
        "unknown_outcomes": "vv_agent.unknown_outcomes",
        "unmatched_work": "vv_agent.unmatched_work",
    }
    _HISTOGRAMS: ClassVar[dict[str, str]] = {
        "step_duration": "vv_agent.step_duration",
        "approval_wait_duration": "vv_agent.approval_wait_duration",
    }

    def __init__(self, meter: Any | None = None, *, meter_provider: Any | None = None, name: str = "vv-agent") -> None:
        if meter is None:
            try:
                from opentelemetry import metrics
            except ModuleNotFoundError as exc:
                raise _otel_dependency_error() from exc
            meter = meter_provider.get_meter(name) if meter_provider is not None else metrics.get_meter(name)
        self._meter = meter
        self._counters = {key: meter.create_counter(metric_name, unit="{events}") for key, metric_name in self._COUNTERS.items()}
        self._histograms = {key: meter.create_histogram(metric_name, unit="s") for key, metric_name in self._HISTOGRAMS.items()}
        self._depth: dict[tuple[tuple[str, str], ...], float] = {}
        self._depth_gauge = None
        self._depth_counter = None
        self._observation_factory = None
        create_gauge = getattr(meter, "create_observable_gauge", None)
        if callable(create_gauge):
            try:
                from opentelemetry.metrics import Observation
            except ModuleNotFoundError:
                observation_factory: Any = None
            else:
                observation_factory = Observation
            self._observation_factory = observation_factory
            self._depth_gauge = create_gauge("vv_agent.due_queue_depth", unit="{items}", callbacks=[self._observe_depth])
        else:
            create_up_down = getattr(meter, "create_up_down_counter", None)
            if not callable(create_up_down):
                raise TypeError("meter must provide create_observable_gauge or create_up_down_counter")
            self._depth_counter = create_up_down("vv_agent.due_queue_depth", unit="{items}")
        self._meter_provider = meter_provider

    @staticmethod
    def _attributes(attributes: MetricAttributes | None) -> dict[str, str | int | float | bool]:
        return dict(attributes or {})

    @staticmethod
    def _key(attributes: MetricAttributes | None) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((str(key), str(value)) for key, value in (attributes or {}).items()))

    def _increment(self, key: str, value: float, attributes: MetricAttributes | None) -> None:
        if not math.isfinite(value):
            raise ValueError("metric value must be finite")
        self._counters[key].add(value, self._attributes(attributes))

    def _observe(self, key: str, value: float, attributes: MetricAttributes | None) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("metric value must be finite and non-negative")
        self._histograms[key].record(value, self._attributes(attributes))

    def lease_lost(self, count: float = 1, *, attributes: MetricAttributes | None = None) -> None:
        self._increment("lease_lost", count, attributes)

    def unknown_outcomes(self, count: float = 1, *, attributes: MetricAttributes | None = None) -> None:
        self._increment("unknown_outcomes", count, attributes)

    def unmatched_work(self, count: float = 1, *, attributes: MetricAttributes | None = None) -> None:
        self._increment("unmatched_work", count, attributes)

    def step_duration(self, seconds: float, *, attributes: MetricAttributes | None = None) -> None:
        self._observe("step_duration", seconds, attributes)

    def approval_wait_duration(self, seconds: float, *, attributes: MetricAttributes | None = None) -> None:
        self._observe("approval_wait_duration", seconds, attributes)

    def due_queue_depth(self, depth: float, *, attributes: MetricAttributes | None = None) -> None:
        if not math.isfinite(depth) or depth < 0:
            raise ValueError("queue depth must be finite and non-negative")
        attrs = self._attributes(attributes)
        if self._depth_gauge is not None:
            self._depth[self._key(attributes)] = depth
            return
        key = self._key(attributes)
        previous = self._depth.get(key, 0)
        self._depth[key] = depth
        assert self._depth_counter is not None
        self._depth_counter.add(depth - previous, attrs)

    def _observe_depth(self, options: Any) -> list[Any]:
        del options
        if self._observation_factory is None:
            return []
        return [self._observation_factory(value, dict(key)) for key, value in self._depth.items()]

    def flush(self) -> None:
        force_flush = getattr(self._meter_provider, "force_flush", None)
        if callable(force_flush):
            force_flush()


# Keep the short name convenient for hosts that do not care which exporter backs it.
MetricRecorder = OpenTelemetryMetricRecorder


class JsonlTraceExporter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = Lock()

    def _write(self, event: str, span: Span) -> None:
        payload = {"event": event, "timestamp": time.time(), "span": span.to_dict()}
        with self._lock:
            self._file.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")

    def on_span_start(self, span: Span) -> None:
        self._write("span_start", span)

    def on_span_end(self, span: Span) -> None:
        self._write("span_end", span)

    def flush(self) -> None:
        with self._lock:
            self._file.flush()


def trace_processors(run_config: RunConfig) -> list[TraceProcessor]:
    tracing = run_config.tracing or {}
    raw_processors = tracing.get("processors") if isinstance(tracing, dict) else None
    if not isinstance(raw_processors, list):
        return []
    processors: list[TraceProcessor] = []
    for processor in raw_processors:
        if callable(getattr(processor, "on_span_start", None)) and callable(getattr(processor, "on_span_end", None)):
            processors.append(processor)
    return processors
