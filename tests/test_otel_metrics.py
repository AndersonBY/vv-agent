from __future__ import annotations

from typing import Any

import pytest

from vv_agent.tracing import MetricRecorder, OpenTelemetryMetricRecorder, OpenTelemetryTraceProcessor, Span


class _FakeSpan:
    def __init__(self, name: str, **kwargs: Any) -> None:
        self.name = name
        self.kwargs = kwargs
        self.end_calls: list[dict[str, Any]] = []
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def end(self, **kwargs: Any) -> None:
        self.end_calls.append(kwargs)


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def start_span(self, name: str, **kwargs: Any) -> _FakeSpan:
        span = _FakeSpan(name, **kwargs)
        self.spans.append(span)
        return span


class _FakeInstrument:
    def __init__(self) -> None:
        self.calls: list[tuple[float, dict[str, Any]]] = []

    def add(self, value: float, attributes: dict[str, Any]) -> None:
        self.calls.append((value, attributes))

    def record(self, value: float, attributes: dict[str, Any]) -> None:
        self.calls.append((value, attributes))


class _FakeMeter:
    def __init__(self) -> None:
        self.instruments: dict[str, _FakeInstrument] = {}

    def create_counter(self, name: str, **_: Any) -> _FakeInstrument:
        instrument = self.instruments.setdefault(name, _FakeInstrument())
        return instrument

    def create_histogram(self, name: str, **_: Any) -> _FakeInstrument:
        instrument = self.instruments.setdefault(name, _FakeInstrument())
        return instrument

    def create_up_down_counter(self, name: str, **_: Any) -> _FakeInstrument:
        instrument = self.instruments.setdefault(name, _FakeInstrument())
        return instrument


def test_otel_trace_processor_forwards_structure_without_metadata() -> None:
    tracer = _FakeTracer()
    processor = OpenTelemetryTraceProcessor(tracer)
    root = Span("run", "trace", span_id="root", started_at=1.5, metadata={"secret": "do not export"})
    child = Span("tool", "trace", span_id="child", parent_id="root", started_at=2.0)

    processor.on_span_start(root)
    processor.on_span_start(child)
    processor.on_span_end(child)
    processor.on_span_end(root)

    assert [span.name for span in tracer.spans] == ["run", "tool"]
    assert tracer.spans[0].attributes == {"gen_ai.operation.name": "invoke_agent", "gen_ai.system": "vv-agent"}
    assert tracer.spans[1].attributes == {"gen_ai.operation.name": "execute_tool", "gen_ai.system": "vv-agent"}
    assert tracer.spans[0].kwargs == {"start_time": 1_500_000_000}
    assert tracer.spans[1].kwargs == {"start_time": 2_000_000_000}
    assert tracer.spans[0].end_calls == [{}]
    assert tracer.spans[1].end_calls == [{}]


def test_metric_recorder_records_required_w8_series() -> None:
    meter = _FakeMeter()
    recorder = OpenTelemetryMetricRecorder(meter)
    attrs = {"worker": "w1"}
    recorder.lease_lost(attributes=attrs)
    recorder.unknown_outcomes(2, attributes=attrs)
    recorder.unmatched_work(attributes=attrs)
    recorder.step_duration(0.25, attributes=attrs)
    recorder.approval_wait_duration(0.5, attributes=attrs)
    recorder.due_queue_depth(4, attributes=attrs)
    recorder.due_queue_depth(1, attributes=attrs)

    assert meter.instruments["vv_agent.lease_lost"].calls == [(1, attrs)]
    assert meter.instruments["vv_agent.unknown_outcomes"].calls == [(2, attrs)]
    assert meter.instruments["vv_agent.unmatched_work"].calls == [(1, attrs)]
    assert meter.instruments["vv_agent.step_duration"].calls == [(0.25, attrs)]
    assert meter.instruments["vv_agent.approval_wait_duration"].calls == [(0.5, attrs)]
    assert meter.instruments["vv_agent.due_queue_depth"].calls == [(4, attrs), (-3, attrs)]


def test_metric_recorder_rejects_invalid_values() -> None:
    recorder = MetricRecorder(_FakeMeter())
    with pytest.raises(ValueError):
        recorder.step_duration(-1)
    with pytest.raises(ValueError):
        recorder.due_queue_depth(float("nan"))


def test_otel_adapters_fail_with_actionable_extra_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "opentelemetry", None)
    with pytest.raises(RuntimeError, match=r"vv-agent\[otel\]"):
        OpenTelemetryTraceProcessor()
    with pytest.raises(RuntimeError, match=r"vv-agent\[otel\]"):
        OpenTelemetryMetricRecorder()
