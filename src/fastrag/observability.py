"""Prometheus metrics: latency and errors per route, answers by outcome,
pipeline stage durations, and each external source's breaker read at scrape time."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from fastrag.domain import Answer, SourceStatus
from fastrag.sources.breaker import CircuitBreaker

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def external_summary(status: Mapping[str, SourceStatus]) -> str:
    """One label value for all external sources, so the answer counter stays small."""
    values = set(status.values())
    if not values:
        return "disabled"
    if values == {"not_used"}:
        return "not_used"
    if values == {"ok"}:
        return "ok"
    if values <= {"unavailable", "timeout"}:
        return "unavailable"
    return "partial"


@dataclass(frozen=True, slots=True)
class Metrics:
    requests: Histogram
    answers: Counter
    stages: Histogram
    external_queries: Counter

    def observe_answer(self, answer: Answer) -> None:
        self.answers.labels(
            outcome="refused" if answer.refused else "answered",
            reason=answer.reason or "none",
            external=external_summary(answer.external),
        ).inc()
        for source, status in answer.external.items():
            if status != "not_used":
                self.external_queries.labels(source=source, status=status).inc()

    def observe_stage(self, stage: str, seconds: float) -> None:
        self.stages.labels(stage=stage).observe(seconds)


def make_metrics(registry: CollectorRegistry) -> Metrics:
    return Metrics(
        requests=Histogram(
            "fastrag_http_request_duration_seconds",
            "HTTP request latency",
            ["route", "method", "status"],
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ),
        answers=Counter(
            "fastrag_answers",
            "Answers by outcome, refusal reason and external sources summary",
            ["outcome", "reason", "external"],
            registry=registry,
        ),
        external_queries=Counter(
            "fastrag_external_queries",
            "External source queries by source and result",
            ["source", "status"],
            registry=registry,
        ),
        stages=Histogram(
            "fastrag_stage_duration_seconds",
            "Answer pipeline stage latency",
            ["stage"],
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ),
    )


class BreakerCollector(Collector):
    def __init__(self, breakers: Mapping[str, CircuitBreaker]) -> None:
        self.breakers = dict(breakers)

    def collect(self) -> Iterator[Metric]:
        state = GaugeMetricFamily(
            "fastrag_external_breaker_state",
            "Circuit breaker state of each external source, one-hot",
            labels=["source", "state"],
        )
        failures = CounterMetricFamily(
            "fastrag_external_failures",
            "External source failures; timeouts apart from other errors",
            labels=["source", "kind"],
        )
        for source, breaker in self.breakers.items():
            snap = breaker.snapshot()
            for name in ("closed", "half_open", "open"):
                state.add_metric([source, name], 1.0 if snap["state"] == name else 0.0)
            failures.add_metric([source, "timeout"], float(snap["timeouts"]))
            failures.add_metric([source, "error"], float(snap["errors"]))
        yield state
        yield failures
