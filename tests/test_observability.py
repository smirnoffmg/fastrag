import pytest
from prometheus_client import CollectorRegistry

from fastrag.api.http import create_app
from fastrag.observability import BreakerCollector, external_summary
from fastrag.sources.breaker import CircuitBreaker
from tests.test_http import call, fake_services


def sample(registry: CollectorRegistry, name: str, **labels: str) -> float | None:
    return registry.get_sample_value(name, labels)


@pytest.mark.anyio
async def test_ask_is_counted_by_outcome_and_timed_by_route() -> None:
    registry = CollectorRegistry()
    app = create_app(fake_services, registry)
    await call(app, "POST", "/ask", {"question": "отпуск?"})
    assert (
        sample(
            registry,
            "fastrag_answers_total",
            outcome="answered",
            reason="none",
            external="disabled",
        )
        == 1.0
    )
    assert (
        sample(
            registry,
            "fastrag_http_request_duration_seconds_count",
            route="/ask",
            method="POST",
            status="200",
        )
        == 1.0
    )


@pytest.mark.anyio
async def test_metrics_endpoint_exposes_text_format() -> None:
    app = create_app(fake_services, CollectorRegistry())
    status, text = await call(app, "GET", "/metrics", text=True)
    assert status == 200
    assert "fastrag_http_request_duration_seconds" in text


def test_breaker_state_is_one_hot_and_failures_are_counted_by_kind() -> None:
    wiki = CircuitBreaker(failure_threshold=2, reset_after=30.0)
    ruwiki = CircuitBreaker(failure_threshold=2, reset_after=30.0)
    registry = CollectorRegistry()
    registry.register(BreakerCollector({"wikipedia": wiki, "ruwiki": ruwiki}))
    wiki.record_failure(timeout=True)
    wiki.record_failure(timeout=False)
    state = "fastrag_external_breaker_state"
    assert sample(registry, state, source="wikipedia", state="open") == 1.0
    assert sample(registry, state, source="ruwiki", state="closed") == 1.0
    failures = "fastrag_external_failures_total"
    assert sample(registry, failures, source="wikipedia", kind="timeout") == 1.0
    assert sample(registry, failures, source="ruwiki", kind="error") == 0.0


def test_external_summary_label() -> None:
    assert external_summary({}) == "disabled"
    assert external_summary({"a": "not_used", "b": "not_used"}) == "not_used"
    assert external_summary({"a": "ok", "b": "ok"}) == "ok"
    assert external_summary({"a": "ok", "b": "unavailable"}) == "partial"
    assert external_summary({"a": "unavailable"}) == "unavailable"
    assert external_summary({"a": "timeout", "b": "unavailable"}) == "unavailable"
