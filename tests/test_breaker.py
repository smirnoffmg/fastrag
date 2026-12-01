from typing import TYPE_CHECKING

from fastrag.sources.breaker import CircuitBreaker

if TYPE_CHECKING:
    from _pytest.logging import LogCaptureFixture


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_opens_after_threshold_failures_and_blocks_calls() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=2, reset_after=30.0, clock=clock)
    b.record_failure(timeout=True)
    assert b.allow()
    b.record_failure(timeout=False)
    assert b.state == "open"
    assert not b.allow()


def test_half_open_after_reset_period_and_closes_on_success() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, reset_after=30.0, clock=clock)
    b.record_failure(timeout=True)
    clock.now = 31.0
    assert b.allow()
    assert b.state == "half_open"
    b.record_success()
    assert b.snapshot()["state"] == "closed"


def test_failure_in_half_open_reopens() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, reset_after=30.0, clock=clock)
    b.record_failure(timeout=False)
    clock.now = 31.0
    b.allow()
    b.record_failure(timeout=False)
    assert b.state == "open"
    assert not b.allow()


def test_timeouts_are_counted_apart_from_other_failures() -> None:
    b = CircuitBreaker(failure_threshold=10, reset_after=30.0, clock=Clock())
    b.record_failure(timeout=True)
    b.record_failure(timeout=False)
    b.record_failure(timeout=True)
    assert b.snapshot() == {"state": "closed", "timeouts": 2, "errors": 1}


def test_half_open_lets_a_single_trial_call_through() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, reset_after=30.0, clock=clock)
    b.record_failure(timeout=False)
    clock.now = 31.0
    assert b.allow()
    assert not b.allow()
    b.record_success()
    assert b.allow() and b.allow()


def test_trial_that_never_reports_back_is_replaced_after_the_reset_period() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, reset_after=30.0, clock=clock)
    b.record_failure(timeout=False)
    clock.now = 31.0
    assert b.allow()
    clock.now = 62.0
    assert b.allow()


def test_state_changes_are_logged_with_the_source_name(caplog: "LogCaptureFixture") -> None:
    b = CircuitBreaker(failure_threshold=1, reset_after=30.0, clock=Clock(), name="wikipedia")
    b.record_failure(timeout=False)
    assert "wikipedia" in caplog.text and "open" in caplog.text
