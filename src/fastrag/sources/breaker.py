"""Circuit breaker for the external source (Nygard, Release It!, p. 117).

Timeouts are counted apart from other failures, every state change is logged,
and the state is exposed for /health.
"""

import logging
import time
from collections.abc import Callable
from typing import Literal

State = Literal["closed", "open", "half_open"]

log = logging.getLogger(__name__)


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int,
        reset_after: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.reset_after = reset_after
        self.clock = clock
        self.state: State = "closed"
        self.consecutive = 0
        self.opened_at = 0.0
        self.timeouts = 0
        self.errors = 0

    def _set(self, state: State) -> None:
        if state != self.state:
            log.warning("circuit breaker %s -> %s", self.state, state)
            self.state = state

    def allow(self) -> bool:
        if self.state == "open" and self.clock() - self.opened_at >= self.reset_after:
            self._set("half_open")
        return self.state != "open"

    def record_success(self) -> None:
        self.consecutive = 0
        self._set("closed")

    def record_failure(self, *, timeout: bool) -> None:
        if timeout:
            self.timeouts += 1
        else:
            self.errors += 1
        self.consecutive += 1
        if self.state == "half_open" or self.consecutive >= self.failure_threshold:
            self.opened_at = self.clock()
            self._set("open")

    def snapshot(self) -> dict[str, str | int]:
        return {"state": self.state, "timeouts": self.timeouts, "errors": self.errors}
