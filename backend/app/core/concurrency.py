"""Bounded concurrency control for blocking CPU/MPS inference work.

Ensures:
- Blocking OpenCV/PyTorch work never blocks the FastAPI event loop.
- At most ``max_concurrent`` native inference calls execute simultaneously.
- At most ``max_waiting`` additional requests wait in queue; excess requests
  immediately receive ``SERVER_BUSY`` (HTTP 503).
- If an HTTP caller cancels mid-flight, the inference slot remains occupied
  until the underlying native worker thread ACTUALLY finishes, preventing
  oversubscription or unsafe concurrent access.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

from app.core.exceptions import ChairVisionError

T = TypeVar("T")


class ServerBusyError(ChairVisionError):
    """Raised when inference concurrency and bounded waiting queue are full."""

    def __init__(
        self,
        message: str = "Inference server is busy. Please retry shortly.",
        *,
        retry_after_seconds: int = 2,
    ) -> None:
        super().__init__(message, code="SERVER_BUSY")
        self.retry_after_seconds = retry_after_seconds


class InferenceConcurrencyManager:
    """Coordinates bounded thread-pool execution for synchronous ML inference."""

    def __init__(self, max_concurrent: int = 1, max_waiting: int = 2) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1.")
        if max_waiting < 0:
            raise ValueError("max_waiting must be >= 0.")
        self.max_concurrent = max_concurrent
        self.max_waiting = max_waiting
        self.max_in_flight = max_concurrent + max_waiting
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent, thread_name_prefix="chairvision-infer"
        )
        self._lock = asyncio.Lock()
        self._active = 0
        self._waiting = 0
        self._closed = False

    @property
    def active_count(self) -> int:
        return self._active

    @property
    def waiting_count(self) -> int:
        return self._waiting

    @property
    def in_flight_count(self) -> int:
        return self._active + self._waiting

    async def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute ``fn`` on the bounded inference executor without blocking the loop."""
        async with self._lock:
            if self._closed:
                raise ServerBusyError("Inference worker pool is shutting down.")
            if self.in_flight_count >= self.max_in_flight:
                raise ServerBusyError(
                    f"Server busy ({self._active} running, {self._waiting} waiting). "
                    "Please retry shortly."
                )
            if self._active >= self.max_concurrent:
                self._waiting += 1
                counted_as_waiting = True
            else:
                self._active += 1
                counted_as_waiting = False

        loop = asyncio.get_running_loop()
        if counted_as_waiting:
            # Wait briefly by polling executor slot release via an asyncio Event-free loop
            # actually safer: track active slots cleanly via Future callback so cancellation
            # keeps the active slot busy until native work completes!
            await self._wait_for_active_slot()

        fut = loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

        # Keep active slot occupied until the underlying native thread finishes,
        # even if the awaiting HTTP request is cancelled!
        done_event = asyncio.Event()

        def _release(_completed_future) -> None:
            self._active = max(0, self._active - 1)
            done_event.set()

        fut.add_done_callback(_release)
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            # Caller disconnected; slot remains held until `_release` fires when thread exits.
            raise

    async def _wait_for_active_slot(self) -> None:
        try:
            while True:
                async with self._lock:
                    if self._closed:
                        raise ServerBusyError("Inference worker pool is shutting down.")
                    if self._active < self.max_concurrent:
                        self._waiting = max(0, self._waiting - 1)
                        self._active += 1
                        return
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            async with self._lock:
                self._waiting = max(0, self._waiting - 1)
            raise

    def shutdown(self, wait: bool = False) -> None:
        """Shut down the worker pool cleanly during application shutdown."""
        self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=False)
