"""Bounded in-memory sliding-window rate limiter for single-process deployments.

Limitations:
- Per-process memory state resets on restart and is not shared across replicas.
- IP-based limiting can group multiple users behind shared campus NAT/Wi-Fi.
- X-Forwarded-For is NEVER trusted unless ``trust_proxy_headers=True`` AND the
  direct peer IP is listed in ``trusted_proxies``.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Deque, Optional, Tuple


class InMemoryRateLimiter:
    """Thread-safe bounded sliding-window rate limiter (requests per 60s)."""

    def __init__(
        self,
        max_requests_per_minute: int = 30,
        window_seconds: float = 60.0,
        max_clients: int = 10_000,
    ) -> None:
        self.max_requests = max(1, int(max_requests_per_minute))
        self.window_seconds = float(window_seconds)
        self.max_clients = max(10, int(max_clients))
        self._lock = threading.Lock()
        self._clients: OrderedDict[str, Deque[float]] = OrderedDict()

    def check_and_record(self, client_key: str) -> Tuple[bool, Optional[int]]:
        """Check whether ``client_key`` may proceed and record the attempt.

        Returns:
            ``(allowed, retry_after_seconds)``
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            dq = self._clients.get(client_key)
            if dq is None:
                # Evict oldest tracked client when bounded capacity is reached.
                while len(self._clients) >= self.max_clients:
                    self._clients.popitem(last=False)
                dq = deque()
                self._clients[client_key] = dq
            else:
                self._clients.move_to_end(client_key)

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                retry_after = max(1, int(round(self.window_seconds - (now - dq[0]))))
                return False, retry_after

            dq.append(now)
            return True, None


def extract_client_ip(
    direct_host: Optional[str],
    x_forwarded_for: Optional[str],
    *,
    trust_proxy_headers: bool = False,
    trusted_proxies: Tuple[str, ...] = (),
) -> str:
    """Return client identifier without blindly trusting spoofed X-Forwarded-For."""
    peer = (direct_host or "unknown").strip()
    if trust_proxy_headers and x_forwarded_for and peer in trusted_proxies:
        first_hop = x_forwarded_for.split(",")[0].strip()
        if first_hop:
            return first_hop
    return peer
