from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass
class CircuitState:
    failures: int = 0
    opened_at: float = 0.0


_CIRCUITS: dict[str, CircuitState] = {}
_LOCK = threading.Lock()


def post_json(url: str, payload: dict, api_key: str, timeout_seconds: float) -> dict:
    retries = max(0, int(os.getenv("CITEVAULT_PROVIDER_MAX_RETRIES", "3")))
    base_delay = max(0.01, float(os.getenv("CITEVAULT_PROVIDER_RETRY_BASE_SECONDS", "0.25")))
    failure_limit = max(1, int(os.getenv("CITEVAULT_PROVIDER_CIRCUIT_FAILURES", "5")))
    reset_seconds = max(1.0, float(os.getenv("CITEVAULT_PROVIDER_CIRCUIT_RESET_SECONDS", "60")))
    circuit_key = url.split("?", 1)[0]

    with _LOCK:
        state = _CIRCUITS.setdefault(circuit_key, CircuitState())
        if state.failures >= failure_limit and time.monotonic() - state.opened_at < reset_seconds:
            raise RuntimeError("provider circuit is open; retry after the configured reset interval")
        if state.failures >= failure_limit:
            state.failures = 0
            state.opened_at = 0.0

    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries + 1):
        cause: Exception | None = None
        request = Request(
            url,
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                decoded = json.loads(response.read().decode("utf-8"))
            with _LOCK:
                _CIRCUITS[circuit_key] = CircuitState()
            if not isinstance(decoded, dict):
                raise ValueError("provider returned a non-object JSON response")
            return decoded
        except HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            error = RuntimeError(f"provider request failed with HTTP {exc.code}")
            cause = exc
        except (TimeoutError, URLError, OSError) as exc:
            retryable = True
            error = RuntimeError(f"provider request failed: {type(exc).__name__}")
            cause = exc
        except (json.JSONDecodeError, ValueError) as exc:
            retryable = False
            error = RuntimeError(f"provider returned an invalid response: {type(exc).__name__}")
            cause = exc

        if not retryable or attempt >= retries:
            with _LOCK:
                state = _CIRCUITS.setdefault(circuit_key, CircuitState())
                state.failures += 1
                if state.failures >= failure_limit:
                    state.opened_at = time.monotonic()
            raise error from cause
        delay = base_delay * (2**attempt) + random.uniform(0.0, base_delay)
        time.sleep(delay)

    raise RuntimeError("provider request exhausted retries")
