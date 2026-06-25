from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator, MutableMapping


@contextmanager
def profile(name: str, metrics_dict: MutableMapping[str, float]) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        metrics_dict[name] = time.perf_counter() - started
