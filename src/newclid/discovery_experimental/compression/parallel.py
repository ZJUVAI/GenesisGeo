"""Shared fork-pool, Ray distributed execution, and deadline helpers."""

from __future__ import annotations

import gc
import multiprocessing
import signal
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import islice
from typing import Any, TypeVar

from ..ray_backend import is_ray_enabled, ray_map_chunks

T = TypeVar("T")
R = TypeVar("R")


class _SearchExpired(Exception):
    pass


def _expire_search(*_):
    raise _SearchExpired


def search_before_deadline(search, seconds):
    """Run `search()` under a SIGALRM wall-clock deadline; return `(result, timed_out)`."""
    if seconds is None:
        return search(), False
    previous = signal.signal(signal.SIGALRM, _expire_search)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        return search(), False
    except _SearchExpired:
        return None, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def dispatch_chunks(
    fn: Callable[[list[T]], R],
    chunks: list[list[T]],
    workers: int,
    *,
    state: Any = None,
    state_init: Callable[[Any], Any] | None = None,
    ordered: bool = True,
    freeze: bool = True,
) -> list[R]:
    """Run fn over pre-built chunks using Ray when enabled, else a frozen fork pool."""
    if not chunks:
        return []
    if workers <= 1 or len(chunks) <= 1:
        return [fn(chunk) for chunk in chunks]
    if is_ray_enabled():
        return list(
            ray_map_chunks(
                fn,
                chunks,
                workers=workers,
                state=state,
                state_init=state_init,
                ordered=ordered,
            )
        )
    with frozen_fork_pool(min(workers, len(chunks)), freeze=freeze) as pool:
        return list(pool.map(fn, chunks))


@contextmanager
def frozen_fork_pool(
    workers: int,
    *,
    freeze: bool = True,
) -> Iterator[ProcessPoolExecutor]:
    """Yield a fork ProcessPoolExecutor wrapped with pre-fork GC freeze."""
    if freeze:
        gc.collect()
        gc.freeze()
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            yield pool
    finally:
        if freeze:
            gc.unfreeze()


def fork_chunks(
    items: list[T],
    workers: int,
    *,
    max_chunk_size: int = 256,
) -> list[list[T]]:
    """Split items into roughly balanced chunks for fork workers."""
    if not items:
        return []
    chunk_size = min(
        max_chunk_size,
        max(1, (len(items) + workers * 4 - 1) // (workers * 4)),
    )
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def iter_bounded_fork_submit(
    fn: Callable[[T], R],
    items: Iterable[T],
    workers: int,
    *,
    lifetime: int = 16384,
    queue_factor: int = 4,
    freeze: bool = False,
) -> Iterator[R]:
    """Stream FIFO pool.submit results across bounded-lifetime fork pools."""
    item_list = list(items)
    if workers <= 1 or len(item_list) <= 1:
        for item in item_list:
            yield fn(item)
        return
    if freeze:
        gc.collect()
        gc.freeze()
    try:
        context = multiprocessing.get_context("fork")
        for offset in range(0, len(item_list), lifetime):
            chunk = item_list[offset : offset + lifetime]
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                pending = iter(chunk)
                active = deque(
                    pool.submit(fn, item)
                    for item in islice(pending, workers * queue_factor)
                )
                while active:
                    future = active.popleft()
                    following = next(pending, None)
                    if following is not None:
                        active.append(pool.submit(fn, following))
                    yield future.result()
    finally:
        if freeze:
            gc.unfreeze()
