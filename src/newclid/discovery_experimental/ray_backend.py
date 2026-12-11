"""Distributed Ray execution backend with per-worker state caching."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar
from uuid import uuid4

T = TypeVar("T")
R = TypeVar("R")

_RAY_ENABLED: bool = False
_RAY_ADDRESS: str = "auto"

# Per-worker process cache keyed by state_key (cleared when key changes to avoid leaks).
_WORKER_STATE_KEY: str | None = None
_WORKER_STATE_VALUE: Any = None


def is_ray_enabled() -> bool:
    """Return True when distributed Ray execution is active."""
    return _RAY_ENABLED


def get_ray_address() -> str:
    """Return the configured Ray cluster address."""
    return _RAY_ADDRESS


def ensure_ray_initialized(address: str | None = None) -> Any:
    """Connect to the Ray cluster if not already initialized and return the ray module."""
    import ray

    target = address if address is not None else _RAY_ADDRESS
    if not ray.is_initialized():
        ray.init(address=target, ignore_reinit_error=True, log_to_driver=False)
    return ray


def available_ray_cpus() -> int:
    """Return total CPU capacity advertised by the connected Ray cluster."""
    ray = ensure_ray_initialized()
    return max(1, int(ray.cluster_resources().get("CPU", 1)))


def _warmup_worker_impl() -> bool:
    import newclid.discovery_experimental.compression.premise_reduction  # noqa: F401

    return True


_WARMUP_REFS: list[Any] = []


def prewarm_ray_workers(workers: int | None = None) -> None:
    """Fire-and-forget worker boot & module import while local preprocessing runs."""
    global _WARMUP_REFS
    if not _RAY_ENABLED or _WARMUP_REFS:
        return
    ray = ensure_ray_initialized()
    n = workers if workers is not None else available_ray_cpus()
    n = max(1, min(int(n), available_ray_cpus()))
    fn = ray.remote(num_cpus=1)(_warmup_worker_impl)
    _WARMUP_REFS = [fn.remote() for _ in range(n)]


def set_ray_enabled(enabled: bool, *, address: str = "auto") -> None:
    """Toggle Ray execution globally for the current process."""
    global _RAY_ENABLED, _RAY_ADDRESS
    _RAY_ENABLED = bool(enabled)
    _RAY_ADDRESS = address
    if _RAY_ENABLED:
        ensure_ray_initialized(address)
        prewarm_ray_workers()


@contextmanager
def ray_execution(enabled: bool = True, *, address: str = "auto") -> Iterator[None]:
    """Context manager to enable or disable Ray execution within a block."""
    prev_enabled = _RAY_ENABLED
    prev_address = _RAY_ADDRESS
    set_ray_enabled(enabled, address=address)
    try:
        yield
    finally:
        set_ray_enabled(prev_enabled, address=prev_address)


def _ensure_worker_state(
    state_key: str | None,
    state_ref: Any,
    state_init: Callable[[Any], Any] | None,
) -> Any:
    """Materialize and cache shared state once per Ray worker process."""
    global _WORKER_STATE_KEY, _WORKER_STATE_VALUE
    if state_key is None:
        return None
    if _WORKER_STATE_KEY != state_key:
        _WORKER_STATE_VALUE = None
        raw = state_ref
        if state_init is not None:
            _WORKER_STATE_VALUE = state_init(raw)
        else:
            _WORKER_STATE_VALUE = raw
        _WORKER_STATE_KEY = state_key
    return _WORKER_STATE_VALUE


def _run_chunk_impl(
    fn: Callable[[T], R],
    chunk: list[T],
    state_key: str | None,
    state_ref: Any,
    state_init: Callable[[Any], Any] | None,
    pass_state: bool,
) -> list[R]:
    state = _ensure_worker_state(state_key, state_ref, state_init)
    if pass_state:
        return [fn(item, state) for item in chunk]
    return [fn(item) for item in chunk]


def _run_batch_impl(
    fn: Callable[[list[T]], R],
    chunk: list[T],
    state_key: str | None,
    state_ref: Any,
    state_init: Callable[[Any], Any] | None,
    pass_state: bool,
) -> R:
    state = _ensure_worker_state(state_key, state_ref, state_init)
    if pass_state:
        return fn(chunk, state)
    return fn(chunk)


_REMOTE_CHUNK_FN = None
_REMOTE_BATCH_FN = None
_REMOTE_TIMED_BATCH_FN = None
_LOCAL_TIMED_WORKERS_KEY: Any = None
_LOCAL_TIMED_WORKERS: Any = None


def _get_local_timed_workers(fn_key: Any, limit: int = 128) -> Any:
    """Reuse a single process-worker pool inside each Ray worker per callable."""
    global _LOCAL_TIMED_WORKERS_KEY, _LOCAL_TIMED_WORKERS
    if _LOCAL_TIMED_WORKERS is not None and _LOCAL_TIMED_WORKERS_KEY != (fn_key, limit):
        _LOCAL_TIMED_WORKERS.close()
        _LOCAL_TIMED_WORKERS = None
    if _LOCAL_TIMED_WORKERS is None:
        from newclid.process_workers import Workers

        _LOCAL_TIMED_WORKERS = Workers(limit=limit)
        _LOCAL_TIMED_WORKERS_KEY = (fn_key, limit)
    return _LOCAL_TIMED_WORKERS


def _run_timed_batch_impl(
    fn: Callable[..., Any],
    fn_key: str,
    args_batch: list[tuple[Any, ...]],
    timeout: float,
    limit: int,
) -> list[dict[str, Any]]:
    children = _get_local_timed_workers(fn_key, limit)
    return [children.call(fn, args, timeout) for args in args_batch]


def _get_remote_runners():
    global _REMOTE_CHUNK_FN, _REMOTE_BATCH_FN, _REMOTE_TIMED_BATCH_FN
    ray = ensure_ray_initialized()
    if _REMOTE_CHUNK_FN is None:
        _REMOTE_CHUNK_FN = ray.remote(num_cpus=1)(_run_chunk_impl)
        _REMOTE_BATCH_FN = ray.remote(num_cpus=1)(_run_batch_impl)
        _REMOTE_TIMED_BATCH_FN = ray.remote(num_cpus=1)(_run_timed_batch_impl)
    return ray, _REMOTE_CHUNK_FN, _REMOTE_BATCH_FN


def ray_timed_batches(
    fn: Callable[..., Any],
    batches: Iterable[tuple[Any, list[tuple[Any, ...]]]],
    timeout: float,
    *,
    workers: int | None = None,
    limit: int = 128,
    ordered: bool = False,
    max_in_flight: int | None = None,
) -> Iterator[tuple[Any, list[dict[str, Any]]]]:
    """Execute timed Workers.call batches across the Ray cluster.

    Each element of `batches` is `(meta, args_batch)`. Yields `(meta, results)`.
    """
    ray, _, _ = _get_remote_runners()
    assert _REMOTE_TIMED_BATCH_FN is not None
    effective_workers = (
        workers if workers is not None and workers > 0 else available_ray_cpus()
    )
    cap = (
        max_in_flight
        if max_in_flight is not None
        else max(int(effective_workers * 1.5), 48)
    )
    fn_key = uuid4().hex
    pending = iter(batches)
    if ordered:
        active: deque[tuple[Any, Any]] = deque()
        for _ in range(cap):
            item = next(pending, None)
            if item is None:
                break
            meta, args_batch = item
            active.append(
                (
                    meta,
                    _REMOTE_TIMED_BATCH_FN.remote(
                        fn, fn_key, args_batch, timeout, limit
                    ),
                )
            )
        while active:
            meta, ref = active.popleft()
            nxt = next(pending, None)
            if nxt is not None:
                n_meta, n_args = nxt
                active.append(
                    (
                        n_meta,
                        _REMOTE_TIMED_BATCH_FN.remote(
                            fn, fn_key, n_args, timeout, limit
                        ),
                    )
                )
            yield meta, ray.get(ref)
    else:
        in_flight: dict[Any, Any] = {}
        for _ in range(cap):
            item = next(pending, None)
            if item is None:
                break
            meta, args_batch = item
            ref = _REMOTE_TIMED_BATCH_FN.remote(fn, fn_key, args_batch, timeout, limit)
            in_flight[ref] = meta
        while in_flight:
            ready, _ = ray.wait(list(in_flight.keys()), num_returns=1)
            for ref in ready:
                meta = in_flight.pop(ref)
                nxt = next(pending, None)
                if nxt is not None:
                    n_meta, n_args = nxt
                    n_ref = _REMOTE_TIMED_BATCH_FN.remote(
                        fn, fn_key, n_args, timeout, limit
                    )
                    in_flight[n_ref] = n_meta
                yield meta, ray.get(ref)


def _chunk_list(
    items: list[T], num_chunks: int, max_chunk_size: int | None
) -> list[list[T]]:
    if not items:
        return []
    size = max(1, (len(items) + max(1, num_chunks) - 1) // max(1, num_chunks))
    if max_chunk_size is not None:
        size = min(size, max(1, max_chunk_size))
    return [items[i : i + size] for i in range(0, len(items), size)]


def ray_map_chunks(
    fn: Callable[..., R],
    chunks: Iterable[list[T]],
    *,
    workers: int | None = None,
    state: Any = None,
    state_init: Callable[[Any], Any] | None = None,
    pass_state: bool = False,
    ordered: bool = True,
    max_in_flight: int | None = None,
    stall_timeout: float | None = None,
) -> Iterator[R]:
    """Execute fn(chunk) across the Ray cluster with bounded in-flight scheduling."""
    ray, _, remote_batch = _get_remote_runners()
    effective_workers = (
        workers if workers is not None and workers > 0 else available_ray_cpus()
    )
    limit = (
        max_in_flight
        if max_in_flight is not None
        else max(int(effective_workers * 1.5), 48)
    )

    state_key: str | None = None
    state_ref: Any = None
    task_memory = None
    if state is not None or state_init is not None:
        state_key = uuid4().hex
        state_ref = ray.put(state)
        task_memory = (
            2 * 1024 * 1024 * 1024
        )  # 2 GiB reservation for slim stateful workers

    runner = (
        remote_batch.options(memory=task_memory)
        if task_memory is not None
        else remote_batch
    )

    pending = iter(chunks)
    if ordered:
        active: deque[Any] = deque()
        for _ in range(limit):
            chunk = next(pending, None)
            if chunk is None:
                break
            active.append(
                runner.remote(fn, chunk, state_key, state_ref, state_init, pass_state)
            )
        while active:
            ref = active.popleft()
            nxt = next(pending, None)
            if nxt is not None:
                active.append(
                    runner.remote(fn, nxt, state_key, state_ref, state_init, pass_state)
                )
            yield ray.get(ref)
    else:
        in_flight: list[Any] = []
        for _ in range(limit):
            chunk = next(pending, None)
            if chunk is None:
                break
            in_flight.append(
                runner.remote(fn, chunk, state_key, state_ref, state_init, pass_state)
            )
        while in_flight:
            ready, in_flight = ray.wait(in_flight, num_returns=1)
            for ref in ready:
                nxt = next(pending, None)
                if nxt is not None:
                    in_flight.append(
                        runner.remote(
                            fn, nxt, state_key, state_ref, state_init, pass_state
                        )
                    )
                yield ray.get(ref)


def ray_map_items(
    fn: Callable[..., R],
    items: list[T],
    *,
    workers: int | None = None,
    chunk_size: int | None = None,
    max_chunk_size: int | None = 256,
    state: Any = None,
    state_init: Callable[[Any], Any] | None = None,
    pass_state: bool = False,
    ordered: bool = True,
    max_in_flight: int | None = None,
    stall_timeout: float | None = None,
) -> Iterator[R]:
    """Execute fn(item) over items in balanced chunks across the Ray cluster."""
    if not items:
        return
    ray, remote_chunk, _ = _get_remote_runners()
    effective_workers = (
        workers if workers is not None and workers > 0 else available_ray_cpus()
    )
    if chunk_size is not None:
        chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    else:
        chunks = _chunk_list(items, effective_workers * 4, max_chunk_size)
    limit = (
        max_in_flight
        if max_in_flight is not None
        else max(int(effective_workers * 1.5), 48)
    )

    state_key: str | None = None
    state_ref: Any = None
    task_memory = None
    if state is not None or state_init is not None:
        state_key = uuid4().hex
        state_ref = ray.put(state)
        task_memory = (
            2 * 1024 * 1024 * 1024
        )  # 2 GiB reservation for slim stateful workers

    runner = (
        remote_chunk.options(memory=task_memory)
        if task_memory is not None
        else remote_chunk
    )

    pending = iter(chunks)
    if ordered:
        active: deque[Any] = deque()
        for _ in range(limit):
            chunk = next(pending, None)
            if chunk is None:
                break
            active.append(
                runner.remote(fn, chunk, state_key, state_ref, state_init, pass_state)
            )
        while active:
            ref = active.popleft()
            nxt = next(pending, None)
            if nxt is not None:
                active.append(
                    runner.remote(fn, nxt, state_key, state_ref, state_init, pass_state)
                )
            yield from ray.get(ref)
    else:
        in_flight: list[Any] = []
        for _ in range(limit):
            chunk = next(pending, None)
            if chunk is None:
                break
            in_flight.append(
                runner.remote(fn, chunk, state_key, state_ref, state_init, pass_state)
            )
        while in_flight:
            ready, in_flight = ray.wait(in_flight, num_returns=1, timeout=stall_timeout)
            if not ready and stall_timeout is not None:
                for ref in in_flight:
                    ray.cancel(ref, force=True)
                break
            for ref in ready:
                nxt = next(pending, None)
                if nxt is not None:
                    in_flight.append(
                        runner.remote(
                            fn, nxt, state_key, state_ref, state_init, pass_state
                        )
                    )
                yield from ray.get(ref)
