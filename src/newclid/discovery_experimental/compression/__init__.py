"""Run compression passes on certified DDAR rules."""

import os
from collections.abc import Iterable
from time import perf_counter

from .algebra import reduce_premises
from .coverage import (
    merge_conclusions,
    remove_covered_rules,
    remove_renamed_coverage_parallel,
)
from .guards import trim_guards
from .model import Rule, split
from .parallel import frozen_fork_pool
from .premises import (
    contract,
    pack_premises,
    reduce_incidence_premises,
    simplify_collinear_parallel_premises,
)
from .registry import resolve_disabled_stages

__all__ = [
    "Rule",
    "compress_rule_bank",
    "simplify_collinear_parallel_premises",
    "split",
]

_PARALLEL_MIN_RULES = 8192


def _trim_guards_unbounded(rule: Rule) -> Rule:
    return trim_guards(rule, False)


def _trim_guards_bounded(rule: Rule) -> Rule:
    return trim_guards(rule, True)


def _pack_premises_plain(rule: Rule) -> Rule:
    return pack_premises(rule, simplify_shared_pairs=False)


def _pack_premises_shared(rule: Rule) -> Rule:
    return pack_premises(rule, simplify_shared_pairs=True)


_LOCAL_FORK_MAX_WORKERS = 36

_PHASE_RULES: list[Rule] | None = None
_PHASE_STEPS: tuple = ()
_PHASE_TRACK_STATS: bool = False


def _fused_phase_worker(span: tuple[int, int]):
    start, end = span
    rules = _PHASE_RULES
    steps = _PHASE_STEPS
    track = _PHASE_TRACK_STATS
    n_steps = len(steps)
    out = []
    if track:
        prem = [0] * n_steps
        grd = [0] * n_steps
        conc = [0] * n_steps
        for idx in range(start, end):
            rule = rules[idx]
            for s_idx, fn in enumerate(steps):
                rule = fn(rule)
                prem[s_idx] += len(rule.premises)
                grd[s_idx] += len(rule.guards)
                conc[s_idx] += len(rule.conclusions)
            out.append(rule)
        return out, prem, grd, conc
    for idx in range(start, end):
        rule = rules[idx]
        for fn in steps:
            rule = fn(rule)
        out.append(rule)
    return out, None, None, None


def _run_fused_phase(
    source: list[Rule],
    steps: list[tuple[str, object]],
    *,
    workers: int,
    statistics: dict | None,
    on_stage,
) -> list[Rule]:
    global _PHASE_RULES, _PHASE_STEPS, _PHASE_TRACK_STATS
    if not steps:
        return source
    track = statistics is not None or on_stage is not None
    local_workers = min(workers, os.cpu_count() or 1, _LOCAL_FORK_MAX_WORKERS)
    if local_workers <= 1 or len(source) < _PARALLEL_MIN_RULES:
        for name, fn in steps:
            started = perf_counter()
            source = [fn(rule) for rule in source]
            if track:
                metrics = {
                    "rules": len(source),
                    "premises": sum(len(rule.premises) for rule in source),
                    "guards": sum(len(rule.guards) for rule in source),
                    "conclusions": sum(len(rule.conclusions) for rule in source),
                    "seconds": perf_counter() - started,
                }
                if statistics is not None:
                    statistics[name] = metrics
                if on_stage is not None:
                    on_stage(name, metrics)
        return source

    started = perf_counter()
    n = len(source)
    n_chunks = min(n, max(local_workers * 4, 1))
    chunk_size = (n + n_chunks - 1) // n_chunks
    spans = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
    _PHASE_RULES = source
    _PHASE_STEPS = tuple(fn for _, fn in steps)
    _PHASE_TRACK_STATS = track
    try:
        with frozen_fork_pool(min(local_workers, len(spans))) as pool:
            parts = list(pool.map(_fused_phase_worker, spans))
    finally:
        _PHASE_RULES = None
        _PHASE_STEPS = ()
        _PHASE_TRACK_STATS = False

    out: list[Rule] = []
    for chunk, _, _, _ in parts:
        out.extend(chunk)
    elapsed = perf_counter() - started
    if track:
        per_step_sec = elapsed / len(steps)
        for s_idx, (name, _) in enumerate(steps):
            metrics = {
                "rules": len(out),
                "premises": sum(p[1][s_idx] for p in parts),
                "guards": sum(p[2][s_idx] for p in parts),
                "conclusions": sum(p[3][s_idx] for p in parts),
                "seconds": per_step_sec,
            }
            if statistics is not None:
                statistics[name] = metrics
            if on_stage is not None:
                on_stage(name, metrics)
    return out


def compress_rule_bank(
    source: list[Rule],
    *,
    allow_aliased_points: bool,
    bounded_coordinates: bool = False,
    algebraic_compression: bool = True,
    simplify_shared_pairs: bool = False,
    statistics: dict | None = None,
    on_stage=None,
    workers: int = 1,
    disabled_stages: Iterable[str] | None = None,
) -> list[Rule]:
    disabled = resolve_disabled_stages(disabled_stages)

    def apply(name, transform):
        nonlocal source
        if name != "input" and name in disabled:
            return
        started = perf_counter()
        source = transform(source)
        if statistics is not None or on_stage is not None:
            metrics = {
                "rules": len(source),
                "premises": sum(len(rule.premises) for rule in source),
                "guards": sum(len(rule.guards) for rule in source),
                "conclusions": sum(len(rule.conclusions) for rule in source),
                "seconds": perf_counter() - started,
            }
            if statistics is not None:
                statistics[name] = metrics
            if on_stage is not None:
                on_stage(name, metrics)

    if statistics is not None or on_stage is not None:
        apply("input", lambda rules: rules)
    trim_fn = _trim_guards_bounded if bounded_coordinates else _trim_guards_unbounded
    phase1_steps: list[tuple[str, object]] = []
    if allow_aliased_points and "contract_points" not in disabled:
        phase1_steps.append(("contract_points", contract))
    if "reduce_incidence_premises" not in disabled:
        phase1_steps.append(("reduce_incidence_premises", reduce_incidence_premises))
    if "trim_guards" not in disabled:
        phase1_steps.append(("trim_guards", trim_fn))
    source = _run_fused_phase(
        source,
        phase1_steps,
        workers=workers,
        statistics=statistics,
        on_stage=on_stage,
    )
    apply(
        "remove_covered_rules",
        lambda rules: remove_covered_rules(rules, workers=workers),
    )
    apply(
        "remove_renamed_covered_rules",
        lambda rules: remove_renamed_coverage_parallel(
            rules, workers, on_progress=on_stage
        ),
    )
    pack_fn = _pack_premises_shared if simplify_shared_pairs else _pack_premises_plain
    phase3_steps: list[tuple[str, object]] = []
    if "pack_premises" not in disabled:
        phase3_steps.append(("pack_premises", pack_fn))
    if algebraic_compression and "reduce_algebraic_premises" not in disabled:
        phase3_steps.append(("reduce_algebraic_premises", reduce_premises))
    source = _run_fused_phase(
        source,
        phase3_steps,
        workers=workers,
        statistics=statistics,
        on_stage=on_stage,
    )
    apply(
        "remove_covered_simplified_rules",
        lambda rules: remove_covered_rules(rules, workers=workers),
    )
    apply("merge_conclusions", merge_conclusions)
    return source
