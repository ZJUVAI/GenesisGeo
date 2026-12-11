"""Leave-one-out proof search backed by compiled native DDAR."""

import heapq
import json
from collections import Counter
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    wait,
)
from contextlib import closing
from itertools import islice
from pathlib import Path
from time import monotonic

from ...api import DDAR
from ...process_workers import Workers, configure_runtime
from ..rules import parse_predicate
from .model import write_bank
from .short_reduction import search_before_deadline
from .certificate import (
    builtin_theory,
    certify_algebraic_shortening_status,
    certify_native_derivation,
    slice_proof_premises,
)
from .model import COMPRESSION_PRELOAD, is_point_rule
from .parallel import iter_bounded_fork_submit
from ..ray_backend import is_ray_enabled, ray_map_chunks, ray_map_items

_RESTRICTED_BUILTINS = (
    "r27",
    "r34",
    "r35",
    "r41",
    "r52",
    "r53",
    "r60",
    "r61",
    "r62",
    "r63",
    "r105",
    "r106",
    "r107",
    "r108",
    "r109",
    "r110",
    "r111",
    "r112",
    "r113",
)
_ORIENTATION_UNLOCK_BUILTINS = (
    "r34",
    "r35",
    "r52",
    "r53",
    "r60",
    "r61",
    "r62",
    "r63",
    "r110",
    "r111",
    "r112",
    "r113",
)
_ORIENTATION_GUARDS = frozenset({"sameclock", "sameside", "nsameside"})
_NATIVE_STATE = None


def _init_core_prefilter_state(raw_state):
    """Initialize compiled Core(p<=max_premises) DDAR bank once per Ray worker."""
    core_lines, timeout_seconds = raw_state
    from ...configs import load_solver_config

    cfg = dict(
        load_solver_config(),
        verdict_only=True,
        export_goal_proofs_only=True,
        custom_deduplicate_grounded_early=True,
        custom_bound_checks_first=True,
        custom_try_builtin_first=True,
        custom_try_anchored=True,
        custom_try_shortlist=True,
        custom_try_fact_anchored=True,
        custom_alpha_prefix=True,
        custom_compact_prefix=True,
        immutable_dependency_tokens=True,
    )
    return DDAR.compile_custom_theorems(core_lines), cfg, float(timeout_seconds)


def _run_core_prefilter_chunk(chunk, state) -> list[str]:
    """Return rule IDs in ``chunk`` that are NOT proved by Core DDAR within timeout."""
    compiled, cfg, timeout_seconds = state
    survivors: list[str] = []
    for rid, prems, concs, pts in chunk:
        p_parsed = [(k, list(a)) for k, a in map(parse_predicate, prems)]
        g_parsed = [(k, list(a)) for k, a in map(parse_predicate, concs)]
        try:
            ok, _ = DDAR.run_ddar_with_compiled_theorems(
                rid,
                pts,
                p_parsed,
                g_parsed,
                compiled,
                500,
                cfg,
                timeout_seconds=timeout_seconds,
            )
            if ok:
                continue
        except Exception:
            pass
        survivors.append(rid)
    return survivors


def prefilter_rules_with_core(
    items: list[tuple[str, list[str], list[str], list[tuple[str, float, float]]]],
    core_rule_lines: list[str],
    *,
    max_premises: int = 5,
    timeout_seconds: float = 0.05,
    workers: int = 1,
) -> tuple[set[str], dict]:
    """Losslessly eliminate incoming rules already proved by DDAR + Core(p<=max_premises).

    Returns (surviving_rule_ids, stats_dict). Strictly lossless: any eliminated rule r
    satisfies r in Th(DDAR + Core(p<=max_premises)) <= Th(B_prev).
    """
    started = monotonic()
    core_filtered = [
        line
        for line in core_rule_lines
        if len([p for p in line.split("|")[1].split(",") if p.strip()]) <= max_premises
    ]
    if not items:
        return set(), {
            "input_rules": 0,
            "core_rules": len(core_filtered),
            "eliminated": 0,
            "survived": 0,
            "seconds": 0.0,
        }
    raw_state = (core_filtered, timeout_seconds)
    if is_ray_enabled() and workers > 1 and len(items) > 64:
        n_chunks = min(max(workers * 2, 1), len(items))
        chunks = [items[i::n_chunks] for i in range(n_chunks)]
        batches = ray_map_chunks(
            _run_core_prefilter_chunk,
            chunks,
            workers=workers,
            state=raw_state,
            state_init=_init_core_prefilter_state,
            pass_state=True,
            ordered=False,
        )
        survived = {rid for batch in batches for rid in batch}
    else:
        state = _init_core_prefilter_state(raw_state)
        survived = set(_run_core_prefilter_chunk(items, state))
    elapsed = monotonic() - started
    eliminated = len(items) - len(survived)
    return survived, {
        "input_rules": len(items),
        "core_rules": len(core_filtered),
        "eliminated": eliminated,
        "survived": len(survived),
        "eliminated_pct": round(100.0 * eliminated / max(len(items), 1), 2),
        "rules_per_sec": round(len(items) / max(elapsed, 1e-6), 1),
        "seconds": round(elapsed, 3),
    }


def _certify_native_slice(task):
    rule, proposal, points, seconds = task
    shortened, timed_out = certify_algebraic_shortening_status(
        rule, proposal, points, seconds=seconds, skip_runtime_check=False
    )
    if shortened is not None:
        return rule.name, "accepted", shortened
    return rule.name, ("timeout" if timed_out else "rejected"), None


def _prove_native_target(rule_name: str):
    (
        snapshot,
        coordinates,
        compiled,
        config,
        builtin_rules,
        max_levels,
        attempt_seconds,
        slice_uncertified,
        slice_min_premises,
        algebraic_seconds,
        algebraic_budget,
        unlock_aa_builtins,
    ) = _NATIVE_STATE
    target = snapshot[rule_name]
    points = coordinates[rule_name]
    premises = [
        (kind, list(args)) for kind, args in map(parse_predicate, target.premises)
    ]
    goals = [
        (kind, list(args)) for kind, args in map(parse_predicate, target.conclusions)
    ]

    def search():
        search_started = monotonic()
        target_has_sameclock = any(
            g.startswith("sameclock ") for g in target.guards
        ) or any(
            p.startswith(("simtri ", "simtrir ", "contri ", "contrir "))
            for p in target.premises
        )
        run_cfg = config
        if unlock_aa_builtins or target_has_sameclock:
            run_cfg = dict(config)
            if unlock_aa_builtins:
                # AA similarity (r34/r35) + properties (r52/r53) are mathematically
                # orientation-entailed under strict ncoll guards (native_aa_simtri/r).
                run_cfg["r34"] = True
                run_cfg["r35"] = True
                run_cfg["r52"] = True
                run_cfg["r53"] = True
            if target_has_sameclock:
                run_cfg.update(dict.fromkeys(_ORIENTATION_UNLOCK_BUILTINS, True))
        solved, trace = DDAR.run_ddar_with_compiled_theorems(
            target.name,
            points,
            premises,
            goals,
            compiled,
            max_levels,
            run_cfg,
            timeout_seconds=attempt_seconds,
        )
        if not solved:
            if (
                attempt_seconds > 0
                and monotonic() - search_started >= attempt_seconds * 0.95
            ):
                return "timeout", None
            return "unsolved", None
        proof = certify_native_derivation(
            target,
            snapshot,
            builtin_rules,
            trace,
            coordinates=points,
            algebraic_seconds=algebraic_seconds,
            algebraic_budget=algebraic_budget,
        )
        if proof is not None:
            return "proved", proof
        if (unlock_aa_builtins or target_has_sameclock) and any(
            fact and fact[0] == "sameclock" and reason == "Numerical Check"
            for fact, _, reason in trace
        ):
            alt_solved, alt_trace = DDAR.run_ddar_with_compiled_theorems(
                target.name,
                points,
                premises,
                goals,
                compiled,
                max_levels,
                config,
                timeout_seconds=attempt_seconds,
            )
            if alt_solved:
                alt_proof = certify_native_derivation(
                    target,
                    snapshot,
                    builtin_rules,
                    alt_trace,
                    coordinates=points,
                    algebraic_seconds=algebraic_seconds,
                    algebraic_budget=algebraic_budget,
                )
                if alt_proof is not None:
                    return "proved", alt_proof
        if slice_uncertified and len(target.premises) >= slice_min_premises:
            steps = tuple(
                (list(stmt), [list(dep) for dep in deps], reason)
                for stmt, deps, reason in trace
            )
            return "uncertified", slice_proof_premises(target, steps)
        return "uncertified", None

    try:
        result, expired = search_before_deadline(search, attempt_seconds + 0.5)
    except Exception:
        return rule_name, "error", None
    if expired:
        return rule_name, "timeout", None
    status, proof = result
    return rule_name, status, proof


def _native_config():
    base_config, builtin_rules = builtin_theory()
    config = dict(base_config)
    config.update(dict.fromkeys(_RESTRICTED_BUILTINS, False))
    config.update(
        custom_skip_problem_name=True,
        custom_deduplicate_grounded_early=True,
        custom_bound_checks_first=True,
        custom_try_builtin_first=True,
        custom_try_anchored=True,
        custom_try_shortlist=True,
        custom_try_fact_anchored=True,
        custom_alpha_prefix=True,
        custom_compact_prefix=True,
        export_goal_proofs_only=True,
        skip_unsolved_export=True,
        immutable_dependency_tokens=True,
        allow_duplicate_points=False,
        targeted_ar=False,
        simplify_ar=False,
    )
    return config, builtin_rules


def _commit_proved_rules(bank, snapshot, proved, counts, audit, stale_names=None):
    if not proved:
        return
    deps = {
        name: {
            source for source in proof.sources if source in snapshot and source != name
        }
        for name, proof in proved.items()
    }
    in_degree = dict.fromkeys(proved, 0)
    for sources in deps.values():
        for source in sources:
            if source in in_degree:
                in_degree[source] += 1
    ordered = sorted(
        proved,
        key=lambda name: (
            len(snapshot[name].premises),
            len(snapshot[name].guards),
            name,
        ),
        reverse=True,
    )
    rank = {name: index for index, name in enumerate(ordered)}
    remaining = set(proved)
    zero_heap = [(rank[name], name) for name in ordered if in_degree[name] == 0]
    all_heap = [(rank[name], name) for name in ordered]
    heapq.heapify(zero_heap)
    heapq.heapify(all_heap)

    while remaining:
        picked = None
        while zero_heap:
            _, candidate = heapq.heappop(zero_heap)
            if candidate in remaining and in_degree[candidate] == 0:
                picked = candidate
                break
        if picked is None:
            while all_heap:
                _, candidate = heapq.heappop(all_heap)
                if candidate in remaining:
                    picked = candidate
                    break
        remaining.remove(picked)
        if picked in bank and all(
            bank.get(source) == snapshot[source] for source in deps[picked]
        ):
            del bank[picked]
            counts["removed"] += 1
            audit.write(
                json.dumps(
                    {
                        "original": snapshot[picked].pipe(),
                        "certificate": proved[picked]._asdict(),
                        "replacement": None,
                    }
                )
                + "\n"
            )
        else:
            counts["stale_dependency"] += 1
            if stale_names is not None:
                stale_names.add(picked)
        for source in deps[picked]:
            if source in remaining:
                in_degree[source] -= 1
                if in_degree[source] == 0:
                    heapq.heappush(zero_heap, (rank[source], source))


def _has_eqar_premise(rule) -> bool:
    return any(p.startswith(("eqangle ", "eqratio ")) for p in rule.premises)


def _apply_native_slices(
    bank,
    snapshot,
    sliced_proposals,
    coordinates,
    workers,
    slice_attempt_seconds,
    counts,
    audit,
):
    live_slices = [
        (snapshot[name], proposal, coordinates[name], slice_attempt_seconds)
        for name, proposal in sliced_proposals.items()
        if bank.get(name) == snapshot[name] and name in coordinates
    ]
    counts["sliced_candidates"] = len(live_slices)
    if not live_slices:
        return
    slice_wall = max(2.0, slice_attempt_seconds * 4 + 1.0)
    if workers <= 1 or len(live_slices) == 1:
        results = [
            {"status": "ok", "output": _certify_native_slice(task)}
            for task in live_slices
        ]
    else:
        results = []
        configure_runtime(*COMPRESSION_PRELOAD)
        with (
            closing(Workers(2048)) as children,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending = iter(live_slices)
            active = {
                pool.submit(children.call, _certify_native_slice, task, slice_wall)
                for task in islice(pending, workers * 2)
            }
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    active.remove(future)
                    nxt = next(pending, None)
                    if nxt is not None:
                        active.add(
                            pool.submit(
                                children.call, _certify_native_slice, nxt, slice_wall
                            )
                        )
                    results.append(future.result())
    for res in results:
        if res["status"] != "ok":
            counts[f"sliced_{res['status']}"] += 1
            continue
        rname, sl_status, shortened = res["output"]
        counts[f"sliced_{sl_status}"] += 1
        if (
            sl_status == "accepted"
            and shortened is not None
            and bank.get(rname) == snapshot[rname]
        ):
            orig = snapshot[rname]
            bank[rname] = shortened
            counts["sliced_premises_removed"] += len(orig.premises) - len(
                shortened.premises
            )
            counts["sliced_guards_removed"] += len(orig.guards) - len(shortened.guards)
            audit.write(
                json.dumps(
                    {
                        "original": orig.pipe(),
                        "replacement": shortened.pipe(),
                        "method": "native_trace_slice",
                    }
                )
                + "\n"
            )


def _select_native_targets(
    snapshot: dict,
    coordinates: dict,
    target_max_premises: int | None,
    include_names: set[str] | None = None,
    exclude_names: set[str] | None = None,
) -> list:
    return sorted(
        (
            rule
            for rule in snapshot.values()
            if is_point_rule(rule)
            and rule.conclusions
            and coordinates.get(rule.name)
            and (include_names is None or rule.name in include_names)
            and (not exclude_names or rule.name not in exclude_names)
            and (
                target_max_premises is None or len(rule.premises) <= target_max_premises
            )
        ),
        key=lambda rule: (len(rule.premises), len(rule.guards), rule.name),
        reverse=True,
    )


def _select_native_sources(
    snapshot: dict,
    *,
    exclude_orientation_sources: bool,
    source_max_premises: int | None,
    source_max_eqar_premises: int | None,
    source_rule_limit: int | None,
    prioritize_non_eqar: bool = True,
    diff_only_guards: bool = False,
) -> list:
    sort_key = (
        (
            lambda rule: (
                len(rule.premises) > 3 and _has_eqar_premise(rule),
                len(rule.premises),
                _has_eqar_premise(rule),
                len(rule.guards),
                rule.name,
            )
        )
        if prioritize_non_eqar
        else (lambda rule: (len(rule.premises), len(rule.guards), rule.name))
    )
    source_rules = sorted(
        (
            rule
            for rule in snapshot.values()
            if is_point_rule(rule)
            and (
                not exclude_orientation_sources
                or not any(
                    parse_predicate(g)[0] in _ORIENTATION_GUARDS for g in rule.guards
                )
            )
            and (
                not diff_only_guards
                or all(parse_predicate(g)[0] == "diff" for g in rule.guards)
            )
            and (
                source_max_premises is None or len(rule.premises) <= source_max_premises
            )
            and (
                source_max_eqar_premises is None
                or len(rule.premises) <= source_max_eqar_premises
                or not _has_eqar_premise(rule)
            )
        ),
        key=sort_key,
    )
    if source_rule_limit is not None:
        source_rules = source_rules[:source_rule_limit]
    return source_rules


_COMPILED_DDAR_DIGEST: str | None = None
_COMPILED_DDAR_BANK = None


def _init_ray_native_state(payload):
    """Compile source theorems once per Ray worker process (cached across passes) and populate _NATIVE_STATE."""
    global _NATIVE_STATE, _COMPILED_DDAR_DIGEST, _COMPILED_DDAR_BANK
    import hashlib

    (
        snapshot,
        target_coordinates,
        source_pipes,
        config,
        builtin_rules,
        max_levels,
        attempt_seconds,
        slice_uncertified,
        slice_min_premises,
        algebraic_seconds,
        algebraic_budget,
        unlock_aa_builtins,
    ) = payload
    digest = hashlib.sha256("\n".join(source_pipes).encode("utf-8")).hexdigest()
    if _COMPILED_DDAR_DIGEST != digest or _COMPILED_DDAR_BANK is None:
        _COMPILED_DDAR_BANK = DDAR.compile_custom_theorems(source_pipes)
        _COMPILED_DDAR_DIGEST = digest
    compiled = _COMPILED_DDAR_BANK
    _NATIVE_STATE = (
        snapshot,
        target_coordinates,
        compiled,
        config,
        builtin_rules,
        max_levels,
        attempt_seconds,
        slice_uncertified,
        slice_min_premises,
        algebraic_seconds,
        algebraic_budget,
        unlock_aa_builtins,
    )
    return True


def _execute_native_pass(
    bank: dict,
    coordinates: dict,
    workers: int,
    audit,
    *,
    max_levels: int,
    attempt_seconds: float,
    source_max_premises: int | None,
    source_max_eqar_premises: int | None,
    source_rule_limit: int | None,
    target_max_premises: int | None,
    exclude_orientation_sources: bool,
    slice_uncertified: bool,
    slice_min_premises: int,
    slice_attempt_seconds: float,
    prioritize_non_eqar: bool = True,
    diff_only_guards: bool = False,
    algebraic_seconds: float = 0.06,
    algebraic_budget: int = 6,
    unlock_aa_builtins: bool = False,
    skip_full_bank: bool = False,
    include_targets: set[str] | None = None,
    retry_names: set[str] | None = None,
    unsolved_names: set[str] | None = None,
    exclude_targets: set[str] | None = None,
    uncertified_names: set[str] | None = None,
) -> tuple[Counter, int, int, float]:
    """Run one compiled-DDAR leave-one-out pass against live ``bank``."""
    global _NATIVE_STATE
    pass_started = monotonic()
    snapshot = dict(bank)
    targets = _select_native_targets(
        snapshot,
        coordinates,
        target_max_premises,
        include_names=include_targets,
        exclude_names=exclude_targets,
    )
    counts = Counter()
    proved = {}
    sliced_proposals = {}
    compiled_sources = 0
    if targets:
        config, builtin_rules = _native_config()
        if skip_full_bank:
            config["custom_skip_full_bank"] = True
        source_rules = _select_native_sources(
            snapshot,
            exclude_orientation_sources=exclude_orientation_sources,
            source_max_premises=source_max_premises,
            source_max_eqar_premises=source_max_eqar_premises,
            source_rule_limit=source_rule_limit,
            prioritize_non_eqar=prioritize_non_eqar,
            diff_only_guards=diff_only_guards,
        )
        compiled_sources = len(source_rules)
        source_pipes = [rule.pipe() for rule in source_rules]
        target_coordinates = {rule.name: coordinates[rule.name] for rule in targets}
        target_names = [rule.name for rule in targets]
        use_ray = is_ray_enabled() and workers > 1 and len(targets) > 1
        if use_ray:
            needed_names = set(target_names) | {rule.name for rule in source_rules}
            slim_snapshot = {name: snapshot[name] for name in needed_names}
            ray_payload = (
                slim_snapshot,
                target_coordinates,
                source_pipes,
                config,
                builtin_rules,
                max_levels,
                attempt_seconds,
                slice_uncertified,
                slice_min_premises,
                algebraic_seconds,
                algebraic_budget,
                unlock_aa_builtins,
            )
            chunk_sz = (
                1
                if attempt_seconds >= 1.5
                else max(2, min(16, len(target_names) // max(workers * 4, 1) or 1))
            )
            stride = max(1, (len(target_names) + chunk_sz - 1) // chunk_sz)
            balanced_targets = [
                name
                for offset in range(stride)
                for name in target_names[offset::stride]
            ]
            result_iter = ray_map_items(
                _prove_native_target,
                balanced_targets,
                workers=workers,
                chunk_size=chunk_sz,
                state=ray_payload,
                state_init=_init_ray_native_state,
                ordered=False,
                stall_timeout=90.0,
            )
        else:
            compiled = DDAR.compile_custom_theorems(source_pipes)
            _NATIVE_STATE = (
                snapshot,
                target_coordinates,
                compiled,
                config,
                builtin_rules,
                max_levels,
                attempt_seconds,
                slice_uncertified,
                slice_min_premises,
                algebraic_seconds,
                algebraic_budget,
                unlock_aa_builtins,
            )
            result_iter = iter_bounded_fork_submit(
                _prove_native_target,
                target_names,
                workers,
                lifetime=16384,
                freeze=True,
            )
        try:
            for checked, (rule_name, status, payload) in enumerate(result_iter, 1):
                counts[status] += 1
                if status == "proved" and payload is not None:
                    proved[rule_name] = payload
                elif status == "uncertified":
                    if payload is not None:
                        sliced_proposals[rule_name] = payload
                    if uncertified_names is not None:
                        uncertified_names.add(rule_name)
                elif status == "timeout" and retry_names is not None:
                    retry_names.add(rule_name)
                elif status == "unsolved" and unsolved_names is not None:
                    unsolved_names.add(rule_name)
                if checked % 512 == 0:
                    elapsed = monotonic() - pass_started
                    print(
                        json.dumps(
                            {
                                "stage": "reproof-native-leave-one",
                                "checked": checked,
                                "targets": len(targets),
                                "proved": counts["proved"],
                                "rules_per_second": checked / elapsed,
                                "estimated_remaining": (len(targets) - checked)
                                * elapsed
                                / checked,
                            }
                        ),
                        flush=True,
                    )
        finally:
            _NATIVE_STATE = None

    _commit_proved_rules(bank, snapshot, proved, counts, audit, stale_names=retry_names)
    if slice_uncertified and sliced_proposals:
        _apply_native_slices(
            bank,
            snapshot,
            sliced_proposals,
            coordinates,
            workers,
            slice_attempt_seconds,
            counts,
            audit,
        )
    return counts, compiled_sources, len(targets), monotonic() - pass_started


def run_native_leave_one(
    bank: dict,
    coordinates: dict,
    output: Path,
    workers: int,
    *,
    max_levels: int = 3,
    attempt_seconds: float = 4.0,
    source_max_premises: int | None = None,
    source_max_eqar_premises: int | None = None,
    source_rule_limit: int | None = None,
    target_max_premises: int | None = None,
    exclude_orientation_sources: bool = False,
    slice_uncertified: bool = False,
    slice_min_premises: int = 11,
    slice_attempt_seconds: float = 0.20,
    prioritize_non_eqar: bool = True,
    diff_only_guards: bool = False,
    algebraic_seconds: float = 0.06,
    algebraic_budget: int = 6,
    unlock_aa_builtins: bool = False,
    skip_full_bank: bool = False,
    pass_configs: tuple[dict, ...] | None = None,
):
    """Attempt leave-one-out proofs via fork-shared compiled DDAR."""
    started = monotonic()
    output.mkdir(parents=True, exist_ok=True)
    base_kwargs = {
        "max_levels": max_levels,
        "attempt_seconds": attempt_seconds,
        "source_max_premises": source_max_premises,
        "source_max_eqar_premises": source_max_eqar_premises,
        "source_rule_limit": source_rule_limit,
        "target_max_premises": target_max_premises,
        "exclude_orientation_sources": exclude_orientation_sources,
        "slice_uncertified": slice_uncertified,
        "slice_min_premises": slice_min_premises,
        "slice_attempt_seconds": slice_attempt_seconds,
        "prioritize_non_eqar": prioritize_non_eqar,
        "diff_only_guards": diff_only_guards,
        "algebraic_seconds": algebraic_seconds,
        "algebraic_budget": algebraic_budget,
        "unlock_aa_builtins": unlock_aa_builtins,
        "skip_full_bank": skip_full_bank,
    }
    specs = (
        tuple({**base_kwargs, **override} for override in pass_configs)
        if pass_configs
        else (base_kwargs,)
    )
    total_counts = Counter()
    pass_summaries = []
    prev_retry_names: set[str] | None = None
    prev_unsolved_names: set[str] | None = None
    prev_uncertified: set[str] | None = None
    with (output / "edits.jsonl").open("x") as audit:
        for index, raw_spec in enumerate(specs, 1):
            spec = dict(raw_spec)
            retry_prev_timeout_only = spec.pop("retry_prev_timeout_only", False)
            retry_prev_unsolved = spec.pop("retry_prev_unsolved", False)
            retry_prev_uncertified = spec.pop("retry_prev_uncertified", False)
            skip_prev_uncertified = spec.pop("skip_prev_uncertified", False)
            if retry_prev_timeout_only:
                include_targets = set(prev_retry_names or ())
                if retry_prev_unsolved and prev_unsolved_names:
                    include_targets |= prev_unsolved_names
                if retry_prev_uncertified and prev_uncertified:
                    include_targets |= prev_uncertified
            else:
                include_targets = None
            exclude_targets = (
                (prev_uncertified or set()) if skip_prev_uncertified else None
            )
            cur_retry: set[str] = set()
            cur_unsolved: set[str] = set()
            cur_uncertified: set[str] = set()
            p_counts, p_sources, p_targets, p_seconds = _execute_native_pass(
                bank,
                coordinates,
                workers,
                audit,
                include_targets=include_targets,
                retry_names=cur_retry,
                unsolved_names=cur_unsolved,
                exclude_targets=exclude_targets,
                uncertified_names=cur_uncertified,
                **spec,
            )
            prev_retry_names = cur_retry
            prev_unsolved_names = cur_unsolved
            prev_uncertified = cur_uncertified
            total_counts.update(p_counts)
            pass_summaries.append(
                {
                    "pass": index,
                    "checked": p_targets,
                    "compiled_sources": p_sources,
                    "counts": dict(p_counts),
                    "attempt_seconds": spec["attempt_seconds"],
                    "source_max_premises": spec["source_max_premises"],
                    "source_rule_limit": spec["source_rule_limit"],
                    "slice_uncertified": spec["slice_uncertified"],
                    "seconds": p_seconds,
                }
            )

    last_spec = specs[-1]
    summary = {
        "output_rules": len(bank),
        "premises": sum(len(rule.premises) for rule in bank.values()),
        "guards": sum(len(rule.guards) for rule in bank.values()),
        "checked": pass_summaries[0]["checked"],
        "counts": dict(total_counts),
        "max_levels": last_spec["max_levels"],
        "source_max_premises": last_spec["source_max_premises"],
        "source_max_eqar_premises": last_spec["source_max_eqar_premises"],
        "source_rule_limit": last_spec["source_rule_limit"],
        "exclude_orientation_sources": last_spec["exclude_orientation_sources"],
        "slice_uncertified": last_spec["slice_uncertified"],
        "compiled_sources": pass_summaries[-1]["compiled_sources"],
        "seconds": monotonic() - started,
    }
    if pass_configs:
        summary["passes"] = pass_summaries
    if last_spec["target_max_premises"] is not None:
        summary["target_max_premises"] = last_spec["target_max_premises"]
    write_bank(output, bank, summary)
