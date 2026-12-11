"""Recheck premise deletions and proofs using only the built-in DDAR rules."""

import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from functools import partial
from itertools import combinations, islice
from time import monotonic

from ...process_workers import Workers, configure_runtime
from ..algebra.predicate_encodings import EXPLICIT_NONZERO, domain_guards
from ..algebra.search import prove
from ..algebra.strict_certificate import linear_anchor
from ..rules import canonical, parse_predicate
from ..runtime import check_runtime, check_statements
from .algebra import LINEAR_CONCLUSIONS, check_linear_conclusion
from .body_merging import head_domains_hold
from .certificate import (
    analyze_builtin_rule,
    builtin_shortening,
    certify_algebraic_rule_status,
    certify_algebraic_shortening,
    certify_algebraic_shortening_status,
    certify_equivalent_slice,
    find_builtin_derivation,
    is_valid_shortening,
    shortening_obligation,
    slice_proof_premises,
)
from .guards import trim_guards, trim_native_distance_guards
from .matching import entailed_guards, guard_key
from .model import COMPRESSION_PRELOAD, is_point_rule, write_bank
from .numerical_filter import (
    RuleCounterexampleFilter,
    essential_premises,
    has_counterexample,
)
from .parallel import dispatch_chunks, dispatch_items, frozen_fork_pool
from ..ray_backend import is_ray_enabled, ray_map_chunks
from .short_reduction import search_before_deadline

_DEFAULT_CERTIFY_SHORTENING = certify_algebraic_shortening
_DEFAULT_CERTIFY_SHORTENING_STATUS = certify_algebraic_shortening_status
_DEFAULT_FIND_BUILTIN = find_builtin_derivation
_DEFAULT_BUILTIN_SHORTENING = builtin_shortening
_DEFAULT_ESSENTIAL_PREMISES = essential_premises
_DEFAULT_HAS_COUNTEREXAMPLE = has_counterexample


def _reprove_length_budget(
    n_in, attempts, attempt_seconds, max_consecutive_timeouts, adaptive_budget
):
    if not adaptive_budget:
        return attempt_seconds, attempts, max_consecutive_timeouts, 1, None
    if n_in <= 8:
        cap, secs, mct, max_passes = 10, 0.20, 2, 2
    elif n_in <= 12:
        cap, secs, mct, max_passes = 8, 0.12, 2, 2
    elif n_in <= 16:
        cap, secs, mct, max_passes = 6, 0.11, 2, 1
    else:
        cap, secs, mct, max_passes = 6, 0.10, 2, 1
    if attempt_seconds is not None:
        secs = min(secs, attempt_seconds)
    capped_attempts = min(attempts, cap) if attempts is not None else cap
    return secs, capped_attempts, mct, 1, max_passes


def _project_premises(base, dropped):
    retained = tuple(fact for fact in base.premises if fact not in dropped)
    bound = {point for fact in retained for point in parse_predicate(fact)[1]}
    return base._replace(
        premises=retained,
        guards=tuple(
            guard
            for guard in base.guards
            if bound.issuperset(parse_predicate(guard)[1])
        ),
    )


def _rank_drop_premises(rule, essential):
    conc_points = {pt for fact in rule.conclusions for pt in parse_predicate(fact)[1]}
    point_degrees = Counter(
        pt for fact in rule.premises for pt in set(parse_predicate(fact)[1])
    )

    def _drop_priority(fact):
        kind, args = parse_predicate(fact)
        pts = set(args)
        ext = pts - conc_points
        min_ext_deg = min((point_degrees[p] for p in ext), default=999)
        return (
            kind not in {"eqangle", "eqratio"},
            min_ext_deg,
            -len(ext),
            -len(pts),
        )

    return sorted(
        (fact for fact in rule.premises if fact not in essential),
        key=_drop_priority,
    )


def _verify_runtime_steps(steps, points):
    pts_list = [{"name": name, "x": x, "y": y} for name, x, y in points]
    for idx in range(len(steps) - 1, -1, -1):
        cand = steps[idx]
        runtime_row = {
            "points": pts_list,
            "guards": ", ".join(cand.guards),
            "rule_text": (
                ", ".join(cand.premises) + " => " + ", ".join(cand.conclusions)
            ),
        }
        if (
            all(
                check_statements(
                    runtime_row, (*cand.premises, *cand.guards, *cand.conclusions)
                )
            )
            and check_runtime(runtime_row)["passed"]
        ):
            return steps[: idx + 1]
    return []


def _reprove_length(
    rule,
    points,
    attempts,
    timeout,
    *,
    attempt_seconds=0.10,
    max_consecutive_timeouts=2,
    adaptive_budget=False,
):
    """Try dropping groups of premises, retaining only independently re-proved rules."""
    (
        attempt_seconds,
        attempts,
        max_consecutive_timeouts,
        greedy_nl,
        max_greedy_passes,
    ) = _reprove_length_budget(
        len(rule.premises),
        attempts,
        attempt_seconds,
        max_consecutive_timeouts,
        adaptive_budget,
    )
    use_status = certify_algebraic_shortening is _DEFAULT_CERTIFY_SHORTENING
    fast_certify = (
        use_status
        and certify_algebraic_shortening_status is _DEFAULT_CERTIFY_SHORTENING_STATUS
        and bool(points)
    )
    if fast_certify and not rule.conclusions:
        return None, False
    current = rule
    steps = []
    checked = 0
    consecutive_timeouts = 0
    use_cached_filter = (
        essential_premises is _DEFAULT_ESSENTIAL_PREMISES
        and has_counterexample is _DEFAULT_HAS_COUNTEREXAMPLE
    )
    cx_filter = RuleCounterexampleFilter(rule, points) if use_cached_filter else None
    essential = (
        cx_filter.essential_premises()
        if cx_filter is not None
        else essential_premises(current, points)
    )

    def _has_cx(base, proposal, *, nonlinear_directions=0):
        if cx_filter is not None:
            return cx_filter.has_counterexample(
                proposal, nonlinear_directions=nonlinear_directions
            )
        return has_counterexample(base, proposal, points)

    def try_drop(facts):
        nonlocal current, checked, consecutive_timeouts
        if (
            not facts
            or (attempts is not None and checked >= attempts)
            or (
                max_consecutive_timeouts is not None
                and consecutive_timeouts >= max_consecutive_timeouts
            )
        ):
            return
        proposal = _project_premises(current, set(facts))
        replacement = None
        timed_out = False
        if is_valid_shortening(current, proposal) and not _has_cx(
            current, proposal, nonlinear_directions=1
        ):
            checked += 1
            if adaptive_budget and len(facts) > 1 and len(proposal.premises) <= 10:
                probe_seconds = attempt_seconds * 0.65
            else:
                probe_seconds = attempt_seconds * (0.40 if len(facts) > 1 else 0.55)
            if fast_certify:
                replacement, timed_out = certify_algebraic_shortening_status(
                    current,
                    proposal,
                    points,
                    seconds=probe_seconds,
                    skip_runtime_check=True,
                )
            elif use_status:
                replacement, timed_out = certify_algebraic_shortening_status(
                    current, proposal, points, seconds=probe_seconds
                )
            else:
                replacement = certify_algebraic_shortening(
                    current, proposal, points, seconds=probe_seconds
                )
        if replacement is not None:
            consecutive_timeouts = 0
            current = replacement
            steps.append(replacement)
            return
        if timed_out:
            consecutive_timeouts += 1
        if len(facts) > 1 and (
            max_consecutive_timeouts is None
            or consecutive_timeouts < max_consecutive_timeouts
        ):
            middle = len(facts) // 2
            try_drop(facts[:middle])
            try_drop(facts[middle:])

    def search():
        ranked = _rank_drop_premises(rule, essential)
        if len(ranked) > 1 and points:
            drop_all = _project_premises(current, set(ranked))
            if not is_valid_shortening(current, drop_all) or _has_cx(
                current, drop_all, nonlinear_directions=1
            ):
                untried = list(ranked)
                greedy_passes = 0
                while (
                    untried
                    and (max_greedy_passes is None or greedy_passes < max_greedy_passes)
                    and (attempts is None or checked < attempts)
                    and (
                        max_consecutive_timeouts is None
                        or consecutive_timeouts < max_consecutive_timeouts
                    )
                ):
                    greedy_passes += 1
                    tentative = current
                    batch = []
                    for fact in untried:
                        prop = _project_premises(tentative, {fact})
                        if is_valid_shortening(current, prop) and not _has_cx(
                            current, prop, nonlinear_directions=greedy_nl
                        ):
                            tentative = prop
                            batch.append(fact)
                    if not batch:
                        break
                    batch_set = set(batch)
                    try_drop(batch)
                    untried = [
                        f
                        for f in untried
                        if f in current.premises and f not in batch_set
                    ]
                    if len(current.premises) == len(tentative.premises):
                        break
                return
        try_drop(ranked)

    _, expired = search_before_deadline(search, timeout)
    if fast_certify and steps:
        steps = _verify_runtime_steps(steps, points)
    return steps or None, expired


def _has_eligible_external_point(rule) -> bool:
    if not is_point_rule(rule):
        return False
    heads = {p for head in rule.conclusions for p in parse_predicate(head)[1]}
    degrees = Counter(
        point for fact in rule.premises for point in frozenset(parse_predicate(fact)[1])
    )
    return any(deg <= 4 for point, deg in degrees.items() if point not in heads)


def _reprove_external_points(rule, coordinates):
    """Try eliminating auxiliary points together with their binding conditions."""
    if not is_point_rule(rule):
        return None

    def points(fact):
        return frozenset(parse_predicate(fact)[1])

    body = {fact: points(fact) for fact in rule.premises}
    guards = {fact: points(fact) for fact in rule.guards}
    heads = frozenset().union(*map(points, rule.conclusions))
    use_cached_filter = has_counterexample is _DEFAULT_HAS_COUNTEREXAMPLE and bool(
        coordinates
    )
    cx_filter = (
        RuleCounterexampleFilter(rule, coordinates) if use_cached_filter else None
    )
    steps = []
    attempted = set()
    while True:
        degrees = Counter(point for fact in rule.premises for point in body[fact])
        candidates = sorted(
            (
                point
                for point in degrees.keys() - heads - attempted
                if degrees[point] <= 4
            ),
            key=lambda point: (degrees[point], point),
        )
        for point in candidates:
            attempted.add(point)
            retained = tuple(fact for fact in rule.premises if point not in body[fact])
            bound = frozenset().union(*(body[fact] for fact in retained))
            proposal = rule._replace(
                premises=retained,
                guards=tuple(fact for fact in rule.guards if guards[fact] <= bound),
            )
            if not is_valid_shortening(rule, proposal):
                continue
            refuted = (
                cx_filter.has_counterexample(proposal)
                if cx_filter is not None
                else has_counterexample(rule, proposal, coordinates)
            )
            if refuted:
                continue
            replacement = certify_algebraic_shortening(
                rule, proposal, coordinates, seconds=0.15
            )
            if replacement is not None:
                rule = replacement
                steps.append(rule)
                if use_cached_filter:
                    cx_filter = RuleCounterexampleFilter(rule, coordinates)
                # Removing one point can make an adjacent point eligible.
                break
        else:
            return steps or None


def _external_point_groups(rule):
    """Prefer adjacent auxiliary points whose combined deletion removes facts."""
    heads = {point for head in rule.conclusions for point in parse_predicate(head)[1]}
    incident = defaultdict(set)
    neighbors = defaultdict(set)
    for i, fact in enumerate(rule.premises):
        external = set(parse_predicate(fact)[1]) - heads
        for point in external:
            incident[point].add(i)
        for a, b in combinations(sorted(external), 2):
            neighbors[a].add(b)
            neighbors[b].add(a)

    groups = {frozenset((a, b)) for a, nodes in neighbors.items() for b in nodes}
    pending = set(neighbors)
    while pending:
        component = set()
        queue = [pending.pop()]
        while queue:
            point = queue.pop()
            component.add(point)
            new = neighbors[point] & pending
            pending.difference_update(new)
            queue.extend(new)
        if len(component) > 2:
            groups.add(frozenset(component))
    candidates = [
        (group, len(set().union(*(incident[point] for point in group))))
        for group in groups
    ]
    return sorted(
        candidates, key=lambda entry: (entry[1], -len(entry[0]), sorted(entry[0]))
    )


def _reprove_external_groups(rule, coordinates, attempts):
    if not is_point_rule(rule):
        return None
    current = rule
    chain = []
    for group, _ in _external_point_groups(rule)[:attempts]:
        retained = tuple(
            premise
            for premise in current.premises
            if group.isdisjoint(parse_predicate(premise)[1])
        )
        bound = {point for premise in retained for point in parse_predicate(premise)[1]}
        proposal = current._replace(
            premises=retained,
            guards=tuple(
                guard
                for guard in current.guards
                if bound.issuperset(parse_predicate(guard)[1])
            ),
        )
        replacement = certify_algebraic_shortening(
            current, proposal, coordinates, seconds=0.8
        )
        if replacement is not None:
            current = replacement
            chain.append(replacement)
    return chain or None


def _recheck(
    task,
    *,
    timeout=None,
    attempt_seconds=0.8,
    adaptive_budget=False,
    weaken_ncoll=False,
    drop_redundant_orientation=False,
):
    rule, points, proposal, mode, attempts = task
    if mode == "reduce-builtin":
        if find_builtin_derivation is not _DEFAULT_FIND_BUILTIN:
            return find_builtin_derivation(rule, points)
        if attempt_seconds < 0.03:
            return find_builtin_derivation(
                rule, points, levels=4, timeout_seconds=attempt_seconds
            )
        return find_builtin_derivation(rule, points)
    if mode == "reduce-builtin-cached":
        if find_builtin_derivation is not _DEFAULT_FIND_BUILTIN:
            proof = find_builtin_derivation(rule, points)
            return ("proved", proof) if proof is not None else ("unknown", None)
        return analyze_builtin_rule(rule, points)
    if mode == "certify-shortening":
        return certify_algebraic_shortening(
            rule, proposal, points, seconds=attempt_seconds
        )
    if mode == "reduce-builtin-heads":
        edits = []
        for head in rule.conclusions:
            target = rule._replace(conclusions=(head,))
            if parse_predicate(head)[0] not in LINEAR_CONCLUSIONS:
                continue
            if not check_linear_conclusion(target):
                continue
            proof = find_builtin_derivation(target, points)
            if proof is not None:
                edits.append((head, proof._asdict()))
        return edits or None
    if mode == "slice-builtin-premises":
        if builtin_shortening is not _DEFAULT_BUILTIN_SHORTENING:
            return builtin_shortening(rule, points)
        return builtin_shortening(rule, points, seconds=attempt_seconds)
    if mode == "slice-equivalent-premises":
        return certify_equivalent_slice(rule, proposal, points)
    if mode == "reprove-length":
        return _reprove_length(
            rule,
            points,
            attempts,
            timeout,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
        )
    if mode == "reprove-external-points":
        return _reprove_external_points(rule, points)
    if mode == "reprove-external-groups":
        return _reprove_external_groups(rule, points, attempts)
    if mode == "reprove-minimal-guards":
        return reprove_minimal_guards(
            rule,
            points,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
            weaken_ncoll=weaken_ncoll,
            drop_redundant_orientation=drop_redundant_orientation,
        )

    priority = []
    for fact in rule.premises:
        kind, args = parse_predicate(fact)
        if kind in LINEAR_CONCLUSIONS:
            priority.append((fact, len(set(args))))
    priority.sort(key=lambda entry: -entry[1])
    chain = []
    for premise, _ in priority[:attempts]:
        shorter = rule._replace(
            premises=tuple(fact for fact in rule.premises if fact != premise)
        )
        obligation = shortening_obligation(rule, shorter)
        if obligation is not None and check_linear_conclusion(obligation):
            chain.append(shorter)
            rule = shorter
    return chain or None


def _read_slices(path, bank):
    slices = {}
    if path is not None:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                rule = bank.get(row["name"])
                if rule is not None and row.get("status") == "unchecked":
                    proposal = slice_proof_premises(rule, row["trace"])
                    if proposal is not None:
                        slices[rule.name] = proposal
    return slices


def read_coordinates(path, needed):
    """Read only the needed rule coordinates from a JSONL file."""
    coordinates = {}
    if needed:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                name = row["rule_id"]
                if name in needed:
                    coordinates[name] = [
                        (p["name"], p["x"], p["y"]) for p in row["points"]
                    ]
                    needed.remove(name)
                    if not needed:
                        break
    return coordinates


_EQUIVALENT_MIN_PARALLEL = 256


def _resolve_builtin_task(rule, mode, slices, builtin_cache):
    task_mode = mode
    task_proposal = slices.get(rule.name)
    if builtin_cache is None:
        return task_mode, task_proposal, False
    cached = builtin_cache.get(rule.name)
    if cached is None:
        return task_mode, task_proposal, False
    kind = cached[0]
    if (
        mode == "reduce-builtin"
        and find_builtin_derivation is _DEFAULT_FIND_BUILTIN
        and rule.conclusions == cached[2]
        and (
            (kind == "unsolved" and frozenset(rule.premises) <= cached[1])
            or (kind == "solved_proposal" and rule.premises == cached[1])
        )
    ):
        return None, None, True
    if (
        mode == "slice-builtin-premises"
        and builtin_shortening is _DEFAULT_BUILTIN_SHORTENING
    ):
        if (
            kind == "unsolved"
            and frozenset(rule.premises) <= cached[1]
            and rule.conclusions == cached[2]
        ):
            return None, None, True
        if (
            kind == "solved_proposal"
            and rule.premises == cached[1]
            and rule.conclusions == cached[2]
        ):
            task_proposal = cached[3]
            if task_proposal is None:
                return None, None, True
            task_mode = "certify-shortening"
    return task_mode, task_proposal, False


def _equivalent_length_chunk(chunk_and_attempts):
    rules_chunk, attempts = chunk_and_attempts
    return [
        (rule.name, _recheck((rule, None, None, "equivalent-length", attempts)))
        for rule in rules_chunk
    ]


def _select_reduction_targets(
    bank,
    mode,
    budget,
    slices,
    proof_traces,
    drop_redundant_orientation,
    max_target_premises=None,
    min_target_premises=None,
):
    ordered = sorted(
        bank.values(),
        key=(
            (lambda rule: (-len(rule.guards), rule.name))
            if mode == "reprove-minimal-guards"
            else (lambda rule: (-len(rule.premises), rule.name))
        ),
    )
    eligible = (rule for rule in ordered if proof_traces is None or rule.name in slices)
    if max_target_premises is not None and mode in {
        "reprove-length",
        "slice-builtin-premises",
    }:
        eligible = (
            rule for rule in eligible if len(rule.premises) <= max_target_premises
        )
    if min_target_premises is not None and mode in {
        "reprove-length",
        "slice-builtin-premises",
    }:
        eligible = (
            rule for rule in eligible if len(rule.premises) >= min_target_premises
        )
    if mode == "reprove-external-groups":
        eligible = (rule for rule in eligible if _external_point_groups(rule))
    elif mode == "reprove-external-points":
        eligible = (rule for rule in eligible if _has_eligible_external_point(rule))
    elif mode == "reprove-minimal-guards":
        target_guards = (
            MINIMIZABLE_GUARDS | {"sameclock", "sameside"}
            if drop_redundant_orientation
            else MINIMIZABLE_GUARDS
        )
        eligible = (
            rule
            for rule in eligible
            if any(parse_predicate(guard)[0] in target_guards for guard in rule.guards)
        )
    return ordered, list(islice(eligible, budget))


def _build_reduction_worker(
    mode,
    timeout,
    attempt_seconds,
    adaptive_budget,
    weaken_ncoll,
    drop_redundant_orientation,
):
    if mode == "reprove-length":
        return partial(
            _recheck,
            timeout=timeout,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
        )
    if mode == "reprove-minimal-guards":
        return partial(
            _recheck,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
            weaken_ncoll=weaken_ncoll,
            drop_redundant_orientation=drop_redundant_orientation,
        )
    if mode in {"reduce-builtin", "slice-builtin-premises"}:
        return partial(
            _recheck,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
        )
    return _recheck


def _build_work_items(
    targets, needed, mode, slices, builtin_cache, caching_builtin, stats
):
    work_items = []
    default_task_mode = "reduce-builtin-cached" if caching_builtin else mode
    for rule in targets:
        if rule.name in needed:
            continue
        if builtin_cache is not None and not caching_builtin:
            task_mode, task_proposal, skipped = _resolve_builtin_task(
                rule, mode, slices, builtin_cache
            )
            if skipped:
                stats["no_certificate"] += 1
                continue
        else:
            task_mode = default_task_mode
            task_proposal = slices.get(rule.name)
        work_items.append((rule, task_mode, task_proposal))
    if work_items:
        configure_runtime(*COMPRESSION_PRELOAD)
    return work_items


def _record_reduction_edit(
    bank,
    rule,
    edit,
    mode,
    chain_mode,
    algebraic_chain,
    stats,
    audit,
):
    if mode == "reduce-builtin":
        del bank[rule.name]
        event = {
            "method": "builtin_proof",
            "certificate": edit._asdict(),
            "replacement": None,
        }
    elif mode == "reduce-builtin-heads":
        proved = dict(edit)
        retained = tuple(head for head in rule.conclusions if head not in proved)
        replacement = rule._replace(conclusions=retained) if retained else None
        if replacement is None:
            del bank[rule.name]
        else:
            bank[rule.name] = replacement
        stats["removed_heads"] += len(proved)
        event = {
            "method": "builtin_head_proofs",
            "certificates": proved,
            "replacement": replacement.pipe() if replacement else None,
        }
    else:
        replacement = edit[-1] if chain_mode else edit
        bank[rule.name] = replacement
        stats["premises_removed"] += len(rule.premises) - len(replacement.premises)
        stats["guards_removed"] += len(rule.guards) - len(replacement.guards)
        event = {"replacement": replacement.pipe()}
        if chain_mode:
            event.update(
                method="direct_algebra_and_ddar"
                if algebraic_chain
                else "exact_linear_implication",
                steps=[step.pipe() for step in edit],
            )
        else:
            event["method"] = "exact_algebra_and_ddar"
    stats["accepted"] += 1
    audit.write(json.dumps({"original": rule.pipe(), **event}) + "\n")


def _run_direct_reduction_batch(args_batch, *, worker):
    results = []
    for task in args_batch:
        rule = task[0]
        try:
            results.append((rule.name, {"status": "ok", "output": worker(task)}))
        except Exception as exc:
            results.append(
                (
                    rule.name,
                    {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                )
            )
    return results


def _iter_worker_results(
    work_items, coordinates, worker, premise_attempts, worker_timeout, workers
):
    if is_ray_enabled() and workers > 1 and len(work_items) > 1:
        chunk_size = max(4, min(32, len(work_items) // max(workers * 6, 1) or 1))
        num_batches = max(1, (len(work_items) + chunk_size - 1) // chunk_size)
        by_name = {item[0].name: item[0] for item in work_items}

        def _make_batches():
            # Strided slicing spreads longest/hardest rules evenly across batches.
            for offset in range(num_batches):
                sub = work_items[offset::num_batches]
                yield [
                    (
                        rule,
                        coordinates.get(rule.name),
                        task_proposal,
                        task_mode,
                        premise_attempts,
                    )
                    for rule, task_mode, task_proposal in sub
                ]

        # Run directly inside Ray workers (preserving warm per-worker Singular
        # sessions and eliminating nested multiprocessing + double Rule pickling).
        for batch_results in ray_map_chunks(
            partial(_run_direct_reduction_batch, worker=worker),
            _make_batches(),
            workers=workers,
            ordered=False,
        ):
            for name, result in batch_results:
                yield by_name[name], result
        return

    with (
        closing(Workers(2048)) as processes,
        ThreadPoolExecutor(workers) as pool,
    ):

        def investigate(item):
            rule, task_mode, task_proposal = item
            task = (
                rule,
                coordinates.get(rule.name),
                task_proposal,
                task_mode,
                premise_attempts,
            )
            return processes.call(worker, task, worker_timeout)

        pending = iter(work_items)
        # Each proof uses only its target, so edits can be audited as jobs finish.
        active = {
            pool.submit(investigate, item): item[0] for item in islice(pending, workers)
        }
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                rule = active.pop(future)
                following = next(pending, None)
                if following is not None:
                    active[pool.submit(investigate, following)] = following[0]
                yield rule, future.result()


def run_premise_reduction(
    bank,
    coordinates_path,
    output,
    mode,
    workers,
    timeout,
    budget,
    premise_attempts=12,
    proof_traces=None,
    training_coordinates=None,
    attempt_seconds=0.8,
    adaptive_budget=False,
    builtin_cache=None,
    record_builtin_cache=False,
    weaken_ncoll=False,
    drop_redundant_orientation=False,
    max_target_premises: int | None = None,
    min_target_premises: int | None = None,
):
    """Run one premise- or guard-reduction pass and write audit logs."""
    output.mkdir(parents=True, exist_ok=False)
    slices = _read_slices(proof_traces, bank)
    ordered, targets = _select_reduction_targets(
        bank,
        mode,
        budget,
        slices,
        proof_traces,
        drop_redundant_orientation,
        max_target_premises=max_target_premises,
        min_target_premises=min_target_premises,
    )
    needed = {rule.name for rule in targets} if mode != "equivalent-length" else set()
    if training_coordinates is None:
        coordinates = read_coordinates(coordinates_path, needed)
    else:
        coordinates = {
            name: training_coordinates[name]
            for name in needed
            if name in training_coordinates
        }
        needed.difference_update(coordinates)
    stats = Counter(missing_coordinates=len(needed))
    started = monotonic()
    reprove = mode == "reprove-length"
    caching_builtin = (
        mode == "reduce-builtin" and record_builtin_cache and builtin_cache is not None
    )
    worker = _build_reduction_worker(
        mode,
        timeout,
        attempt_seconds,
        adaptive_budget,
        weaken_ncoll,
        drop_redundant_orientation,
    )
    worker_timeout = timeout + 2 if reprove else timeout
    algebraic_chain = reprove or mode in {
        "reprove-external-points",
        "reprove-external-groups",
        "reprove-minimal-guards",
    }
    chain_mode = algebraic_chain or mode == "equivalent-length"
    fork_equivalent = (
        mode == "equivalent-length"
        and workers > 1
        and len(targets) >= _EQUIVALENT_MIN_PARALLEL
    )
    work_items = (
        None
        if fork_equivalent
        else _build_work_items(
            targets, needed, mode, slices, builtin_cache, caching_builtin, stats
        )
    )
    total_work = len(targets) - len(needed) if work_items is None else len(work_items)

    def _emit_audit_rows(completed_iter, audit, unresolved):
        for processed, (rule, result) in enumerate(completed_iter, 1):
            if processed % 512 == 0:
                elapsed = monotonic() - started
                rate = processed / elapsed
                print(
                    json.dumps(
                        {
                            "checked": processed,
                            "eligible_targets": total_work,
                            "rules_per_second": rate,
                            "estimated_remaining": (total_work - processed) / rate,
                            "accepted": stats["accepted"],
                        }
                    ),
                    flush=True,
                )
            if result["status"] != "ok":
                stats[result["status"]] += 1
                unresolved.write(json.dumps({"original": rule.pipe(), **result}) + "\n")
                continue
            edit = result["output"]
            if caching_builtin:
                cache_status, payload = edit
                if cache_status == "proved":
                    edit = payload
                else:
                    if cache_status == "unsolved":
                        builtin_cache[rule.name] = (
                            "unsolved",
                            frozenset(rule.premises),
                            rule.conclusions,
                        )
                    elif cache_status == "solved_proposal":
                        builtin_cache[rule.name] = (
                            "solved_proposal",
                            rule.premises,
                            rule.conclusions,
                            payload,
                        )
                    edit = None
            if reprove:
                edit, expired = edit
                if expired:
                    stats["proof_deadline"] += 1
            if edit is None:
                stats["no_certificate"] += 1
                continue
            _record_reduction_edit(
                bank, rule, edit, mode, chain_mode, algebraic_chain, stats, audit
            )

    with (
        (output / "edits.jsonl").open("x") as audit,
        (output / "unresolved.jsonl").open("x") as unresolved,
    ):
        for rule in targets:
            if rule.name in needed:
                unresolved.write(
                    json.dumps(
                        {"original": rule.pipe(), "status": "missing_coordinates"}
                    )
                    + "\n"
                )
        if fork_equivalent:
            # Targets are sorted longest-first; strided slicing across workers*4 chunks
            # balances heavy rules across all 159 Ray CPUs while returning only (name, edit).
            num_chunks = min(len(targets), max(workers * 4, 1))
            chunks = [
                (targets[offset::num_chunks], premise_attempts)
                for offset in range(num_chunks)
            ]
            chunk_results = dispatch_chunks(
                _equivalent_length_chunk, chunks, workers, ordered=False
            )
            by_name = {rule.name: rule for rule in targets}
            completed = (
                (by_name[name], {"status": "ok", "output": edit})
                for chunk_rows in chunk_results
                for name, edit in chunk_rows
            )
            _emit_audit_rows(completed, audit, unresolved)
        elif work_items:
            _emit_audit_rows(
                _iter_worker_results(
                    work_items,
                    coordinates,
                    worker,
                    premise_attempts,
                    worker_timeout,
                    workers,
                ),
                audit,
                unresolved,
            )

    report = {
        "mode": mode,
        "input_rules": len(ordered),
        "output_rules": len(bank),
        "premises": sum(len(rule.premises) for rule in bank.values()),
        "guards": sum(len(rule.guards) for rule in bank.values()),
        "targets": len(targets),
        "premise_attempts": premise_attempts,
        "seconds": monotonic() - started,
        "counts": dict(stats),
    }
    if reprove:
        report["attempt_seconds"] = attempt_seconds
    write_bank(output, bank, report)
    print(json.dumps(report))


MINIMIZABLE_GUARDS = frozenset({"diff", "ncoll", "npara", "nperp", "ncyclic"})
_ORIENTATION_GUARDS = frozenset({"sameclock", "sameside"})


def guard_cost(guards):
    """Rank guard tuples by count, orientation count, then heavy polynomial guards."""
    ori = 0
    heavy = 0
    for guard in guards:
        kind = parse_predicate(guard)[0]
        if kind in _ORIENTATION_GUARDS:
            ori += 1
        elif kind in {"ncoll", "npara", "nperp", "ncyclic"}:
            heavy += 1
    return (len(guards), ori, heavy)


def _cand_cost(cand):
    return (
        guard_cost(trim_native_distance_guards(cand, distance_chains=True).guards),
        guard_cost(cand.guards),
    )


def select_guard_anchor(
    non_diff,
    diffs,
    best_pair,
    *,
    prefer_diff=False,
):
    """Choose the best required anchor guard aligned with best_pair."""
    if best_pair:
        pair_set = set(best_pair)
        diff_match = next(
            (guard for guard in diffs if set(parse_predicate(guard)[1]) == pair_set),
            None,
        )
        ncoll_match = next(
            (
                guard
                for guard in non_diff
                if guard.startswith("ncoll ")
                and pair_set <= set(parse_predicate(guard)[1])
            ),
            None,
        )
        nperp_match = next(
            (
                guard
                for guard in non_diff
                if guard.startswith("nperp ")
                and set(parse_predicate(guard)[1][:2])
                == set(parse_predicate(guard)[1][2:])
                == pair_set
            ),
            None,
        )
        ordered = (
            (diff_match, ncoll_match, nperp_match)
            if prefer_diff
            else (ncoll_match, diff_match, nperp_match)
        )
        for choice in ordered:
            if choice is not None:
                return choice
    if prefer_diff:
        return (
            (diffs[0] if diffs else None)
            or next((guard for guard in non_diff if guard.startswith("ncoll ")), None)
            or (non_diff[0] if non_diff else None)
        )
    return (
        next((guard for guard in non_diff if guard.startswith("ncoll ")), None)
        or (diffs[0] if diffs else None)
        or (non_diff[0] if non_diff else None)
    )


def _weak_diffs_for(guards, existing_keys):
    diffs = []
    for guard in guards:
        kind, points = parse_predicate(guard)
        if kind in {"ncoll", "ncyclic"}:
            for pair in combinations(sorted(set(points)), 2):
                diff_guard = f"diff {pair[0]} {pair[1]}"
                key = guard_key(diff_guard)
                if key not in existing_keys:
                    existing_keys.add(key)
                    diffs.append(diff_guard)
    return diffs


def _finalize_guard_candidate(rule, kept_set, candidate_source, avail_keys):
    kept_keys = {guard_key(guard) for guard in kept_set}
    if not (kept_keys <= avail_keys):
        return None

    def _select(keys):
        seen_keys = set()
        selected = []
        for guard in candidate_source:
            key = guard_key(guard)
            if key in keys and key not in seen_keys:
                selected.append(guard)
                seen_keys.add(key)
        return rule._replace(guards=tuple(selected))

    candidate = _select(kept_keys)
    if not head_domains_hold(rule, candidate, runtime_domains=True):
        dom_guards = [
            guard
            for conclusion in rule.conclusions
            for guard in domain_guards(conclusion)
        ]
        needed_non_diff = {
            guard_key(guard) for guard in dom_guards if not guard.startswith("diff ")
        }
        if needed_non_diff - kept_keys:
            candidate = _select(kept_keys | needed_non_diff)
        if not head_domains_hold(rule, candidate, runtime_domains=True):
            needed_dom = {guard_key(guard) for guard in dom_guards}
            candidate = _select(kept_keys | needed_dom)
            if not head_domains_hold(rule, candidate, runtime_domains=True):
                return None
    return trim_guards(candidate, False)


def _try_tier(
    rule,
    premises_text,
    runtime_fixed,
    orientation_guards,
    required_guards,
    propose_guards,
    attempt_seconds,
    tried_required,
):
    tried_required.add(frozenset(required_guards))
    kept = set(runtime_fixed) | set(required_guards)
    proposals = tuple(dict.fromkeys((*propose_guards, *orientation_guards)))
    for goal in rule.conclusions:
        status, added, _ = prove(
            f"{premises_text} => {goal}",
            tuple(required_guards),
            lambda props=proposals: props,
            seconds=attempt_seconds,
            timings={},
        )
        if status != "certified":
            return None, status
        kept.update(added)
    return kept, "certified"


def _run_guard_attempts(try_tier, needs_guard, tier_anchor, pool):
    if needs_guard:
        return (
            try_tier([tier_anchor], [g for g in pool if g != tier_anchor])
            if tier_anchor
            else (None, "rejected_model")
        )
    found, tier_status = try_tier([], pool)
    if tier_status == "rejected_model" and tier_anchor:
        found, tier_status = try_tier(
            [tier_anchor], [g for g in pool if g != tier_anchor]
        )
    return found, tier_status


def _clean_covered_diffs(rule, cand, candidate_source, avail_keys, try_tier):
    for candidate_diff in [g for g in cand.guards if parse_predicate(g)[0] == "diff"]:
        if candidate_diff not in cand.guards:
            continue
        diff_pts = set(parse_predicate(candidate_diff)[1])
        covering = next(
            (
                g
                for g in cand.guards
                if g != candidate_diff
                and parse_predicate(g)[0] in {"ncoll", "ncyclic"}
                and diff_pts <= set(parse_predicate(g)[1])
            ),
            None,
        )
        if covering is not None:
            other_props = [
                g
                for g in cand.guards
                if g not in {candidate_diff, covering}
                and parse_predicate(g)[0] in (*MINIMIZABLE_GUARDS, *_ORIENTATION_GUARDS)
            ]
            recheck_kept, _ = try_tier([covering], other_props)
            if recheck_kept is None:
                continue
            cleaned = _finalize_guard_candidate(
                rule, recheck_kept, candidate_source, avail_keys
            )
            if cleaned is not None and _cand_cost(cleaned) < _cand_cost(cand):
                cand = cleaned
    return cand


def _weaken_ncoll_guards(
    rule,
    best_cand,
    non_diff,
    diff_only,
    alg,
    best_pair,
    anchor,
    orig_avail,
    try_tier,
    run_attempts,
):
    if best_cand is None:
        weak_diffs = _weak_diffs_for(non_diff, {guard_key(g) for g in alg})
        all_diffs = [*diff_only, *weak_diffs]
        other_non_diff = [
            g for g in non_diff if parse_predicate(g)[0] not in {"ncoll", "ncyclic"}
        ]
        weak_pool = [*all_diffs, *other_non_diff]
        diff_anchor = select_guard_anchor(
            non_diff, all_diffs, best_pair, prefer_diff=True
        )
        if diff_anchor and diff_anchor != anchor and all_diffs:
            alt_kept, _ = run_attempts(diff_anchor, weak_pool)
            if alt_kept is not None:
                alt_source = list(dict.fromkeys([*rule.guards, *weak_diffs]))
                alt_avail = orig_avail | {guard_key(g) for g in weak_diffs}
                alt_cand = _finalize_guard_candidate(
                    rule, alt_kept, alt_source, alt_avail
                )
                if alt_cand is not None:
                    best_cand = _clean_covered_diffs(
                        rule, alt_cand, alt_source, alt_avail, try_tier
                    )
    if best_cand is None:
        return None
    dom_keys = {
        guard_key(guard)
        for conclusion in rule.conclusions
        for guard in domain_guards(conclusion)
    }
    weakenable = [
        g
        for g in best_cand.guards
        if parse_predicate(g)[0] in {"ncoll", "ncyclic"}
        and guard_key(g) not in dom_keys
    ]
    if not weakenable:
        return best_cand

    def _try_weaken(drop_set, base_cand):
        drop_ordered = [g for g in base_cand.guards if g in drop_set]
        kept_alg = [
            g
            for g in base_cand.guards
            if g not in drop_set and parse_predicate(g)[0] in MINIMIZABLE_GUARDS
        ]
        kept_non_diff = [g for g in kept_alg if not g.startswith("diff ")]
        kept_diffs = [g for g in kept_alg if g.startswith("diff ")]
        sub_weak_diffs = _weak_diffs_for(drop_ordered, {guard_key(g) for g in kept_alg})
        sub_diffs = [*kept_diffs, *sub_weak_diffs]
        sub_pool = [*sub_diffs, *kept_non_diff]
        sub_anchor = select_guard_anchor(
            kept_non_diff, sub_diffs, best_pair, prefer_diff=True
        )
        alt_kept, _ = run_attempts(sub_anchor, sub_pool)
        if alt_kept is None:
            return None
        sub_source = list(dict.fromkeys([*base_cand.guards, *sub_weak_diffs]))
        sub_avail = orig_avail | {guard_key(g) for g in sub_weak_diffs}
        alt_cand = _finalize_guard_candidate(rule, alt_kept, sub_source, sub_avail)
        if alt_cand is not None:
            alt_cand = _clean_covered_diffs(
                rule, alt_cand, sub_source, sub_avail, try_tier
            )
        if alt_cand is not None and _cand_cost(alt_cand) < _cand_cost(base_cand):
            return alt_cand
        return None

    alt = _try_weaken(set(weakenable), best_cand)
    if alt is not None:
        return alt
    if 1 < len(weakenable) <= 3:
        for guard in weakenable:
            alt = _try_weaken({guard}, best_cand)
            if alt is not None:
                best_cand = alt
    return best_cand


def _runtime_verify_rule(rule, coordinates):
    row = {
        "points": [{"name": name, "x": x, "y": y} for name, x, y in coordinates],
        "guards": ", ".join(rule.guards),
        "rule_text": ", ".join(rule.premises) + " => " + ", ".join(rule.conclusions),
    }
    return (
        all(check_statements(row, (*rule.premises, *rule.guards, *rule.conclusions)))
        and check_runtime(row)["passed"]
    )


def reprove_minimal_guards(
    rule,
    coordinates,
    *,
    attempt_seconds=0.075,
    adaptive_budget=False,
    weaken_ncoll=False,
    drop_redundant_orientation=False,
):
    """Find a smaller or weaker certified guard subset using optional-factor Singular search."""
    if not is_point_rule(rule):
        return None
    if adaptive_budget:
        n_in = len(rule.premises)
        attempt_seconds = 0.12 if n_in <= 10 else (0.08 if n_in <= 16 else 0.06)
    alg = [
        guard
        for guard in rule.guards
        if parse_predicate(guard)[0] in MINIMIZABLE_GUARDS
    ]
    keep_fixed = [
        guard
        for guard in rule.guards
        if parse_predicate(guard)[0] not in MINIMIZABLE_GUARDS
    ]
    orientation_guards = [
        guard
        for guard in keep_fixed
        if parse_predicate(guard)[0] in _ORIENTATION_GUARDS
    ]
    runtime_fixed = (
        [
            guard
            for guard in keep_fixed
            if parse_predicate(guard)[0] not in _ORIENTATION_GUARDS
        ]
        if drop_redundant_orientation
        else keep_fixed
    )
    if not alg and not (drop_redundant_orientation and orientation_guards):
        return None
    non_diff = [guard for guard in alg if not guard.startswith("diff ")]
    diff_only = [guard for guard in alg if guard.startswith("diff ")]
    best_pair = linear_anchor((*rule.premises, *alg))
    premises_text = ", ".join(rule.premises)
    tried_required = set()

    def try_tier(required_guards, propose_guards):
        return _try_tier(
            rule,
            premises_text,
            runtime_fixed,
            orientation_guards,
            required_guards,
            propose_guards,
            attempt_seconds,
            tried_required,
        )

    def run_attempts(tier_anchor, pool):
        return _run_guard_attempts(try_tier, needs_guard, tier_anchor, pool)

    needs_guard = not any(
        parse_predicate(p)[0] in EXPLICIT_NONZERO for p in rule.premises
    ) and any(domain_guards(g) for g in rule.conclusions)
    has_weakenable = weaken_ncoll and any(
        parse_predicate(g)[0] in {"ncoll", "ncyclic"} for g in non_diff
    )
    has_ori_opt = bool(drop_redundant_orientation and orientation_guards)
    if needs_guard and not (len(alg) > 1 or has_weakenable or has_ori_opt):
        return None

    orig_avail = {guard_key(guard) for guard in (*rule.guards, *entailed_guards(rule))}
    anchor = select_guard_anchor(non_diff, diff_only, best_pair, prefer_diff=False)

    best_cand = None
    if needs_guard and len(alg) <= 1 and not has_ori_opt:
        if not has_weakenable:
            return None
        best_cand = rule
    else:
        kept, status = run_attempts(anchor, alg)
        if (
            kept is None
            and status != "backend_timeout"
            and diff_only
            and non_diff
            and len(diff_only) > 1
            and frozenset(non_diff) not in tried_required
        ):
            kept, status = try_tier(non_diff, diff_only)
        if kept is not None:
            best_cand = _finalize_guard_candidate(rule, kept, rule.guards, orig_avail)
            if best_cand is not None:
                best_cand = _clean_covered_diffs(
                    rule, best_cand, rule.guards, orig_avail, try_tier
                )

    if weaken_ncoll:
        best_cand = _weaken_ncoll_guards(
            rule,
            best_cand,
            non_diff,
            diff_only,
            alg,
            best_pair,
            anchor,
            orig_avail,
            try_tier,
            run_attempts,
        )
    if best_cand is None:
        return None
    improved = (
        _cand_cost(best_cand) < _cand_cost(rule)
        if (weaken_ncoll or drop_redundant_orientation)
        else len(best_cand.guards) < len(rule.guards)
    )
    if not improved:
        return None
    if coordinates and not _runtime_verify_rule(best_cand, coordinates):
        return None
    return [best_cand]


_COINCIDENT_TOL = 1e-6


def _normalize_points(raw_points):
    if not raw_points:
        return {}
    coords = {}
    for entry in raw_points:
        if isinstance(entry, dict):
            coords[entry["name"]] = (float(entry["x"]), float(entry["y"]))
        else:
            name, x, y = entry
            coords[name] = (float(x), float(y))
    return coords


def _to_point_tuples(coords):
    return [(name, x, y) for name, (x, y) in coords.items()]


def _coincident_pairs(rule, coords):
    premise_pts = sorted(
        {
            pt
            for fact in rule.premises
            for pt in parse_predicate(fact)[1]
            if pt in coords
        }
    )
    if len(premise_pts) < 2:
        return ()
    existing_concs = {canonical(c) for c in rule.conclusions}
    existing_diffs = {
        canonical(g) for g in rule.guards if parse_predicate(g)[0] == "diff"
    }
    pairs = []
    for a, b in combinations(premise_pts, 2):
        xa, ya = coords[a]
        xb, yb = coords[b]
        if math.hypot(xa - xb, ya - yb) >= _COINCIDENT_TOL:
            continue
        if canonical(f"eqpoint {a} {b}") in existing_concs:
            continue
        if canonical(f"diff {a} {b}") in existing_diffs:
            continue
        pairs.append((a, b))
    return tuple(pairs)


def _is_trivial_under_eqpoint(fact: str, rep: dict[str, str]) -> bool:
    kind, args = parse_predicate(fact)
    sub = tuple(rep.get(arg, arg) for arg in args)
    n = len(sub)
    if kind in {"cong", "para"} and n == 4:
        return frozenset(sub[:2]) == frozenset(sub[2:])
    if kind in {"eqangle", "eqratio"} and n == 8:
        s0, s1, s2, s3 = (frozenset(sub[i : i + 2]) for i in range(0, 8, 2))
        return (s0 == s2 and s1 == s3) or (s0 == s1 and s2 == s3)
    if kind in {"simtri", "simtrir", "contri", "contrir"} and n == 6:
        return sub[:3] == sub[3:]
    if kind == "coll" and n == 3:
        return len(set(sub)) < 3
    if kind == "eqpoint" and n == 2:
        return sub[0] == sub[1]
    return False


def _promote_worker(item):
    rule, raw_points, pairs, attempt_seconds = item
    coords = _normalize_points(raw_points)
    pts = _to_point_tuples(coords)
    parent = {}

    def find(pt):
        while parent.get(pt, pt) != pt:
            parent[pt] = parent.get(parent[pt], parent[pt])
            pt = parent[pt]
        return pt

    certified_pairs = []
    for a, b in pairs:
        if find(a) == find(b):
            continue
        candidate = rule._replace(conclusions=(f"eqpoint {a} {b}",))
        status = certify_algebraic_rule_status(candidate, pts, seconds=attempt_seconds)
        if status == "certified":
            certified_pairs.append((a, b))
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    if not certified_pairs:
        return rule.name, None, 0

    rep = {pt: find(pt) for pt in coords}
    kept = []
    seen = set()
    dropped_trivial = 0
    for conc in rule.conclusions:
        if _is_trivial_under_eqpoint(conc, rep):
            dropped_trivial += 1
            continue
        key = canonical(conc)
        if key not in seen:
            seen.add(key)
            kept.append(conc)
    for a, b in certified_pairs:
        eq = "eqpoint " + " ".join(sorted((a, b)))
        key = canonical(eq)
        if key not in seen:
            seen.add(key)
            kept.append(eq)
    if not kept:
        kept = ["eqpoint " + " ".join(sorted(certified_pairs[0]))]
    return rule.name, rule._replace(conclusions=tuple(kept)), dropped_trivial


_PROMOTE_SCAN_RULES = None
_PROMOTE_SCAN_COORDS = None


def _promote_scan_worker(span: tuple[int, int]):
    start, end = span
    rules = _PROMOTE_SCAN_RULES
    coords_map = _PROMOTE_SCAN_COORDS
    found = []
    for idx in range(start, end):
        rule = rules[idx]
        raw = coords_map.get(rule.name)
        if not raw:
            continue
        coords = _normalize_points(raw)
        pairs = _coincident_pairs(rule, coords)
        if pairs:
            found.append((idx, pairs))
    return found


def promote_eqpoint(
    bank,
    training_coordinates,
    stage,
    workers,
    *,
    attempt_seconds: float = 0.15,
):
    """Add certified eqpoint conclusions and drop conclusions trivialized by them."""
    global _PROMOTE_SCAN_RULES, _PROMOTE_SCAN_COORDS
    started = monotonic()
    stage.mkdir()
    tasks = []
    if training_coordinates:
        rules_list = list(bank.values())
        local_workers = min(workers, os.cpu_count() or 1, 36)
        if local_workers > 1 and len(rules_list) >= 4096:
            n = len(rules_list)
            n_chunks = min(n, max(local_workers * 4, 1))
            chunk_size = (n + n_chunks - 1) // n_chunks
            spans = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
            _PROMOTE_SCAN_RULES = rules_list
            _PROMOTE_SCAN_COORDS = training_coordinates
            try:
                with frozen_fork_pool(min(local_workers, len(spans))) as pool:
                    for part in pool.map(_promote_scan_worker, spans):
                        for idx, pairs in part:
                            rule = rules_list[idx]
                            tasks.append(
                                (
                                    rule,
                                    training_coordinates[rule.name],
                                    pairs,
                                    attempt_seconds,
                                )
                            )
            finally:
                _PROMOTE_SCAN_RULES = None
                _PROMOTE_SCAN_COORDS = None
        else:
            for rule in rules_list:
                raw = training_coordinates.get(rule.name)
                if not raw:
                    continue
                coords = _normalize_points(raw)
                pairs = _coincident_pairs(rule, coords)
                if pairs:
                    tasks.append((rule, raw, pairs, attempt_seconds))

    results = (
        list(dispatch_items(_promote_worker, tasks, workers, chunk_size=8))
        if tasks
        else []
    )
    promoted_rules = 0
    eqpoints_added = 0
    trivial_dropped = 0
    with (stage / "edits.jsonl").open("x") as audit:
        for name, updated, dropped in results:
            if updated is None:
                continue
            original = bank[name]
            bank[name] = updated
            promoted_rules += 1
            eqpoints_added += sum(
                1 for c in updated.conclusions if parse_predicate(c)[0] == "eqpoint"
            ) - sum(
                1 for c in original.conclusions if parse_predicate(c)[0] == "eqpoint"
            )
            trivial_dropped += dropped
            audit.write(
                json.dumps(
                    {
                        "original": original.pipe(),
                        "replacement": updated.pipe(),
                        "trivial_conclusions_dropped": dropped,
                    }
                )
                + "\n"
            )

    write_bank(
        stage,
        bank,
        {
            "input_rules": len(bank),
            "output_rules": len(bank),
            "candidates": len(tasks),
            "promoted_rules": promoted_rules,
            "eqpoints_added": eqpoints_added,
            "trivial_conclusions_dropped": trivial_dropped,
            "premises": sum(len(r.premises) for r in bank.values()),
            "guards": sum(len(r.guards) for r in bank.values()),
            "seconds": monotonic() - started,
        },
    )
