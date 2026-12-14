"""Merge conclusions across near-neighbor rule bodies via rowspace and local screening."""

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from functools import lru_cache, partial
from heapq import heappop, heappush
from itertools import islice
from sqlite3 import connect
from time import monotonic

from ...process_workers import Workers, configure_runtime
from ..ray_backend import is_ray_enabled, ray_map_chunks
from ..rules import canonical, is_point, parse_predicate
from ..runtime import check_runtime, check_statements
from .certificate import (
    certify_algebraic_rule,
)
from .domain_entailment import (
    available_guard_keys,
    domain_evidence,
    entails_guards,
    prove_pair,
    rowspace_key,
    unproved_premises,
)
from .guard_merging import (
    certify_rule_with_runtime_domains,
    guard_key_set,
    head_domains_hold,
    merge_equivalent_renamed_guards,
    merge_shared_guards,
    retain_guards,
    runtime_domain_heads_eligible,
    shorten_directional_guards,
)
from .matching import PremisePrefixIndex
from .model import COMPRESSION_PRELOAD, is_point_rule, write_bank
from .numerical_filter import has_counterexample
from .parallel import fork_chunks, frozen_fork_pool

__all__ = [
    "certify_rule_with_runtime_domains",
    "guard_key_set",
    "head_domains_hold",
    "merge_cross_body",
    "merge_equivalent_renamed_guards",
    "merge_shared_guards",
    "retain_guards",
    "runtime_domain_heads_eligible",
    "shorten_directional_guards",
]


class _UncertifiedContext(Exception):
    """Keep an unsuccessful or timed-out attempt out of the proof cache."""


@lru_cache(maxsize=1024)
def _certify_context(rule, points):
    if not certify_algebraic_rule(rule, points, seconds=0.05):
        raise _UncertifiedContext


@lru_cache(maxsize=1024)
def _certify_context_runtime_domains(original, context, points):
    if not certify_rule_with_runtime_domains(original, context, points, seconds=0.05):
        raise _UncertifiedContext


@lru_cache(maxsize=65536)
def _runtime_domain_heads_eligible_cached(replacement):
    return runtime_domain_heads_eligible(replacement)


def _context_domains_eligible(original, proposed):
    # Mathematically equivalent to head_domains_hold(..., runtime_domains=True)
    # or runtime_domain_heads_eligible(proposed): if any conclusion has
    # kind not in _DDAR_HEAD_DOMAINS and its required guards aren't entailed,
    # both return False; otherwise runtime_domain_heads_eligible returns True.
    if not proposed.conclusions:
        return True
    return _runtime_domain_heads_eligible_cached(proposed._replace(name="_"))


def _reuse_context(original, proposed, points, *, reprove_prerequisites=False):
    if not entails_guards(proposed, original):
        return None, ()
    missing = unproved_premises(proposed, original)
    evidence = ()
    if missing:
        if not reprove_prerequisites:
            return None, ()
        status, evidence = prove_pair((proposed, original, (missing, ())))
        if status != "certified":
            return None, ()
    row = {
        "points": [{"name": name, "x": x, "y": y} for name, x, y in points],
        "guards": ", ".join(proposed.guards),
        "rule_text": ", ".join(proposed.premises)
        + " => "
        + ", ".join(proposed.conclusions),
    }
    compatible = (
        all(
            check_statements(
                row, (*proposed.premises, *proposed.guards, *proposed.conclusions)
            )
        )
        and check_runtime(row)["passed"]
    )
    return compatible, evidence


def _prove_cross_body(
    job, *, reuse_certified_conclusions=False, reprove_reuse_prerequisites=False
):
    source, representative, common, source_points, representative_points = job
    representative_context = retain_guards(representative, common)
    if common <= guard_key_set(source):
        source_context = retain_guards(source, common)._replace(
            premises=representative.premises
        )
    else:
        if not entails_guards(source, representative_context):
            return "representative_guards_unproved", ()
        source_context = representative_context._replace(
            name=source.name, conclusions=source.conclusions
        )
    for original, proposed in (
        (source, source_context),
        (representative, representative_context),
    ):
        if original != proposed and not _context_domains_eligible(original, proposed):
            return "head_domain_unproved", ()

    if (
        source != source_context
        and source_points
        and has_counterexample(
            source, source_context, source_points, nonlinear_directions=1
        )
    ):
        return "source_head_unproved", ()
    if (
        representative != representative_context
        and representative_points
        and has_counterexample(
            representative,
            representative_context,
            representative_points,
            nonlinear_directions=1,
        )
    ):
        return "representative_head_unproved", ()

    status, evidence = prove_pair(
        (source, representative, (unproved_premises(source, representative), ()))
    )
    if status != "certified":
        return status, ()
    for original, context, points, failure in (
        (source, source_context, source_points, "source_head_unproved"),
        (
            representative,
            representative_context,
            representative_points,
            "representative_head_unproved",
        ),
    ):
        if original != context:
            if reuse_certified_conclusions:
                reused, prerequisites = _reuse_context(
                    original,
                    context,
                    points,
                    reprove_prerequisites=reprove_reuse_prerequisites,
                )
                if reused is False:
                    return failure, ()
                if reused:
                    evidence.extend(prerequisites)
                    evidence.append(
                        (
                            original.name,
                            tuple(context.conclusions),
                            "reused_certified_conclusions",
                            (),
                        )
                    )
                    continue
            try:
                if head_domains_hold(original, context, runtime_domains=True):
                    _certify_context(context, tuple(points))
                else:
                    _certify_context_runtime_domains(original, context, tuple(points))
            except _UncertifiedContext:
                return failure, ()
    return "certified", evidence


def _passes_cross_body_prefilter(
    source,
    representative,
    common,
    rows,
    point_names,
    checked_conclusions,
    counts,
):
    representative_context = retain_guards(representative, common)
    source_context = (
        retain_guards(source, common)._replace(premises=representative.premises)
        if common <= guard_key_set(source)
        else representative_context._replace(
            name=source.name, conclusions=source.conclusions
        )
    )
    if (
        source != source_context
        and not _context_domains_eligible(source, source_context)
    ) or (
        representative != representative_context
        and not _context_domains_eligible(representative, representative_context)
    ):
        counts["head_domain_unproved"] += 1
        return False
    if source != source_context:
        rep_points = point_names[representative.name]
        checked = checked_conclusions[representative.name]
        to_check = tuple(
            fact
            for fact in source.conclusions
            if fact not in checked
            and all(pt in rep_points for pt in parse_predicate(fact)[1])
        )
        if to_check:
            checked.update(
                zip(
                    to_check,
                    check_statements(rows[representative.name], to_check),
                    strict=True,
                )
            )
        if any(fact in checked and not checked[fact] for fact in source.conclusions):
            counts["dual_numerical_rejected"] += 1
            return False
    if point_names[source.name]:
        for fact in unproved_premises(source, representative):
            if domain_evidence(source, fact) is None:
                counts["missing_domain"] += 1
                return False
    return True


_PARALLEL_MIN_WORK = 1024
_PARALLEL_MIN_LOCAL = 256
_CROSS_SCREEN_STATE = None
_LOCAL_SCREEN_STATE = None
_ROWSPACE_STATE = None


def _rowspace_keys_chunk(name_chunk, *, state=None):
    bank = _ROWSPACE_STATE if state is None else state
    return [(name, rowspace_key(bank[name])) for name in name_chunk]


def _compute_rowspace_keys(bank, names, workers):
    if not names:
        return {}
    local_workers = min(workers, os.cpu_count() or 1, 36)
    if local_workers <= 1 or len(names) < _PARALLEL_MIN_LOCAL:
        return dict(_rowspace_keys_chunk(names, state=bank))
    chunks = fork_chunks(names, local_workers, max_chunk_size=512)
    signatures = {}
    # Local CoW fork pool avoids shipping the entire bank dict across Ray RPCs (~15x faster).
    global _ROWSPACE_STATE
    _ROWSPACE_STATE = bank
    try:
        with frozen_fork_pool(min(local_workers, len(chunks))) as pool:
            for chunk_rows in pool.map(_rowspace_keys_chunk, chunks):
                signatures.update(chunk_rows)
    finally:
        _ROWSPACE_STATE = None
    return signatures


def _screen_cross_batches(batches, *, state=None):
    (
        bank,
        coordinates,
        bodies,
        guards,
        shared_lengths,
        rows,
        point_names,
        buckets_list,
        filter_missing,
    ) = _CROSS_SCREEN_STATE if state is None else state
    local_counts = Counter()
    checked_conclusions = defaultdict(dict)
    avail_cache = {}
    emitted = []
    for bucket_id, start, stop in batches:
        is_direction, group = buckets_list[bucket_id]
        checked_literals = defaultdict(dict)
        n = len(group)
        for i in range(start, stop):
            first = group[i]
            first_len = shared_lengths.get(first.name) if is_direction else None
            first_body = bodies[first.name]
            for j in range(i + 1, n):
                second = group[j]
                if first_len and first_len == shared_lengths.get(second.name):
                    continue
                if first_body == bodies[second.name]:
                    continue
                for source, representative in ((first, second), (second, first)):
                    if len(representative.premises) > len(source.premises):
                        continue
                    missing = len(bodies[representative.name] - bodies[source.name])
                    if missing > 3 and filter_missing:
                        continue
                    local_counts["eligible"] += 1
                    checked = checked_literals[source.name]
                    if any(
                        checked.get(fact) is False for fact in representative.premises
                    ):
                        local_counts["numerical_rejected"] += 1
                        continue
                    unchecked = tuple(
                        fact for fact in representative.premises if fact not in checked
                    )
                    if unchecked:
                        checked.update(
                            zip(
                                unchecked,
                                check_statements(rows[source.name], unchecked),
                                strict=True,
                            )
                        )
                    if not all(checked[fact] for fact in representative.premises):
                        local_counts["numerical_rejected"] += 1
                        continue
                    avail = avail_cache.get(source.name)
                    if avail is None:
                        avail = avail_cache[source.name] = available_guard_keys(source)
                    common = avail & guards[representative.name]
                    if not _passes_cross_body_prefilter(
                        source,
                        representative,
                        common,
                        rows,
                        point_names,
                        checked_conclusions,
                        local_counts,
                    ):
                        continue
                    emitted.append(
                        (
                            missing,
                            len(set(source.guards) ^ set(representative.guards)),
                            source.name,
                            representative.name,
                            common,
                        )
                    )
    return emitted, local_counts


def _cross_body_candidates(bank, coordinates, counts, *, workers=1):
    """Yield numerically plausible same-rowspace pairs for Singular certification."""
    buckets = defaultdict(list)
    bodies = {}
    guards = {}
    shared_lengths = {}
    filter_missing = True
    for name, rule in bank.items():
        if name not in coordinates or not is_point_rule(rule):
            continue
        bodies[name] = frozenset(map(canonical, rule.premises))
        guards[name] = guard_key_set(rule)
    if bodies:
        signatures = _compute_rowspace_keys(bank, list(bodies), workers)
        for name, (points, lengths, directions) in signatures.items():
            rule = bank[name]
            if lengths:
                shared_lengths[name] = lengths
                buckets["length", points, lengths].append(rule)
            if directions:
                buckets["direction", points, directions].append(rule)

    rows = {
        name: {"points": [{"name": p, "x": x, "y": y} for p, x, y in coordinates[name]]}
        for name in bodies
    }
    point_names = {
        name: {point for point, _, _ in coordinates[name]} for name in bodies
    }
    buckets_list = []
    tasks = []
    total_pairs = 0
    for key, group in buckets.items():
        n = len(group)
        if n < 2:
            continue
        is_direction = (
            filter_missing and isinstance(key, tuple) and key[0] == "direction"
        )
        bucket_id = len(buckets_list)
        buckets_list.append((is_direction, group))
        step = n if n <= 256 else 128
        for start in range(0, n, step):
            stop = min(start + step, n)
            weight = sum(n - 1 - idx for idx in range(start, stop))
            total_pairs += weight
            tasks.append((weight, (bucket_id, start, stop)))
    if not tasks:
        return

    state = (
        bank,
        coordinates,
        bodies,
        guards,
        shared_lengths,
        rows,
        point_names,
        buckets_list,
        filter_missing,
    )
    local_workers = min(workers, os.cpu_count() or 1, 36)
    if local_workers <= 1 or total_pairs < _PARALLEL_MIN_WORK:
        emitted, local_counts = _screen_cross_batches(
            [item for _, item in tasks], state=state
        )
        counts += local_counts
    else:
        num_batches = min(len(tasks), max(local_workers * 4, 1))
        batches = [[] for _ in range(num_batches)]
        heap = [(0, idx) for idx in range(num_batches)]
        for weight, item in sorted(tasks, key=lambda entry: entry[0], reverse=True):
            load, batch_idx = heappop(heap)
            batches[batch_idx].append(item)
            heappush(heap, (load + weight, batch_idx))
        emitted = []
        # Local CoW fork pool avoids pickling hundreds of MB of bank+coords+rows to Ray workers (3.3x faster).
        global _CROSS_SCREEN_STATE
        _CROSS_SCREEN_STATE = state
        try:
            with frozen_fork_pool(min(local_workers, len(batches))) as pool:
                for batch_emitted, local_counts in pool.map(
                    _screen_cross_batches, batches
                ):
                    counts += local_counts
                    emitted.extend(batch_emitted)
        finally:
            _CROSS_SCREEN_STATE = None

    emitted.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    per_source = Counter()
    capped = []
    for item in emitted:
        src = item[2]
        if per_source[src] < 2:
            per_source[src] += 1
            capped.append(item)
    emitted = capped

    for missing, diff_len, source_name, rep_name, common in emitted:
        yield (
            missing,
            diff_len,
            source_name,
            rep_name,
            (
                bank[source_name],
                bank[rep_name],
                common,
                coordinates[source_name],
                coordinates[rep_name],
            ),
        )


def _screen_local_sources(source_names, *, state=None):
    (
        bank,
        bodies,
        body_keys,
        body_masks,
        guards,
        heads,
        signatures,
        rows,
        point_names,
        index,
    ) = _LOCAL_SCREEN_STATE if state is None else state
    local_counts = Counter()
    checked_conclusions = defaultdict(dict)
    emitted = []
    for source in source_names:
        available = bodies[source]
        representatives = index.candidates(source, max_size=len(available))
        points, lengths, directions = signatures[source]
        absent_mask = ~body_masks[source]
        available_keys = body_keys[source]
        probes = {}
        eligible = []
        for name in representatives:
            body = bodies[name]
            other_points, other_lengths, other_directions = signatures[name]
            if (
                source == name
                or len(body) > len(available)
                or not heads[source] <= other_points
                or (body_masks[name] & absent_mask).bit_count() > 4
            ):
                continue
            missing = body_keys[name] - available_keys
            if len(missing) > 4 or (not missing and len(body) == len(available)):
                continue
            if (
                0 < len(missing) <= 3
                and points == other_points
                and (
                    (lengths and lengths == other_lengths)
                    or (directions and directions == other_directions)
                )
            ):
                continue
            local_counts["eligible"] += 1
            eligible.append((name, missing))
            for fact_key in missing:
                if fact_key not in probes:
                    probes[fact_key] = body[fact_key]
        rejected = set()
        if probes:
            probe_keys = tuple(probes)
            results = check_statements(rows[source], tuple(probes.values()))
            rejected = {
                fact_key
                for fact_key, passed in zip(probe_keys, results, strict=True)
                if not passed
            }
        source_rule = bank[source]
        source_avail = None
        for name, missing in eligible:
            if rejected and not missing.isdisjoint(rejected):
                local_counts["numerical_rejected"] += 1
                continue
            if source_avail is None:
                source_avail = available_guard_keys(source_rule)
            representative_rule = bank[name]
            common = source_avail & guards[name]
            if not _passes_cross_body_prefilter(
                source_rule,
                representative_rule,
                common,
                rows,
                point_names,
                checked_conclusions,
                local_counts,
            ):
                continue
            emitted.append(
                (
                    len(missing),
                    len(guards[source] ^ guards[name]),
                    source,
                    name,
                    common,
                )
            )
    return emitted, local_counts


def _local_body_candidates(bank, coordinates, counts, *, workers=1):
    """Find shared bodies with at most four premises to prove."""
    bodies = {}
    body_keys = {}
    body_masks = {}
    guards = {}
    heads = {}
    frequency = Counter()
    for name, rule in bank.items():
        if name not in coordinates or not is_point_rule(rule):
            continue
        facts = {canonical(fact): fact for fact in rule.premises}
        if not facts:
            continue
        bodies[name] = facts
        body_keys[name] = frozenset(facts)
        guards[name] = guard_key_set(rule)
        heads[name] = {
            p
            for head in rule.conclusions
            for p in parse_predicate(head)[1]
            if is_point(p)
        }
        frequency.update(facts.keys())
    signatures = _compute_rowspace_keys(bank, list(bodies), workers)

    # Each absent bit witnesses at least one missing literal. Collisions can
    # hide missing literals, so surviving pairs still need the exact difference.
    literal_bits = {
        fact: 1 << (index % 256)
        for index, fact in enumerate(sorted(frequency, key=frequency.__getitem__))
    }
    for name, body in bodies.items():
        mask = 0
        for fact in body:
            mask |= literal_bits[fact]
        body_masks[name] = mask
    rows = {
        name: {"points": [{"name": p, "x": x, "y": y} for p, x, y in coordinates[name]]}
        for name in bodies
    }
    point_names = {
        name: {point for point, _, _ in coordinates[name]} for name in bodies
    }
    index = PremisePrefixIndex(body_keys, max_missing=4)
    source_list = list(bodies)
    state = (
        bank,
        bodies,
        body_keys,
        body_masks,
        guards,
        heads,
        signatures,
        rows,
        point_names,
        index,
    )
    local_workers = min(workers, os.cpu_count() or 1, 36)
    if local_workers <= 1 or len(source_list) < _PARALLEL_MIN_LOCAL:
        emitted, local_counts = _screen_local_sources(source_list, state=state)
        counts += local_counts
    else:
        chunks = fork_chunks(source_list, local_workers, max_chunk_size=256)
        emitted = []
        # Local CoW fork pool avoids pickling bank+rows+PremisePrefixIndex to Ray workers (3.5x faster).
        global _LOCAL_SCREEN_STATE
        _LOCAL_SCREEN_STATE = state
        try:
            with frozen_fork_pool(min(local_workers, len(chunks))) as pool:
                for chunk_emitted, local_counts in pool.map(
                    _screen_local_sources, chunks
                ):
                    counts += local_counts
                    emitted.extend(chunk_emitted)
        finally:
            _LOCAL_SCREEN_STATE = None

    for missing_len, guard_diff, source, name, common in emitted:
        yield (
            missing_len,
            guard_diff,
            source,
            name,
            (
                bank[source],
                bank[name],
                common,
                coordinates[source],
                coordinates[name],
            ),
        )


def _run_direct_cross_body_batch(sub_jobs, *, prove_job):
    results = []
    for job in sub_jobs:
        try:
            results.append({"status": "ok", "output": prove_job(job)})
        except Exception as exc:
            results.append({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    return sub_jobs, results


def merge_cross_body(
    bank,
    coordinates,
    output,
    workers,
    *,
    local_index=False,
    proof_checkpoint=None,
    candidate_jobs=None,
    reuse_certified_conclusions=False,
    reprove_reuse_prerequisites=False,
    pair_wall_seconds=15,
):
    """Run after symbolic reduction, with the same output semantics as DDAR."""
    started = monotonic()
    counts = Counter()
    if candidate_jobs is not None:
        candidates = candidate_jobs
    else:
        find_candidates = (
            _local_body_candidates if local_index else _cross_body_candidates
        )
        candidates = find_candidates(bank, coordinates, counts, workers=workers)
    ordered = sorted(candidates, key=lambda item: item[:4])
    jobs = [job for _, _, _, _, job in ordered]
    output.mkdir()
    if proof_checkpoint is not None and candidate_jobs is not None:
        with (output / "proof-jobs.jsonl").open("x") as schedule:
            for missing, difference, source, representative, _ in ordered:
                schedule.write(
                    json.dumps((missing, difference, source, representative)) + "\n"
                )
    del ordered
    counts["proof_candidates"] = len(jobs)
    contexts = defaultdict(dict)
    configure_runtime(*COMPRESSION_PRELOAD)
    journal_context = (
        closing(connect(proof_checkpoint[0])) if proof_checkpoint else nullcontext()
    )
    use_ray = is_ray_enabled() and workers > 1 and len(jobs) > 1
    with (
        journal_context as journal,
        nullcontext() if use_ray else closing(Workers(2048)) as processes,
        nullcontext() if use_ray else ThreadPoolExecutor(workers) as threads,
    ):
        checked = 0

        def record_result(job, status, evidence):
            source, representative, common, _, _ = job
            counts[status] += 1
            if status == "certified":
                contexts[representative.name, common][source.name] = evidence

        if journal is not None:
            journal.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT)")
            journal.execute(
                "CREATE TABLE IF NOT EXISTS proofs "
                "(idx INTEGER PRIMARY KEY, status TEXT, evidence TEXT)"
            )
            fingerprint = proof_checkpoint[1]
            stored = journal.execute("SELECT fingerprint FROM metadata").fetchall()
            if not stored:
                journal.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
            elif stored != [(fingerprint,)]:
                raise ValueError("Cross-body proof checkpoint fingerprint mismatch")
            for index, status, evidence in journal.execute(
                "SELECT idx, status, evidence FROM proofs ORDER BY idx"
            ):
                if index != checked or index >= len(jobs):
                    raise ValueError(
                        "Cross-body proof checkpoint is not a contiguous prefix"
                    )
                record_result(jobs[index], status, json.loads(evidence))
                checked += 1
            journal.commit()
            if checked:
                print(f"Resuming {checked}/{len(jobs)} cross-body proofs", flush=True)
        reused = checked
        proof_started = monotonic()
        prove_job = partial(
            _prove_cross_body,
            reuse_certified_conclusions=reuse_certified_conclusions,
            reprove_reuse_prerequisites=reprove_reuse_prerequisites,
        )
        if use_ray and len(jobs) - checked > 1:
            remaining_jobs = jobs[checked:]
            chunk_size = max(
                4, min(24, len(remaining_jobs) // max(workers * 6, 1) or 1)
            )
            num_batches = max(1, (len(remaining_jobs) + chunk_size - 1) // chunk_size)
            batch_iter = (
                remaining_jobs[offset::num_batches] for offset in range(num_batches)
            )
            for sub_jobs, sub_results in ray_map_chunks(
                partial(_run_direct_cross_body_batch, prove_job=prove_job),
                batch_iter,
                workers=workers,
                ordered=journal is not None,
            ):
                for job, result in zip(sub_jobs, sub_results, strict=True):
                    status, evidence = (
                        result["output"]
                        if result["status"] == "ok"
                        else (result["status"], ())
                    )
                    record_result(job, status, evidence)
                    if journal is not None:
                        journal.execute(
                            "INSERT INTO proofs VALUES (?, ?, ?)",
                            (checked, status, json.dumps(evidence)),
                        )
                    checked += 1
                    if checked % 128 == 0 and journal is not None:
                        journal.commit()
                    if checked % 512 == 0:
                        elapsed = monotonic() - proof_started
                        rate = (checked - reused) / elapsed
                        print(
                            json.dumps(
                                {
                                    "checked": checked,
                                    "proof_candidates": len(jobs),
                                    "certified": counts["certified"],
                                    "pairs_per_second": rate,
                                    "estimated_remaining": (len(jobs) - checked) / rate,
                                }
                            ),
                            flush=True,
                        )
        else:
            pending = enumerate(islice(jobs, checked, None), start=checked)
            active = {}
            ready = {}
            active_limit = workers * 4
            buffer_limit = workers * 16

            def fill():
                slots = min(
                    active_limit - len(active), buffer_limit - len(active) - len(ready)
                )
                for index, job in islice(pending, slots):
                    active[
                        threads.submit(
                            processes.call, prove_job, job, pair_wall_seconds
                        )
                    ] = index

            fill()
            while active or ready:
                if checked not in ready:
                    completed, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in completed:
                        ready[active.pop(future)] = future
                    fill()
                    continue
                job = jobs[checked]
                result = ready.pop(checked).result()
                status, evidence = (
                    result["output"]
                    if result["status"] == "ok"
                    else (result["status"], ())
                )
                record_result(job, status, evidence)
                if journal is not None:
                    journal.execute(
                        "INSERT INTO proofs VALUES (?, ?, ?)",
                        (checked, status, json.dumps(evidence)),
                    )
                checked += 1
                fill()
                if checked % 128 == 0 and journal is not None:
                    journal.commit()
                if checked % 512 == 0:
                    elapsed = monotonic() - proof_started
                    rate = (checked - reused) / elapsed
                    print(
                        json.dumps(
                            {
                                "checked": checked,
                                "proof_candidates": len(jobs),
                                "certified": counts["certified"],
                                "pairs_per_second": rate,
                                "estimated_remaining": (len(jobs) - checked) / rate,
                            }
                        ),
                        flush=True,
                    )
        if journal is not None:
            journal.commit()

    used = set()
    with (output / "edits.jsonl").open("x") as audit:
        for (name, common), sources in sorted(
            contexts.items(),
            key=lambda item: (-len(item[1]), len(item[0][1]), item[0][0]),
        ):
            if name in used:
                continue
            active = [source for source in sources if source not in used]
            if not active:
                continue
            representative = bank[name]
            heads = {canonical(head): head for head in representative.conclusions}
            members = []
            for source in active:
                rule = bank.pop(source)
                for head in rule.conclusions:
                    heads.setdefault(canonical(head), head)
                members.append({"source": rule.pipe(), "evidence": sources[source]})
            replacement = retain_guards(representative, common)._replace(
                conclusions=tuple(heads.values())
            )
            bank[name] = replacement
            used.add(name)
            used.update(active)
            counts["removed"] += len(active)
            audit.write(
                json.dumps(
                    {
                        "representative": representative.pipe(),
                        "replacement": replacement.pipe(),
                        "sources": members,
                    }
                )
                + "\n"
            )

    write_bank(
        output,
        bank,
        {
            "output_rules": len(bank),
            "premises": sum(len(rule.premises) for rule in bank.values()),
            "guards": sum(len(rule.guards) for rule in bank.values()),
            "counts": dict(counts),
            "local_index": local_index,
            "reuse_certified_conclusions": reuse_certified_conclusions,
            "reprove_reuse_prerequisites": reprove_reuse_prerequisites,
            "pair_wall_seconds": pair_wall_seconds,
            "seconds": monotonic() - started,
        },
    )
