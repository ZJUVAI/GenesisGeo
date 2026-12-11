"""Remove covered rules and share identical antecedents."""

import heapq
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache, partial
from time import perf_counter

from ..rules import canonical, parse_predicate
from .algebra import LINEAR_CONCLUSIONS, check_linear_conclusion
from .matching import (
    build_match_options,
    extract_literals,
    fact_variants,
    find_match,
    guard_key,
    incidence_signature,
    point_literals_only,
    predicate_shape,
    supported_literals,
)
from .model import Rule, rename_fact
from .parallel import frozen_fork_pool
from ..ray_backend import is_ray_enabled, ray_map_chunks

_DEFAULT_FIND_MATCH = find_match
_DEFAULT_BUILD_MATCH_OPTIONS = build_match_options
_NATIVE_COVERAGE_MIN_GROUP = 64
_MERGE_CHUNKS = None
_MERGE_FN = None
_MERGE_WITNESSES = False


_EXACT_COV_GROUPS = None


def _exact_covered_chunk(indices: list[int]) -> set[str]:
    covered: set[str] = set()
    groups = _EXACT_COV_GROUPS
    for idx in indices:
        group = groups[idx]
        retained = []
        for rule in sorted(group, key=lambda r: len(r.premises) + len(r.guards)):
            premises = frozenset(map(canonical, rule.premises))
            guards = frozenset(map(guard_key, rule.guards))
            lp = len(premises)
            lg = len(guards)
            if any(
                pl <= lp and gl <= lg and p <= premises and g <= guards
                for pl, gl, p, g in retained
            ):
                covered.add(rule.name)
            else:
                retained.append((lp, lg, premises, guards))
    return covered


def remove_covered_rules(rules: list[Rule], *, workers: int = 1) -> list[Rule]:
    groups = defaultdict(list)
    for rule in rules:
        concs = rule.conclusions
        key = (
            canonical(concs[0]) if len(concs) == 1 else frozenset(map(canonical, concs))
        )
        groups[key].append(rule)

    non_singletons = [g for g in groups.values() if len(g) > 1]
    if not non_singletons:
        return list(rules)
    local_workers = min(workers, os.cpu_count() or 1, 36, len(non_singletons))
    covered: set[str] = set()
    if local_workers > 1 and len(rules) >= 8192 and len(non_singletons) >= 64:
        global _EXACT_COV_GROUPS
        # Sort largest-first and round-robin across chunks for balanced load.
        non_singletons.sort(key=len, reverse=True)
        num_chunks = min(len(non_singletons), local_workers * 4)
        chunks = [
            list(range(i, len(non_singletons), num_chunks)) for i in range(num_chunks)
        ]
        _EXACT_COV_GROUPS = non_singletons
        try:
            with frozen_fork_pool(local_workers) as pool:
                for part in pool.map(_exact_covered_chunk, chunks):
                    covered.update(part)
        finally:
            _EXACT_COV_GROUPS = None
    else:
        for group in non_singletons:
            retained = []
            for rule in sorted(group, key=lambda r: len(r.premises) + len(r.guards)):
                premises = frozenset(map(canonical, rule.premises))
                guards = frozenset(map(guard_key, rule.guards))
                lp = len(premises)
                lg = len(guards)
                if any(
                    pl <= lp and gl <= lg and p <= premises and g <= guards
                    for pl, gl, p, g in retained
                ):
                    covered.add(rule.name)
                else:
                    retained.append((lp, lg, premises, guards))
    return [rule for rule in rules if rule.name not in covered]


def remove_individually_covered_conclusions(
    rules,
    *,
    candidate_limit=128,
    witnesses=None,
    allow_partial=False,
):
    """Remove heads proved by unchanged single-conclusion rules."""
    if candidate_limit < 1:
        raise ValueError("candidate_limit must be positive")
    signatures = defaultdict(lambda: defaultdict(list))
    slots = {}

    def mask(literals):
        value = 0
        for key, count in Counter(
            (field, shape) for field, shape, _ in literals
        ).items():
            for occurrence in range(count):
                value |= 1 << slots.setdefault((key, occurrence), len(slots))
        return value

    for source in sorted(rules, key=lambda rule: len(rule.premises) + len(rule.guards)):
        if len(source.conclusions) == 1 and point_literals_only(source):
            literals = extract_literals(source)
            signatures[literals[0][1]][mask(literals)].append((source.name, literals))

    removed = set()
    shortened = {}
    for target in rules:
        if len(target.conclusions) < 2 or not point_literals_only(target):
            continue
        targets = supported_literals(
            target,
            extract_literals(target._replace(conclusions=())),
            True,
            True,
        )
        checked = {}
        for conclusion in target.conclusions:
            head = predicate_shape(conclusion, 0)
            literals = [(0, head, conclusion), *targets]
            bits = mask(literals)
            options = build_match_options(literals)
            found = None
            attempts = 0
            for signature, candidates in signatures.get(head, {}).items():
                if signature & bits != signature:
                    continue
                for name, source in candidates:
                    mapping = {}
                    attempts += 1
                    if find_match(source, options, witness=mapping):
                        found = (name, mapping)
                        break
                    if attempts >= candidate_limit:
                        break
                if found is not None or attempts >= candidate_limit:
                    break
            if found is not None:
                checked[conclusion] = found
            elif not allow_partial:
                checked.clear()
                break
        if not checked:
            continue
        remaining = tuple(head for head in target.conclusions if head not in checked)
        if remaining:
            shortened[target.name] = target._replace(conclusions=remaining)
        else:
            removed.add(target.name)
        if witnesses is not None:
            witnesses[target.name] = checked
    return [
        shortened.get(rule.name, rule) for rule in rules if rule.name not in removed
    ]


_PERMS_CACHE: dict[tuple, list[list[int]]] = {}


def _pack_renamed_covered_native(ordered_group):
    """Pack one single-conclusion shape group for C++ find_renamed_covered_indices."""
    shape_to_id = {}
    perms_by_shape = []
    perms_cache = _PERMS_CACHE
    rule_specs = []
    parse = parse_predicate
    for rule in ordered_group:
        literals = extract_literals(rule)
        parsed = []
        pts_set = set()
        pts_update = pts_set.update
        for field, shape, literal in literals:
            kind, args = parse(literal)
            arity = len(args)
            if arity > 8:
                return None
            pts_update(args)
            parsed.append((field, shape, kind, args, arity))
        n_pts = len(pts_set)
        if n_pts > 64:
            return None
        point_to_id = {point: idx for idx, point in enumerate(sorted(pts_set))}
        spec_lits = []
        for field, shape, kind, args, arity in parsed:
            shape_key = (field, shape)
            sid = shape_to_id.get(shape_key)
            if sid is None:
                sid = len(shape_to_id)
                if sid >= 512:
                    return None
                shape_to_id[shape_key] = sid
                perm_key = (kind, field, shape, arity)
                perms = perms_cache.get(perm_key)
                if perms is None:
                    synth = " ".join((kind, *(f"p{k}" for k in range(arity))))
                    pos_by_tok = {f"p{k}": k for k in range(arity)}
                    perms = [
                        [pos_by_tok[tok] for tok in variant]
                        for variant in fact_variants(synth, field)
                    ]
                    perms_cache[perm_key] = perms
                perms_by_shape.append(perms)
            spec_lits.append((sid, [point_to_id[point] for point in args]))
        rule_specs.append((n_pts, spec_lits))
    return len(shape_to_id), perms_by_shape, rule_specs


def _remove_renamed_covered_native(ordered_group, candidate_limit):
    """Run C++ renamed-coverage matching for one single-conclusion shape group."""
    try:
        from ...DDAR.build import DDAR
    except Exception:
        return None
    if not hasattr(DDAR, "find_renamed_covered_indices"):
        return None
    packed = _pack_renamed_covered_native(ordered_group)
    if packed is None:
        return None
    n_shapes, perms_by_shape, rule_specs = packed
    covered_indices = DDAR.find_renamed_covered_indices(
        n_shapes,
        perms_by_shape,
        rule_specs,
        0 if candidate_limit is None else candidate_limit,
        2048,
    )
    return {ordered_group[idx].name for idx in covered_indices}


def remove_renamed_covered_rules(
    rules: list[Rule],
    *,
    include_multi_conclusion: bool = False,
    candidate_limit: int | None = 128,
    entail_premises: bool = False,
    entail_guards: bool = False,
    witnesses: dict[str, tuple[str, dict[str, str]]] | None = None,
    accept=None,
    on_progress=None,
) -> list[Rule]:
    """Drop an implication after an injective match and optional witness check."""
    if candidate_limit is not None and candidate_limit < 1:
        raise ValueError("candidate_limit must be positive")
    started = perf_counter()
    ordered = sorted(rules, key=lambda r: len(r.premises) + len(r.guards))
    if (
        not include_multi_conclusion
        and not entail_premises
        and not entail_guards
        and witnesses is None
        and accept is None
        and len(rules) >= _NATIVE_COVERAGE_MIN_GROUP
        and len({r.name for r in rules}) == len(rules)
        and find_match is _DEFAULT_FIND_MATCH
        and build_match_options is _DEFAULT_BUILD_MATCH_OPTIONS
    ):
        shape_groups = defaultdict(list)
        for rule in ordered:
            if len(rule.conclusions) == 1 and point_literals_only(rule):
                shape_groups[predicate_shape(rule.conclusions[0], 0)].append(rule)
        covered = set()
        checked = len(ordered) - sum(map(len, shape_groups.values()))
        next_report = checked + 8192
        try:
            from ...DDAR.build import DDAR as _ddar_mod
        except Exception:
            _ddar_mod = None
        native_fn = (
            getattr(_ddar_mod, "find_renamed_covered_indices", None)
            if _ddar_mod is not None
            else None
        )
        cand_lim = 0 if candidate_limit is None else candidate_limit
        pending_futures = []
        python_groups = []
        sorted_groups = sorted(shape_groups.values(), key=len, reverse=True)
        if native_fn is not None:
            with ThreadPoolExecutor(max_workers=16) as pool:
                for group in sorted_groups:
                    if len(group) >= _NATIVE_COVERAGE_MIN_GROUP:
                        packed = _pack_renamed_covered_native(group)
                        if packed is not None:
                            n_shapes, perms_by_shape, rule_specs = packed
                            fut = pool.submit(
                                native_fn,
                                n_shapes,
                                perms_by_shape,
                                rule_specs,
                                cand_lim,
                                2048,
                            )
                            pending_futures.append((group, fut))
                            continue
                    python_groups.append(group)
                for group, fut in pending_futures:
                    covered_indices = fut.result()
                    covered.update(group[idx].name for idx in covered_indices)
                    checked += len(group)
                    if on_progress is not None and checked >= next_report:
                        _coverage_progress(
                            on_progress, started, checked, len(ordered), len(covered)
                        )
                        next_report = checked + 8192
        else:
            python_groups = sorted_groups

        for group in python_groups:
            retained = _remove_renamed_covered_python(
                group,
                group,
                include_multi_conclusion=False,
                candidate_limit=candidate_limit,
                entail_premises=False,
                entail_guards=False,
                witnesses=None,
                accept=None,
                on_progress=None,
                started=started,
            )
            retained_names = {rule.name for rule in retained}
            covered.update(
                rule.name for rule in group if rule.name not in retained_names
            )
            checked += len(group)
            if on_progress is not None and checked >= next_report:
                _coverage_progress(
                    on_progress, started, checked, len(ordered), len(covered)
                )
                next_report = checked + 8192
        return [rule for rule in rules if rule.name not in covered]

    return _remove_renamed_covered_python(
        rules,
        ordered,
        include_multi_conclusion=include_multi_conclusion,
        candidate_limit=candidate_limit,
        entail_premises=entail_premises,
        entail_guards=entail_guards,
        witnesses=witnesses,
        accept=accept,
        on_progress=on_progress,
        started=started,
    )


def _remove_renamed_covered_python(
    rules: list[Rule],
    ordered: list[Rule],
    *,
    include_multi_conclusion: bool,
    candidate_limit: int | None,
    entail_premises: bool,
    entail_guards: bool,
    witnesses: dict[str, tuple[str, dict[str, str]]] | None,
    accept,
    on_progress,
    started: float,
) -> list[Rule]:

    groups = defaultdict(lambda: defaultdict(list))
    slots = {}
    covered = set()

    def shape_mask(items):
        counts = Counter((field, key) for field, key, _ in items)
        mask = 0
        for key, count in counts.items():
            for occurrence in range(count):
                bit = slots.setdefault((key, occurrence), len(slots))
                mask |= 1 << bit
        return mask

    for checked, rule in enumerate(ordered):
        if on_progress is not None and checked and checked % 8192 == 0:
            _coverage_progress(
                on_progress, started, checked, len(ordered), len(covered)
            )
        if not rule.conclusions or (
            len(rule.conclusions) > 1 and not include_multi_conclusion
        ):
            continue
        if not point_literals_only(rule):
            continue
        if len(rule.conclusions) == 1:
            literals = extract_literals(rule)
            head_shapes = (predicate_shape(rule.conclusions[0], 0),)
        else:
            heads = {}
            for conclusion in rule.conclusions:
                # Count distinct conclusions in the same symmetry orbit only once.
                kind, _ = parse_predicate(conclusion)
                heads.setdefault((kind, min(fact_variants(conclusion, 0))), conclusion)
            literals = extract_literals(
                rule._replace(conclusions=tuple(heads.values()))
            )
            head_shapes = tuple(sorted(key for field, key, _ in literals if field == 0))
        # Each occurrence claims its own bit. Subset comparisons then test
        # multiplicity as well as the presence of each literal shape.
        mask = shape_mask(literals)
        target_literals = (
            supported_literals(rule, literals, entail_premises, entail_guards)
            if entail_premises or entail_guards
            else literals
        )
        target_mask = (
            shape_mask(target_literals)
            if len(target_literals) > len(literals)
            else mask
        )
        # With equally many distinct heads, an injective match of the source
        # heads covers every target head under the same point renaming.
        retained = groups[head_shapes]
        options = None
        examined = 0
        for fingerprint, sources in retained.items():
            if fingerprint & target_mask != fingerprint:
                continue
            if options is None:
                options = build_match_options(target_literals)
            for source_name, source in sources:
                examined += 1
                mapping = {} if witnesses is not None else None
                matched = options.supports_bindings(source) and find_match(
                    source,
                    options,
                    witness=mapping,
                    accept=(
                        partial(accept, rule.name, source_name)
                        if accept is not None
                        else None
                    ),
                )
                if matched:
                    covered.add(rule.name)
                    if witnesses is not None:
                        witnesses[rule.name] = (source_name, mapping)
                    break
                if examined == candidate_limit:
                    break
            if rule.name in covered or examined == candidate_limit:
                break
        if rule.name not in covered:
            retained[mask].append((rule.name, literals))
    return [rule for rule in rules if rule.name not in covered]


def _coverage_progress(report, started, checked, total, covered):
    rate = checked / (perf_counter() - started)
    report(
        "remove_renamed_covered_rules_progress",
        {
            "checked": checked,
            "total": total,
            "covered": covered,
            "rules_per_second": round(rate, 2),
            "estimated_remaining_seconds": round((total - checked) / rate, 1),
        },
    )


def _covered_names(group, candidate_limit):
    retained = {
        rule.name
        for rule in remove_renamed_covered_rules(group, candidate_limit=candidate_limit)
    }
    return {rule.name for rule in group if rule.name not in retained}


_COV_GROUPS = None
_COV_CANDIDATE_LIMIT = 128


def _covered_names_cow(group_idx: int):
    return _covered_names(_COV_GROUPS[group_idx], _COV_CANDIDATE_LIMIT)


def remove_renamed_coverage_parallel(
    rules, workers, *, candidate_limit=128, on_progress=None
):
    """Process independent single-conclusion shape groups concurrently."""
    if workers <= 1 or len(rules) < 8192 or len({r.name for r in rules}) != len(rules):
        return remove_renamed_covered_rules(
            rules, candidate_limit=candidate_limit, on_progress=on_progress
        )

    started = perf_counter()
    groups = defaultdict(list)
    for rule in rules:
        if len(rule.conclusions) == 1:
            groups[predicate_shape(rule.conclusions[0], 0)].append(rule)
    if len(groups) <= 1:
        return remove_renamed_covered_rules(
            rules, candidate_limit=candidate_limit, on_progress=on_progress
        )

    total = len(rules)
    checked = total - sum(map(len, groups.values()))
    next_report = checked + 8192
    covered = set()
    # No two groups can cover each other. Keep the original relative order
    # inside each group and apply deletions in the original bank order.
    ordered_groups = sorted(groups.values(), key=len, reverse=True)
    # Local CoW fork pool avoids pickling 50K-466K Rule objects across Ray RPCs or pipes.
    global _COV_GROUPS, _COV_CANDIDATE_LIMIT
    local_workers = min(workers, os.cpu_count() or 1, 36, len(ordered_groups))
    _COV_GROUPS = ordered_groups
    _COV_CANDIDATE_LIMIT = candidate_limit
    try:
        with frozen_fork_pool(local_workers) as pool:
            pending = {
                pool.submit(_covered_names_cow, idx): len(group)
                for idx, group in enumerate(ordered_groups)
            }
            for future in as_completed(pending):
                checked += pending[future]
                covered.update(future.result())
                if on_progress is not None and checked >= next_report:
                    _coverage_progress(
                        on_progress, started, checked, total, len(covered)
                    )
                    next_report = checked + 8192
    finally:
        _COV_GROUPS = None
    return [rule for rule in rules if rule.name not in covered]


def antecedent_predicate_profile(rule):
    """Count premise and guard predicates independently of point names."""
    return tuple(
        tuple(sorted(Counter(fact.partition(" ")[0] for fact in conditions).items()))
        for conditions in (rule.premises, rule.guards)
    )


def merge_renamed_antecedents(rules, *, witnesses=None, changed_names=None):
    """Merge guarded antecedents, optionally revisiting only affected profiles.

    Use changed_names when the unchanged portion was already merged.
    """
    affected = (
        {
            antecedent_predicate_profile(rule)
            for rule in rules
            if rule.name in changed_names
        }
        if changed_names is not None
        else None
    )
    groups = defaultdict(list)
    merged = {}
    for rule in rules:
        if (
            affected is not None and antecedent_predicate_profile(rule) not in affected
        ) or not point_literals_only(rule):
            merged[rule.name] = rule
            continue
        body = extract_literals(rule._replace(conclusions=()))
        signature = incidence_signature(body)
        for representative, previous_body in groups[signature]:
            previous = build_match_options(previous_body)
            mapping = {}
            if not find_match(body, previous, witness=mapping):
                continue

            if not all(
                point in mapping
                for conclusion in rule.conclusions
                for point in parse_predicate(conclusion)[1]
            ):
                continue
            # A shape may have multiple distinct literals, so compare complete orbits.
            expected = {
                (field, shape, args)
                for (field, shape), tuples in previous.items()
                for args in tuples
            }
            actual = {
                (field, shape, args)
                for field, shape, fact in body
                for args in fact_variants(rename_fact(fact, mapping), field)
            }
            if actual != expected:
                continue
            current = merged[representative]
            conclusions = {canonical(fact): fact for fact in current.conclusions}
            for conclusion in rule.conclusions:
                mapped = rename_fact(conclusion, mapping)
                conclusions.setdefault(canonical(mapped), mapped)
            merged[representative] = current._replace(
                conclusions=tuple(conclusions.values())
            )
            if witnesses is not None:
                witnesses[rule.name] = (representative, mapping)
            break
        else:
            groups[signature].append((rule.name, body))
            merged[rule.name] = rule
    return list(merged.values())


def _merge_chunk_direct(chunk, *, merge_fn, want_witnesses):
    local_witnesses = {} if want_witnesses else None
    merged = merge_fn(chunk, witnesses=local_witnesses)
    return {rule.name: rule for rule in merged}, local_witnesses


def _merge_worker(chunk_idx):
    local_witnesses = {} if _MERGE_WITNESSES else None
    merged = _MERGE_FN(_MERGE_CHUNKS[chunk_idx], witnesses=local_witnesses)
    return {rule.name: rule for rule in merged}, local_witnesses


def _run_merge_chunks_parallel(
    rules, groups, passthrough, workers, merge_fn, witnesses
):
    global _MERGE_CHUNKS, _MERGE_FN, _MERGE_WITNESSES
    all_merged = dict(passthrough)
    pending_groups = []
    for group in groups.values():
        if len(group) == 1:
            only = group[0]
            all_merged[only.name] = only
        else:
            pending_groups.append(group)
    if not pending_groups:
        return [all_merged[rule.name] for rule in rules if rule.name in all_merged]

    bucket_count = min(len(pending_groups), max(workers * 4, 1))
    chunks = [[] for _ in range(bucket_count)]
    heap = [(0, i) for i in range(bucket_count)]
    heapq.heapify(heap)
    for group in sorted(pending_groups, key=len, reverse=True):
        load, idx = heapq.heappop(heap)
        chunks[idx].extend(group)
        heapq.heappush(heap, (load + len(group), idx))
    chunks = [chunk for chunk in chunks if chunk]

    if is_ray_enabled() and workers > 1 and len(chunks) > 1:
        from functools import partial as _partial

        want_w = witnesses is not None
        for chunk_merged, local_witnesses in ray_map_chunks(
            _partial(_merge_chunk_direct, merge_fn=merge_fn, want_witnesses=want_w),
            chunks,
            workers=workers,
            ordered=False,
        ):
            all_merged.update(chunk_merged)
            if witnesses is not None and local_witnesses:
                witnesses.update(local_witnesses)
    else:
        local_workers = min(workers, os.cpu_count() or 1, 36)
        _MERGE_CHUNKS = chunks
        _MERGE_FN = merge_fn
        _MERGE_WITNESSES = witnesses is not None
        try:
            with frozen_fork_pool(min(local_workers, len(chunks))) as pool:
                for chunk_merged, local_witnesses in pool.map(
                    _merge_worker, range(len(chunks))
                ):
                    all_merged.update(chunk_merged)
                    if witnesses is not None and local_witnesses:
                        witnesses.update(local_witnesses)
        finally:
            _MERGE_CHUNKS = None
            _MERGE_FN = None
            _MERGE_WITNESSES = False
    return [all_merged[rule.name] for rule in rules if rule.name in all_merged]


def merge_renamed_antecedents_parallel(
    rules, workers, *, witnesses=None, changed_names=None
):
    """Run merge_renamed_antecedents across independent profiles in fork workers."""
    if workers <= 1 or len(rules) < 8192 or len({r.name for r in rules}) != len(rules):
        return merge_renamed_antecedents(
            rules, witnesses=witnesses, changed_names=changed_names
        )
    affected = (
        {
            antecedent_predicate_profile(rule)
            for rule in rules
            if rule.name in changed_names
        }
        if changed_names is not None
        else None
    )
    groups = defaultdict(list)
    passthrough = {}
    for rule in rules:
        if not point_literals_only(rule):
            passthrough[rule.name] = rule
            continue
        profile = antecedent_predicate_profile(rule)
        if affected is not None and profile not in affected:
            passthrough[rule.name] = rule
            continue
        groups[profile].append(rule)
    return _run_merge_chunks_parallel(
        rules, groups, passthrough, workers, merge_renamed_antecedents, witnesses
    )


def merge_algebraic_antecedents_parallel(rules, workers, *, witnesses=None):
    """Run merge_algebraic_antecedents across independent premise keys in fork workers."""
    if workers <= 1 or len(rules) < 8192 or len({r.name for r in rules}) != len(rules):
        return merge_algebraic_antecedents(rules, witnesses=witnesses)
    groups = defaultdict(list)
    passthrough = {}
    for rule in rules:
        if not point_literals_only(rule):
            passthrough[rule.name] = rule
            continue
        key = (
            frozenset(map(guard_key, rule.guards)),
            frozenset(
                canonical(fact)
                for fact in rule.premises
                if parse_predicate(fact)[0] not in LINEAR_CONCLUSIONS
            ),
            frozenset(
                point for fact in rule.premises for point in parse_predicate(fact)[1]
            ),
        )
        groups[key].append(rule)
    return _run_merge_chunks_parallel(
        rules, groups, passthrough, workers, merge_algebraic_antecedents, witnesses
    )


def merge_algebraic_antecedents(rules, *, witnesses=None):
    """Share an antecedent only when exact algebra proves both implications."""
    groups = defaultdict(list)
    merged = {}

    @lru_cache(maxsize=65536)
    def proves(premises, guards, goal):
        return check_linear_conclusion(Rule("", premises, (goal,), guards))

    def entails(left, right):
        known = set(map(canonical, left.premises))
        return all(
            canonical(fact) in known or proves(left.premises, left.guards, fact)
            for fact in right.premises
        )

    for rule in sorted(
        rules, key=lambda item: (len(item.premises), len(item.guards), item.name)
    ):
        if not point_literals_only(rule):
            merged[rule.name] = rule
            continue
        key = (
            frozenset(map(guard_key, rule.guards)),
            frozenset(
                canonical(fact)
                for fact in rule.premises
                if parse_predicate(fact)[0] not in LINEAR_CONCLUSIONS
            ),
            frozenset(
                point for fact in rule.premises for point in parse_predicate(fact)[1]
            ),
        )
        for name in groups[key]:
            representative = merged[name]
            if not (entails(rule, representative) and entails(representative, rule)):
                continue
            conclusions = {canonical(fact): fact for fact in representative.conclusions}
            for conclusion in rule.conclusions:
                conclusions.setdefault(canonical(conclusion), conclusion)
            merged[name] = representative._replace(
                conclusions=tuple(conclusions.values())
            )
            if witnesses is not None:
                witnesses[rule.name] = (name, None)
            break
        else:
            groups[key].append(rule.name)
            merged[rule.name] = rule
    return [merged[rule.name] for rule in rules if rule.name in merged]


def merge_conclusions(rules: list[Rule]) -> list[Rule]:
    """Match exact antecedents once while retaining all their conclusions."""
    groups = {}
    merged = {}
    for rule in rules:
        key = frozenset(rule.premises), frozenset(rule.guards)
        if key in groups:
            name = groups[key]
            first = merged[name]
            conclusions = tuple(dict.fromkeys((*first.conclusions, *rule.conclusions)))
            merged[name] = first._replace(conclusions=conclusions)
        else:
            groups[key] = rule.name
            merged[rule.name] = rule
    return list(merged.values())
