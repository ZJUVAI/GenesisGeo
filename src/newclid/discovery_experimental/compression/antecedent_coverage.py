"""Remove covered conclusions using directional algebraic implication."""

import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, islice
from time import monotonic

from ...process_workers import Workers, configure_runtime
from ..algebra.predicate_encodings import domain_guards
from ..rules import canonical, orbit, parse_predicate
from ..runtime import check_statements
from .algebra import (
    LENGTH,
    LINEAR_CONCLUSIONS,
    LinearBasis,
    build_geometry_basis,
    check_linear_conclusion,
    conclusion_domain,
    midpoint_length_rows,
    segment_equation,
    triangle_guards,
    triangle_ratio_premises,
)
from .guards import (
    angle_guard_aliases,
    angle_guard_slopes,
    implied_angle_guards,
    slope_guard_entailed,
    with_entailed_distance_guards,
)
from .matching import (
    direction_guard_by_contradiction,
    distinct_by_collision,
    entailed_guards,
    geometric_domain,
    guard_key,
)
from .model import (
    COMPRESSION_PRELOAD,
    is_point_rule,
    rename_fact,
    rename_rule,
    write_bank,
)
from .parallel import dispatch_chunks, fork_chunks, frozen_fork_pool
from ..ray_backend import is_ray_enabled, ray_timed_batches

_PREMISE_ANCHORS = {"coll", "cong", "perp", "para", "midp", "cyclic", "circle"}
_PARALLEL_MIN_TARGETS = 256
_PARALLEL_MIN_BUCKETS = 32
_COVERAGE_SCREEN_STATE = None


def _algebraic_premise_count(rule) -> int:
    return sum(
        1
        for fact in rule.premises
        if parse_predicate(fact)[0] in {"eqangle", "eqratio"}
    )


def _has_circular_obligation(target_rule, missing) -> bool:
    target_conclusions = {canonical(head) for head in target_rule.conclusions}
    return any(canonical(fact) in target_conclusions for fact in missing)


def _candidate_keys_chunk(name_chunk, *, state=None):
    bank, _ = _COVERAGE_SCREEN_STATE if state is None else state
    return [
        (
            name,
            candidate_key(bank[name], normalize_diff=False),
            candidate_key(bank[name], normalize_diff=True),
        )
        for name in name_chunk
    ]


def _equivalent_guard_candidates(bank, heads, *, workers=1):
    groups = defaultdict(list)
    names = list(bank)
    if workers <= 1 or len(names) < _PARALLEL_MIN_TARGETS:
        for rule in bank.values():
            for normalize_diff in (False, True):
                key = candidate_key(rule, normalize_diff=normalize_diff)
                groups[normalize_diff, key].append(rule)
    else:
        chunk_size = min(1024, max(1, (len(names) + workers * 4 - 1) // (workers * 4)))
        chunks = [names[i : i + chunk_size] for i in range(0, len(names), chunk_size)]
        for chunk_rows in _run_fork_screen(
            _candidate_keys_chunk, chunks, (bank, workers)
        ):
            for name, raw_key, norm_key in chunk_rows:
                rule = bank[name]
                groups[False, raw_key].append(rule)
                groups[True, norm_key].append(rule)
    seen = set()
    for (normalize_diff, _), group in groups.items():
        for first, second in combinations(group, 2):
            for target, support in ((first, second), (second, first)):
                pair = target.name, support.name
                if pair not in seen and heads[target.name] <= heads[support.name]:
                    seen.add(pair)
                    yield target, support, (), normalize_diff


def _prepare_entailed_guard_index(bank, heads, *, support_names=None):
    postings = defaultdict(lambda: defaultdict(list))
    guard_keys = {}
    points = {}
    support_points = defaultdict(set)
    guard_sets = {}
    point_sets = {}
    guard_frequency = Counter()
    for rule in bank.values():
        keys = frozenset(map(guard_key, rule.guards))
        keys = guard_sets.setdefault(keys, keys)
        guard_keys[rule.name] = keys
        guard_frequency.update(keys)
        nodes = frozenset(
            point for fact in rule.premises for point in parse_predicate(fact)[1]
        )
        points[rule.name] = point_sets.setdefault(nodes, nodes)
        if support_names is None or rule.name in support_names:
            for head in heads[rule.name]:
                postings[head][keys].append(rule)
                support_points[head].add(points[rule.name])
    bucket_sizes = {head: len(groups) for head, groups in postings.items()}
    sorted_support_points = {
        head: tuple(sorted(nodes_set, key=len))
        for head, nodes_set in support_points.items()
    }
    indices = {}
    for head, groups in postings.items():
        by_anchor = defaultdict(list)
        for order, (conditions, supports) in enumerate(groups.items()):
            anchor = min(conditions, key=guard_frequency.__getitem__, default=None)
            by_anchor[anchor].append((order, conditions, supports))
        indices[head] = by_anchor
    return guard_keys, points, sorted_support_points, bucket_sizes, indices


def _iter_entailed_guard_matches(
    heads, prepared, target_iterable, *, pair_filter=None, support_names=None
):
    guard_keys, points, support_points, bucket_sizes, indices = prepared
    for target in target_iterable:
        required = heads[target.name]
        if not required:
            continue
        head = min(required, key=lambda fact: (bucket_sizes.get(fact, 0), fact))
        target_pts = points[target.name]
        # In the aligned frame, every support point must occur in the target.
        # Check this before expanding the target's implicit guards.
        if not any(nodes <= target_pts for nodes in support_points.get(head, ())):
            continue
        derived = {guard_key(fact) for fact in entailed_guards(target)} | {
            ("diff", pair) for pair in conclusion_domain(target) if pair[0] != pair[1]
        }
        keys = guard_keys[target.name]
        allowed = keys | derived
        allowed_len = len(allowed)
        by_anchor = indices[head]
        for bucket in (
            by_anchor.get(None, ()),
            *(by_anchor[key] for key in allowed if key in by_anchor),
        ):
            for _, conditions, supports in bucket:
                if len(conditions) > allowed_len or not conditions <= allowed:
                    continue
                for support in supports:
                    if (
                        support.name != target.name
                        and (support_names is None or support.name in support_names)
                        and heads[support.name] >= required
                        and points[support.name] <= target_pts
                        and (pair_filter is None or pair_filter(target, support))
                    ):
                        added = tuple(
                            g for g in support.guards if guard_key(g) not in keys
                        )
                        yield target, support, added, False


def _entailed_guard_candidates(
    bank, heads, *, targets=None, pair_filter=None, support_names=None
):
    prepared = _prepare_entailed_guard_index(bank, heads, support_names=support_names)
    target_iterable = (
        bank.values()
        if targets is None
        else (rule for rule in bank.values() if rule.name in targets)
    )
    yield from _iter_entailed_guard_matches(
        heads,
        prepared,
        target_iterable,
        pair_filter=pair_filter,
        support_names=support_names,
    )


def _frame_bucket_pairs(
    bank,
    entries,
    *,
    targets=None,
    include_identity=False,
    precheck=None,
    support_names=None,
):
    originals = {}
    frames = {}
    renamed = {}
    for index, (name, frame) in enumerate(entries):
        tag = str(index)
        originals[tag] = name
        frames[tag] = frame
        renamed[tag] = rename_rule(bank[name], frame)._replace(name=tag)
    aligned_heads = {
        name: {canonical(head) for head in rule.conclusions}
        for name, rule in renamed.items()
    }
    tags = (
        None
        if targets is None
        else {tag for tag, name in originals.items() if name in targets}
    )
    support_tags = (
        None
        if support_names is None
        else {tag for tag, name in originals.items() if name in support_names}
    )
    reverse = {
        name: {point: old for old, point in frames[name].items()}
        for name in (frames if tags is None else tags)
    }
    if include_identity and (precheck is not None or support_names is not None):

        def accept_pair(target, support):
            name = originals[target.name]
            support_name = originals[support.name]
            return (
                name != support_name
                and (support_names is None or support_name in support_names)
                and (
                    precheck is None
                    or precheck(name, frames[target.name], target, support)
                )
            )

        pairs = _entailed_guard_candidates(
            renamed,
            aligned_heads,
            targets=tags,
            pair_filter=accept_pair,
            support_names=support_tags,
        )
    else:
        pairs = _entailed_guard_candidates(
            renamed, aligned_heads, targets=tags, support_names=support_tags
        )

    for target, support, additional, _ in pairs:
        a, b = originals[target.name], originals[support.name]
        if a == b or (support_names is not None and b not in support_names):
            continue
        inverse = reverse[target.name]
        mapping = {
            point: inverse[renamed_point]
            for point, renamed_point in frames[support.name].items()
        }
        identity = all(point == other for point, other in mapping.items())
        if identity and not include_identity:
            continue
        if (
            precheck is not None
            and not include_identity
            and not precheck(a, frames[target.name], target, support)
        ):
            continue
        yield (
            bank[a],
            bank[b] if identity else rename_rule(bank[b], mapping),
            tuple(rename_fact(guard, inverse) for guard in additional),
            False,
            {} if identity else mapping,
        )


def _head_aligned_candidates(
    bank,
    heads,
    *,
    structural=False,
    targets=None,
    include_identity=False,
    precheck=None,
    support_names=None,
):
    entries = (
        (name, head_frame(rule, structural=structural))
        for name, rule in bank.items()
        if heads[name] and is_point_rule(rule)
    )
    yield from _frame_bucket_pairs(
        bank,
        entries,
        targets=targets,
        include_identity=include_identity,
        precheck=precheck,
        support_names=support_names,
    )


def _premise_frames(rule):
    head = min(
        rule.conclusions,
        key=lambda fact: (
            parse_predicate(fact)[0],
            min(map(point_pattern, orbit(fact))),
            fact,
        ),
    )
    kind, points = parse_predicate(head)
    anchored = set(points)
    ordered = orbit(head)
    pattern = min(map(point_pattern, ordered))
    heads = [args for args in ordered if point_pattern(args) == pattern]
    tail = sorted(
        {point for fact in rule.premises for point in parse_predicate(fact)[1]}
    )
    emitted = set()
    for fact in rule.premises:
        anchor, args = parse_predicate(fact)
        vertices = set(args)
        if (
            anchor not in _PREMISE_ANCHORS
            or not anchored & vertices
            or vertices <= anchored
        ):
            continue
        template, first = min(
            (point_pattern((*a, *b)), (*a, *b)) for a in heads for b in orbit(fact)
        )
        key = kind, anchor, template
        order = tuple(dict.fromkeys((*first, *tail)))
        if (key, order) not in emitted:
            emitted.add((key, order))
            yield key, {point: f"p{i}" for i, point in enumerate(order)}


def _premise_aligned_candidates(bank, heads):
    buckets = defaultdict(list)
    lexical, structural = {}, {}
    for name, rule in bank.items():
        if not heads[name] or not is_point_rule(rule):
            continue
        lexical[name] = head_frame(rule)
        structural[name] = head_frame(rule, structural=True)
        for key, frame in _premise_frames(rule):
            buckets[key].append((name, frame))
    for _, bucket in sorted(buckets.items()):
        if len({name for name, _ in bucket}) < 2:
            continue
        for target, support, added, normalized, mapping in _frame_bucket_pairs(
            bank, bucket
        ):
            if not any(
                all(
                    known[support.name][p] == known[target.name][q]
                    for p, q in mapping.items()
                )
                for known in (lexical, structural)
            ):
                yield target, support, added, normalized, mapping


class _FrameScreener:
    """Cache numerical target checks in normalized and original point frames."""

    def __init__(self, bank, coordinates, counts, *, report_screening=None):
        self.bank = bank
        self.coordinates = coordinates
        self.counts = counts
        self.report_screening = report_screening
        self._rows = {}
        self._validated = {}
        self._cached_name = None
        self._cached_frame = None
        self._frame_row = None
        self._frame_known = None
        self._frame_rejected = set()

    def _training_row(self, name):
        row = self._rows.get(name)
        if row is None:
            row = {
                "points": [
                    {"name": p, "x": x, "y": y} for p, x, y in self.coordinates[name]
                ]
            }
            if len(self._rows) >= 32768:
                self._rows.clear()
            self._rows[name] = row
        return row

    def validated_target_facts(self, name):
        known = self._validated.get(name)
        if known is not None or name in self._validated:
            return known
        original = self.bank[name]
        facts = (*original.premises, *original.guards)
        result = (
            dict.fromkeys(facts, True)
            if all(check_statements(self._training_row(name), facts))
            else None
        )
        if len(self._validated) >= 32768:
            self._validated.clear()
        self._validated[name] = result
        return result

    def check_target_support(self, target, support):
        if target.name not in self.coordinates:
            self.counts["missing_coordinates"] += 1
            return False
        known = self.validated_target_facts(target.name)
        if known is None:
            self.counts["numerical_rejected"] += 1
            return False
        facts = (*support.premises, *support.guards)
        unchecked = tuple(fact for fact in facts if fact not in known)
        if unchecked:
            known.update(
                zip(
                    unchecked,
                    check_statements(self._training_row(target.name), unchecked),
                    strict=True,
                )
            )
        if not all(known[fact] for fact in facts):
            self.counts["numerical_rejected"] += 1
            return False
        return True

    def check_frame(self, name, frame, target, support):
        # Reject in the normalized frame before renaming all support literals
        # back into the target's original point names.
        self.counts["candidates"] += 1
        if self.report_screening is not None:
            self.report_screening()
        return self.check_frame_only(name, frame, target, support)

    def _frame_facts_hold(self, facts):
        if not facts:
            return True
        known = self._frame_known
        rejected = self._frame_rejected
        unchecked = tuple(fact for fact in facts if fact not in known)
        if unchecked:
            results = tuple(check_statements(self._frame_row, unchecked))
            known.update(zip(unchecked, results, strict=True))
            rejected.update(
                fact
                for fact, passed in zip(unchecked, results, strict=True)
                if not passed
            )
        return rejected.isdisjoint(facts)

    def check_frame_only(self, name, frame, target, support):
        if name not in self.coordinates:
            self.counts["missing_coordinates"] += 1
            return False
        if self._cached_name != name or self._cached_frame != frame:
            self._frame_row = {
                "points": [
                    {"name": frame.get(point, point), "x": x, "y": y}
                    for point, x, y in self.coordinates[name]
                    if point in frame
                ]
            }
            facts = (*target.premises, *target.guards)
            checked = check_statements(self._frame_row, facts)
            self._frame_known = dict.fromkeys(facts, True) if all(checked) else None
            self._frame_rejected.clear()
            self._cached_name, self._cached_frame = name, frame
        if self._frame_known is not None:
            rejected = self._frame_rejected
            if (
                rejected.isdisjoint(support.premises)
                and rejected.isdisjoint(support.guards)
                and self._frame_facts_hold(support.premises)
                and self._frame_facts_hold(support.guards)
            ):
                return True
        self.counts["numerical_rejected"] += 1
        return False


def _is_identity_frames(target_frame, support_frame):
    return all(target_frame.get(p) == rp for p, rp in support_frame.items())


def _all_fact_points_in_frame(rule, frame):
    return all(
        point in frame
        for fact in (*rule.premises, *rule.guards)
        for point in parse_predicate(fact)[1]
    )


def _set_coverage_screen_state(state):
    global _COVERAGE_SCREEN_STATE
    _COVERAGE_SCREEN_STATE = state
    return True


def _run_fork_screen(fn, chunks, state, *, ordered=True):
    global _COVERAGE_SCREEN_STATE
    workers = state[-1]
    if is_ray_enabled() and workers > 1 and len(chunks) > 1:
        return dispatch_chunks(
            fn,
            chunks,
            workers,
            state=state,
            state_init=_set_coverage_screen_state,
            ordered=ordered,
        )
    _COVERAGE_SCREEN_STATE = state
    results = []
    try:
        with frozen_fork_pool(workers) as pool:
            for item in pool.map(fn, chunks):
                results.append(item)
    finally:
        _COVERAGE_SCREEN_STATE = None
    return results


def _build_premise_anchor_chunk(name_chunk, *, state=None):
    bank, _ = _COVERAGE_SCREEN_STATE if state is None else state
    results = []
    for name in name_chunk:
        rule = bank[name]
        results.append(
            (
                name,
                head_frame(rule),
                head_frame(rule, structural=True),
                list(_premise_frames(rule)),
            )
        )
    return results


def _build_aligned_head_chunk(name_chunk, *, state=None):
    bank, is_structural, _ = _COVERAGE_SCREEN_STATE if state is None else state
    results = []
    for name in name_chunk:
        rule = bank[name]
        frame = head_frame(rule, structural=is_structural)
        renamed_rule = rename_rule(rule, frame)
        head_set = {canonical(head) for head in renamed_rule.conclusions}
        results.append((name, frame, renamed_rule, head_set))
    return results


def _prepare_premise_bucket(bank, bucket):
    originals = {}
    frames = {}
    renamed = {}
    all_in_frame = {}
    for index, (name, frame) in enumerate(bucket):
        tag = str(index)
        originals[tag] = name
        frames[tag] = frame
        renamed[tag] = rename_rule(bank[name], frame)._replace(name=tag)
        all_in_frame[tag] = _all_fact_points_in_frame(bank[name], frame)
    aligned_heads = {
        name: {canonical(head) for head in rule.conclusions}
        for name, rule in renamed.items()
    }
    prepared = _prepare_entailed_guard_index(renamed, aligned_heads)
    return originals, frames, renamed, aligned_heads, prepared, all_in_frame


def _screen_premise_bucket_targets(
    bucket_id,
    tag_chunk,
    *,
    bank,
    lexical,
    structural,
    targets,
    originals,
    frames,
    renamed,
    aligned_heads,
    prepared,
    all_in_frame,
    screener,
    local_counts,
):
    target_tags = [
        tag for tag in tag_chunk if targets is None or originals[tag] in targets
    ]
    if not target_tags:
        return []
    reverse = {}
    cached_target_tag = None
    cached_a = None
    cached_a_frame = None
    cached_lex_inv = None
    cached_str_inv = None
    cached_a_in_frame = False

    def accept_pair(target, support):
        nonlocal cached_target_tag, cached_a, cached_a_frame
        nonlocal cached_lex_inv, cached_str_inv, cached_a_in_frame
        if target.name != cached_target_tag:
            cached_target_tag = target.name
            cached_a = originals[target.name]
            cached_a_frame = frames[target.name]
            cached_lex = lexical[cached_a]
            cached_str = structural[cached_a]
            cached_lex_inv = {
                rp: cached_lex[old]
                for old, rp in cached_a_frame.items()
                if old in cached_lex
            }
            cached_str_inv = {
                rp: cached_str[old]
                for old, rp in cached_a_frame.items()
                if old in cached_str
            }
            cached_a_in_frame = all_in_frame[target.name]
        b = originals[support.name]
        if cached_a == b:
            return False
        b_frame = frames[support.name]
        if _is_identity_frames(cached_a_frame, b_frame):
            return False
        b_lex = lexical[b]
        if all(
            p in b_lex and rp in cached_lex_inv and b_lex[p] == cached_lex_inv[rp]
            for p, rp in b_frame.items()
        ):
            return False
        b_str = structural[b]
        if all(
            p in b_str and rp in cached_str_inv and b_str[p] == cached_str_inv[rp]
            for p, rp in b_frame.items()
        ):
            return False
        local_counts["candidates"] += 1
        if cached_a_in_frame and all_in_frame[support.name]:
            return screener.check_frame_only(cached_a, cached_a_frame, target, support)
        inverse = reverse.get(target.name)
        if inverse is None:
            inverse = {point: old for old, point in cached_a_frame.items()}
            reverse[target.name] = inverse
        mapping = {
            point: inverse[renamed_point] for point, renamed_point in b_frame.items()
        }
        return screener.check_target_support(
            bank[cached_a], rename_rule(bank[b], mapping)
        )

    emitted = []
    seq_idx = 0
    for target, support, additional, _ in _iter_entailed_guard_matches(
        aligned_heads,
        prepared,
        (renamed[tag] for tag in target_tags),
        pair_filter=accept_pair,
    ):
        a, b = originals[target.name], originals[support.name]
        a_frame = frames[target.name]
        inverse = reverse.get(target.name)
        if inverse is None:
            inverse = {point: old for old, point in a_frame.items()}
            reverse[target.name] = inverse
        mapping = {
            point: inverse[renamed_point]
            for point, renamed_point in frames[support.name].items()
        }
        added_orig = tuple(rename_fact(guard, inverse) for guard in additional)
        emitted.append(
            (
                bucket_id,
                (int(target.name), seq_idx),
                a,
                b,
                tuple(sorted(mapping.items())),
                added_orig,
                False,
            )
        )
        seq_idx += 1
    return emitted


def _screen_premise_bucket_batch(bucket_items, *, state=None):
    (
        bank,
        coordinates,
        lexical,
        structural,
        targets,
        non_singleton,
        _,
    ) = _COVERAGE_SCREEN_STATE if state is None else state
    local_counts = Counter()
    screener = _FrameScreener(bank, coordinates, local_counts)
    emitted = []
    prepared_cache = {}
    for item in bucket_items:
        if isinstance(item, tuple):
            bucket_id, start, stop = item
        else:
            bucket_id, start, stop = item, None, None
        prep = prepared_cache.get(bucket_id)
        if prep is None:
            prep = _prepare_premise_bucket(bank, non_singleton[bucket_id])
            if start is not None:
                prepared_cache[bucket_id] = prep
        (
            originals,
            frames,
            renamed,
            aligned_heads,
            prepared,
            all_in_frame,
        ) = prep
        all_tags = list(renamed)
        tag_chunk = all_tags if start is None else all_tags[start:stop]
        emitted.extend(
            _screen_premise_bucket_targets(
                bucket_id,
                tag_chunk,
                bank=bank,
                lexical=lexical,
                structural=structural,
                targets=targets,
                originals=originals,
                frames=frames,
                renamed=renamed,
                aligned_heads=aligned_heads,
                prepared=prepared,
                all_in_frame=all_in_frame,
                screener=screener,
                local_counts=local_counts,
            )
        )
    return emitted, local_counts


def _screen_directional_chunk(pair_chunk, *, state=None):
    bank, coordinates, _ = _COVERAGE_SCREEN_STATE if state is None else state
    local_counts = Counter()
    screener = _FrameScreener(bank, coordinates, local_counts)
    emitted = []
    for target_name, support_name, normalize_diff in pair_chunk:
        local_counts["candidates"] += 1
        target = bank[target_name]
        support = bank[support_name]
        if not screener.check_target_support(target, support):
            continue
        emitted.append((target_name, support_name, (), (), normalize_diff))
    return emitted, local_counts


def _screen_aligned_head_chunk(tag_chunk, *, state=None):
    (
        bank,
        coordinates,
        originals,
        frames,
        renamed,
        aligned_heads,
        prepared,
        include_identity,
        support_tags,
        support_names,
        resolve_tasks,
        _,
    ) = _COVERAGE_SCREEN_STATE if state is None else state
    local_counts = Counter()
    screener = _FrameScreener(bank, coordinates, local_counts)
    emitted = []
    reverse = {}
    local_seen = set() if resolve_tasks else None
    if include_identity:

        def accept_pair(target, support):
            name = originals[target.name]
            support_name = originals[support.name]
            return (
                name != support_name
                and (support_names is None or support_name in support_names)
                and screener.check_frame(name, frames[target.name], target, support)
            )
    else:

        def accept_pair(target, support):
            name = originals[target.name]
            support_name = originals[support.name]
            return (
                name != support_name
                and (support_names is None or support_name in support_names)
                and not _is_identity_frames(frames[target.name], frames[support.name])
                and screener.check_frame(name, frames[target.name], target, support)
            )

    pairs = _iter_entailed_guard_matches(
        aligned_heads,
        prepared,
        (renamed[tag] for tag in tag_chunk),
        pair_filter=accept_pair,
        support_names=support_tags,
    )

    for target, support, additional, _ in pairs:
        a, b = originals[target.name], originals[support.name]
        inverse = reverse.get(target.name)
        if inverse is None:
            inverse = {point: old for old, point in frames[target.name].items()}
            reverse[target.name] = inverse
        mapping = {
            point: inverse[renamed_point]
            for point, renamed_point in frames[support.name].items()
        }
        identity = (
            all(point == other for point, other in mapping.items())
            if include_identity
            else False
        )
        a_frame = frames[target.name]
        b_frame = frames[support.name]
        all_in_frame = _all_fact_points_in_frame(
            bank[a], a_frame
        ) and _all_fact_points_in_frame(bank[b], b_frame)
        mapped_support = None
        if not all_in_frame:
            mapped_support = bank[b] if identity else rename_rule(bank[b], mapping)
            if not screener.check_target_support(bank[a], mapped_support):
                continue
        added_orig = tuple(rename_fact(guard, inverse) for guard in additional)
        mapping_items = () if identity else tuple(sorted(mapping.items()))
        if resolve_tasks:
            key = (a, b, mapping_items)
            if key in local_seen:
                local_counts["duplicate_mapping"] += 1
                continue
            local_seen.add(key)
            support_rule = (
                mapped_support
                if mapped_support is not None
                else (bank[b] if identity else rename_rule(bank[b], mapping))
            )
            proof_source = bank[a]._replace(guards=(*bank[a].guards, *added_orig))
            missing = unproved_premises(proof_source, support_rule)
            if _has_circular_obligation(bank[a], missing):
                local_counts["circular_obligation"] += 1
                continue
            if not all(domain_available(proof_source, fact) for fact in missing):
                emitted.append((key, None))
                continue
            emitted.append(
                (
                    key,
                    (
                        proof_source,
                        support_rule,
                        (missing, ()),
                        added_orig,
                        False,
                        {} if identity else mapping,
                    ),
                )
            )
        else:
            emitted.append((a, b, mapping_items, added_orig, False))
    return emitted, local_counts


def _screen_entailed_guard_chunk(name_chunk, *, state=None):
    bank, coordinates, heads, prepared, support_names, _ = (
        _COVERAGE_SCREEN_STATE if state is None else state
    )
    local_counts = Counter()
    screener = _FrameScreener(bank, coordinates, local_counts)

    def accept_pair(target, support):
        local_counts["candidates"] += 1
        return screener.check_target_support(target, support)

    emitted = [
        (target.name, support.name, (), additional, normalize_diff)
        for target, support, additional, normalize_diff in _iter_entailed_guard_matches(
            heads,
            prepared,
            (bank[name] for name in name_chunk),
            pair_filter=accept_pair,
            support_names=support_names,
        )
    ]
    return emitted, local_counts


def _make_task_collector(bank, counts, tasks, checked):
    def add_task(
        target_rule, support_rule, key_items, additional, normalize_diff, mapping
    ):
        key = (target_rule.name, support_rule.name, key_items)
        if key in checked:
            counts["duplicate_mapping"] += 1
            return
        checked.add(key)
        proof_source = target_rule._replace(guards=(*target_rule.guards, *additional))
        missing = unproved_premises(proof_source, support_rule)
        if _has_circular_obligation(target_rule, missing):
            counts["circular_obligation"] += 1
            return
        if not all(domain_available(proof_source, fact) for fact in missing):
            counts["missing_domain"] += 1
            return
        tasks.append(
            (
                proof_source,
                support_rule,
                (missing, ()),
                additional,
                normalize_diff,
                mapping,
            )
        )

    def finalize_emitted(emitted_rows):
        for (
            target_name,
            support_name,
            mapping_items,
            additional,
            normalize_diff,
        ) in emitted_rows:
            mapping = dict(mapping_items)
            support_rule = (
                bank[support_name]
                if not mapping
                else rename_rule(bank[support_name], mapping)
            )
            add_task(
                bank[target_name],
                support_rule,
                mapping_items,
                additional,
                normalize_diff,
                mapping,
            )

    return add_task, finalize_emitted


def _collect_candidate_pair_tasks(
    bank,
    coordinates,
    heads,
    counts,
    report_screening,
    add_task,
    *,
    candidate_pairs,
    support_names,
    targets,
):
    screener = _FrameScreener(
        bank, coordinates, counts, report_screening=report_screening
    )
    pairs = (
        (bank[target], bank[support], (), False, {})
        for first, second in candidate_pairs
        if first in bank and second in bank and first != second
        for target, support in ((first, second), (second, first))
        if (support_names is None or support in support_names)
        and heads[target] & heads[support]
        and entails_guards(bank[target], bank[support])
    )
    for target, support, additional, normalize_diff, mapping in pairs:
        if targets is not None and target.name not in targets:
            continue
        counts["candidates"] += 1
        report_screening()
        if not screener.check_target_support(target, support):
            continue
        add_task(
            target,
            support,
            tuple(sorted(mapping.items())),
            additional,
            normalize_diff,
            mapping,
        )


def _collect_directional_tasks(
    bank, coordinates, heads, workers, targets, counts, finalize_emitted
):
    raw_pairs = [
        (target.name, support.name, normalize_diff)
        for target, support, _, normalize_diff in _equivalent_guard_candidates(
            bank, heads, workers=workers
        )
        if targets is None or target.name in targets
    ]
    if not raw_pairs:
        return
    if workers <= 1 or len(raw_pairs) < _PARALLEL_MIN_TARGETS:
        emitted, local_counts = _screen_directional_chunk(
            raw_pairs, state=(bank, coordinates, workers)
        )
        counts += local_counts
    else:
        chunks = fork_chunks(raw_pairs, workers, max_chunk_size=512)
        emitted = []
        for chunk_emitted, local_counts in _run_fork_screen(
            _screen_directional_chunk, chunks, (bank, coordinates, workers)
        ):
            counts += local_counts
            emitted.extend(chunk_emitted)
    finalize_emitted(emitted)


def _collect_premise_anchor_tasks(
    bank, coordinates, heads, workers, targets, counts, finalize_emitted
):
    eligible_names = [
        name for name, rule in bank.items() if heads[name] and is_point_rule(rule)
    ]
    buckets = defaultdict(list)
    lexical, structural = {}, {}
    if eligible_names:
        build_state = (bank, workers)
        if workers <= 1 or len(eligible_names) < _PARALLEL_MIN_TARGETS:
            built_rows = _build_premise_anchor_chunk(eligible_names, state=build_state)
        else:
            chunks = fork_chunks(eligible_names, workers, max_chunk_size=1024)
            built_rows = [
                row
                for chunk_rows in _run_fork_screen(
                    _build_premise_anchor_chunk, chunks, build_state
                )
                for row in chunk_rows
            ]
        for name, lex_frame, struct_frame, premise_entries in built_rows:
            lexical[name] = lex_frame
            structural[name] = struct_frame
            for key, frame in premise_entries:
                buckets[key].append((name, frame))
    non_singleton = [
        bucket
        for _, bucket in sorted(buckets.items())
        if len({name for name, _ in bucket}) >= 2
    ]
    if not non_singleton:
        return
    state = (
        bank,
        coordinates,
        lexical,
        structural,
        targets,
        non_singleton,
        workers,
    )
    if workers <= 1 or len(non_singleton) < _PARALLEL_MIN_BUCKETS:
        emitted, local_counts = _screen_premise_bucket_batch(
            list(range(len(non_singleton))), state=state
        )
        counts += local_counts
    else:
        # Shard large buckets (> 512 entries) across workers so no single huge O(B^2)
        # bucket stalls the cluster as a single-core straggler.
        weighted_work = []
        shard_size = 256
        for bucket_id, bucket in enumerate(non_singleton):
            n = len(bucket)
            if n > 512:
                for start in range(0, n, shard_size):
                    stop = min(n, start + shard_size)
                    weighted_work.append((n * (stop - start), (bucket_id, start, stop)))
            else:
                weighted_work.append((n * n, bucket_id))
        num_batches = min(len(weighted_work), max(workers * 8, 64))
        batches = [[] for _ in range(num_batches)]
        heap = [(0, idx) for idx in range(num_batches)]
        weighted_work.sort(key=lambda item: item[0], reverse=True)
        for weight, item in weighted_work:
            load, batch_idx = heappop(heap)
            batches[batch_idx].append(item)
            heappush(heap, (load + weight, batch_idx))
        emitted = []
        for batch_emitted, local_counts in _run_fork_screen(
            _screen_premise_bucket_batch, batches, state, ordered=False
        ):
            counts += local_counts
            emitted.extend(batch_emitted)
    emitted.sort(key=lambda row: (row[0], row[1]))
    finalize_emitted(row[2:] for row in emitted)


def _collect_aligned_head_tasks(
    bank,
    coordinates,
    heads,
    workers,
    targets,
    support_names,
    structural_frame,
    also_align_structurally,
    include_identity,
    counts,
    tasks,
    checked,
    finalize_emitted,
):
    eligible_names = [
        name for name, rule in bank.items() if heads[name] and is_point_rule(rule)
    ]
    frame_modes = [structural_frame]
    if also_align_structurally and not structural_frame:
        frame_modes.append(True)
    resolve_tasks = len(frame_modes) == 1
    for is_structural in frame_modes:
        originals = {}
        frames = {}
        renamed = {}
        aligned_heads = {}
        if eligible_names:
            build_state = (bank, is_structural, workers)
            if workers <= 1 or len(eligible_names) < _PARALLEL_MIN_TARGETS:
                built_rows = _build_aligned_head_chunk(
                    eligible_names, state=build_state
                )
            else:
                chunks = fork_chunks(eligible_names, workers, max_chunk_size=1024)
                built_rows = [
                    row
                    for chunk_rows in _run_fork_screen(
                        _build_aligned_head_chunk, chunks, build_state
                    )
                    for row in chunk_rows
                ]
            for name, frame, renamed_rule, head_set in built_rows:
                tag = str(len(originals))
                originals[tag] = name
                frames[tag] = frame
                renamed[tag] = renamed_rule._replace(name=tag)
                aligned_heads[tag] = head_set
        support_tags = (
            None
            if support_names is None
            else {tag for tag, name in originals.items() if name in support_names}
        )
        prepared = _prepare_entailed_guard_index(
            renamed, aligned_heads, support_names=support_tags
        )
        target_tags = [
            tag for tag, orig in originals.items() if targets is None or orig in targets
        ]
        if not target_tags:
            continue
        state = (
            bank,
            coordinates,
            originals,
            frames,
            renamed,
            aligned_heads,
            prepared,
            include_identity,
            support_tags,
            support_names,
            resolve_tasks,
            workers,
        )
        if workers <= 1 or len(target_tags) < _PARALLEL_MIN_TARGETS:
            emitted, local_counts = _screen_aligned_head_chunk(target_tags, state=state)
            counts += local_counts
        else:
            chunks = fork_chunks(target_tags, workers, max_chunk_size=256)
            emitted = []
            for chunk_emitted, local_counts in _run_fork_screen(
                _screen_aligned_head_chunk, chunks, state
            ):
                counts += local_counts
                emitted.extend(chunk_emitted)
        if resolve_tasks:
            for key, task in emitted:
                if key in checked:
                    counts["duplicate_mapping"] += 1
                    continue
                checked.add(key)
                if task is None:
                    counts["missing_domain"] += 1
                    continue
                tasks.append(task)
        else:
            finalize_emitted(emitted)


def _collect_entailed_guard_tasks(
    bank, coordinates, heads, workers, targets, support_names, counts, finalize_emitted
):
    prepared = _prepare_entailed_guard_index(bank, heads, support_names=support_names)
    target_names = [
        rule.name for rule in bank.values() if targets is None or rule.name in targets
    ]
    if not target_names:
        return
    state = (bank, coordinates, heads, prepared, support_names, workers)
    if workers <= 1 or len(target_names) < _PARALLEL_MIN_TARGETS:
        emitted, local_counts = _screen_entailed_guard_chunk(target_names, state=state)
        counts += local_counts
    else:
        chunks = fork_chunks(target_names, workers, max_chunk_size=256)
        emitted = []
        for chunk_emitted, local_counts in _run_fork_screen(
            _screen_entailed_guard_chunk, chunks, state
        ):
            counts += local_counts
            emitted.extend(chunk_emitted)
    finalize_emitted(emitted)


def _run_coverage_proof_tasks(
    bank, stage, tasks, workers, counts, candidate_pairs, defer_commit, proof_started
):
    pinned_heads = defaultdict(set)

    def _iter_results():
        if is_ray_enabled() and workers > 1 and len(tasks) > 1:
            chunk_size = max(4, min(16, len(tasks) // max(workers * 4, 1) or 1))
            batch_iter = (
                (tasks[i : i + chunk_size], [t[:3] for t in tasks[i : i + chunk_size]])
                for i in range(0, len(tasks), chunk_size)
            )
            for sub_tasks, sub_results in ray_timed_batches(
                prove_pair,
                batch_iter,
                10,
                workers=workers,
                limit=256,
                ordered=True,
            ):
                yield from zip(sub_tasks, sub_results, strict=True)
            return
        with (
            closing(Workers(2048)) as children,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending = iter(tasks)

            def submit(task):
                return task, pool.submit(children.call, prove_pair, task[:3], 10)

            active = deque(map(submit, islice(pending, workers * 4)))
            while active:
                task, future = active.popleft()
                following = next(pending, None)
                if following is not None:
                    active.append(submit(following))
                yield task, future.result()

    with (stage / "edits.jsonl").open("x") as audit:
        for task, result in _iter_results():
            target, support, obligations, additional, normalize_diff, mapping = task
            counts["checked_proofs"] += 1
            if counts["checked_proofs"] % 512 == 0:
                elapsed = monotonic() - proof_started
                rate = counts["checked_proofs"] / elapsed
                print(
                    json.dumps(
                        {
                            "checked": counts["checked_proofs"],
                            "proof_candidates": len(tasks),
                            "pairs_per_second": rate,
                            "estimated_remaining": (
                                len(tasks) - counts["checked_proofs"]
                            )
                            / rate,
                        }
                    ),
                    flush=True,
                )
            if result["status"] != "ok":
                counts[result["status"]] += 1
                continue
            status, evidence = result["output"]
            counts[status] += 1
            if (
                status != "certified"
                or target.name not in bank
                or support.name not in bank
            ):
                continue
            original = bank[target.name]
            record = {}
            if candidate_pairs is not None:
                support_heads = {
                    canonical(head) for head in bank[support.name].conclusions
                }
                covered = {
                    canonical(head)
                    for head in original.conclusions
                    if canonical(head) in support_heads
                } - pinned_heads[target.name]
                if not covered:
                    continue
                record["covered_heads"] = sorted(covered)
                if not defer_commit:
                    pinned_heads[support.name].update(covered)
                    retained = tuple(
                        head
                        for head in original.conclusions
                        if canonical(head) not in covered
                    )
                    counts["removed_heads"] += len(covered)
                    if retained:
                        bank[target.name] = original._replace(conclusions=retained)
                    else:
                        del bank[target.name]
                        counts["removed"] += 1
                else:
                    counts["proofs_recorded"] += 1
            elif defer_commit:
                counts["proofs_recorded"] += 1
            else:
                del bank[target.name]
                counts["removed"] += 1
            audit.write(
                json.dumps(
                    {
                        "target": original.pipe(),
                        "support": bank[support.name].pipe(),
                        "point_mapping": mapping,
                        "normalize_diff": normalize_diff,
                        "additional_guards": additional,
                        "obligations": obligations[0],
                        "evidence": evidence,
                        **record,
                    }
                )
                + "\n"
            )


def cover_certified_antecedents(
    bank,
    coordinates,
    stage,
    workers,
    *,
    entailed_guards,
    align_heads=False,
    structural_frame=False,
    premise_anchors=False,
    targets=None,
    defer_commit=False,
    include_identity=False,
    also_align_structurally=False,
    support_names=None,
    candidate_pairs=None,
):
    """Use a surviving rule to cover a target, or shared heads of supplied pairs."""
    started = monotonic()
    counts = Counter()
    heads = {
        rule.name: {canonical(head) for head in rule.conclusions}
        for rule in bank.values()
    }
    tasks = []
    checked = set()

    def report_screening():
        if counts["candidates"] % 32768 == 0:
            print(
                json.dumps(
                    {
                        "stage": "screening",
                        "candidates": counts["candidates"],
                        "proof_candidates": len(tasks),
                        "pairs_per_second": counts["candidates"]
                        / (monotonic() - started),
                    }
                ),
                flush=True,
            )

    add_task, finalize_emitted = _make_task_collector(bank, counts, tasks, checked)
    if candidate_pairs is not None:
        _collect_candidate_pair_tasks(
            bank,
            coordinates,
            heads,
            counts,
            report_screening,
            add_task,
            candidate_pairs=candidate_pairs,
            support_names=support_names,
            targets=targets,
        )
    elif not entailed_guards and not align_heads and not premise_anchors:
        _collect_directional_tasks(
            bank, coordinates, heads, workers, targets, counts, finalize_emitted
        )
    elif premise_anchors:
        _collect_premise_anchor_tasks(
            bank, coordinates, heads, workers, targets, counts, finalize_emitted
        )
    elif align_heads:
        _collect_aligned_head_tasks(
            bank,
            coordinates,
            heads,
            workers,
            targets,
            support_names,
            structural_frame,
            also_align_structurally,
            include_identity,
            counts,
            tasks,
            checked,
            finalize_emitted,
        )
    else:
        _collect_entailed_guard_tasks(
            bank,
            coordinates,
            heads,
            workers,
            targets,
            support_names,
            counts,
            finalize_emitted,
        )

    tasks.sort(
        key=lambda task: (
            -len(task[0].premises),
            len(task[1].premises),
            -_algebraic_premise_count(task[0]),
            _algebraic_premise_count(task[1]),
            -len(task[0].guards),
            len(task[1].guards),
            task[0].name,
            task[1].name,
        )
    )
    configure_runtime(*COMPRESSION_PRELOAD)
    stage.mkdir()
    proof_started = monotonic()
    print(
        json.dumps(
            {
                "stage": "proof",
                "candidates": counts["candidates"],
                "proof_candidates": len(tasks),
                "screening_seconds": proof_started - started,
            }
        ),
        flush=True,
    )
    _run_coverage_proof_tasks(
        bank,
        stage,
        tasks,
        workers,
        counts,
        candidate_pairs,
        defer_commit,
        proof_started,
    )
    write_bank(
        stage,
        bank,
        {
            "counts": dict(counts),
            "include_identity": include_identity,
            "also_align_structurally": also_align_structurally,
            "output_rules": len(bank),
            "premises": sum(len(rule.premises) for rule in bank.values()),
            "guards": sum(len(rule.guards) for rule in bank.values()),
            "seconds": monotonic() - started,
        },
    )


_POINT_ROLES = (
    (0, "ncoll"),
    (0, "angle_defined"),
    (0, "npara"),
    (0, "sameclock"),
    (1, "midp"),
    (1, "cyclic"),
    (1, "coll"),
    (1, "perp"),
    (1, "cong"),
    (1, "eqangle"),
    (1, "eqratio"),
    (0, "diff"),
)


def candidate_key(rule, *, normalize_diff=False):
    if normalize_diff:
        other = tuple(g for g in rule.guards if parse_predicate(g)[0] != "diff")
        domain = conclusion_domain(rule._replace(guards=other))
        guards = []
        for guard in rule.guards:
            kind, points = parse_predicate(guard)
            if kind != "diff" or tuple(sorted(points)) not in domain:
                guards.append(guard)
        rule = rule._replace(guards=tuple(guards))
    return (
        frozenset(map(guard_key, rule.guards)),
        frozenset(
            point for fact in rule.premises for point in parse_predicate(fact)[1]
        ),
        frozenset(
            canonical(fact)
            for fact in rule.premises
            if parse_predicate(fact)[0] not in LINEAR_CONCLUSIONS
        ),
    )


def explicit_domain_available(rule, goal):
    kind, args = parse_predicate(goal)
    if kind not in LINEAR_CONCLUSIONS:
        return False
    domain = conclusion_domain(rule)
    triangles = {frozenset(points) for points in triangle_guards(rule)}
    for requirement in domain_guards(goal):
        predicate, points = parse_predicate(requirement)
        if predicate == "diff" and (
            points[0] == points[1] or tuple(sorted(points)) not in domain
        ):
            return False
        if predicate == "ncoll" and frozenset(points) not in triangles:
            return False
    if kind != "eqangle":
        return True
    guard = "angle_defined " + " ".join(args)
    known = tuple(g for g in rule.guards if parse_predicate(g)[0] == "angle_defined")
    known += tuple(
        "angle_defined " + " ".join(points)
        for predicate, points in map(parse_predicate, rule.premises)
        if predicate == "eqangle"
    )
    if any(guard_key(fact) == guard_key(guard) for fact in known):
        return True
    extended = rule._replace(guards=(*rule.guards, *known, guard))
    aliases, _ = angle_guard_aliases(extended)
    key = aliases.get(guard)
    if key is not None:
        directions = set(key)
        if any(fact in aliases and set(aliases[fact]) <= directions for fact in known):
            return True
    return guard in implied_angle_guards(rule._replace(guards=(*rule.guards, guard)))


@lru_cache(maxsize=65536)
def domain_evidence(rule, goal):
    if explicit_domain_available(rule, goal):
        return ()
    kind, args = parse_predicate(goal)
    if kind not in LINEAR_CONCLUSIONS:
        return None
    inferred = geometric_domain(rule)
    domain = conclusion_domain(inferred)
    required = tuple(domain_guards(goal))
    extra = []
    for guard in required:
        predicate, points = parse_predicate(guard)
        if predicate != "diff":
            continue
        pair = tuple(sorted(points))
        if pair[0] == pair[1]:
            return None
        if pair not in domain:
            if not distinct_by_collision(inferred, pair):
                return None
            extra.append(guard)
    if extra:
        inferred = inferred._replace(guards=(*inferred.guards, *extra))
    if explicit_domain_available(inferred, goal):
        return required
    if kind == "eqangle" and len(args) == 8:
        for a, b in combinations(sorted(set(angle_guard_slopes(args))), 2):
            perpendicular = "perp " + " ".join((*a, *b))
            if check_linear_conclusion(inferred._replace(conclusions=(perpendicular,))):
                return required
        if direction_guard_by_contradiction(
            inferred, "angle_defined " + " ".join(args)
        ):
            return required
    if kind == "cyclic" and all(
        direction_guard_by_contradiction(inferred, guard)
        for guard in required
        if guard.startswith("ncoll ")
    ):
        return required
    return None


def domain_available(rule, goal):
    return domain_evidence(rule, goal) is not None


def unproved_premises(source, target):
    known = {canonical(fact) for fact in source.premises}

    def proved(fact):
        return canonical(fact) in known or check_linear_conclusion(
            source._replace(conclusions=(fact,))
        )

    def implied(fact):
        if proved(fact):
            return True
        kind, points = parse_predicate(fact)
        if kind != "midp" or len(points) != 3 or len(set(points)) != 3:
            return False
        midpoint, left, right = points
        required = {tuple(sorted(pair)) for pair in combinations(points, 2)}
        return required <= conclusion_domain(source) and all(
            map(
                proved,
                (
                    f"coll {midpoint} {left} {right}",
                    f"cong {midpoint} {left} {midpoint} {right}",
                ),
            )
        )

    return tuple(fact for fact in target.premises if not implied(fact))


def basis_signature(basis):
    return tuple(
        (
            pivot,
            tuple(
                sorted(
                    basis.reduce(
                        {key: value for key, value in row.items() if key != pivot}
                    ).items()
                )
            ),
        )
        for pivot, row in sorted(basis.rows.items())
    )


def rowspace_key(
    rule, *, projection=None, triangle_sides=False, midpoint_lengths=False
):
    """Group candidates by length and direction equations over the named points.

    Rational reduction of direction rows is only an index. The proof
    checker still treats angles modulo pi and checks the required domains.
    """
    lengths, directions = LinearBasis(), LinearBasis()
    points = set()
    for kind, args in map(parse_predicate, rule.premises):
        points.update(args)
        if (
            midpoint_lengths
            and projection in (None, "length")
            and kind == "midp"
            and len(set(args)) == len(args) == 3
        ):
            for row in midpoint_length_rows(*args):
                lengths.add(row)
        for predicate, operands in ((kind, args), *build_geometry_basis(kind, args)):
            equation = segment_equation(predicate, operands)
            if equation is not None:
                if predicate in LENGTH:
                    if projection in (None, "length"):
                        lengths.add(equation[1])
                elif projection in (None, "direction"):
                    directions.add(equation[1])
    if triangle_sides and projection in (None, "length"):
        for fact in triangle_ratio_premises(rule):
            _, row = segment_equation(*parse_predicate(fact))
            lengths.add(row)

    return frozenset(points), basis_signature(lengths), basis_signature(directions)


@lru_cache(maxsize=32768)
def available_guard_keys(rule):
    return frozenset(map(guard_key, (*rule.guards, *entailed_guards(rule))))


@lru_cache(maxsize=32768)
def distinct_domain(rule):
    return conclusion_domain(geometric_domain(rule))


def entails_guards(source, target):
    if not target.guards:
        return True
    available = available_guard_keys(source)
    missing = [
        (guard, *parse_predicate(guard))
        for guard in target.guards
        if guard_key(guard) not in available
    ]
    # DDAR checks angles using absolute tolerances relative to the first
    # segment. An unrecognized angle guard cannot be recovered by algebra.
    if any(kind == "angle_defined" for _, kind, _ in missing):
        return False
    for guard, kind, points in missing:
        if kind == "diff":
            pair = tuple(sorted(points))
            if pair[0] != pair[1] and (
                pair in distinct_domain(source) or distinct_by_collision(source, pair)
            ):
                continue
        if (
            kind in {"npara", "nperp"}
            and len(points) == 4
            and slope_guard_entailed(
                source.premises,
                source.guards,
                kind,
                points,
                domain=distinct_domain(source),
            )
        ):
            continue
        if not direction_guard_by_contradiction(source, guard):
            return False
    return True


def prove_rowspace_pair(task):
    first, second = task
    if not (entails_guards(first, second) and entails_guards(second, first)):
        return "unproved_guards", [], ()
    obligations = (
        unproved_premises(first, second),
        unproved_premises(second, first),
    )
    status, evidence = prove_pair((first, second, obligations))
    return status, evidence, obligations


def prove_pair(task):
    from ..algebra.search import prove

    first, second, obligations = task
    jobs = []
    for source, goals in zip((first, second), obligations, strict=True):
        guards = tuple(
            guard
            for guard in with_entailed_distance_guards(source).guards
            if parse_predicate(guard)[0] not in {"sameclock", "sameside"}
        )
        orientation_guards = tuple(
            guard
            for guard in source.guards
            if parse_predicate(guard)[0] in {"sameclock", "sameside"}
        )
        available = available_guard_keys(source) if orientation_guards else frozenset()
        premises = ", ".join(source.premises)
        for fact in goals:
            domains = domain_evidence(source, fact)
            if domains is None:
                return "missing_domain", []
            conditions = tuple(dict.fromkeys((*guards, *domains)))
            jobs.append(
                (
                    source.name,
                    fact,
                    premises,
                    conditions,
                    domains,
                    orientation_guards,
                    available,
                )
            )
    evidence = []
    for (
        name,
        fact,
        premises,
        conditions,
        domains,
        orientation_guards,
        available,
    ) in jobs:
        try:
            status, added, backend = prove(
                f"{premises} => {fact}",
                conditions,
                lambda o=orientation_guards: o,
                seconds=0.10,
                timings={},
            )
        except (KeyError, ValueError, NotImplementedError):
            return "unsupported", []
        if status != "certified" or (
            added and not all(guard_key(g) in available for g in added)
        ):
            return "unproved" if added else status, []
        evidence.append((name, fact, backend, domains))
    return "certified", evidence


@lru_cache(maxsize=65536)
def point_pattern(points):
    ids = {}
    return tuple(ids.setdefault(point, len(ids)) for point in points)


def head_frame(rule, *, structural=False):
    points = {point for fact in rule.premises for point in parse_predicate(fact)[1]}
    roles = {}
    if structural:
        counts = defaultdict(Counter)
        for field, facts in enumerate((rule.guards, rule.premises)):
            for fact in facts:
                kind, args = parse_predicate(fact)
                for point in set(args):
                    counts[point][field, kind] += 1
        roles = {
            point: tuple(-counts[point][role] for role in _POINT_ROLES)
            for point in points
        }

    def frame_key(args):
        return point_pattern(args), tuple(roles.get(point, ()) for point in args), args

    frames = []
    for head in rule.conclusions:
        kind, _ = parse_predicate(head)
        frames.append((kind, *min(map(frame_key, orbit(head)))))
    *_, first = min(frames)
    order = dict.fromkeys(
        (*first, *sorted(points, key=lambda point: (roles.get(point, ()), point)))
    )
    return {point: f"p{index}" for index, point in enumerate(order)}
