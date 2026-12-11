"""Strict Tier-2 runtime matcher and isolated single-point branch runner."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from typing import Iterable

from ...api import DDAR
from ..compression.matching import (
    build_match_options,
    extract_literals,
    find_match,
    is_point,
)
from ..compression.model import Rule
from ..rules import parse_predicate
from .geometry import PointCoord, expand_aux_premises, solve_aux_coordinates
from .miner import AuxRule


def _dist(a: PointCoord, b: PointCoord) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


_KIND_BITS: dict[str, int] = {}


def _kind_bit(kind: str) -> int:
    bit = _KIND_BITS.get(kind)
    if bit is None:
        bit = 1 << len(_KIND_BITS)
        _KIND_BITS[kind] = bit
    return bit


@lru_cache(maxsize=32768)
def _compiled_aux_rule(aux_rule: AuxRule):
    src_lits = tuple(
        extract_literals(Rule(aux_rule.rule_id, aux_rule.premises, (), ()))
    )
    prems_parsed = tuple(parse_predicate(p) for p in aux_rule.premises)
    cons_parsed = tuple(parse_predicate(c) for c in aux_rule.construct)
    kind_counts = Counter(p.split()[0] for p in aux_rule.premises)
    req_kinds = frozenset(kind_counts.keys())
    req_counts = tuple(kind_counts.items())
    req_mask = 0
    for k in req_kinds:
        req_mask |= _kind_bit(k)
    req_shapes = tuple((field, shape) for field, shape, _ in src_lits)
    cons_base_vars = tuple(
        dict.fromkeys(
            a for _, args in cons_parsed for a in args if a != aux_rule.aux_point
        )
    )
    n_base_pts = len(cons_base_vars)
    # Precompile specialized 1-premise direct scan or 2-premise hash-join plan.
    fast_join = None
    if len(src_lits) == 1:
        (f0, s0, l0) = src_lits[0]
        args0 = parse_predicate(l0)[1]
        if all(is_point(a) for a in args0):
            first_pos0: dict[str, int] = {}
            uniq0: list[tuple[int, str]] = []
            eq0: list[tuple[int, int]] = []
            for idx, a in enumerate(args0):
                if a not in first_pos0:
                    first_pos0[a] = idx
                    uniq0.append((idx, a))
                else:
                    eq0.append((first_pos0[a], idx))
            fast_join = ("single", (f0, s0), tuple(uniq0), tuple(eq0))
    elif len(src_lits) == 2:
        (f0, s0, l0), (f1, s1, l1) = src_lits
        args0 = parse_predicate(l0)[1]
        args1 = parse_predicate(l1)[1]
        if all(is_point(a) for a in args0) and all(is_point(a) for a in args1):
            first_pos0: dict[str, int] = {}
            uniq0: list[tuple[int, str]] = []
            eq0: list[tuple[int, int]] = []
            for idx, a in enumerate(args0):
                if a not in first_pos0:
                    first_pos0[a] = idx
                    uniq0.append((idx, a))
                else:
                    eq0.append((first_pos0[a], idx))
            first_pos1: dict[str, int] = {}
            eq1: list[tuple[int, int]] = []
            join_p0: list[int] = []
            join_p1: list[int] = []
            new1: list[tuple[int, str]] = []
            for idx, a in enumerate(args1):
                if a not in first_pos1:
                    first_pos1[a] = idx
                    if a in first_pos0:
                        join_p0.append(first_pos0[a])
                        join_p1.append(idx)
                    else:
                        new1.append((idx, a))
                else:
                    eq1.append((first_pos1[a], idx))
            fast_join = (
                (f0, s0),
                (f1, s1),
                tuple(uniq0),
                tuple(eq0),
                tuple(eq1),
                tuple(join_p0),
                tuple(join_p1),
                tuple(new1),
            )
    return (
        src_lits,
        prems_parsed,
        cons_parsed,
        req_kinds,
        req_mask,
        req_counts,
        req_shapes,
        n_base_pts,
        fast_join,
        cons_base_vars,
    )


def match_aux_rule(
    aux_rule: AuxRule,
    problem_premises: Iterable[str],
    coords: dict[str, PointCoord],
    *,
    tgt_opts=None,
    prob_kinds: frozenset[str] | None = None,
    max_hits: int = 8,
    dedup_tol: float = 1e-4,
    match_budget: int = 256,
    compiled=None,
    coord_cache: dict | None = None,
    prem_match_cache: dict | None = None,
    allow_coincident_novel: bool = False,
    existing_facts: frozenset[str] | None = None,
) -> list[
    tuple[
        PointCoord,
        list[tuple[str, tuple[str, ...]]],
        list[tuple[str, tuple[str, ...]]],
    ]
]:
    """Match a single AuxRule against problem_premises and return deduplicated candidate points."""
    (
        src_lits,
        prems_parsed,
        cons_parsed,
        req_kinds,
        _,
        _,
        req_shapes,
        _,
        fast_join,
        cons_base_vars,
    ) = compiled if compiled is not None else _compiled_aux_rule(aux_rule)
    if prob_kinds is not None and not req_kinds <= prob_kinds:
        return []
    if tgt_opts is None:
        tgt_rule = Rule("problem", tuple(problem_premises), (), ())
        tgt_opts = build_match_options(extract_literals(tgt_rule))
    for sk in req_shapes:
        if sk not in tgt_opts:
            return []

    seen_cons_bindings: set[tuple[str, ...]] = set()
    hits: list[
        tuple[
            PointCoord,
            list[tuple[str, tuple[str, ...]]],
            list[tuple[str, tuple[str, ...]]],
        ]
    ] = []
    aux_pt = aux_rule.aux_point

    def _accept(mapping: dict[str, str]) -> bool:
        ckey = tuple(mapping[v] for v in cons_base_vars)
        if ckey in seen_cons_bindings:
            return False
        seen_cons_bindings.add(ckey)
        inst_cons = [
            (
                kind,
                tuple(aux_pt if a == aux_pt else mapping[a] for a in args),
            )
            for kind, args in cons_parsed
        ]
        if coord_cache is not None:
            sol_key = (aux_pt, tuple(inst_cons))
            pts = coord_cache.get(sol_key)
            if pts is None:
                pts = solve_aux_coordinates(
                    aux_pt,
                    inst_cons,
                    coords,
                    dedup_tol=dedup_tol,
                    allow_coincident_novel=allow_coincident_novel,
                    existing_facts=existing_facts,
                )
                coord_cache[sol_key] = pts
        else:
            pts = solve_aux_coordinates(
                aux_pt,
                inst_cons,
                coords,
                dedup_tol=dedup_tol,
                allow_coincident_novel=allow_coincident_novel,
                existing_facts=existing_facts,
            )
        if not pts:
            return False
        inst_prems = [
            (kind, tuple(mapping.get(a, a) for a in args))
            for kind, args in prems_parsed
        ]
        for pt in pts:
            if any(_dist(pt, prev_pt) < dedup_tol for prev_pt, _, _ in hits):
                continue
            hits.append((pt, inst_cons, inst_prems))
            if len(hits) >= max_hits:
                return True
        return False

    if prem_match_cache is not None:
        cached = prem_match_cache.get(aux_rule.premises)
        if cached is not None:
            for mapping in cached:
                if _accept(mapping):
                    return hits
            return hits

    if prem_match_cache is not None:
        # Collect all valid premise mappings up to match_budget once per unique premise tuple
        # so sibling rules sharing identical premises reuse them in O(1) without re-matching.
        collected: list[dict[str, str]] = []

        def _collect(mapping: dict[str, str]) -> bool:
            collected.append(mapping)
            return False

        _sink = _collect
    else:
        _sink = _accept

    def _finish() -> list[
        tuple[
            PointCoord,
            list[tuple[str, tuple[str, ...]]],
            list[tuple[str, tuple[str, ...]]],
        ]
    ]:
        if prem_match_cache is not None:
            prem_match_cache[aux_rule.premises] = collected
            for mapping in collected:
                if _accept(mapping):
                    return hits
        return hits

    if fast_join is not None and fast_join[0] == "single":
        _, sk0, uniq0, eq0 = fast_join
        n_uniq0 = len(uniq0)
        rem = match_budget
        for t0 in tgt_opts[sk0]:
            if rem <= 0:
                return _finish()
            rem -= 1
            if eq0 and any(t0[a] != t0[b] for a, b in eq0):
                continue
            vals0 = [t0[p] for p, _ in uniq0]
            if len(set(vals0)) != n_uniq0:
                continue
            mapping = {var: val for (_, var), val in zip(uniq0, vals0)}
            if _sink(mapping):
                return hits
        return _finish()

    if fast_join is not None:
        sk0, sk1, uniq0, eq0, eq1, join_p0, join_p1, new1 = fast_join
        n_uniq0 = len(uniq0)
        n_new1 = len(new1)
        v0 = tgt_opts[sk0]
        v1 = tgt_opts[sk1]
        if join_p0:
            # Hash-join on shared variable positions (cached on tgt_opts.by_position).
            idx_cache = getattr(tgt_opts, "by_position", None)
            cache_key = ("_aux_join", sk1, join_p1, eq1)
            bucket_map = idx_cache.get(cache_key) if idx_cache is not None else None
            if bucket_map is None:
                bucket_map = {}
                if len(join_p1) == 1:
                    jp1 = join_p1[0]
                    for t1 in v1:
                        if eq1 and any(t1[a] != t1[b] for a, b in eq1):
                            continue
                        bucket_map.setdefault(t1[jp1], []).append(t1)
                elif len(join_p1) == 2:
                    jp1a, jp1b = join_p1
                    for t1 in v1:
                        if eq1 and any(t1[a] != t1[b] for a, b in eq1):
                            continue
                        bucket_map.setdefault((t1[jp1a], t1[jp1b]), []).append(t1)
                else:
                    for t1 in v1:
                        if eq1 and any(t1[a] != t1[b] for a, b in eq1):
                            continue
                        k = tuple(t1[p] for p in join_p1)
                        bucket_map.setdefault(k, []).append(t1)
                if idx_cache is not None:
                    idx_cache[cache_key] = bucket_map
            rem = match_budget
            if len(join_p0) == 1:
                jp0 = join_p0[0]
                for t0 in v0:
                    if eq0 and any(t0[a] != t0[b] for a, b in eq0):
                        continue
                    matches1 = bucket_map.get(t0[jp0])
                    if not matches1:
                        continue
                    used0 = {t0[p] for p, _ in uniq0}
                    if len(used0) != n_uniq0:
                        continue
                    for t1 in matches1:
                        if rem <= 0:
                            return _finish()
                        rem -= 1
                        if n_new1:
                            vals1 = [t1[p] for p, _ in new1]
                            if len(set(vals1)) != n_new1 or any(
                                v in used0 for v in vals1
                            ):
                                continue
                        mapping = {var: t0[p] for p, var in uniq0}
                        for p, var in new1:
                            mapping[var] = t1[p]
                        if _sink(mapping):
                            return hits
            elif len(join_p0) == 2:
                jp0a, jp0b = join_p0
                for t0 in v0:
                    if eq0 and any(t0[a] != t0[b] for a, b in eq0):
                        continue
                    matches1 = bucket_map.get((t0[jp0a], t0[jp0b]))
                    if not matches1:
                        continue
                    used0 = {t0[p] for p, _ in uniq0}
                    if len(used0) != n_uniq0:
                        continue
                    for t1 in matches1:
                        if rem <= 0:
                            return _finish()
                        rem -= 1
                        if n_new1:
                            vals1 = [t1[p] for p, _ in new1]
                            if len(set(vals1)) != n_new1 or any(
                                v in used0 for v in vals1
                            ):
                                continue
                        mapping = {var: t0[p] for p, var in uniq0}
                        for p, var in new1:
                            mapping[var] = t1[p]
                        if _sink(mapping):
                            return hits
            else:
                for t0 in v0:
                    if eq0 and any(t0[a] != t0[b] for a, b in eq0):
                        continue
                    matches1 = bucket_map.get(tuple(t0[p] for p in join_p0))
                    if not matches1:
                        continue
                    used0 = {t0[p] for p, _ in uniq0}
                    if len(used0) != n_uniq0:
                        continue
                    for t1 in matches1:
                        if rem <= 0:
                            return _finish()
                        rem -= 1
                        if n_new1:
                            vals1 = [t1[p] for p, _ in new1]
                            if len(set(vals1)) != n_new1 or any(
                                v in used0 for v in vals1
                            ):
                                continue
                        mapping = {var: t0[p] for p, var in uniq0}
                        for p, var in new1:
                            mapping[var] = t1[p]
                        if _sink(mapping):
                            return hits
            return _finish()
        # Disconnected 2-premise fallback
        rem = match_budget
        for t0 in v0:
            if eq0 and any(t0[a] != t0[b] for a, b in eq0):
                continue
            used0 = {t0[p] for p, _ in uniq0}
            if len(used0) != n_uniq0:
                continue
            for t1 in v1:
                if rem <= 0:
                    return _finish()
                rem -= 1
                if eq1 and any(t1[a] != t1[b] for a, b in eq1):
                    continue
                if n_new1:
                    vals1 = [t1[p] for p, _ in new1]
                    if len(set(vals1)) != n_new1 or any(v in used0 for v in vals1):
                        continue
                mapping = {var: t0[p] for p, var in uniq0}
                for p, var in new1:
                    mapping[var] = t1[p]
                if _sink(mapping):
                    return hits
        return _finish()

    find_match(
        src_lits, tgt_opts, remaining=match_budget, accept=_sink, charge_skipped=False
    )
    return _finish()


def match_multi_point_aux_rule(
    aux_rule: AuxRule,
    problem_premises: Iterable[str],
    coords: dict[str, PointCoord],
    *,
    tgt_opts=None,
    prob_kinds: frozenset[str] | None = None,
    max_hits: int = 8,
    dedup_tol: float = 1e-4,
    match_budget: int = 64,
    prem_match_cache: dict | None = None,
) -> list[
    tuple[
        list[PointCoord],
        list[list[tuple[str, tuple[str, ...]]]],
        list[tuple[str, tuple[str, ...]]],
    ]
]:
    """Match a k-point (k >= 2) Tier-2 AuxRule and solve (x0, ..., x_{k-1}) sequentially."""
    if not aux_rule.extra_aux:
        return []
    cache = prem_match_cache if prem_match_cache is not None else {}
    if aux_rule.premises not in cache:
        match_aux_rule(
            aux_rule,
            problem_premises,
            coords,
            tgt_opts=tgt_opts,
            prob_kinds=prob_kinds,
            max_hits=1,
            dedup_tol=dedup_tol,
            match_budget=match_budget,
            prem_match_cache=cache,
        )
    mappings = cache.get(aux_rule.premises) or []
    if not mappings:
        return []
    steps: list[tuple[str, list[tuple[str, tuple[str, ...]]]]] = [
        (aux_rule.aux_point, [parse_predicate(c) for c in aux_rule.construct])
    ]
    for ax_name, ax_cons in aux_rule.extra_aux:
        steps.append((ax_name, [parse_predicate(c) for c in ax_cons]))
    parsed_rp = [parse_predicate(p) for p in aux_rule.premises]
    hits: list[
        tuple[
            list[PointCoord],
            list[list[tuple[str, tuple[str, ...]]]],
            list[tuple[str, tuple[str, ...]]],
        ]
    ] = []
    seen_tuples: set[tuple[tuple[int, int], ...]] = set()
    n_steps = len(steps)

    for mapping in mappings:
        inst_prems = [
            (k, tuple(mapping.get(a, a) for a in args)) for k, args in parsed_rp
        ]
        # Iterative DFS over the k sequential construction steps
        stack: list[
            tuple[
                int,
                dict[str, PointCoord],
                list[PointCoord],
                list[tuple[int, int]],
                list[list[tuple[str, tuple[str, ...]]]],
                frozenset[str],
            ]
        ] = [(0, coords, [], [], [], frozenset())]
        while stack:
            step_idx, cur_coords, cur_pts, cur_keys, cur_cons, prev_aux = stack.pop()
            ax_name, parsed_c = steps[step_idx]
            active_aux = prev_aux | {ax_name}
            try:
                inst_c = [
                    (
                        k,
                        tuple(a if a in active_aux else mapping[a] for a in args),
                    )
                    for k, args in parsed_c
                ]
            except KeyError:
                continue
            pts = solve_aux_coordinates(
                ax_name, inst_c, cur_coords, dedup_tol=dedup_tol
            )
            if not pts:
                continue
            for pt in pts:
                pk = (round(pt[0] * 1000), round(pt[1] * 1000))
                if pk in cur_keys:
                    continue
                next_pts = cur_pts + [pt]
                next_keys = cur_keys + [pk]
                next_cons = cur_cons + [inst_c]
                if step_idx + 1 == n_steps:
                    sig = tuple(sorted(next_keys))
                    if sig in seen_tuples:
                        continue
                    seen_tuples.add(sig)
                    hits.append((next_pts, next_cons, inst_prems))
                    if len(hits) >= max_hits:
                        return hits
                else:
                    next_coords = dict(cur_coords)
                    next_coords[ax_name] = pt
                    stack.append(
                        (
                            step_idx + 1,
                            next_coords,
                            next_pts,
                            next_keys,
                            next_cons,
                            active_aux,
                        )
                    )
    return hits


def match_two_point_aux_rule(
    aux_rule: AuxRule,
    problem_premises: Iterable[str],
    coords: dict[str, PointCoord],
    *,
    tgt_opts=None,
    prob_kinds: frozenset[str] | None = None,
    max_hits: int = 8,
    dedup_tol: float = 1e-4,
    match_budget: int = 64,
    prem_match_cache: dict | None = None,
) -> list[
    tuple[
        PointCoord,
        PointCoord,
        list[tuple[str, tuple[str, ...]]],
        list[tuple[str, tuple[str, ...]]],
        list[tuple[str, tuple[str, ...]]],
    ]
]:
    """Backward-compatible wrapper for 2-point Tier-2 AuxRules."""
    if len(aux_rule.extra_aux) != 1:
        return []
    hits = match_multi_point_aux_rule(
        aux_rule,
        problem_premises,
        coords,
        tgt_opts=tgt_opts,
        prob_kinds=prob_kinds,
        max_hits=max_hits,
        dedup_tol=dedup_tol,
        match_budget=match_budget,
        prem_match_cache=prem_match_cache,
    )
    return [(pts[0], pts[1], cons[0], cons[1], ip) for pts, cons, ip in hits]


def _rule_base_weight(rule: AuxRule) -> float:
    return rule.yield_per_trigger * math.log1p(max(rule.support, 1))


@lru_cache(maxsize=32)
def _prepare_aux_bank(
    aux_rules_tuple: tuple[AuxRule, ...],
):
    # Sort descending by base weight once so exact branch-and-bound early exit
    # always triggers as early as possible with 100% identical top-k output.
    ordered = sorted(aux_rules_tuple, key=_rule_base_weight, reverse=True)
    n = len(ordered)
    weights = [_rule_base_weight(r) for r in ordered]
    suffix = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        w = weights[i]
        suffix[i] = w if w > suffix[i + 1] else suffix[i + 1]
    out = []
    for i, rule in enumerate(ordered):
        compiled = _compiled_aux_rule(rule)
        out.append(
            (compiled[4], compiled[5], compiled, rule, weights[i], suffix[i + 1])
        )
    return tuple(out)


def generate_aux_candidates(
    aux_rules: list[AuxRule],
    problem_premises: Iterable[str],
    coords: dict[str, PointCoord],
    *,
    goal_points: set[str] | None = None,
    top_k: int = 8,
    per_rule_limit: int = 4,
    dedup_tol: float = 1e-4,
    match_budget: int = 256,
    sym_groups_out: dict[str, list] | None = None,
    allow_coincident_novel: bool = False,
) -> list[
    tuple[
        float,
        AuxRule,
        PointCoord,
        list[tuple[str, tuple[str, ...]]],
        list[tuple[str, tuple[str, ...]]],
    ]
]:
    """Generate globally deduplicated, ranked Top-K Tier-2 auxiliary point candidates."""
    prems_tuple = expand_aux_premises(problem_premises)
    existing_facts_set = frozenset(prems_tuple) if allow_coincident_novel else None
    prob_counts = Counter(p.split()[0] for p in prems_tuple if p)
    prob_kinds = frozenset(prob_counts.keys())
    prob_mask = 0
    for k in prob_kinds:
        prob_mask |= _kind_bit(k)
    tgt_opts = None
    goal_pts = goal_points or set()
    max_mult = 1.0 + 0.5 * min(4, len(goal_pts))
    prepared_bank = _prepare_aux_bank(tuple(aux_rules))

    raw_candidates: list[
        tuple[
            float,
            AuxRule,
            PointCoord,
            list[tuple[str, tuple[str, ...]]],
            list[tuple[str, tuple[str, ...]]],
        ]
    ] = []

    def _dedup_top(items):
        items.sort(key=lambda item: item[0], reverse=True)
        clusters = []  # [agg_score, best_item, seen_rule_ids]
        inv_cell = 1.0 / max(dedup_tol, 1e-9)
        grid: dict[tuple[int, int], list[int]] = {}
        for item in items:
            pt = item[2]
            rid = item[1].rule_id
            gx = math.floor(pt[0] * inv_cell)
            gy = math.floor(pt[1] * inv_cell)
            matched_idx = -1
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = grid.get((gx + dx, gy + dy))
                    if bucket is None:
                        continue
                    for ci in bucket:
                        if _dist(pt, clusters[ci][1][2]) < dedup_tol:
                            matched_idx = ci
                            break
                    if matched_idx != -1:
                        break
                if matched_idx != -1:
                    break
            if matched_idx != -1:
                cl = clusters[matched_idx]
                if rid not in cl[2]:
                    cl[2].add(rid)
                    cl[0] += 0.35 * item[0]
            else:
                ci = len(clusters)
                clusters.append([item[0], item, {rid}])
                grid.setdefault((gx, gy), []).append(ci)
        clusters.sort(key=lambda cl: cl[0], reverse=True)
        return [
            (cl[0], cl[1][1], cl[1][2], cl[1][3], cl[1][4]) for cl in clusters[:top_k]
        ]

    matched_rules = 0
    kth_score = 0.0
    n_goal_pts = len(goal_pts)
    coord_cache: dict = {}
    prem_match_cache: dict = {}
    for req_mask, req_counts, compiled, rule, base_w, next_max_w in prepared_bank:
        # Exact branch-and-bound early exit BEFORE matching remaining lower-weight rules.
        if kth_score > 0.0 and base_w * max_mult <= kth_score:
            return _dedup_top(raw_candidates)
        if (req_mask & prob_mask) != req_mask:
            continue
        if any(prob_counts[k] < cnt for k, cnt in req_counts):
            continue
        if kth_score > 0.0:
            rule_max_mult = 1.0 + 0.5 * min(compiled[7], n_goal_pts)
            if base_w * rule_max_mult <= kth_score:
                continue
        if tgt_opts is None:
            tgt_opts = build_match_options(
                extract_literals(Rule("problem", prems_tuple, (), ()))
            )
        hits = match_aux_rule(
            rule,
            prems_tuple,
            coords,
            tgt_opts=tgt_opts,
            prob_kinds=prob_kinds,
            max_hits=per_rule_limit,
            dedup_tol=dedup_tol,
            match_budget=match_budget,
            compiled=compiled,
            coord_cache=coord_cache,
            prem_match_cache=prem_match_cache,
            allow_coincident_novel=allow_coincident_novel,
            existing_facts=existing_facts_set,
        )
        if hits:
            matched_rules += 1
            rule_scored = []
            for pt, inst_cons, inst_prems in hits:
                used_pts = {
                    a for _, args in inst_cons for a in args if a != rule.aux_point
                }
                overlap = len(used_pts & goal_pts)
                score = base_w * (1.0 + 0.5 * overlap)
                rule_scored.append((score, rule, pt, inst_cons, inst_prems))
            # Keep top-8 goal-overlapping hits for lifted 1-premise parents, top-4 for >=2-prem rules
            # so lifted parents never lose coverage while no single rule crowds Stage 2B/2C/2E.
            rule_cap = 8 if len(rule.premises) == 1 else 4
            if len(rule_scored) > rule_cap:
                rule_scored.sort(key=lambda item: item[0], reverse=True)
                rule_scored = rule_scored[:rule_cap]
            if sym_groups_out is not None and 2 <= len(rule_scored) <= 6:
                sym_groups_out[rule.rule_id] = list(rule_scored)
            raw_candidates.extend(rule_scored)
            if len(raw_candidates) >= top_k and (
                kth_score == 0.0 or (matched_rules & 3) == 0
            ):
                top_now = _dedup_top(raw_candidates)
                if len(top_now) >= top_k:
                    kth_score = top_now[-1][0]
                    if next_max_w > 0.0 and kth_score >= next_max_w * max_mult:
                        return top_now

    # Sort before coordinate deduplication so each unique geometric point keeps its highest score.
    return _dedup_top(raw_candidates)


_EMPTY_DDAR_BANK = None


def _get_empty_ddar_bank():
    global _EMPTY_DDAR_BANK
    if _EMPTY_DDAR_BANK is None:
        _EMPTY_DDAR_BANK = DDAR.compile_custom_theorems([])
    return _EMPTY_DDAR_BANK


def _point_sort_key(name: str) -> tuple[int, str]:
    """Match C++ Point::operator< ordering: (-1 for no digits else int suffix, alpha prefix)."""
    i = 0
    n = len(name)
    while i < n and name[i].isalpha():
        i += 1
    prefix = name[:i]
    suffix = name[i:]
    idx = int(suffix) if suffix.isdigit() else -1
    return (idx, prefix)


def _next_aux_point_name(existing_names: Iterable[str]) -> str:
    """Return the next PointNaming-ordered name strictly after all existing point names.

    Follows PointNaming order: a..z (-1), a0..z0 (0), a1..z1 (1), ...
    so the auxiliary point always sorts to the end of Problem::_points in C++ DDAR.
    """
    names = set(existing_names)
    if not names:
        return "a"
    max_idx, max_prefix = max(_point_sort_key(nm) for nm in names)
    if max_idx < 0 and len(max_prefix) == 1 and "a" <= max_prefix < "z":
        cand = chr(ord(max_prefix) + 1)
        if cand not in names:
            return cand
    next_idx = max_idx + 1
    while True:
        cand = f"a{next_idx}"
        if cand not in names:
            return cand
        next_idx += 1


def _next_aux_point_names(existing_names: Iterable[str], count: int) -> list[str]:
    """Return ``count`` distinct PointNaming-ordered names strictly after ``existing_names``."""
    names = set(existing_names)
    out: list[str] = []
    for _ in range(count):
        nm = _next_aux_point_name(names)
        names.add(nm)
        out.append(nm)
    return out


_STEP4_DERIVED_KINDS = frozenset({"cyclic", "midp", "perp", "para", "coll", "cong"})


def _run_multi_point_batches(
    batches: list[
        tuple[float, str, list[tuple[str, float, float]], list[tuple[str, list[str]]]]
    ],
    *,
    problem_name: str,
    base_points: list[tuple[str, float, float]],
    seed_prems: list[tuple[str, list[str]]],
    goals: list[tuple[str, list[str]]],
    compiled_tier1,
    max_levels: int,
    branch_cfg: dict,
    skip_baseline: bool,
    full_tier1_k: int,
    t1_cap: int,
    baseline_branch_seconds: float,
    branch_seconds: float,
) -> tuple[bool, str]:
    """Run Baseline DDAR across all multi-point batches, then full Tier-1 DDAR on top ``t1_cap``."""
    if not batches:
        return False, ""
    if not skip_baseline:
        empty_bank = _get_empty_ddar_bank()
        for _, tag, extra_pts, extra_p in batches:
            try:
                solved, _ = DDAR.run_ddar_with_compiled_theorems(
                    problem_name,
                    list(base_points) + extra_pts,
                    seed_prems + extra_p,
                    goals,
                    empty_bank,
                    max_levels,
                    branch_cfg,
                    timeout_seconds=baseline_branch_seconds,
                )
            except Exception:
                continue
            if solved:
                return True, tag
    if compiled_tier1 is not None and full_tier1_k > 0:
        for _, tag, extra_pts, extra_p in batches[:t1_cap]:
            try:
                solved, _ = DDAR.run_ddar_with_compiled_theorems(
                    problem_name,
                    list(base_points) + extra_pts,
                    seed_prems + extra_p,
                    goals,
                    compiled_tier1,
                    max_levels,
                    branch_cfg,
                    timeout_seconds=branch_seconds,
                )
            except Exception:
                continue
            if solved:
                return True, tag
    return False, ""


def _extract_step4_derived_facts(
    problem_name: str,
    pts: list[tuple[str, float, float]],
    prems: list[tuple[str, list[str]]],
    goals: list[tuple[str, list[str]]],
    empty_bank,
    max_levels: int,
    base_cfg: dict,
    existing_prem_strs: set[str],
    timeout_seconds: float = 0.05,
    max_facts: int = 128,
) -> tuple[bool, list[str]]:
    """Run a fast Baseline DDAR closure after Step-1 aux points and export novel derived facts."""
    cfg = dict(base_cfg)
    cfg["goal_proofs_only"] = False
    try:
        solved, trace = DDAR.run_ddar_with_compiled_theorems(
            problem_name,
            pts,
            prems,
            goals,
            empty_bank,
            max_levels,
            cfg,
            timeout_seconds=timeout_seconds,
        )
    except Exception:
        return False, []
    if solved:
        return True, []
    if not isinstance(trace, list):
        return False, []
    out: list[str] = []
    seen = set(existing_prem_strs)
    for entry in trace:
        if not entry or not isinstance(entry[0], (list, tuple)) or len(entry[0]) < 3:
            continue
        fact_toks = entry[0]
        kind = fact_toks[0]
        if kind not in _STEP4_DERIVED_KINDS:
            continue
        f_str = f"{kind} {' '.join(fact_toks[1:])}"
        if f_str in seen:
            continue
        seen.add(f_str)
        out.append(f_str)
        if len(out) >= max_facts:
            break
    return False, out


def run_tier2_aux_branches(
    problem_name: str,
    base_points: list[tuple[str, float, float]],
    base_premises: list[tuple[str, list[str]]],
    goals: list[tuple[str, list[str]]],
    compiled_tier1,
    config: dict,
    aux_rules: list[AuxRule],
    *,
    match_premises: list[str] | None = None,
    derived_premises: list[tuple[str, list[str]]] | None = None,
    max_levels: int = 500,
    top_k: int = 400,
    per_rule_limit: int = 8,
    match_budget: int = 256,
    full_tier1_k: int = 160,
    baseline_branch_seconds: float = 0.12,
    branch_seconds: float = 1.0,
    skip_baseline: bool = False,
    enable_multi_point: bool = True,
    enable_two_step: bool = True,
) -> tuple[bool, str]:
    """Run isolated single-point Tier-2 branches ONLY after Tier-1 fails.

    Step 1: fast Baseline DDAR sweep across up to ``top_k`` single-point candidates.
    Step 2: full ``compiled_tier1`` bank on the top ``full_tier1_k`` candidates.
    Returns (solved, winning_aux_rule_id).
    """
    if not aux_rules:
        return False, ""
    one_pt_rules = [r for r in aux_rules if not r.extra_aux]
    two_pt_rules = [r for r in aux_rules if r.extra_aux]
    coords = {n: (float(x), float(y)) for n, x, y in base_points}
    prem_strs = (
        match_premises
        if match_premises is not None
        else [" ".join((k, *args)) for k, args in base_premises]
    )
    goal_pts = {a for _, args in goals for a in args if a in coords}
    sym_groups_raw: dict[str, list] = {}
    candidates = (
        generate_aux_candidates(
            one_pt_rules,
            prem_strs,
            coords,
            goal_points=goal_pts,
            top_k=top_k,
            per_rule_limit=per_rule_limit,
            match_budget=match_budget,
            sym_groups_out=sym_groups_raw if enable_multi_point else None,
            allow_coincident_novel=True,
        )
        if one_pt_rules
        else []
    )
    if not candidates and not two_pt_rules:
        return False, ""

    cpp_branches = []
    rule_ids = []
    seed_prems = list(base_premises)
    base_prem_keys = {(k, tuple(args)) for k, args in seed_prems}
    if derived_premises:
        for k, args in derived_premises:
            key = (k, tuple(args))
            if key not in base_prem_keys:
                base_prem_keys.add(key)
                seed_prems.append((k, list(args)))
    aux_name = _next_aux_point_name(coords.keys())
    for idx, (_, rule, pt_xy, inst_cons, inst_prems) in enumerate(candidates):
        extra_prems = [
            (k, list(args)) for k, args in inst_prems if (k, args) not in base_prem_keys
        ]
        cons_prems = [
            (k, [aux_name if a == rule.aux_point else a for a in args])
            for k, args in inst_cons
        ]
        rule_ids.append(rule.rule_id)
        cpp_branches.append(((aux_name, pt_xy[0], pt_xy[1]), extra_prems + cons_prems))

    # Enable fast C++ DDAR verdict-only execution and custom-theorem indexing flags.
    branch_cfg = dict(config)
    branch_cfg["verdict_only"] = True
    branch_cfg.setdefault("export_goal_proofs_only", True)
    branch_cfg.setdefault("custom_deduplicate_grounded_early", True)
    branch_cfg.setdefault("custom_bound_checks_first", True)
    branch_cfg.setdefault("custom_try_builtin_first", True)
    branch_cfg.setdefault("custom_try_anchored", True)
    branch_cfg.setdefault("custom_try_shortlist", True)
    branch_cfg.setdefault("custom_try_fact_anchored", True)
    branch_cfg.setdefault("custom_alpha_prefix", True)
    branch_cfg.setdefault("custom_compact_prefix", True)
    branch_cfg.setdefault("immutable_dependency_tokens", True)

    use_cpp_batch = hasattr(DDAR, "run_ddar_aux_branches")

    # Step 1: fast Baseline DDAR sweep across all top_k candidates
    if not skip_baseline:
        empty_bank = _get_empty_ddar_bank()
        if use_cpp_batch:
            try:
                solved, win_idx = DDAR.run_ddar_aux_branches(
                    problem_name,
                    base_points,
                    seed_prems,
                    goals,
                    cpp_branches,
                    empty_bank,
                    max_levels,
                    branch_cfg,
                    timeout_seconds=baseline_branch_seconds,
                )
                if solved and 0 <= win_idx < len(rule_ids):
                    return True, rule_ids[win_idx]
            except Exception:
                pass
        else:
            for rule_id, (aux_pt, extra_p) in zip(rule_ids, cpp_branches):
                try:
                    solved, _ = DDAR.run_ddar_with_compiled_theorems(
                        problem_name,
                        list(base_points) + [aux_pt],
                        seed_prems + extra_p,
                        goals,
                        empty_bank,
                        max_levels,
                        branch_cfg,
                        timeout_seconds=baseline_branch_seconds,
                    )
                except Exception:
                    continue
                if solved:
                    return True, rule_id

    # Step 2: full Tier-1 bank on top full_tier1_k candidates
    if compiled_tier1 is not None and full_tier1_k > 0:
        if use_cpp_batch:
            try:
                solved, win_idx = DDAR.run_ddar_aux_branches(
                    problem_name,
                    base_points,
                    seed_prems,
                    goals,
                    cpp_branches[:full_tier1_k],
                    compiled_tier1,
                    max_levels,
                    branch_cfg,
                    timeout_seconds=branch_seconds,
                )
                if solved and 0 <= win_idx < len(rule_ids):
                    return True, rule_ids[win_idx]
            except Exception:
                pass
        else:
            for rule_id, (aux_pt, extra_p) in zip(
                rule_ids[:full_tier1_k], cpp_branches[:full_tier1_k]
            ):
                try:
                    solved, _ = DDAR.run_ddar_with_compiled_theorems(
                        problem_name,
                        list(base_points) + [aux_pt],
                        seed_prems + extra_p,
                        goals,
                        compiled_tier1,
                        max_levels,
                        branch_cfg,
                        timeout_seconds=branch_seconds,
                    )
                except Exception:
                    continue
                if solved:
                    return True, rule_id

    # Step 3: Same-rule natural symmetric multi-aux-point grouping (ONLY after single-point Step 1+2 fail).
    # Zero human pairing priors: places 2..6 symmetric hits of the same Tier-2 rule into one DDAR branch.
    multi_batches: list[
        tuple[float, str, list[tuple[str, float, float]], list[tuple[str, list[str]]]]
    ] = []
    if enable_multi_point and len(candidates) >= 2:

        def _pack_group(sym_sc: float, tag: str, grp) -> None:
            pt_names = _next_aux_point_names(coords.keys(), len(grp))
            extra_pts: list[tuple[str, float, float]] = []
            extra_prems: list[tuple[str, list[str]]] = []
            seen_ep = set(base_prem_keys)
            for nm, (_, rule, pt_xy, inst_cons, inst_prems) in zip(pt_names, grp):
                extra_pts.append((nm, pt_xy[0], pt_xy[1]))
                for k, args in inst_prems:
                    if (k, args) not in seen_ep:
                        seen_ep.add((k, args))
                        extra_prems.append((k, list(args)))
                for k, args in inst_cons:
                    mapped = tuple(nm if a == rule.aux_point else a for a in args)
                    if (k, mapped) not in seen_ep:
                        seen_ep.add((k, mapped))
                        extra_prems.append((k, list(mapped)))
            multi_batches.append((sym_sc, tag, extra_pts, extra_prems))

        # Use intact per-rule symmetric groups captured BEFORE cross-rule coordinate dedup
        # (deduplicating identical coordinate sets across rules).
        sym_base_cap = max(24, top_k // 4)
        sym_t1_cap = max(16, top_k // 8)
        ranked_sym = sorted(
            sym_groups_raw.items(),
            key=lambda kv: max(item[0] for item in kv[1]),
            reverse=True,
        )
        seen_sym_sigs: set[frozenset[tuple[int, int]]] = set()
        for rid, grp in ranked_sym:
            if 2 <= len(grp) <= 6:
                sig = frozenset(
                    (round(item[2][0] * 1000), round(item[2][1] * 1000)) for item in grp
                )
                if len(sig) < 2 or sig in seen_sym_sigs:
                    continue
                seen_sym_sigs.add(sig)
                _pack_group(max(item[0] for item in grp), f"sym:{rid}", grp)
                if len(multi_batches) >= sym_base_cap:
                    break

        ok, tag = _run_multi_point_batches(
            multi_batches,
            problem_name=problem_name,
            base_points=base_points,
            seed_prems=seed_prems,
            goals=goals,
            compiled_tier1=compiled_tier1,
            max_levels=max_levels,
            branch_cfg=branch_cfg,
            skip_baseline=skip_baseline,
            full_tier1_k=full_tier1_k,
            t1_cap=sym_t1_cap,
            baseline_branch_seconds=baseline_branch_seconds,
            branch_seconds=branch_seconds,
        )
        if ok:
            return True, tag

    # Step 3.5: Native k-Point Tier-2 Rules (k >= 2 via extra_aux), ONLY after single-point Step 1-3 fail.
    mp_batches: list[
        tuple[float, str, list[tuple[str, float, float]], list[tuple[str, list[str]]]]
    ] = []
    if two_pt_rules:
        exp_prems_mp = expand_aux_premises(prem_strs)
        tgt_opts_mp = build_match_options(
            extract_literals(Rule("p", tuple(exp_prems_mp), (), ()))
        )
        prob_kinds_mp = frozenset(f.split()[0] for f in exp_prems_mp)
        seen_mp_coords: set[tuple[tuple[int, int], ...]] = set()
        prem_cache_mp: dict = {}
        max_k = max(1 + len(r.extra_aux) for r in two_pt_rules)
        nm_pool = _next_aux_point_names(coords.keys(), max_k)
        for r in two_pt_rules:
            aux_names = [r.aux_point] + [ax for ax, _ in r.extra_aux]
            nm_map = {ax: nm_pool[i] for i, ax in enumerate(aux_names)}
            hits_mp = match_multi_point_aux_rule(
                r,
                exp_prems_mp,
                coords,
                tgt_opts=tgt_opts_mp,
                prob_kinds=prob_kinds_mp,
                max_hits=4,
                match_budget=min(match_budget, 32),
                prem_match_cache=prem_cache_mp,
            )
            for pts_list, cons_list, inst_prems in hits_mp:
                sig = tuple(
                    sorted(
                        (round(pt[0] * 1000), round(pt[1] * 1000)) for pt in pts_list
                    )
                )
                if sig in seen_mp_coords:
                    continue
                seen_mp_coords.add(sig)
                extra_pts = [
                    (nm_pool[i], pt[0], pt[1]) for i, pt in enumerate(pts_list)
                ]
                extra_prems: list[tuple[str, list[str]]] = []
                seen_ep = set(base_prem_keys)
                for k, args in inst_prems:
                    if (k, args) not in seen_ep:
                        seen_ep.add((k, args))
                        extra_prems.append((k, list(args)))
                for step_cons in cons_list:
                    for k, args in step_cons:
                        mapped = tuple(nm_map.get(a, a) for a in args)
                        if (k, mapped) not in seen_ep:
                            seen_ep.add((k, mapped))
                            extra_prems.append((k, list(mapped)))
                matched_pts = {a for _, args in inst_prems for a in args}
                goal_overlap = len(matched_pts & goal_pts)
                sc = r.yield_per_trigger * (1.0 + 0.25 * goal_overlap)
                mp_batches.append((sc, r.rule_id, extra_pts, extra_prems))
        if mp_batches:
            mp_batches.sort(key=lambda x: x[0], reverse=True)
            mp_base_cap = max(96, top_k // 4)
            mp_t1_cap = max(48, top_k // 8)
            k3_plus = [b for b in mp_batches if len(b[2]) >= 3]
            k2_only = [b for b in mp_batches if len(b[2]) < 3]
            k3_res = max(16, mp_t1_cap // 3)
            mp_batches = (
                k2_only[: mp_t1_cap - k3_res]
                + k3_plus[:k3_res]
                + k2_only[mp_t1_cap - k3_res : mp_base_cap]
                + k3_plus[k3_res : mp_base_cap // 2]
            )[:mp_base_cap]
            ok, tag = _run_multi_point_batches(
                mp_batches,
                problem_name=problem_name,
                base_points=base_points,
                seed_prems=seed_prems,
                goals=goals,
                compiled_tier1=compiled_tier1,
                max_levels=max_levels,
                branch_cfg=branch_cfg,
                skip_baseline=skip_baseline,
                full_tier1_k=full_tier1_k,
                t1_cap=mp_t1_cap,
                baseline_branch_seconds=baseline_branch_seconds,
                branch_seconds=branch_seconds,
            )
            if ok:
                return True, tag

    # Step 4: General 2-step rule composition with deductive closure (X1/sym/k-pt -> DDAR derived -> X2/sym2),
    # scaling expansion width proportionally with top_k without restrictive causal-only filters.
    if enable_two_step and (candidates or mp_batches):
        empty_bank = _get_empty_ddar_bank()
        base_prem_str_set = set(prem_strs)
        two_step_batches: list[
            tuple[
                float, str, list[tuple[str, float, float]], list[tuple[str, list[str]]]
            ]
        ] = []
        seen_pair_coords: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        x1_expand = max(24, top_k // 16)
        sym_expand = max(16, top_k // 24)
        s4_base_cap = max(192, top_k // 3)
        s4_t1_cap = max(80, top_k // 8)
        for sc1, r1, pt1, cons1, prems1 in candidates[:x1_expand]:
            nm1, nm2 = _next_aux_point_names(coords.keys(), 2)
            coords1 = dict(coords)
            coords1[nm1] = pt1
            p1_key = (round(pt1[0] * 1000), round(pt1[1] * 1000))
            added_prems1 = [
                (k, [nm1 if a == r1.aux_point else a for a in args])
                for k, args in cons1
            ]
            added_strs1 = [f"{k} {' '.join(args)}" for k, args in added_prems1]
            closed_ok, novel_derived1 = _extract_step4_derived_facts(
                problem_name,
                list(base_points) + [(nm1, pt1[0], pt1[1])],
                seed_prems + added_prems1,
                goals,
                empty_bank,
                max_levels,
                branch_cfg,
                base_prem_str_set | set(added_strs1),
                timeout_seconds=0.05,
            )
            if closed_ok:
                return True, f"chain2_close:{r1.rule_id}"
            prems_for_step2 = list(prem_strs) + added_strs1 + novel_derived1
            step2_cands = generate_aux_candidates(
                one_pt_rules,
                prems_for_step2,
                coords1,
                goal_points=goal_pts,
                top_k=48,
                per_rule_limit=4,
                match_budget=64,
                allow_coincident_novel=True,
            )
            added_for_root = 0
            dep_by_r2: dict[str, list] = {}
            for sc2, r2, pt2, cons2, prems2 in step2_cands:
                p2_key = (round(pt2[0] * 1000), round(pt2[1] * 1000))
                if p2_key == p1_key:
                    continue
                if any(nm1 in args for _, args in cons2) or any(
                    nm1 in args for _, args in prems2
                ):
                    dep_by_r2.setdefault(r2.rule_id, []).append(
                        (sc2, r2, pt2, cons2, prems2)
                    )
                pair_key = (p1_key, p2_key) if p1_key <= p2_key else (p2_key, p1_key)
                if pair_key in seen_pair_coords:
                    continue
                seen_pair_coords.add(pair_key)
                extra_pts = [(nm1, pt1[0], pt1[1]), (nm2, pt2[0], pt2[1])]
                extra_prems: list[tuple[str, list[str]]] = []
                seen_ep = set(base_prem_keys)
                for k, args in prems1:
                    if (k, args) not in seen_ep:
                        seen_ep.add((k, args))
                        extra_prems.append((k, list(args)))
                for k, args in cons1:
                    mapped = tuple(nm1 if a == r1.aux_point else a for a in args)
                    if (k, mapped) not in seen_ep:
                        seen_ep.add((k, mapped))
                        extra_prems.append((k, list(mapped)))
                for k, args in prems2:
                    if (k, args) not in seen_ep:
                        seen_ep.add((k, args))
                        extra_prems.append((k, list(args)))
                for k, args in cons2:
                    mapped = tuple(nm2 if a == r2.aux_point else a for a in args)
                    if (k, mapped) not in seen_ep:
                        seen_ep.add((k, mapped))
                        extra_prems.append((k, list(mapped)))
                two_step_batches.append(
                    (
                        sc1 + sc2,
                        f"chain2:{r1.rule_id}->{r2.rule_id}",
                        extra_pts,
                        extra_prems,
                    )
                )
                added_for_root += 1
                if added_for_root >= 10:
                    break
            # Pure-rule 1-pt -> sym: composition (reuses dep_by_r2 at zero extra matching cost)
            sym2_added = 0
            for r2_id, grp2 in dep_by_r2.items():
                if not (2 <= len(grp2) <= 4):
                    continue
                nms_all = _next_aux_point_names(coords.keys(), 1 + len(grp2))
                nm_root = nms_all[0]
                extra_pts_s = [(nm_root, pt1[0], pt1[1])]
                extra_prems_s: list[tuple[str, list[str]]] = []
                seen_ep_s = set(base_prem_keys)
                for k, args in prems1:
                    if (k, args) not in seen_ep_s:
                        seen_ep_s.add((k, args))
                        extra_prems_s.append((k, list(args)))
                for k, args in cons1:
                    mapped = tuple(nm_root if a == r1.aux_point else a for a in args)
                    if (k, mapped) not in seen_ep_s:
                        seen_ep_s.add((k, mapped))
                        extra_prems_s.append((k, list(mapped)))
                for nm_g, (_, r2_i, pt2_i, cons2_i, prems2_i) in zip(nms_all[1:], grp2):
                    extra_pts_s.append((nm_g, pt2_i[0], pt2_i[1]))
                    for k, args in prems2_i:
                        mapped = tuple(nm_root if a == nm1 else a for a in args)
                        if (k, mapped) not in seen_ep_s:
                            seen_ep_s.add((k, mapped))
                            extra_prems_s.append((k, list(mapped)))
                    for k, args in cons2_i:
                        mapped = tuple(
                            nm_g
                            if a == r2_i.aux_point
                            else (nm_root if a == nm1 else a)
                            for a in args
                        )
                        if (k, mapped) not in seen_ep_s:
                            seen_ep_s.add((k, mapped))
                            extra_prems_s.append((k, list(mapped)))
                two_step_batches.append(
                    (
                        sc1 + grp2[0][0] * 1.15,
                        f"chain2_sym:{r1.rule_id}->sym:{r2_id}",
                        extra_pts_s,
                        extra_prems_s,
                    )
                )
                sym2_added += 1
                if sym2_added >= 2:
                    break

        # Pure-rule sym: -> DDAR derived -> 1-pt composition on top sym_expand groups from Step 3
        if enable_multi_point and multi_batches:
            for sym_sc, sym_tag, sym_pts, sym_prems in multi_batches[:sym_expand]:
                coords_s = dict(coords)
                for nm_s, sx, sy in sym_pts:
                    coords_s[nm_s] = (sx, sy)
                sym_strs = [f"{k} {' '.join(args)}" for k, args in sym_prems]
                closed_ok, novel_derived_s = _extract_step4_derived_facts(
                    problem_name,
                    list(base_points) + list(sym_pts),
                    seed_prems + list(sym_prems),
                    goals,
                    empty_bank,
                    max_levels,
                    branch_cfg,
                    base_prem_str_set | set(sym_strs),
                    timeout_seconds=0.06,
                )
                if closed_ok:
                    return True, f"chain2_close:{sym_tag}"
                step2_s = generate_aux_candidates(
                    one_pt_rules,
                    list(prem_strs) + sym_strs + novel_derived_s,
                    coords_s,
                    goal_points=goal_pts,
                    top_k=32,
                    per_rule_limit=4,
                    match_budget=64,
                    allow_coincident_novel=True,
                )
                nm_next = _next_aux_point_name(coords_s.keys())
                added_s = 0
                for sc2, r2, pt2, cons2, prems2 in step2_s:
                    extra_pts_s = list(sym_pts) + [(nm_next, pt2[0], pt2[1])]
                    extra_prems_s = list(sym_prems)
                    seen_ep_s = set(base_prem_keys) | {
                        (k, tuple(args)) for k, args in sym_prems
                    }
                    for k, args in prems2:
                        if (k, args) not in seen_ep_s:
                            seen_ep_s.add((k, args))
                            extra_prems_s.append((k, list(args)))
                    for k, args in cons2:
                        mapped = tuple(
                            nm_next if a == r2.aux_point else a for a in args
                        )
                        if (k, mapped) not in seen_ep_s:
                            seen_ep_s.add((k, mapped))
                            extra_prems_s.append((k, list(mapped)))
                    two_step_batches.append(
                        (
                            sym_sc + sc2,
                            f"chain2_sym:{sym_tag}->{r2.rule_id}",
                            extra_pts_s,
                            extra_prems_s,
                        )
                    )
                    added_s += 1
                    if added_s >= 8:
                        break

            # Pure-rule sym1 + sym2 composition (pairs of distinct top symmetric groups, <= 6 total pts)
            top_syms = multi_batches[:10]
            seen_sym_pair: set[frozenset[tuple[int, int]]] = set()
            for i in range(len(top_syms)):
                sc_a, tag_a, pts_a, prems_a = top_syms[i]
                sig_a = {(round(x * 1000), round(y * 1000)) for _, x, y in pts_a}
                for j in range(i + 1, len(top_syms)):
                    sc_b, tag_b, pts_b, prems_b = top_syms[j]
                    sig_b = {(round(x * 1000), round(y * 1000)) for _, x, y in pts_b}
                    if sig_a & sig_b:
                        continue
                    if len(pts_a) + len(pts_b) > 6:
                        continue
                    union_sig = frozenset(sig_a | sig_b)
                    if union_sig in seen_sym_pair:
                        continue
                    seen_sym_pair.add(union_sig)
                    nms_b = _next_aux_point_names(
                        set(coords.keys()) | {nm for nm, _, _ in pts_a}, len(pts_b)
                    )
                    b_map = {
                        old_nm: new_nm for (old_nm, _, _), new_nm in zip(pts_b, nms_b)
                    }
                    extra_pts_ab = list(pts_a) + [
                        (b_map[nm], x, y) for nm, x, y in pts_b
                    ]
                    extra_prems_ab = list(prems_a)
                    seen_ep_ab = set(base_prem_keys) | {
                        (k, tuple(args)) for k, args in prems_a
                    }
                    for k, args in prems_b:
                        mapped = tuple(b_map.get(a, a) for a in args)
                        if (k, mapped) not in seen_ep_ab:
                            seen_ep_ab.add((k, mapped))
                            extra_prems_ab.append((k, list(mapped)))
                    two_step_batches.append(
                        (
                            (sc_a + sc_b) * 1.05,
                            f"sym2:{tag_a}+{tag_b}",
                            extra_pts_ab,
                            extra_prems_ab,
                        )
                    )

        # Pure-rule k-pt -> DDAR derived -> 1-pt composition on top discovered k-pt hits
        if mp_batches and one_pt_rules:
            for mp_sc, mp_tag, mp_pts, mp_prems in mp_batches[:12]:
                coords_m = dict(coords)
                for nm_m, mx, my in mp_pts:
                    coords_m[nm_m] = (mx, my)
                mp_strs = [f"{k} {' '.join(args)}" for k, args in mp_prems]
                closed_ok, novel_derived_m = _extract_step4_derived_facts(
                    problem_name,
                    list(base_points) + list(mp_pts),
                    seed_prems + list(mp_prems),
                    goals,
                    empty_bank,
                    max_levels,
                    branch_cfg,
                    base_prem_str_set | set(mp_strs),
                    timeout_seconds=0.05,
                )
                if closed_ok:
                    return True, f"chain2_close:{mp_tag}"
                step2_m = generate_aux_candidates(
                    one_pt_rules,
                    list(prem_strs) + mp_strs + novel_derived_m,
                    coords_m,
                    goal_points=goal_pts,
                    top_k=24,
                    per_rule_limit=4,
                    match_budget=64,
                    allow_coincident_novel=True,
                )
                nm_next = _next_aux_point_name(coords_m.keys())
                added_m = 0
                for sc2, r2, pt2, cons2, prems2 in step2_m:
                    extra_pts_m = list(mp_pts) + [(nm_next, pt2[0], pt2[1])]
                    extra_prems_m = list(mp_prems)
                    seen_ep_m = set(base_prem_keys) | {
                        (k, tuple(args)) for k, args in mp_prems
                    }
                    for k, args in prems2:
                        if (k, args) not in seen_ep_m:
                            seen_ep_m.add((k, args))
                            extra_prems_m.append((k, list(args)))
                    for k, args in cons2:
                        mapped = tuple(
                            nm_next if a == r2.aux_point else a for a in args
                        )
                        if (k, mapped) not in seen_ep_m:
                            seen_ep_m.add((k, mapped))
                            extra_prems_m.append((k, list(mapped)))
                    two_step_batches.append(
                        (
                            mp_sc + sc2,
                            f"chain_kpt:{mp_tag}->{r2.rule_id}",
                            extra_pts_m,
                            extra_prems_m,
                        )
                    )
                    added_m += 1
                    if added_m >= 6:
                        break
        if two_step_batches:
            two_step_batches.sort(key=lambda x: x[0], reverse=True)
            two_step_batches = two_step_batches[:s4_base_cap]
            ok, tag = _run_multi_point_batches(
                two_step_batches,
                problem_name=problem_name,
                base_points=base_points,
                seed_prems=seed_prems,
                goals=goals,
                compiled_tier1=compiled_tier1,
                max_levels=max_levels,
                branch_cfg=branch_cfg,
                skip_baseline=skip_baseline,
                full_tier1_k=full_tier1_k,
                t1_cap=s4_t1_cap,
                baseline_branch_seconds=baseline_branch_seconds,
                branch_seconds=branch_seconds,
            )
            if ok:
                return True, tag
    return False, ""
