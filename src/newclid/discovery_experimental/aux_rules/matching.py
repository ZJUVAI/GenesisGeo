"""Pure Tier-2 auxiliary-rule pattern matching and candidate generation."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from typing import Iterable

from ..compression.matching import (
    build_match_options,
    extract_literals,
    find_match,
    is_point,
)
from ..compression.model import Rule
from ..rules import parse_predicate
from .geometry import PointCoord, _dist, expand_aux_premises, solve_aux_coordinates
from .model import AuxRule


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


def _rule_base_weight(rule: AuxRule) -> float:
    ypt = rule.yield_per_trigger
    if rule.reverse_checked > 0:
        ypt = (rule.reverse_solved / rule.reverse_checked) / max(
            rule.avg_triggers, 0.05
        )
    return ypt * math.log1p(max(rule.support, 1))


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
    focus_points: set[str] | None = None,
    novel_premises: Iterable[str] | None = None,
    top_k: int = 8,
    per_rule_limit: int = 4,
    rule_cap_override: int | None = None,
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
    from ..extraction import normalize_fact

    prems_tuple = expand_aux_premises(problem_premises)
    existing_facts_set = frozenset(prems_tuple) if allow_coincident_novel else None
    prob_counts = Counter(p.split()[0] for p in prems_tuple if p)
    prob_kinds = frozenset(prob_counts.keys())
    prob_mask = 0
    for k in prob_kinds:
        prob_mask |= _kind_bit(k)
    tgt_opts = None
    goal_pts = goal_points or set()
    focus_pts = focus_points or set()

    novel_tuple: tuple[str, ...] | None = None
    novel_norm_set: frozenset[str] | None = None
    novel_mask = prob_mask
    novel_tgt_opts = None
    novel_kinds: frozenset[str] = prob_kinds
    if novel_premises is not None:
        novel_tuple = expand_aux_premises(novel_premises)
        novel_norm_set = frozenset(normalize_fact(p) for p in novel_tuple if p)
        novel_kinds = frozenset(p.split()[0] for p in novel_tuple if p)
        novel_mask = 0
        for k in novel_kinds:
            novel_mask |= _kind_bit(k)
        if novel_mask == 0 and not focus_pts:
            return []

    is_step1_full = novel_premises is None and (
        bool(goal_pts) or sym_groups_out is not None
    )
    if is_step1_full:
        collect_hits = max(per_rule_limit * 6, 48)
        eff_budget = max(match_budget, 2048)
    elif novel_premises is not None:
        collect_hits = max(per_rule_limit * 3, 12)
        eff_budget = match_budget
    else:
        collect_hits = per_rule_limit
        eff_budget = match_budget
    max_mult = 1.0 + 0.5 * min(4, len(goal_pts)) + (1.2 if focus_pts else 0.0)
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
        clusters = []  # [agg_score, best_item, seen_rule_ids, best_cons_sig, best_alt_item]
        inv_cell = 1.0 / max(dedup_tol, 1e-9)
        grid: dict[tuple[int, int], list[int]] = {}
        for item in items:
            pt = item[2]
            rid = item[1].rule_id
            cons_sig = tuple(sorted(k for k, _ in item[3]))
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
                    if len(cl[2]) <= 4:
                        cl[0] += 0.35 * item[0]
                if cons_sig != cl[3] and cl[4] is None:
                    cl[4] = item
            else:
                ci = len(clusters)
                clusters.append([item[0], item, {rid}, cons_sig, None])
                grid.setdefault((gx, gy), []).append(ci)
        ranked_out = []
        for cl in clusters:
            best = cl[1]
            ranked_out.append((cl[0], best[1], best[2], best[3], best[4]))
            alt = cl[4]
            if alt is not None:
                # Keep one distinct-predicate alternate construction at the same
                # coordinate as an independent branch (strictly sound: never merges
                # predicates across rules; prevents weaker definitions from masking
                # stronger geometric definitions of the same point).
                ranked_out.append((alt[0], alt[1], alt[2], alt[3], alt[4]))
        ranked_out.sort(key=lambda row: row[0], reverse=True)
        return ranked_out[:top_k]

    matched_rules = 0
    kth_score = 0.0
    n_goal_pts = len(goal_pts)
    coord_cache: dict = {}
    prem_match_cache: dict = {}
    novel_prem_cache: dict = {}
    can_early_exit = sym_groups_out is None and top_k <= 64
    cluster_headroom = 2.1 if novel_premises is not None else 1.0
    for req_mask, req_counts, compiled, rule, base_w, next_max_w in prepared_bank:
        if (
            can_early_exit
            and kth_score > 0.0
            and base_w * max_mult * cluster_headroom <= kth_score
        ):
            return _dedup_top(raw_candidates)
        if (req_mask & prob_mask) != req_mask:
            continue
        if novel_premises is not None and (req_mask & novel_mask) == 0:
            continue
        if any(prob_counts[k] < cnt for k, cnt in req_counts):
            continue
        if can_early_exit and kth_score > 0.0:
            rule_max_mult = (
                1.0 + 0.5 * min(compiled[7], n_goal_pts) + (1.2 if focus_pts else 0.0)
            )
            if base_w * rule_max_mult * cluster_headroom <= kth_score:
                continue
        if novel_tuple is not None and len(rule.premises) == 1:
            if not (compiled[3] <= novel_kinds):
                continue
            if novel_tgt_opts is None:
                novel_tgt_opts = build_match_options(
                    extract_literals(Rule("novel", novel_tuple, (), ()))
                )
            hits = match_aux_rule(
                rule,
                novel_tuple,
                coords,
                tgt_opts=novel_tgt_opts,
                prob_kinds=novel_kinds,
                max_hits=collect_hits,
                dedup_tol=dedup_tol,
                match_budget=eff_budget,
                compiled=compiled,
                coord_cache=coord_cache,
                prem_match_cache=novel_prem_cache,
                allow_coincident_novel=allow_coincident_novel,
                existing_facts=existing_facts_set,
            )
        else:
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
                max_hits=collect_hits,
                dedup_tol=dedup_tol,
                match_budget=eff_budget,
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
                all_pts = (
                    used_pts | {a for _, args in inst_prems for a in args}
                    if focus_pts
                    else used_pts
                )
                if novel_norm_set is not None and len(rule.premises) > 1:
                    if not any(
                        normalize_fact(f"{k} {' '.join(args)}") in novel_norm_set
                        for k, args in inst_prems
                    ):
                        continue
                overlap = len(used_pts & goal_pts)
                focus_ov = len(all_pts & focus_pts) if focus_pts else 0
                score = base_w * (1.0 + 0.5 * overlap + 0.6 * min(2, focus_ov))
                rule_scored.append((score, rule, pt, inst_cons, inst_prems))
            if not rule_scored:
                continue
            # Capture intact natural symmetric orbits (2..10 hits) BEFORE per-rule truncation.
            if sym_groups_out is not None and 2 <= len(rule_scored) <= 10:
                sym_groups_out[rule.rule_id] = list(rule_scored)
            rule_cap = (
                rule_cap_override
                if rule_cap_override is not None
                else (10 if len(rule.premises) == 1 else 6)
            )
            if len(rule_scored) > rule_cap:
                rule_scored.sort(key=lambda item: item[0], reverse=True)
                rule_scored = rule_scored[:rule_cap]
            raw_candidates.extend(rule_scored)
            if (
                can_early_exit
                and len(raw_candidates) >= top_k
                and (kth_score == 0.0 or (matched_rules & 3) == 0)
            ):
                top_now = _dedup_top(raw_candidates)
                if len(top_now) >= top_k:
                    kth_score = top_now[-1][0]
                    if (
                        next_max_w > 0.0
                        and kth_score >= next_max_w * max_mult * cluster_headroom
                    ):
                        return top_now

    # Sort before coordinate deduplication so each unique geometric point keeps its highest score.
    return _dedup_top(raw_candidates)
