"""Branch execution context and multi-stage Tier-2 search strategies."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

from ...api import DDAR
from ..compression.matching import build_match_options, extract_literals
from ..compression.model import Rule
from .geometry import PointCoord, expand_aux_premises
from .matching import generate_aux_candidates, match_multi_point_aux_rule
from .model import AuxRule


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


_STEP4_DERIVED_KINDS = frozenset(
    {"cyclic", "midp", "perp", "circle", "para", "coll", "cong", "eqangle"}
)
_STEP4_PRIO = {
    "midp": 0,
    "circle": 1,
    "cyclic": 2,
    "perp": 3,
    "para": 4,
    "cong": 5,
    "coll": 6,
    "eqangle": 7,
}


_MultiBatch = tuple[
    float, str, list[tuple[str, float, float]], list[tuple[str, list[str]]]
]


def _coord_key(pt: PointCoord) -> tuple[int, int]:
    return (round(pt[0] * 1000), round(pt[1] * 1000))


def _pack_aux_items(
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
    items: Iterable[
        tuple[
            str,
            AuxRule,
            PointCoord,
            list[tuple[str, tuple[str, ...]]],
            list[tuple[str, tuple[str, ...]]],
            dict[str, str] | None,
        ]
    ],
    *,
    existing_pts: Iterable[tuple[str, float, float]] = (),
    existing_prems: Iterable[tuple[str, list[str]]] = (),
) -> tuple[list[tuple[str, float, float]], list[tuple[str, list[str]]]]:
    """Pack auxiliary point coordinates and deduplicated premises/constructions."""
    extra_pts = list(existing_pts)
    extra_prems = list(existing_prems)
    seen = set(base_prem_keys) | {(k, tuple(a)) for k, a in extra_prems}
    for nm, rule, pt_xy, inst_cons, inst_prems, remap in items:
        extra_pts.append((nm, pt_xy[0], pt_xy[1]))
        for k, args in inst_prems:
            mapped = tuple(remap.get(a, a) for a in args) if remap else args
            if (k, mapped) not in seen:
                seen.add((k, mapped))
                extra_prems.append((k, list(mapped)))
        for k, args in inst_cons:
            if remap:
                mapped = tuple(
                    nm if a == rule.aux_point else remap.get(a, a) for a in args
                )
            else:
                mapped = tuple(nm if a == rule.aux_point else a for a in args)
            if (k, mapped) not in seen:
                seen.add((k, mapped))
                extra_prems.append((k, list(mapped)))
    return extra_pts, extra_prems


@dataclass
class _BranchContext:
    """Shared DDAR branch execution context across all Tier-2 search stages."""

    problem_name: str
    base_points: list[tuple[str, float, float]]
    base_premises: list[tuple[str, list[str]]]
    seed_prems: list[tuple[str, list[str]]]
    goals: list[tuple[str, list[str]]]
    compiled_tier1: object
    max_levels: int
    branch_cfg: dict
    skip_baseline: bool
    full_tier1_k: int
    baseline_branch_seconds: float
    branch_seconds: float

    def run_single(
        self,
        cpp_branches: list[
            tuple[tuple[str, float, float], list[tuple[str, list[str]]]]
        ],
        rule_ids: list[str],
        *,
        bank,
        timeout: float,
    ) -> tuple[bool, str]:
        try:
            solved, win_idx = DDAR.run_ddar_aux_branches(
                self.problem_name,
                self.base_points,
                self.seed_prems,
                self.goals,
                cpp_branches,
                bank,
                self.max_levels,
                self.branch_cfg,
                timeout_seconds=timeout,
            )
            if solved and 0 <= win_idx < len(rule_ids):
                return True, rule_ids[win_idx]
        except Exception:
            pass
        return False, ""

    def run_multi(
        self,
        batches: list[_MultiBatch],
        *,
        t1_cap: int,
        seed_prems: list[tuple[str, list[str]]] | None = None,
        baseline_timeout: float | None = None,
        branch_timeout: float | None = None,
        run_baseline: bool = True,
        run_tier1: bool = True,
    ) -> tuple[bool, str]:
        """Run Baseline DDAR across all batches, then full Tier-1 DDAR on top ``t1_cap``."""
        if not batches:
            return False, ""
        prems = self.seed_prems if seed_prems is None else seed_prems
        t_base = (
            self.baseline_branch_seconds
            if baseline_timeout is None
            else baseline_timeout
        )
        t_full = self.branch_seconds if branch_timeout is None else branch_timeout
        if run_baseline and not self.skip_baseline:
            used_fast = False
            try:
                c_batches = [(pts, ep) for _, _, pts, ep in batches]
                solved, win_idx = DDAR.run_ddar_multi_branches(
                    self.base_points,
                    prems,
                    self.goals,
                    c_batches,
                    self.max_levels,
                    timeout_seconds=t_base,
                )
                if solved and 0 <= win_idx < len(batches):
                    return True, batches[win_idx][1]
                if win_idx != -2:
                    used_fast = True
            except Exception:
                pass
            if not used_fast:
                empty_bank = _get_empty_ddar_bank()
                for _, tag, extra_pts, extra_p in batches:
                    try:
                        ok, _ = DDAR.run_ddar_with_compiled_theorems(
                            self.problem_name,
                            list(self.base_points) + extra_pts,
                            prems + extra_p,
                            self.goals,
                            empty_bank,
                            self.max_levels,
                            self.branch_cfg,
                            timeout_seconds=t_base,
                        )
                    except Exception:
                        continue
                    if ok:
                        return True, tag
        if (
            run_tier1
            and t1_cap > 0
            and self.compiled_tier1 is not None
            and self.full_tier1_k > 0
        ):
            for _, tag, extra_pts, extra_p in batches[:t1_cap]:
                try:
                    solved, _ = DDAR.run_ddar_with_compiled_theorems(
                        self.problem_name,
                        list(self.base_points) + extra_pts,
                        prems + extra_p,
                        self.goals,
                        self.compiled_tier1,
                        self.max_levels,
                        self.branch_cfg,
                        timeout_seconds=t_full,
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
    bank,
    max_levels: int,
    base_cfg: dict,
    existing_prem_strs: set[str],
    *,
    base_point_names: set[str] | None = None,
    focus_points: set[str] | None = None,
    timeout_seconds: float = 0.06,
    max_facts: int = 192,
) -> tuple[bool, list[str]]:
    """Run DDAR closure after Step-1 aux points and export prioritized novel derived facts."""
    cfg = dict(base_cfg)
    cfg["verdict_only"] = False
    cfg["export_goal_proofs_only"] = False
    cfg["skip_unsolved_export"] = False
    cfg["export_goal_predicates_only"] = False
    cfg["immutable_dependency_tokens"] = True
    try:
        solved, trace = DDAR.run_ddar_with_compiled_theorems(
            problem_name,
            pts,
            prems,
            goals,
            bank,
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
    from ..extraction import normalize_fact

    pts_xy = {n: (float(x), float(y)) for n, x, y in pts}

    def _line_sig(a: str, b: str) -> tuple[int, int, int] | None:
        pa = pts_xy.get(a)
        pb = pts_xy.get(b)
        if pa is None or pb is None:
            return None
        dx = pb[0] - pa[0]
        dy = pb[1] - pa[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return None
        nx, ny = -dy / length, dx / length
        if nx < -1e-6 or (abs(nx) <= 1e-6 and ny < 0.0):
            nx, ny = -nx, -ny
        c_off = nx * pa[0] + ny * pa[1]
        return (round(nx * 2000), round(ny * 2000), round(c_off * 2000))

    seen = {normalize_fact(f) for f in existing_prem_strs if f}
    known_perp_lines: set[frozenset[tuple[int, int, int]]] = set()
    known_para_lines: set[frozenset[tuple[int, int, int]]] = set()
    for ex_f in seen:
        toks = ex_f.split()
        if len(toks) == 5 and toks[0] in ("perp", "para"):
            l1 = _line_sig(toks[1], toks[2])
            l2 = _line_sig(toks[3], toks[4])
            if l1 is not None and l2 is not None and l1 != l2:
                pair = frozenset((l1, l2))
                if toks[0] == "perp":
                    known_perp_lines.add(pair)
                else:
                    known_para_lines.add(pair)

    base_nms = base_point_names or set()
    focus_nms = focus_points or set()
    novel: list[tuple[int, int, str]] = []
    for entry in trace:
        if not entry or not isinstance(entry[0], (list, tuple)) or len(entry[0]) < 3:
            continue
        fact_toks = entry[0]
        kind = fact_toks[0]
        if kind not in _STEP4_DERIVED_KINDS:
            continue
        args = fact_toks[1:]
        if kind in ("para", "perp") and len(args) == 4:
            l1 = _line_sig(args[0], args[1])
            l2 = _line_sig(args[2], args[3])
            if l1 is None or l2 is None or l1 == l2:
                # Reject degenerate collinear 4-point para emitted by slope table.
                continue
            pair = frozenset((l1, l2))
            if kind == "para" and pair in known_para_lines:
                continue
            if kind == "perp" and pair in known_perp_lines:
                continue
        f_str = normalize_fact(f"{kind} {' '.join(args)}")
        if f_str in seen:
            continue
        seen.add(f_str)
        prio = _STEP4_PRIO.get(kind, 8)
        if base_nms and prio <= 5 and all(a in base_nms for a in args):
            tier = 0
        elif focus_nms and any(a in focus_nms for a in args):
            tier = 1
        else:
            tier = 2
        novel.append((tier, prio, f_str))
    novel.sort()
    return False, [f for _, _, f in novel[:max_facts]]


def _rerank_candidates_by_deductive_gain(
    base_points: list[tuple[str, float, float]],
    seed_prems: list[tuple[str, list[str]]],
    goals: list[tuple[str, list[str]]],
    candidates: list,
    max_levels: int,
    *,
    probe_limit: int = 320,
    probe_timeout: float = 0.012,
    rerank_levels_cap: int = 6,
    coord_gain_out: dict[tuple[int, int], tuple[int, int]] | None = None,
    coord_delta_keys_out: dict[tuple[int, int], set[int]] | None = None,
) -> tuple[bool, str, list]:
    """Zero-prior Deductive Closure Gain beam reranking over single-point candidates."""
    if len(candidates) <= 2:
        return False, "", candidates
    rerank_levels = min(max_levels, rerank_levels_cap)
    base_names = {n for n, _, _ in base_points}
    aux_nm = _next_aux_point_name(base_names)
    head = candidates[:probe_limit]
    tail = candidates[probe_limit:]

    c_branches = []
    for _, rule, pt, cons, _ in head:
        ep = [
            (k, [aux_nm if a == rule.aux_point else a for a in args])
            for k, args in cons
        ]
        c_branches.append(([(aux_nm, pt[0], pt[1])], ep))
    try:
        st, win_idx, scores, delta_keys = DDAR.score_ddar_multi_branches(
            base_points,
            seed_prems,
            goals,
            c_branches,
            rerank_levels,
            timeout_seconds=probe_timeout,
            return_keys=(coord_delta_keys_out is not None),
        )
    except Exception:
        return False, "", candidates
    if st == 1:
        rid = head[win_idx][1].rule_id if 0 <= win_idx < len(head) else "base_close"
        return True, rid, candidates
    if st == 0 and len(scores) == len(head):
        scored_head = []
        for idx, (cand, sc4) in enumerate(zip(head, scores)):
            ng_hi, ng, nb_hi, nb = sc4
            ck = _coord_key(cand[2])
            if coord_gain_out is not None:
                prev = coord_gain_out.get(ck)
                g_pair = (ng_hi * 4 + ng, nb_hi * 2 + nb)
                if prev is None or g_pair > prev:
                    coord_gain_out[ck] = g_pair
            if (
                coord_delta_keys_out is not None
                and idx < len(delta_keys)
                and delta_keys[idx]
            ):
                ks = set(delta_keys[idx])
                prev_k = coord_delta_keys_out.get(ck)
                if prev_k is None or len(ks) > len(prev_k):
                    coord_delta_keys_out[ck] = ks
            scored_head.append(((ng_hi, ng, nb_hi, nb, cand[0]), cand))
        scored_head.sort(key=lambda item: item[0], reverse=True)
        return False, "", [c for _, c in scored_head] + list(tail)
    return False, "", candidates


def _build_symmetric_groups(
    sym_groups_raw: dict[str, list],
    coords: dict[str, PointCoord],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
    sym_base_cap: int,
) -> list[_MultiBatch]:
    """Pack natural per-rule symmetric multi-aux-point groups (2..10 points).

    Interleaves two zero-prior statistical orderings:
      1. Selectivity-weighted score (``max(item[0])``)
      2. Generalizability / support score (``support * reverse_solve_rate``)
    so high-support general symmetric constructions are never starved by
    zero-trigger niche rules.
    """
    valid_items = [
        (rid, grp) for rid, grp in sym_groups_raw.items() if 2 <= len(grp) <= 10
    ]
    if not valid_items:
        return []
    by_selectivity = sorted(
        valid_items,
        key=lambda kv: max(item[0] for item in kv[1]),
        reverse=True,
    )
    by_support = sorted(
        valid_items,
        key=lambda kv: max(
            item[1].support * (item[1].reverse_solved / max(item[1].reverse_checked, 1))
            for item in kv[1]
        ),
        reverse=True,
    )
    interleaved: list[tuple[str, list]] = []
    seen_rids: set[str] = set()
    for pair in zip(by_selectivity, by_support):
        for rid, grp in pair:
            if rid not in seen_rids:
                seen_rids.add(rid)
                interleaved.append((rid, grp))
    batches: list[_MultiBatch] = []
    seen_sigs: set[frozenset[tuple[int, int]]] = set()
    for rid, grp in interleaved:
        sig = frozenset(_coord_key(item[2]) for item in grp)
        if len(sig) < 2 or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        pt_names = _next_aux_point_names(coords.keys(), len(grp))
        extra_pts, extra_prems = _pack_aux_items(
            base_prem_keys,
            [
                (nm, rule, pt_xy, inst_cons, inst_prems, None)
                for nm, (_, rule, pt_xy, inst_cons, inst_prems) in zip(pt_names, grp)
            ],
        )
        batches.append(
            (max(item[0] for item in grp), f"sym:{rid}", extra_pts, extra_prems)
        )
        if len(batches) >= sym_base_cap:
            break
    return batches


def _build_multi_point_batches(
    two_pt_rules: list[AuxRule],
    prem_strs: list[str],
    coords: dict[str, PointCoord],
    goal_pts: set[str],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
    *,
    top_k: int,
    match_budget: int,
) -> tuple[list[_MultiBatch], int]:
    """Match native k-point (k >= 2) Tier-2 rules and balance k=2 vs k>=3 batches."""
    exp_prems = expand_aux_premises(prem_strs)
    tgt_opts = build_match_options(
        extract_literals(Rule("p", tuple(exp_prems), (), ()))
    )
    prob_kinds = frozenset(f.split()[0] for f in exp_prems)
    seen_coords: set[tuple[tuple[int, int], ...]] = set()
    prem_cache: dict = {}
    max_k = max(1 + len(r.extra_aux) for r in two_pt_rules)
    nm_pool = _next_aux_point_names(coords.keys(), max_k)
    mp_batches: list[_MultiBatch] = []
    for r in two_pt_rules:
        aux_names = [r.aux_point] + [ax for ax, _ in r.extra_aux]
        nm_map = {ax: nm_pool[i] for i, ax in enumerate(aux_names)}
        hits = match_multi_point_aux_rule(
            r,
            exp_prems,
            coords,
            tgt_opts=tgt_opts,
            prob_kinds=prob_kinds,
            max_hits=4,
            match_budget=min(match_budget, 32),
            prem_match_cache=prem_cache,
        )
        for pts_list, cons_list, inst_prems in hits:
            sig = tuple(sorted(_coord_key(pt) for pt in pts_list))
            if sig in seen_coords:
                continue
            seen_coords.add(sig)
            extra_pts = [(nm_pool[i], pt[0], pt[1]) for i, pt in enumerate(pts_list)]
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
            sc = r.yield_per_trigger * (1.0 + 0.25 * len(matched_pts & goal_pts))
            mp_batches.append((sc, r.rule_id, extra_pts, extra_prems))
    mp_t1_cap = max(24, top_k // 16)
    if not mp_batches:
        return [], mp_t1_cap
    mp_batches.sort(key=lambda x: x[0], reverse=True)
    mp_base_cap = max(96, top_k // 4)
    k3_plus = [b for b in mp_batches if len(b[2]) >= 3]
    k2_only = [b for b in mp_batches if len(b[2]) < 3]
    k3_res = max(10, mp_t1_cap // 3)
    balanced = (
        k2_only[: mp_t1_cap - k3_res]
        + k3_plus[:k3_res]
        + k2_only[mp_t1_cap - k3_res : mp_base_cap]
        + k3_plus[k3_res : mp_base_cap // 2]
    )[:mp_base_cap]
    return balanced, mp_t1_cap


def _merge_two_batches(
    pts_a: list[tuple[str, float, float]],
    prems_a: list[tuple[str, list[str]]],
    pts_b: list[tuple[str, float, float]],
    prems_b: list[tuple[str, list[str]]],
    base_point_set: set[str],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
) -> tuple[list[tuple[str, float, float]], list[tuple[str, list[str]]]]:
    """Merge two disjoint multi-point batches, renaming ``pts_b`` to avoid name collisions."""
    nms_b = _next_aux_point_names(
        base_point_set | {nm for nm, _, _ in pts_a}, len(pts_b)
    )
    b_map = {old_nm: new_nm for (old_nm, _, _), new_nm in zip(pts_b, nms_b)}
    extra_pts = list(pts_a) + [(b_map[nm], x, y) for nm, x, y in pts_b]
    extra_prems = list(prems_a)
    seen_ep = set(base_prem_keys) | {(k, tuple(a)) for k, a in prems_a}
    for k, args in prems_b:
        mapped = tuple(b_map.get(a, a) for a in args)
        if (k, mapped) not in seen_ep:
            seen_ep.add((k, mapped))
            extra_prems.append((k, list(mapped)))
    return extra_pts, extra_prems


def _run_tier1_beam(
    ctx: _BranchContext,
    beam: list[tuple[str, list[tuple[str, float, float]], list[tuple[str, list[str]]]]],
    *,
    deadline: float,
    timeout: float,
) -> tuple[bool, str]:
    """Run full Tier-1 DDAR over a ranked beam of multi-point states until ``deadline``."""
    if ctx.compiled_tier1 is None or ctx.full_tier1_k <= 0:
        return False, ""
    for tag, e_pts, e_prems in beam:
        if time.perf_counter() > deadline:
            break
        try:
            ok_t1, _ = DDAR.run_ddar_with_compiled_theorems(
                ctx.problem_name,
                list(ctx.base_points) + e_pts,
                ctx.seed_prems + e_prems,
                ctx.goals,
                ctx.compiled_tier1,
                ctx.max_levels,
                ctx.branch_cfg,
                timeout_seconds=timeout,
            )
        except Exception:
            continue
        if ok_t1:
            return True, f"t1_{tag}"
    return False, ""


def _run_step4_pair_sweep(
    ctx: _BranchContext,
    beam_candidates: list,
    base_point_set: set[str],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
) -> tuple[bool, str]:
    """Step 4A: fast asymmetric pair sweep over Deductive-Gain beam roots."""
    n_roots = min(10, len(beam_candidates))
    n_partners = min(96, len(beam_candidates))
    nm_p1, nm_p2 = _next_aux_point_names(base_point_set, 2)
    seen_pair_coords: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    pair_batches: list[_MultiBatch] = []
    for i in range(n_roots):
        _, r1, pt1, cons1, prems1 = beam_candidates[i]
        k1 = _coord_key(pt1)
        for j in range(i + 1, n_partners):
            _, r2, pt2, cons2, prems2 = beam_candidates[j]
            k2 = _coord_key(pt2)
            if k1 == k2:
                continue
            pkey = (k1, k2) if k1 <= k2 else (k2, k1)
            if pkey in seen_pair_coords:
                continue
            seen_pair_coords.add(pkey)
            e_pts, e_prems = _pack_aux_items(
                base_prem_keys,
                [
                    (nm_p1, r1, pt1, cons1, prems1, None),
                    (nm_p2, r2, pt2, cons2, prems2, None),
                ],
            )
            beam_score = 1000.0 / (1.0 + i) + 200.0 / (1.0 + j)
            pair_batches.append(
                (beam_score, f"pair2:{r1.rule_id}+{r2.rule_id}", e_pts, e_prems)
            )
    if not pair_batches:
        return False, ""
    pair_batches.sort(key=lambda x: x[0], reverse=True)
    return ctx.run_multi(
        pair_batches,
        t1_cap=16,
        baseline_timeout=min(ctx.baseline_branch_seconds, 0.025),
    )


def _run_step4_sym_composition(
    ctx: _BranchContext,
    multi_batches: list[_MultiBatch],
    one_pt_rules: list[AuxRule],
    prem_strs: list[str],
    coords: dict[str, PointCoord],
    goal_pts: set[str],
    base_point_set: set[str],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
    base_prem_str_set: set[str],
) -> tuple[bool, str]:
    """Step 4B: symmetric-group composition (sym: -> derived -> 1-pt, and sym1 + sym2)."""
    empty_bank = _get_empty_ddar_bank()
    sym_step_batches: list[_MultiBatch] = []
    sym_expand = min(len(multi_batches), 6)
    for idx_s, (_, sym_tag, sym_pts, sym_prems) in enumerate(
        multi_batches[:sym_expand]
    ):
        coords_s = dict(coords)
        sym_names = set()
        for nm_s, sx, sy in sym_pts:
            coords_s[nm_s] = (sx, sy)
            sym_names.add(nm_s)
        sym_strs = [f"{k} {' '.join(args)}" for k, args in sym_prems]
        use_tier1_trace = ctx.compiled_tier1 is not None and idx_s < 2
        closed_ok, novel_derived_s = _extract_step4_derived_facts(
            ctx.problem_name,
            list(ctx.base_points) + list(sym_pts),
            (list(ctx.base_premises) if use_tier1_trace else ctx.seed_prems)
            + list(sym_prems),
            ctx.goals,
            ctx.compiled_tier1 if use_tier1_trace else empty_bank,
            ctx.max_levels,
            ctx.branch_cfg,
            base_prem_str_set | set(sym_strs),
            base_point_names=base_point_set,
            focus_points=sym_names,
            timeout_seconds=4.5 if use_tier1_trace else 0.06,
        )
        if closed_ok:
            return True, f"chain2_close:{sym_tag}"
        base_lemmas_s = [
            nf
            for nf in novel_derived_s
            if nf.split()[0] != "coll"
            and all(a in base_point_set for a in nf.split()[1:])
        ]
        step2_s = []
        if base_lemmas_s:
            step2_s.extend(
                generate_aux_candidates(
                    one_pt_rules,
                    base_lemmas_s,
                    coords_s,
                    goal_points=goal_pts,
                    top_k=8,
                    per_rule_limit=2,
                    rule_cap_override=1,
                    match_budget=128,
                    allow_coincident_novel=True,
                )
            )
        novel_sym = sym_strs + novel_derived_s
        if len(step2_s) < 16:
            seen_s2 = {_coord_key(it[2]) for it in step2_s}
            for cand_s in generate_aux_candidates(
                one_pt_rules,
                novel_sym + list(prem_strs),
                coords_s,
                goal_points=goal_pts,
                focus_points=sym_names,
                novel_premises=novel_sym,
                top_k=16,
                per_rule_limit=6,
                match_budget=96,
                allow_coincident_novel=True,
            ):
                ck = _coord_key(cand_s[2])
                if ck not in seen_s2:
                    seen_s2.add(ck)
                    step2_s.append(cand_s)
                if len(step2_s) >= 16:
                    break
        nm_next = _next_aux_point_name(coords_s.keys())
        sym_rank_bonus = 300.0 / (1.0 + idx_s)
        for s2_idx, (_, r2, pt2, cons2, prems2) in enumerate(step2_s[:8]):
            extra_pts_s, extra_prems_s = _pack_aux_items(
                base_prem_keys,
                [(nm_next, r2, pt2, cons2, prems2, None)],
                existing_pts=sym_pts,
                existing_prems=sym_prems,
            )
            sym_step_batches.append(
                (
                    sym_rank_bonus + 150.0 / (1.0 + s2_idx),
                    f"chain2_sym:{sym_tag}->{r2.rule_id}",
                    extra_pts_s,
                    extra_prems_s,
                )
            )

    # Pure-rule sym1 + sym2 composition (distinct top symmetric groups, <= 8 total pts)
    top_syms = multi_batches[:10]
    seen_sym_pair: set[frozenset[tuple[int, int]]] = set()
    for i in range(len(top_syms)):
        sc_a, tag_a, pts_a, prems_a = top_syms[i]
        sig_a = {_coord_key((x, y)) for _, x, y in pts_a}
        for j in range(i + 1, len(top_syms)):
            sc_b, tag_b, pts_b, prems_b = top_syms[j]
            sig_b = {_coord_key((x, y)) for _, x, y in pts_b}
            if sig_a & sig_b or len(pts_a) + len(pts_b) > 8:
                continue
            union_sig = frozenset(sig_a | sig_b)
            if union_sig in seen_sym_pair:
                continue
            seen_sym_pair.add(union_sig)
            extra_pts_ab, extra_prems_ab = _merge_two_batches(
                pts_a, prems_a, pts_b, prems_b, base_point_set, base_prem_keys
            )
            sym_step_batches.append(
                (
                    200.0 / (1.0 + i + j) + (sc_a + sc_b) * 0.5,
                    f"sym2:{tag_a}+{tag_b}",
                    extra_pts_ab,
                    extra_prems_ab,
                )
            )

    if not sym_step_batches:
        return False, ""
    sym_step_batches.sort(key=lambda x: x[0], reverse=True)
    return ctx.run_multi(
        sym_step_batches[:48],
        t1_cap=6,
        seed_prems=list(ctx.base_premises),
        branch_timeout=max(ctx.branch_seconds, 2.5),
    )


def _build_anchor_groups(
    candidates: list,
    coords: dict[str, PointCoord],
    goal_pts: set[str],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
    *,
    max_groups: int = 128,
) -> list[_MultiBatch]:
    """Group heterogeneous 1-pt candidates sharing a graph anchor point and construction signature.

    Zero human geometric priors: purely groups 2..6 distinct-coordinate candidates
    that share the same anchor vertex and identical construction predicate multiset
    (capturing multi-rule symmetric constructions missed by same-rule ``sym:`` groups).
    """
    buckets: dict[tuple[str, tuple[str, ...]], list] = {}
    for cand in candidates[:512]:
        _, rule, pt, cons, _ = cand
        ck = _coord_key(pt)
        cons_sig = tuple(sorted(k for k, _ in cons))
        anchors = {a for _, args in cons for a in args if a != rule.aux_point}
        for anc in anchors:
            key = (anc, cons_sig)
            grp = buckets.setdefault(key, [])
            if len(grp) < 6 and all(_coord_key(it[2]) != ck for it in grp):
                grp.append(cand)
    ranked = sorted(
        ((k, g) for k, g in buckets.items() if 2 <= len(g) <= 6),
        key=lambda kv: (
            1 if kv[0][0] in goal_pts else 0,
            sum(it[0] for it in kv[1]),
        ),
        reverse=True,
    )
    batches: list[_MultiBatch] = []
    seen_sigs: set[frozenset[tuple[int, int]]] = set()
    for (anc, cons_sig), grp in ranked:
        sig = frozenset(_coord_key(it[2]) for it in grp)
        if len(sig) < 2 or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        pt_names = _next_aux_point_names(coords.keys(), len(grp))
        extra_pts, extra_prems = _pack_aux_items(
            base_prem_keys,
            [
                (nm, rule, pt_xy, inst_cons, inst_prems, None)
                for nm, (_, rule, pt_xy, inst_cons, inst_prems) in zip(pt_names, grp)
            ],
        )
        batches.append(
            (
                sum(it[0] for it in grp),
                f"anchor:{anc}_{'+'.join(cons_sig)}",
                extra_pts,
                extra_prems,
            )
        )
        if len(batches) >= max_groups:
            break
    return batches


def _run_step5_synergy_beam(
    ctx: _BranchContext,
    beam_candidates: list,
    multi_batches: list[_MultiBatch],
    step_rules: list[AuxRule],
    prem_strs: list[str],
    coords: dict[str, PointCoord],
    goal_pts: set[str],
    base_point_set: set[str],
    base_prem_keys: set[tuple[str, tuple[str, ...]]],
    base_prem_str_set: set[str],
    coord_delta_keys: dict[tuple[int, int], set[int]],
    sym_scored_cache: list[
        tuple[tuple[int, int, int, int, float], _MultiBatch, set[int]]
    ],
    *,
    budget_seconds: float = 45.0,
) -> tuple[bool, str]:
    """Phase 5: C++ Batch-Accelerated Stateful Synergy Beam (Depth 2 -> Depth 3 + Sym-Synergy).

    Uses ``DDAR.score_ddar_multi_branches`` to evaluate hundreds of multi-point
    candidates in milliseconds (zero Python/C++ fact serialization), ranking states
    by integer-key cross-point synergy ``len(K_new - K_prev - K_solo)``.
    """
    if len(beam_candidates) < 2 and not multi_batches:
        return False, ""
    t0 = time.perf_counter()
    empty_bank = _get_empty_ddar_bank()

    # Keep only active roots (produced novel base facts) plus top fallback
    active_roots = [
        c for c in beam_candidates[:48] if coord_delta_keys.get(_coord_key(c[2]))
    ]
    if len(active_roots) < 12:
        seen_r = {_coord_key(c[2]) for c in active_roots}
        for c in beam_candidates[:24]:
            ck = _coord_key(c[2])
            if ck not in seen_r:
                seen_r.add(ck)
                active_roots.append(c)
            if len(active_roots) >= 16:
                break
    top_partners = (
        active_roots[:32] if len(active_roots) >= 16 else beam_candidates[:32]
    )

    # Part 5A: Depth-2 batch generation across top 16 active roots (causal + parallel)
    d2_cands = []
    seen_d2_sigs: set[frozenset[tuple[int, int]]] = set()
    for c1 in active_roots[:16]:
        if time.perf_counter() - t0 > budget_seconds * 0.25:
            break
        _, r1, pt1, cons1, prems1 = c1
        k1 = _coord_key(pt1)
        nm1, nm2 = _next_aux_point_names(base_point_set, 2)
        coords1 = dict(coords)
        coords1[nm1] = pt1
        added1 = [
            (k, [nm1 if a == r1.aux_point else a for a in args]) for k, args in cons1
        ]
        added1_strs = [f"{k} {' '.join(a)}" for k, a in added1]
        closed1, novel_d1 = _extract_step4_derived_facts(
            ctx.problem_name,
            list(ctx.base_points) + [(nm1, pt1[0], pt1[1])],
            ctx.seed_prems + added1,
            ctx.goals,
            empty_bank,
            ctx.max_levels,
            ctx.branch_cfg,
            base_prem_str_set | set(added1_strs),
            base_point_names=base_point_set,
            focus_points={nm1},
            timeout_seconds=0.025,
        )
        if closed1:
            return True, f"syn1_close:{r1.rule_id}"
        novel1 = added1_strs + novel_d1
        causal_cands = generate_aux_candidates(
            step_rules,
            novel1 + list(prem_strs),
            coords1,
            goal_points=goal_pts,
            focus_points={nm1},
            novel_premises=novel1,
            top_k=16,
            per_rule_limit=4,
            match_budget=80,
            allow_coincident_novel=True,
        )
        children = [("causal", c) for c in causal_cands[:12]] + [
            ("par", c) for c in top_partners[:24]
        ]
        for kind_tag, c2 in children:
            _, r2, pt2, cons2, prems2 = c2
            k2 = _coord_key(pt2)
            if k2 == k1:
                continue
            sig = frozenset((k1, k2))
            if sig in seen_d2_sigs:
                continue
            seen_d2_sigs.add(sig)
            e_pts, e_prems = _pack_aux_items(
                base_prem_keys,
                [
                    (nm1, r1, pt1, cons1, prems1, None),
                    (nm2, r2, pt2, cons2, prems2, None),
                ],
            )
            d2_cands.append(
                (
                    f"syn2_{kind_tag}:{r1.rule_id}+{r2.rule_id}",
                    e_pts,
                    e_prems,
                    sig,
                    k1,
                    k2,
                    kind_tag,
                )
            )

    d2_beam = []
    if d2_cands:
        st2, win2, sc2_list, keys2_list = DDAR.score_ddar_multi_branches(
            ctx.base_points,
            ctx.seed_prems,
            ctx.goals,
            [(pts, ep) for _, pts, ep, _, _, _, _ in d2_cands],
            6,
            timeout_seconds=0.015,
            return_keys=True,
        )
        if st2 == 1:
            win_tag = d2_cands[win2][0] if 0 <= win2 < len(d2_cands) else "syn2_base"
            return True, f"{win_tag}_base"
        if st2 == 0 and len(sc2_list) == len(d2_cands):
            for (tag2, e_pts, e_prems, sig, k1, k2, kind_tag), sc4, ks2 in zip(
                d2_cands, sc2_list, keys2_list
            ):
                kset2 = set(ks2)
                syn_cnt = len(
                    kset2
                    - coord_delta_keys.get(k1, set())
                    - coord_delta_keys.get(k2, set())
                )
                if syn_cnt > 0 or kind_tag == "causal":
                    ng_hi, ng, nb_hi, nb = sc4
                    rank_key = (syn_cnt > 0, ng_hi, syn_cnt, ng, nb_hi, nb)
                    d2_beam.append((rank_key, tag2, e_pts, e_prems, kset2, sig))
            d2_beam.sort(key=lambda x: x[0], reverse=True)
            ok_t1, tag_t1 = _run_tier1_beam(
                ctx,
                [
                    (tag2, e_pts, e_prems)
                    for _, tag2, e_pts, e_prems, _, _ in d2_beam[:20]
                ],
                deadline=t0 + budget_seconds * 0.48,
                timeout=max(ctx.branch_seconds, 0.18),
            )
            if ok_t1:
                return True, tag_t1

    # Part 5B: Sym-Group Synergy (reuse C++ sym_scored_cache — zero redundant probing!)
    if sym_scored_cache and time.perf_counter() - t0 < budget_seconds * 0.72:
        sym_cands = []
        seen_sym_syn: set[frozenset[tuple[int, int]]] = set()
        top_sp = sym_scored_cache[:10]
        for i in range(len(top_sp)):
            _, (_, tag_a, pts_a, prems_a), ks_a = top_sp[i]
            sig_a = {_coord_key((x, y)) for _, x, y in pts_a}
            for j in range(i + 1, len(top_sp)):
                _, (_, tag_b, pts_b, prems_b), ks_b = top_sp[j]
                sig_b = {_coord_key((x, y)) for _, x, y in pts_b}
                if sig_a & sig_b or len(pts_a) + len(pts_b) > 10:
                    continue
                usig = frozenset(sig_a | sig_b)
                if usig in seen_sym_syn:
                    continue
                seen_sym_syn.add(usig)
                e_pts_ab, e_prems_ab = _merge_two_batches(
                    pts_a, prems_a, pts_b, prems_b, base_point_set, base_prem_keys
                )
                sym_cands.append(
                    (f"syn_sym2:{tag_a}+{tag_b}", e_pts_ab, e_prems_ab, ks_a, ks_b)
                )
        for _, (_, sym_tag, sym_pts, sym_prems), ks_s in top_sp[:8]:
            sig_s = {_coord_key((x, y)) for _, x, y in sym_pts}
            nm_next = _next_aux_point_name(
                base_point_set | {nm for nm, _, _ in sym_pts}
            )
            for c_n in top_partners[:16]:
                _, r_n, pt_n, cons_n, prems_n = c_n
                k_n = _coord_key(pt_n)
                if k_n in sig_s:
                    continue
                usig = frozenset(sig_s | {k_n})
                if usig in seen_sym_syn:
                    continue
                seen_sym_syn.add(usig)
                e_pts_n, e_prems_n = _pack_aux_items(
                    base_prem_keys,
                    [(nm_next, r_n, pt_n, cons_n, prems_n, None)],
                    existing_pts=sym_pts,
                    existing_prems=sym_prems,
                )
                sym_cands.append(
                    (
                        f"syn_sym1:{sym_tag}+{r_n.rule_id}",
                        e_pts_n,
                        e_prems_n,
                        ks_s,
                        coord_delta_keys.get(k_n, set()),
                    )
                )
        if sym_cands:
            st_s, win_s, sc_s_list, keys_s_list = DDAR.score_ddar_multi_branches(
                ctx.base_points,
                ctx.seed_prems,
                ctx.goals,
                [(pts, ep) for _, pts, ep, _, _ in sym_cands],
                6,
                timeout_seconds=0.02,
                return_keys=True,
            )
            if st_s == 1:
                wtag = sym_cands[win_s][0] if 0 <= win_s < len(sym_cands) else "syn_sym"
                return True, f"{wtag}_base"
            if st_s == 0 and len(sc_s_list) == len(sym_cands):
                sym_syn_beam = []
                for (tag_ss, e_pts_ss, e_prems_ss, ks_a, ks_b), sc4, ks_ab in zip(
                    sym_cands, sc_s_list, keys_s_list
                ):
                    syn_cnt = len(set(ks_ab) - ks_a - ks_b)
                    if syn_cnt > 0:
                        ng_hi, ng, nb_hi, nb = sc4
                        sym_syn_beam.append(
                            (
                                (ng_hi, syn_cnt, ng, nb_hi, nb),
                                tag_ss,
                                e_pts_ss,
                                e_prems_ss,
                            )
                        )
                sym_syn_beam.sort(key=lambda x: x[0], reverse=True)
                ok_t1, tag_t1 = _run_tier1_beam(
                    ctx,
                    [
                        (tag_ss, e_pts_ss, e_prems_ss)
                        for _, tag_ss, e_pts_ss, e_prems_ss in sym_syn_beam[:16]
                    ],
                    deadline=t0 + budget_seconds * 0.78,
                    timeout=max(ctx.branch_seconds, 0.22),
                )
                if ok_t1:
                    return True, tag_t1

    # Part 5C: Depth-3 batch expansion from top 8 highest-synergy Depth-2 states
    if d2_beam and time.perf_counter() - t0 < budget_seconds * 0.90:
        d3_cands = []
        seen_d3_sigs: set[frozenset[tuple[int, int]]] = set()
        for _, tag2, pts2, prems2, ks2, sig2 in d2_beam[:8]:
            nm3 = _next_aux_point_name(base_point_set | {nm for nm, _, _ in pts2})
            for c3 in top_partners[:20]:
                _, r3, pt3, cons3, p3 = c3
                k3 = _coord_key(pt3)
                if k3 in sig2:
                    continue
                sig3 = sig2 | {k3}
                if sig3 in seen_d3_sigs:
                    continue
                seen_d3_sigs.add(sig3)
                e_pts3, e_prems3 = _pack_aux_items(
                    base_prem_keys,
                    [(nm3, r3, pt3, cons3, p3, None)],
                    existing_pts=pts2,
                    existing_prems=prems2,
                )
                d3_cands.append(
                    (
                        f"syn3_par:{tag2}+{r3.rule_id}",
                        e_pts3,
                        e_prems3,
                        ks2,
                        coord_delta_keys.get(k3, set()),
                    )
                )
        if d3_cands:
            st3, win3, sc3_list, keys3_list = DDAR.score_ddar_multi_branches(
                ctx.base_points,
                ctx.seed_prems,
                ctx.goals,
                [(pts, ep) for _, pts, ep, _, _ in d3_cands],
                6,
                timeout_seconds=0.015,
                return_keys=True,
            )
            if st3 == 1:
                wtag = d3_cands[win3][0] if 0 <= win3 < len(d3_cands) else "syn3_base"
                return True, f"{wtag}_base"
            if st3 == 0 and len(sc3_list) == len(d3_cands):
                d3_beam = []
                for (tag3, e_pts3, e_prems3, ks2, ks3_solo), sc4, ks3 in zip(
                    d3_cands, sc3_list, keys3_list
                ):
                    syn_cnt = len(set(ks3) - ks2 - ks3_solo)
                    if syn_cnt > 0:
                        ng_hi, ng, nb_hi, nb = sc4
                        d3_beam.append(
                            ((ng_hi, syn_cnt, ng, nb_hi, nb), tag3, e_pts3, e_prems3)
                        )
                d3_beam.sort(key=lambda x: x[0], reverse=True)
                ok_t1, tag_t1 = _run_tier1_beam(
                    ctx,
                    [
                        (tag3, e_pts3, e_prems3)
                        for _, tag3, e_pts3, e_prems3 in d3_beam[:12]
                    ],
                    deadline=t0 + budget_seconds,
                    timeout=max(ctx.branch_seconds, 0.18),
                )
                if ok_t1:
                    return True, tag_t1
    return False, ""
