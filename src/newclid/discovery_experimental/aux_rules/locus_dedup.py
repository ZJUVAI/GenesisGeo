"""Pass T2-2: self-witness Gauss-Newton locus deduplication for Tier-2 aux rules."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..extraction import normalize_fact, point_names
from ..rules import parse_predicate
from .geometry import PointCoord, expand_aux_premises
from .model import AuxRule


def _point_in_set(pt: PointCoord, pts: list[PointCoord], tol2: float = 1e-8) -> bool:
    px, py = pt
    return any((px - qx) ** 2 + (py - qy) ** 2 < tol2 for qx, qy in pts)


def _point_sets_equal(
    a: list[PointCoord], b: list[PointCoord], tol2: float = 1e-8
) -> bool:
    return all(_point_in_set(pt, b, tol2) for pt in a) and all(
        _point_in_set(pt, a, tol2) for pt in b
    )


def _pred_residuals(kind: str, pts_xy: list[tuple[float, float]]) -> list[float]:
    if kind == "coll":
        (x0, y0), (x1, y1), (x2, y2) = pts_xy
        return [(x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)]
    if kind == "midp":
        (xm, ym), (x0, y0), (x1, y1) = pts_xy
        return [2 * xm - x0 - x1, 2 * ym - y0 - y1]
    if kind == "para":
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts_xy
        return [(x1 - x0) * (y3 - y2) - (y1 - y0) * (x3 - x2)]
    if kind == "perp":
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts_xy
        return [(x1 - x0) * (x3 - x2) + (y1 - y0) * (y3 - y2)]
    if kind == "cong":
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts_xy
        return [(x1 - x0) ** 2 + (y1 - y0) ** 2 - ((x3 - x2) ** 2 + (y3 - y2) ** 2)]
    if kind == "circle":
        (xo, yo), (x0, y0), (x1, y1), (x2, y2) = pts_xy
        r0 = (x0 - xo) ** 2 + (y0 - yo) ** 2
        return [
            (x1 - xo) ** 2 + (y1 - yo) ** 2 - r0,
            (x2 - xo) ** 2 + (y2 - yo) ** 2 - r0,
        ]
    if kind == "cyclic":
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts_xy
        u = (x1 - x0, y1 - y0)
        v = (x2 - x0, y2 - y0)
        w = (x3 - x0, y3 - y0)
        du = u[0] ** 2 + u[1] ** 2
        dv = v[0] ** 2 + v[1] ** 2
        dw = w[0] ** 2 + w[1] ** 2
        return [
            du * (v[0] * w[1] - v[1] * w[0])
            - dv * (u[0] * w[1] - u[1] * w[0])
            + dw * (u[0] * v[1] - u[1] * v[0])
        ]
    if kind == "eqratio":
        segs = [
            (pts_xy[i + 1][0] - pts_xy[i][0]) ** 2
            + (pts_xy[i + 1][1] - pts_xy[i][1]) ** 2
            for i in range(0, 8, 2)
        ]
        return [segs[0] * segs[3] - segs[1] * segs[2]]
    if kind == "eqangle":
        vecs = [
            (pts_xy[i + 1][0] - pts_xy[i][0], pts_xy[i + 1][1] - pts_xy[i][1])
            for i in range(0, 8, 2)
        ]
        c1 = vecs[0][0] * vecs[1][1] - vecs[0][1] * vecs[1][0]
        d1 = vecs[0][0] * vecs[1][0] + vecs[0][1] * vecs[1][1]
        c2 = vecs[2][0] * vecs[3][1] - vecs[2][1] * vecs[3][0]
        d2 = vecs[2][0] * vecs[3][0] + vecs[2][1] * vecs[3][1]
        return [c1 * d2 - d1 * c2]
    return [0.0]


def _synthesize_witness_diagrams(
    prems: tuple[str, ...], *, n_trials: int = 2, seed: int = 42
) -> list[dict[str, PointCoord]]:
    """Synthesize generic non-degenerate coordinate realizations for a Tier-2 premise tuple."""
    pts = sorted({p for f in prems for p in point_names(f)})
    if not pts:
        return []
    parsed = [parse_predicate(f) for f in prems]
    idx_map = {p: i for i, p in enumerate(pts)}
    rng = np.random.default_rng(seed)
    diags: list[dict[str, PointCoord]] = []
    for _ in range(n_trials * 5):
        if len(diags) >= n_trials:
            break
        z = rng.uniform(-3.0, 3.0, size=2 * len(pts))
        z[0], z[1] = 0.0, 0.0
        if len(pts) >= 2:
            z[2], z[3] = 2.0, 0.0

        def _eval_f(vec):
            res: list[float] = []
            for k, args in parsed:
                res.extend(
                    _pred_residuals(
                        k,
                        [
                            (float(vec[2 * idx_map[a]]), float(vec[2 * idx_map[a] + 1]))
                            for a in args
                        ],
                    )
                )
            return np.array(res, dtype=float)

        ok = False
        for _it in range(35):
            r0 = _eval_f(z)
            err = float(np.max(np.abs(r0))) if len(r0) else 0.0
            if err < 1e-11:
                ok = True
                break
            eps = 1e-7
            jac = np.zeros((len(r0), len(z)))
            for j in range(4, len(z)):
                zp = z.copy()
                zp[j] += eps
                jac[:, j] = (_eval_f(zp) - r0) / eps
            dz, *_ = np.linalg.lstsq(jac, -r0, rcond=1e-9)
            z = z + dz
        if ok:
            coords = {
                p: (float(z[2 * i]), float(z[2 * i + 1])) for i, p in enumerate(pts)
            }
            vals = list(coords.values())
            if all(
                (vals[i][0] - vals[j][0]) ** 2 + (vals[i][1] - vals[j][1]) ** 2 > 0.02
                for i in range(len(vals))
                for j in range(i + 1, len(vals))
            ):
                diags.append(coords)
    return diags


def _t2_2_dedup_bucket_chunk(buckets, ranked_all) -> list[str]:
    """Ray worker: strictly acyclic 1-pt geometric locus dedup per premise bucket."""
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule
    from .runtime import match_aux_rule

    subsumed_ids: list[str] = []
    for _bp, ep, diags, target_ranks in buckets:
        opts = build_match_options(extract_literals(Rule("w", ep, (), ())))
        pkinds = frozenset(x.split()[0] for x in ep if x)
        pc0, pc1 = {}, {}
        pts_cache: dict[str, tuple[list[PointCoord], list[PointCoord]]] = {}

        def _pts(rule: AuxRule) -> tuple[list[PointCoord], list[PointCoord]]:
            c = pts_cache.get(rule.rule_id)
            if c is not None:
                return c
            res = []
            for co, pc in ((diags[0], pc0), (diags[1], pc1)):
                uniq: list[PointCoord] = []
                for pt, _, _ in match_aux_rule(
                    rule,
                    ep,
                    co,
                    tgt_opts=opts,
                    prob_kinds=pkinds,
                    max_hits=64,
                    match_budget=128,
                    prem_match_cache=pc,
                ):
                    if not _point_in_set(pt, uniq):
                        uniq.append(pt)
                res.append(uniq)
            pair = (res[0], res[1])
            pts_cache[rule.rule_id] = pair
            return pair

        max_target_rank = max(target_ranks)
        # Pre-filter candidate covering rules once for this premise bucket
        eligible = [
            (r_idx, r_obj)
            for r_idx, (r_obj, r_kinds) in enumerate(ranked_all[:max_target_rank])
            if r_kinds <= pkinds
        ]
        for b_rank in target_ranks:
            b = ranked_all[b_rank][0]
            b0, b1 = _pts(b)
            if not b0 or not b1:
                continue
            u0, u1 = list(b0), list(b1)
            for a_rank, a in eligible:
                if a_rank >= b_rank:
                    break
                a0, a1 = _pts(a)
                if u0 and a0:
                    u0 = [pt for pt in u0 if not _point_in_set(pt, a0)]
                if u1 and a1:
                    u1 = [pt for pt in u1 if not _point_in_set(pt, a1)]
                if not u0 and not u1:
                    subsumed_ids.append(b.rule_id)
                    break
    return subsumed_ids


def _self_witness_locus_dedup(
    one_pt: list[AuxRule], multi_pt: list[AuxRule], *, workers: int = 1
) -> tuple[list[AuxRule], list[AuxRule]]:
    """Pass T2-2: Strictly lossless DDAR-closed geometric locus dedup (including sym:1-pt -> k-pt)."""
    from ...api import DDAR
    from ...configs import load_solver_config
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule
    from .runtime import (
        _STEP4_DERIVED_KINDS,
        match_aux_rule,
        match_multi_point_aux_rule,
    )

    empty_bank = DDAR.compile_custom_theorems([])
    ddar_cfg = dict(
        load_solver_config(),
        verdict_only=False,
        export_goal_proofs_only=False,
        goal_proofs_only=False,
        skip_unsolved_export=False,
    )

    distinct_prems = sorted({r.premises for r in (*one_pt, *multi_pt)})
    synth_map: dict[tuple[str, ...], list[dict[str, PointCoord]]] = {}
    exp_map: dict[tuple[str, ...], tuple[str, ...]] = {}
    opts_map: dict[tuple[str, ...], tuple[tuple[str, ...], object, frozenset[str]]] = {}
    prem_caches: dict[tuple[str, ...], tuple[dict, dict]] = {}
    for idx, p in enumerate(distinct_prems):
        ep_set = set(expand_aux_premises(p))
        ds = _synthesize_witness_diagrams(p, n_trials=2, seed=1000 + idx)
        if len(ds) == 2:
            synth_map[p] = ds
            pts = [(n, float(xy[0]), float(xy[1])) for n, xy in ds[0].items()]
            if len(pts) >= 2:
                p_prems = [(k, list(a)) for k, a in map(parse_predicate, p)]
                dummy_goal = [("cong", [pts[0][0], pts[0][0], pts[0][0], pts[1][0]])]
                _, trace = DDAR.run_ddar_with_compiled_theorems(
                    "w",
                    pts,
                    p_prems,
                    dummy_goal,
                    empty_bank,
                    8,
                    ddar_cfg,
                    timeout_seconds=0.04,
                )
                if isinstance(trace, list):
                    for entry in trace:
                        if (
                            entry
                            and isinstance(entry[0], (list, tuple))
                            and len(entry[0]) >= 3
                            and entry[0][0] in _STEP4_DERIVED_KINDS
                        ):
                            ep_set.add(normalize_fact(" ".join(entry[0])))
        ep = tuple(sorted(ep_set))
        exp_map[p] = ep
        opts_map[p] = (
            ep,
            build_match_options(extract_literals(Rule("w", ep, (), ()))),
            frozenset(x.split()[0] for x in ep if x),
        )
        prem_caches[p] = ({}, {})

    a1_hits_cache: dict[
        tuple[str, tuple[str, ...]], list[tuple[list[PointCoord], int]]
    ] = {}

    def _get_a1_pts(
        rule: AuxRule, bp: tuple[str, ...]
    ) -> list[tuple[list[PointCoord], int]]:
        key = (rule.rule_id, bp)
        cached = a1_hits_cache.get(key)
        if cached is not None:
            return cached
        ep, opts, pkinds = opts_map[bp]
        diags = synth_map[bp]
        pc0, pc1 = prem_caches[bp]
        out: list[tuple[list[PointCoord], int]] = []
        for co, pc in ((diags[0], pc0), (diags[1], pc1)):
            uniq: list[PointCoord] = []
            bindings: set[frozenset] = set()
            for pt, _, inst_prems in match_aux_rule(
                rule,
                ep,
                co,
                tgt_opts=opts,
                prob_kinds=pkinds,
                max_hits=64,
                match_budget=128,
                prem_match_cache=pc,
            ):
                bindings.add(frozenset(inst_prems))
                if not _point_in_set(pt, uniq):
                    uniq.append(pt)
            out.append((uniq, len(bindings)))
        a1_hits_cache[key] = out
        return out

    # 1-pt geometric locus dedup (Ray-parallel by premise bucket when workers > 1)
    from ..ray_backend import is_ray_enabled, ray_map_chunks

    ordered_r1 = sorted(
        one_pt,
        key=lambda r: (
            len(exp_map[r.premises]),
            len(r.premises),
            -r.yield_per_trigger,
            -r.support,
            r.rule_id,
        ),
    )
    if is_ray_enabled() and workers > 1 and len(ordered_r1) > 128:
        ranked_all = [
            (r, frozenset(x.split()[0] for x in r.premises)) for r in ordered_r1
        ]
        by_bp: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for rank_i, r in enumerate(ordered_r1):
            if r.premises in synth_map:
                by_bp[r.premises].append(rank_i)
        buckets = [
            (bp, exp_map[bp], synth_map[bp], ranks) for bp, ranks in by_bp.items()
        ]
        n_ch = min(workers, len(buckets))
        chunks = [buckets[i::n_ch] for i in range(n_ch)]
        sub_ids: set[str] = set()
        for res in ray_map_chunks(
            _t2_2_dedup_bucket_chunk,
            chunks,
            workers=workers,
            state=ranked_all,
            pass_state=True,
            ordered=False,
        ):
            sub_ids.update(res)
        kept_r1 = [r for r in ordered_r1 if r.rule_id not in sub_ids]
        kept_r1_meta = [
            (r, frozenset(x.split()[0] for x in r.premises)) for r in kept_r1
        ]
    else:
        kept_r1 = []
        kept_r1_meta = []
        for b in ordered_r1:
            diags = synth_map.get(b.premises)
            if not diags:
                kept_r1.append(b)
                kept_r1_meta.append((b, frozenset(x.split()[0] for x in b.premises)))
                continue
            b_pts = _get_a1_pts(b, b.premises)
            if not all(pts for pts, _ in b_pts):
                kept_r1.append(b)
                kept_r1_meta.append((b, frozenset(x.split()[0] for x in b.premises)))
                continue
            _, _, pkinds = opts_map[b.premises]
            uncov_0 = list(b_pts[0][0])
            uncov_1 = list(b_pts[1][0])
            sub = False
            for a, a_kinds in kept_r1_meta:
                if not (a_kinds <= pkinds):
                    continue
                a_pts = _get_a1_pts(a, b.premises)
                if uncov_0 and a_pts[0][0]:
                    uncov_0 = [
                        pt for pt in uncov_0 if not _point_in_set(pt, a_pts[0][0])
                    ]
                if uncov_1 and a_pts[1][0]:
                    uncov_1 = [
                        pt for pt in uncov_1 if not _point_in_set(pt, a_pts[1][0])
                    ]
                if not uncov_0 and not uncov_1:
                    sub = True
                    break
            if not sub:
                kept_r1.append(b)
                kept_r1_meta.append((b, frozenset(x.split()[0] for x in b.premises)))

    # k-pt geometric locus dedup (sym:1-pt -> k-pt first, then within k)
    kept_rk: list[AuxRule] = []
    kept_rk_meta_by_k: dict[int, list[tuple[AuxRule, frozenset[str]]]] = defaultdict(
        list
    )
    for b in sorted(
        multi_pt,
        key=lambda r: (
            len(exp_map[r.premises]),
            len(r.premises),
            -r.yield_per_trigger,
            -r.support,
            r.rule_id,
        ),
    ):
        k_val = 1 + len(b.extra_aux)
        diags = synth_map.get(b.premises)
        if not diags:
            kept_rk.append(b)
            kept_rk_meta_by_k[k_val].append(
                (b, frozenset(x.split()[0] for x in b.premises))
            )
            continue
        exp_p, opts, pkinds = opts_map[b.premises]
        pc0, pc1 = prem_caches[b.premises]
        b_sets = [
            [
                pts_list
                for pts_list, _, _ in match_multi_point_aux_rule(
                    b,
                    exp_p,
                    co,
                    tgt_opts=opts,
                    prob_kinds=pkinds,
                    max_hits=16,
                    match_budget=64,
                    prem_match_cache=pc,
                )
            ]
            for co, pc in ((diags[0], pc0), (diags[1], pc1))
        ]
        if not all(b_sets):
            kept_rk.append(b)
            kept_rk_meta_by_k[k_val].append(
                (b, frozenset(x.split()[0] for x in b.premises))
            )
            continue
        sub = False
        for a, a_kinds in kept_r1_meta:
            if not (a_kinds <= pkinds):
                continue
            a_pts = _get_a1_pts(a, b.premises)
            if all(
                2 <= len(a_pts[di][0]) <= 6
                and len(a_pts[di][0]) == k_val
                and a_pts[di][1] >= k_val
                and all(_point_sets_equal(b_tup, a_pts[di][0]) for b_tup in b_sets[di])
                for di in (0, 1)
            ):
                sub = True
                break
        if not sub:
            for a, a_kinds in kept_rk_meta_by_k[k_val]:
                if not (a_kinds <= pkinds):
                    continue
                ok = True
                for di_idx, (co, pc) in enumerate(((diags[0], pc0), (diags[1], pc1))):
                    a_sets = [
                        pts_list
                        for pts_list, _, _ in match_multi_point_aux_rule(
                            a,
                            exp_p,
                            co,
                            tgt_opts=opts,
                            prob_kinds=pkinds,
                            max_hits=16,
                            match_budget=64,
                            prem_match_cache=pc,
                        )
                    ]
                    if not all(
                        any(_point_sets_equal(b_tup, a_tup) for a_tup in a_sets)
                        for b_tup in b_sets[di_idx]
                    ):
                        ok = False
                        break
                if ok:
                    sub = True
                    break
        if not sub:
            kept_rk.append(b)
            kept_rk_meta_by_k[k_val].append(
                (b, frozenset(x.split()[0] for x in b.premises))
            )

    return kept_r1, kept_rk
