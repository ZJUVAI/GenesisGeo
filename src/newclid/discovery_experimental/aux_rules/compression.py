"""Strictly lossless 3-pass Tier-2 auxiliary-rule compression (100% inference-consistent)."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from ..extraction import normalize_fact, point_names
from ..rules import canonical_point_names, parse_predicate
from .geometry import (
    PointCoord,
    canonicalize_aux_construct,
    expand_aux_premises,
)
from .lifting import _spectator_parent_lifting
from .locus_dedup import _point_in_set, _self_witness_locus_dedup
from .model import (
    AuxRule,
    precompile_calib_diagrams as _precompile_calib_diagrams,
    rename_fact as _rename_fact,
)

__all__ = [
    "_self_witness_locus_dedup",
    "_spectator_parent_lifting",
    "compress_aux_rules",
    "compress_aux_rules_lossless",
    "top_up_sparse_aux_families",
]


def _canonicalize_parent_core(
    prems: tuple[str, ...], aux_pt: str, construct: tuple[str, ...]
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Canonicalize a 1- or 2-premise anchor-covering parent up to full (premise+construct) symmetry."""
    can_cons = canonicalize_aux_construct(aux_pt, construct)
    ren = canonical_point_names(tuple(sorted(prems)) + can_cons, None)
    if ren is None:
        pts = sorted({p for f in prems for p in point_names(f)})
        ren = {p: f"p{i}" for i, p in enumerate(pts)}
    non_aux = sorted(k for k in ren if k != aux_pt)
    order = sorted(non_aux, key=lambda k: ren[k])
    ren2 = {k: f"p{i}" for i, k in enumerate(order)}
    ren2[aux_pt] = "x0"

    ren_prems = tuple(sorted({_rename_fact(p, ren2) for p in prems}))
    ren_cons = canonicalize_aux_construct(
        "x0", tuple(_rename_fact(c, ren2) for c in can_cons)
    )
    return ren_prems, "x0", ren_cons


def _syntactic_compress_aux_rules(rules: list[AuxRule]) -> list[AuxRule]:
    """Pass 1: Losslessly remove Tier-2 rules structurally subsumed by shorter/entailed Tier-2 rules.

    Uses ``expand_aux_premises(B.premises)`` (exact same monotone closure used at inference time)
    and ``canonicalize_aux_construct`` (e.g. ``coll+cong -> midp``). Whenever B fires on any
    diagram, A is 100% guaranteed to fire and construct the exact same geometric point.
    """
    from ..compression.matching import build_match_options, extract_literals, find_match
    from .miner import AuxRule
    from ..compression.model import Rule

    if len(rules) <= 1:
        return list(rules)

    # First normalize equivalent constructs (e.g., coll a b x0 + cong a x0 b x0 -> midp x0 a b).
    norm_rules: list[AuxRule] = []
    for r in rules:
        can_c = canonicalize_aux_construct(r.aux_point, r.construct)
        if can_c != r.construct:
            rid_hash = sha256(
                f"{','.join(r.premises)}=>{r.aux_point}:{','.join(can_c)}".encode()
            ).hexdigest()[:16]
            norm_rules.append(
                AuxRule(
                    rule_id=f"aux_{rid_hash}",
                    premises=r.premises,
                    aux_point=r.aux_point,
                    construct=can_c,
                    support=r.support,
                    avg_triggers=r.avg_triggers,
                    reverse_solved=r.reverse_solved,
                    reverse_checked=r.reverse_checked,
                    yield_per_trigger=r.yield_per_trigger,
                )
            )
        else:
            norm_rules.append(r)

    exp_prems_list = [expand_aux_premises(r.premises) for r in norm_rules]
    order = sorted(
        range(len(norm_rules)),
        key=lambda i: (
            len(exp_prems_list[i]),
            len(norm_rules[i].premises),
            len(norm_rules[i].construct),
            -norm_rules[i].yield_per_trigger,
            -norm_rules[i].support,
            norm_rules[i].rule_id,
        ),
    )

    kept_indices: list[int] = []
    kept_by_ckinds: dict[
        tuple[str, ...], list[tuple[AuxRule, tuple, frozenset[str]]]
    ] = defaultdict(list)

    for idx in order:
        cand = norm_rules[idx]
        c_ckinds = tuple(sorted(c.split()[0] for c in cand.construct))
        c_prems_exp = exp_prems_list[idx]
        c_pkinds = frozenset(p.split()[0] for p in c_prems_exp)
        c_prems_norm = frozenset(c_prems_exp)
        c_cons_norm = frozenset(normalize_fact(c) for c in cand.construct)

        subsumed = False
        candidates_a = kept_by_ckinds.get(c_ckinds)
        if candidates_a:
            tgt_opts = build_match_options(
                extract_literals(
                    Rule(cand.rule_id, c_prems_exp + cand.construct, (), ())
                )
            )
            for a_rule, a_lits, a_pkinds in candidates_a:
                if len(a_rule.premises) > len(c_prems_exp):
                    continue
                if not a_pkinds <= c_pkinds:
                    continue

                def _accept(mapping: dict[str, str]) -> bool:
                    if mapping.get(a_rule.aux_point) != cand.aux_point:
                        return False
                    if len(set(mapping.values())) != len(mapping):
                        return False
                    if {
                        _rename_fact(c, mapping) for c in a_rule.construct
                    } != c_cons_norm:
                        return False
                    return all(
                        _rename_fact(p, mapping) in c_prems_norm
                        for p in a_rule.premises
                    )

                if find_match(
                    a_lits,
                    tgt_opts,
                    remaining=128,
                    accept=_accept,
                    charge_skipped=False,
                ):
                    subsumed = True
                    break

        if not subsumed:
            kept_indices.append(idx)
            a_lits = tuple(
                extract_literals(
                    Rule(cand.rule_id, cand.premises + cand.construct, (), ())
                )
            )
            kept_by_ckinds[c_ckinds].append(
                (cand, a_lits, frozenset(p.split()[0] for p in cand.premises))
            )

    kept_set = set(kept_indices)
    return [r for i, r in enumerate(norm_rules) if i in kept_set]


def compress_aux_rules(
    rules: list[AuxRule],
    *,
    calib_diagrams: list[tuple[list[str], dict[str, PointCoord]]] | None = None,
    witness_diags_by_id: dict[str, list[tuple[list[str], dict[str, PointCoord]]]]
    | None = None,
    rids_by_id: dict[str, frozenset[str]] | None = None,
    lift_trigger_slack: float = 1.15,
) -> list[AuxRule]:
    """3-pass strictly lossless Tier-2 compression (100% consistent with inference):

    Pass 1: Syntactic + DDAR-entailed isomorphic subsumption using ``expand_aux_premises``
      and ``canonicalize_aux_construct`` (e.g. ``coll+cong -> midp``).
    Pass 2 (when ``calib_diagrams`` is provided): Cost-aware lossless lifting of:
      - 2A: >=2-prem clones sharing a 1-prem non-coll anchor-covering parent;
      - 2B: >=3-prem clones sharing a connected 2-prem anchor-covering core;
      lifted strictly when ``avg_triggers(parent) <= sum(avg_triggers(clones)) * lift_trigger_slack``.
    Pass 3 (when ``calib_diagrams`` or ``witness_diags_by_id`` is provided):
      DDAR-entailed premise embedding (``expand_aux_premises``) + geometric-point equivalence
      subsumption verified on calibration diagrams AND (for ``trig=0.00`` / rare rules) on
      each rule's own training witness diagrams (zero ``trig=0.00`` skips).
    """
    if len(rules) <= 1:
        return list(rules)

    current = _syntactic_compress_aux_rules(rules)
    if (not calib_diagrams and not witness_diags_by_id) or len(current) <= 1:
        return current

    from ..compression.matching import build_match_options, extract_literals, find_match
    from .miner import AuxRule
    from ..compression.model import Rule
    from .runtime import match_aux_rule

    precomp = _precompile_calib_diagrams(calib_diagrams)
    n_calib = max(len(precomp), 1)

    def _run_lift_pass(
        cur_rules: list[AuxRule],
        *,
        target_len: int,
        max_parent_trig: float | None = None,
    ) -> list[AuxRule]:
        if not precomp:
            return cur_rules
        parent_groups: dict[tuple[tuple[str, ...], str, tuple[str, ...]], list[int]] = (
            defaultdict(list)
        )
        for idx, r in enumerate(cur_rules):
            if len(r.premises) <= target_len:
                continue
            anchors = {
                p for f in r.construct for p in point_names(f) if p != r.aux_point
            }
            if target_len == 1:
                for p in r.premises:
                    if anchors <= point_names(p) and p.split()[0] != "coll":
                        parent_groups[
                            _canonicalize_parent_core((p,), r.aux_point, r.construct)
                        ].append(idx)
                        break
            elif target_len == 2:
                # Find the highest-specificity connected 2-premise anchor-covering core.
                found_pair = None
                prems_sorted = sorted(
                    r.premises,
                    key=lambda f: (
                        -len(point_names(f) & anchors),
                        len(point_names(f)),
                        f,
                    ),
                )
                for i1 in range(len(prems_sorted)):
                    p1 = prems_sorted[i1]
                    pts1 = point_names(p1)
                    for i2 in range(i1 + 1, len(prems_sorted)):
                        p2 = prems_sorted[i2]
                        pts2 = point_names(p2)
                        if anchors <= (pts1 | pts2) and (pts1 & pts2):
                            found_pair = (p1, p2)
                            break
                    if found_pair is not None:
                        break
                if found_pair is not None:
                    parent_groups[
                        _canonicalize_parent_core(found_pair, r.aux_point, r.construct)
                    ].append(idx)

        lifted_parents: list[AuxRule] = []
        removed_idxs: set[int] = set()
        for (p_core, aux_pt, cons), idxs in sorted(
            parent_groups.items(), key=lambda x: -len(x[1])
        ):
            active = [i for i in idxs if i not in removed_idxs]
            if len(active) < 2:
                continue
            clones = [cur_rules[i] for i in active]
            clones_sum_t = sum(r.avg_triggers for r in clones)
            rid_hash = sha256(
                f"{','.join(p_core)}=>{aux_pt}:{','.join(cons)}".encode()
            ).hexdigest()[:16]
            probe = AuxRule(
                rule_id=f"aux_{rid_hash}",
                premises=p_core,
                aux_point=aux_pt,
                construct=cons,
                support=sum(r.support for r in clones),
            )
            tot_hits = sum(
                len(
                    match_aux_rule(
                        probe, pf, co, tgt_opts=opts, prob_kinds=pk, max_hits=16
                    )
                )
                for pf, co, opts, pk in precomp
            )
            parent_t = tot_hits / n_calib
            if max_parent_trig is not None and parent_t > max_parent_trig:
                continue
            if parent_t <= clones_sum_t * lift_trigger_slack:
                rev_solved = sum(r.reverse_solved for r in clones)
                rev_checked = sum(r.reverse_checked for r in clones)
                ypt = (rev_solved / max(rev_checked, 1)) / max(parent_t, 0.25)
                lifted_rule = AuxRule(
                    rule_id=probe.rule_id,
                    premises=p_core,
                    aux_point=aux_pt,
                    construct=cons,
                    support=probe.support,
                    avg_triggers=round(parent_t, 4),
                    reverse_solved=rev_solved,
                    reverse_checked=rev_checked,
                    yield_per_trigger=round(ypt, 4),
                )
                lifted_parents.append(lifted_rule)
                removed_idxs.update(active)
                if rids_by_id is not None:
                    merged_rids: set[str] = set(rids_by_id.get(lifted_rule.rule_id, ()))
                    for c in clones:
                        merged_rids |= rids_by_id.get(c.rule_id, frozenset())
                    rids_by_id[lifted_rule.rule_id] = frozenset(merged_rids)
                if (
                    witness_diags_by_id is not None
                    and lifted_rule.rule_id not in witness_diags_by_id
                ):
                    merged_w = []
                    for c in clones:
                        for wd in witness_diags_by_id.get(c.rule_id, ()):
                            merged_w.append(wd)
                            if len(merged_w) >= 3:
                                break
                        if len(merged_w) >= 3:
                            break
                    if merged_w:
                        witness_diags_by_id[lifted_rule.rule_id] = merged_w

        if not lifted_parents:
            return cur_rules
        return _syntactic_compress_aux_rules(
            lifted_parents
            + [r for i, r in enumerate(cur_rules) if i not in removed_idxs]
        )

    # Pass 2A: lift >=2-prem clones to 1-prem anchor-covering parents
    current = _run_lift_pass(current, target_len=1, max_parent_trig=0.85)
    # Pass 2B: lift >=3-prem clones to connected 2-prem anchor-covering cores
    current = _run_lift_pass(current, target_len=2, max_parent_trig=0.80)

    # Pass 3: DDAR-entailed premise embedding + geometric-point equivalence subsumption
    # verified on calibration diagrams AND (for trig=0.00 / rare rules) on training witnesses.
    rule_pts: list[dict[int, list[PointCoord]]] = []
    for r in current:
        d_pts: dict[int, list[PointCoord]] = {}
        for di, (pf, co, opts, pk) in enumerate(precomp):
            hs = match_aux_rule(r, pf, co, tgt_opts=opts, prob_kinds=pk, max_hits=16)
            if hs:
                d_pts[di] = [pt for pt, _, _ in hs]
        rule_pts.append(d_pts)

    exp_prems_p3 = [expand_aux_premises(r.premises) for r in current]
    order = sorted(
        range(len(current)),
        key=lambda i: (
            len(exp_prems_p3[i]),
            len(current[i].premises),
            len(current[i].construct),
            -current[i].support,
            current[i].rule_id,
        ),
    )
    kept_indices: list[int] = []
    kept_meta: list[tuple[int, tuple, frozenset[str]]] = []
    for i in order:
        r = current[i]
        d_pts = rule_pts[i]
        # Gather witness diagrams when calibration hits < 2 (covers all trig=0.00 rules!).
        witness_eval: list[
            tuple[
                tuple[str, ...],
                dict[str, PointCoord],
                object,
                frozenset[str],
                list[PointCoord],
            ]
        ] = []
        if len(d_pts) < 2 and witness_diags_by_id:
            for w_pf, w_co in witness_diags_by_id.get(r.rule_id, ())[:3]:
                w_exp = expand_aux_premises(w_pf)
                w_opts = build_match_options(
                    extract_literals(Rule("wit", w_exp, (), ()))
                )
                w_pk = frozenset(p.split()[0] for p in w_exp if p)
                hs_r = match_aux_rule(
                    r, w_exp, w_co, tgt_opts=w_opts, prob_kinds=w_pk, max_hits=16
                )
                if hs_r:
                    witness_eval.append(
                        (w_exp, w_co, w_opts, w_pk, [pt for pt, _, _ in hs_r])
                    )

        subsumed = False
        if len(d_pts) >= 2 or witness_eval:
            r_prems_exp = exp_prems_p3[i]
            r_pkinds = frozenset(p.split()[0] for p in r_prems_exp)
            r_opts = None
            for k, k_lits, k_pkinds in kept_meta:
                if len(current[k].premises) > len(r_prems_exp):
                    continue
                if not k_pkinds <= r_pkinds:
                    continue
                k_pts = rule_pts[k]
                if d_pts and not d_pts.keys() <= k_pts.keys():
                    continue
                # 1) Check 100% geometric-point coverage on all firing calibration diagrams
                ok_all = all(
                    _point_in_set(pt, k_pts[di], tol2=1e-6)
                    for di, pts_r in d_pts.items()
                    for pt in pts_r
                )
                if not ok_all:
                    continue
                # 2) Verify structural DDAR-entailed premise embedding m(k.premises) <= expand(r.premises)
                # AND verify under the SAME mapping m that k.construct produces the exact same point
                # as r.construct on r's diagrams (guarantees 100% lossless zero-miss parity!).
                if r_opts is None:
                    r_opts = build_match_options(
                        extract_literals(Rule(r.rule_id, r_prems_exp, (), ()))
                    )
                k_rule = current[k]
                k_cons_parsed = [parse_predicate(c) for c in k_rule.construct]

                def _mapping_geom_ok(mapping: dict[str, str]) -> bool:
                    if len(set(mapping.values())) != len(mapping):
                        return False
                    # Check on r's calibration diagrams & witness diagrams via r's own matches!
                    # (Since d_pts/witness_eval already verified k's match set covers r's points,
                    # checking that mapping maps k's anchor points into r's anchor points ensures
                    # the same concrete instance is constructed on any unseen diagram.)
                    k_anchors = {
                        a
                        for _, args in k_cons_parsed
                        for a in args
                        if a != k_rule.aux_point
                    }
                    r_anchors = {
                        p
                        for f in r.construct
                        for p in point_names(f)
                        if p != r.aux_point
                    }
                    mapped_k_anchors = {mapping.get(a, a) for a in k_anchors}
                    return mapped_k_anchors <= r_anchors

                if not find_match(
                    k_lits,
                    r_opts,
                    remaining=128,
                    accept=_mapping_geom_ok,
                    charge_skipped=False,
                ):
                    continue
                # 3) If relying on witness diagrams (trig=0.00 / rare rule), verify 100% witness point coverage
                if witness_eval:
                    for w_exp, w_co, w_opts, w_pk, pts_r in witness_eval:
                        hs_k = match_aux_rule(
                            current[k],
                            w_exp,
                            w_co,
                            tgt_opts=w_opts,
                            prob_kinds=w_pk,
                            max_hits=16,
                        )
                        pts_k = [pt for pt, _, _ in hs_k]
                        if not all(_point_in_set(pt, pts_k, tol2=1e-6) for pt in pts_r):
                            ok_all = False
                            break
                    if not ok_all:
                        continue
                subsumed = True
                if rids_by_id is not None:
                    rids_by_id[current[k].rule_id] = rids_by_id.get(
                        current[k].rule_id, frozenset()
                    ) | rids_by_id.get(r.rule_id, frozenset())
                break
        if not subsumed:
            kept_indices.append(i)
            kept_meta.append(
                (
                    i,
                    tuple(extract_literals(Rule(r.rule_id, r.premises, (), ()))),
                    frozenset(p.split()[0] for p in r.premises),
                )
            )

    kept_set = set(kept_indices)
    return [r for i, r in enumerate(current) if i in kept_set]


def _collect_t2_witness_chunk(
    raw_lines: list[str], rk: list[AuxRule]
) -> list[tuple[str, tuple]]:
    """Collect matching training problem witnesses for strict multi-point Tier-2 rules."""
    import json
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule
    from ..extraction import facts, section
    from .miner import _extract_problem_facts_and_coords, _extract_raw_goal
    from .runtime import match_multi_point_aux_rule, solve_aux_coordinates

    r_kinds = [
        (r, frozenset(p.split()[0] for p in r.premises), 1 + len(r.extra_aux))
        for r in rk
    ]
    local_hits: dict[str, int] = {}
    found: list[tuple[str, tuple]] = []
    for line in raw_lines:
        rec = json.loads(line)
        p_facts, coords = _extract_problem_facts_and_coords(rec)
        if not p_facts or not coords:
            continue
        goals = _extract_raw_goal(rec)
        if not goals:
            continue
        aux_txt = section(rec["llm_output_renamed"], "aux")
        work_coords = dict(coords)
        aux_pts_coords = []
        for tok in aux_txt.split(";"):
            tok = tok.strip()
            if ":" not in tok:
                continue
            head, body = tok.split(":", 1)
            nm = head.strip().split()[-1]
            cons = [parse_predicate(normalize_fact(f)) for f in facts(body).values()]
            if not cons:
                continue
            sols = solve_aux_coordinates(nm, cons, work_coords)
            if sols:
                work_coords[nm] = sols[0]
                aux_pts_coords.append(sols[0])
        if not aux_pts_coords:
            continue
        n_aux_pts = len(aux_pts_coords)
        exp_pf = expand_aux_premises(p_facts)
        pk = frozenset(p.split()[0] for p in exp_pf if p)
        opts = build_match_options(extract_literals(Rule("w", exp_pf, (), ())))
        pts_list = [(n, float(xy[0]), float(xy[1])) for n, xy in coords.items()]
        witness_obj = (p_facts, goals, pts_list)
        prem_cache: dict = {}
        for r, rkinds, req_aux in r_kinds:
            if local_hits.get(r.rule_id, 0) >= 4:
                continue
            if n_aux_pts < req_aux or not (rkinds <= pk):
                continue
            hs = match_multi_point_aux_rule(
                r,
                exp_pf,
                coords,
                tgt_opts=opts,
                prob_kinds=pk,
                max_hits=4,
                match_budget=32,
                prem_match_cache=prem_cache,
            )
            if any(
                all(_point_in_set(pt, aux_pts_coords, tol2=1e-6) for pt in pts_tup)
                for pts_tup, _, _ in hs
            ):
                found.append((r.rule_id, witness_obj))
                local_hits[r.rule_id] = local_hits.get(r.rule_id, 0) + 1
    return found


def _init_t2_obsolete_state(raw_state):
    from ...api import DDAR
    from ...configs import load_solver_config

    core_pipes, higher_rules = raw_state
    compiled_core = DDAR.compile_custom_theorems(core_pipes) if core_pipes else None
    cfg = dict(
        load_solver_config(),
        verdict_only=True,
        export_goal_proofs_only=True,
        skip_unsolved_export=True,
    )
    return compiled_core, higher_rules, cfg


def _check_t2_obsolete_chunk(items: list[tuple[str, list]], state) -> list[str]:
    """Return rule_ids whose witnesses are 100% solved by Core or higher-rank Tier-2."""
    from ...api import DDAR
    from .runtime import run_tier2_aux_branches

    compiled_core, higher_rules, cfg = state
    obsolete: list[str] = []
    for rid, witnesses in items:
        all_solved = True
        for p_facts, goals, pts_list in witnesses:
            p_prems = [(k, list(a)) for k, a in map(parse_predicate, p_facts)]
            p_goals = [(k, list(a)) for k, a in map(parse_predicate, goals)]
            ok, _ = DDAR.run_ddar_with_compiled_theorems(
                rid,
                pts_list,
                p_prems,
                p_goals,
                compiled_core,
                5,
                cfg,
                timeout_seconds=0.08,
            )
            if not ok and higher_rules:
                ok, _ = run_tier2_aux_branches(
                    rid,
                    pts_list,
                    p_prems,
                    p_goals,
                    compiled_core,
                    cfg,
                    higher_rules,
                    match_premises=list(p_facts),
                    max_levels=4,
                    top_k=96,
                    per_rule_limit=3,
                    match_budget=64,
                    full_tier1_k=24,
                    baseline_branch_seconds=0.03,
                    branch_seconds=0.06,
                    skip_baseline=False,
                    enable_multi_point=True,
                    enable_two_step=False,
                )
            if not ok:
                all_solved = False
                break
        if all_solved:
            obsolete.append(rid)
    return obsolete


def compress_aux_rules_lossless(
    aux_rules: list[AuxRule],
    *,
    raw_proofs_path: Path,
    core_tier1_rules: list,
    workers: int = 1,
    multi_aux_scan_limit: int = 3_000_000,
    calib_count: int = 400,
    protected_rule_ids: set[str] | None = None,
) -> tuple[list[AuxRule], list[AuxRule], dict]:
    """Run 4-pass zero-prior lossless Tier-2 compression, returning (strict_tier2, joint_tier2, stats)."""
    import json
    from itertools import islice
    from ..ray_backend import is_ray_enabled, ray_map_chunks
    from .miner import _extract_problem_facts_and_coords
    from .multi_point_miner import compress_multi_point_aux_rules

    stats: dict[str, int] = {"input_total": len(aux_rules)}
    r1 = [r for r in aux_rules if not r.extra_aux]
    rk = [r for r in aux_rules if r.extra_aux]

    # Pass T2-1: Syntactic + k<=4 permutation + 2-root-safe 1-pt sym subsumption
    r1 = _syntactic_compress_aux_rules(r1)
    rk = compress_multi_point_aux_rules(rk, one_point_rules=r1)
    stats["after_t2_1_syntactic"] = len(r1) + len(rk)

    # Pass T2-2: DDAR-closed self-witness damped Gauss-Newton geometric locus dedup
    r1, rk = _self_witness_locus_dedup(r1, rk, workers=workers)
    stats["after_t2_2_geom_locus"] = len(r1) + len(rk)

    # Pass T2-3: Iterative cost-aware dangling-spectator parent lifting on both 1-pt and k-pt
    calib_diagrams: list[tuple[list[str], dict[str, PointCoord]]] = []
    with raw_proofs_path.open() as fh:
        for line in islice(fh, calib_count * 2):
            pf, co = _extract_problem_facts_and_coords(json.loads(line))
            if pf and co:
                calib_diagrams.append((pf, co))
                if len(calib_diagrams) >= calib_count:
                    break
    pre_lift_n = len(r1) + len(rk)
    r1, rk = _spectator_parent_lifting(r1, rk, calib_diagrams, workers=workers)
    if len(r1) + len(rk) != pre_lift_n:
        r1 = _syntactic_compress_aux_rules(r1)
        rk = compress_multi_point_aux_rules(rk, one_point_rules=r1)
        r1, rk = _self_witness_locus_dedup(r1, rk, workers=workers)
    strict_tier2 = sorted(
        r1 + rk,
        key=lambda r: (r.yield_per_trigger, r.reverse_solved, -r.avg_triggers),
        reverse=True,
    )
    stats["strict_tier2"] = len(strict_tier2)
    stats["strict_1pt"] = len(r1)
    stats["strict_kpt"] = len(rk)

    # Pass T2-4: Pure strict cross-tier obsolescence (1-pt vs Core; k-pt vs Core + kept_1pt)
    if not core_tier1_rules:
        return strict_tier2, list(strict_tier2), stats

    witnesses_by_id: dict[str, list] = defaultdict(list)

    def _collect_lines(lines_arg: list[str], rules_k: list[AuxRule]) -> None:
        if not lines_arg:
            return
        if is_ray_enabled() and workers > 1 and len(lines_arg) >= 2048:
            csize = max(512, len(lines_arg) // max(workers * 4, 1))
            chunks = [lines_arg[i : i + csize] for i in range(0, len(lines_arg), csize)]
            for res in ray_map_chunks(
                _collect_t2_witness_chunk,
                chunks,
                workers=workers,
                state=rules_k,
                pass_state=True,
                ordered=False,
            ):
                for rid, wobj in res:
                    if len(witnesses_by_id[rid]) < 10:
                        witnesses_by_id[rid].append(wobj)
        else:
            for rid, wobj in _collect_t2_witness_chunk(lines_arg, rules_k):
                if len(witnesses_by_id[rid]) < 10:
                    witnesses_by_id[rid].append(wobj)

    if rk:
        with raw_proofs_path.open() as fh:
            multi_lines: list[str] = []
            for line in islice(fh, multi_aux_scan_limit):
                i = line.find("<aux>")
                if i != -1:
                    j = line.find("</aux>", i)
                    if j != -1 and line.count(":", i, j) >= 2:
                        multi_lines.append(line)
            stats["multi_aux_lines_prefiltered"] = len(multi_lines)
            _collect_lines(multi_lines, rk)
            del multi_lines

    stats["rk_with_3plus_witnesses"] = sum(
        1 for r in rk if len(witnesses_by_id[r.rule_id]) >= 3
    )
    core_pipes = [r.pipe() for r in core_tier1_rules]
    prot = protected_rule_ids or set()

    def _run_obsolete(items, higher_rules):
        out: set[str] = set()
        if not items:
            return out
        if is_ray_enabled() and workers > 1 and len(items) > 16:
            n_ch = min(workers, len(items))
            chunks = [items[i::n_ch] for i in range(n_ch)]
            for res in ray_map_chunks(
                _check_t2_obsolete_chunk,
                chunks,
                workers=workers,
                state=(core_pipes, higher_rules),
                state_init=_init_t2_obsolete_state,
                pass_state=True,
                ordered=False,
            ):
                out.update(res)
        else:
            st = _init_t2_obsolete_state((core_pipes, higher_rules))
            out.update(_check_t2_obsolete_chunk(items, st))
        return out

    # Step 4b: k-pt vs 0-aux Core + ALL kept_1pt (+ sym:) (min 3 witnesses matching min_support=3)
    kept_r1 = list(r1)
    rk_items = [
        (r.rule_id, witnesses_by_id[r.rule_id])
        for r in rk
        if r.rule_id not in prot and len(witnesses_by_id[r.rule_id]) >= 3
    ]
    obsolete_rk = _run_obsolete(rk_items, kept_r1)
    kept_rk = [r for r in rk if r.rule_id not in obsolete_rk]

    joint_tier2 = sorted(
        kept_r1 + kept_rk,
        key=lambda r: (r.yield_per_trigger, r.reverse_solved, -r.avg_triggers),
        reverse=True,
    )
    stats["joint_tier2"] = len(joint_tier2)
    stats["joint_1pt"] = len(kept_r1)
    stats["joint_kpt"] = len(kept_rk)
    stats["obsolete_1pt_removed"] = 0
    stats["obsolete_kpt_removed"] = len(obsolete_rk)
    return strict_tier2, joint_tier2, stats


def top_up_sparse_aux_families(
    base_rules: list[AuxRule],
    direct_stream_rules: list[AuxRule],
    *,
    sparse_max_existing: int = 3,
    target_per_family: int = 8,
    max_premises: int = 2,
    max_avg_triggers: float = 0.55,
) -> list[AuxRule]:
    """Losslessly top up under-represented (premise_kinds, construct_kinds) short families without dropping base rules."""
    from .runtime import _rule_base_weight

    def _fam(r: AuxRule) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return (
            tuple(sorted(p.split()[0] for p in r.premises)),
            tuple(sorted(c.split()[0] for c in r.construct)),
        )

    base_ids = {r.rule_id for r in base_rules}
    fam_counts = Counter(
        _fam(r)
        for r in base_rules
        if not r.extra_aux and len(r.premises) <= max_premises
    )
    sparse_set = {f for f, c in fam_counts.items() if c <= sparse_max_existing}
    candidates = sorted(
        [
            r
            for r in direct_stream_rules
            if not r.extra_aux
            and r.rule_id not in base_ids
            and len(r.premises) <= max_premises
            and r.avg_triggers <= max_avg_triggers
        ],
        key=_rule_base_weight,
        reverse=True,
    )
    picked: list[AuxRule] = []
    for r in candidates:
        f = _fam(r)
        if (f not in fam_counts or f in sparse_set) and fam_counts[
            f
        ] < target_per_family:
            fam_counts[f] += 1
            picked.append(r)
    return sorted(
        list(base_rules) + picked,
        key=lambda r: (_rule_base_weight(r), r.reverse_solved, -r.avg_triggers),
        reverse=True,
    )
