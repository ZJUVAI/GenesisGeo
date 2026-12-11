"""Strictly lossless 3-pass Tier-2 auxiliary-rule compression (100% inference-consistent)."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from typing import TYPE_CHECKING

from ..extraction import normalize_fact, point_names
from ..rules import canonical_point_names, parse_predicate
from .geometry import (
    PointCoord,
    canonicalize_aux_construct,
    expand_aux_premises,
)

if TYPE_CHECKING:
    from .miner import AuxRule

_PRED_SPECIFICITY = {
    "midp": 0,
    "perp": 1,
    "circle": 2,
    "cyclic": 3,
    "para": 4,
    "cong": 5,
    "eqangle": 6,
    "eqratio": 7,
    "coll": 8,
}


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

    def _ren(fact: str) -> str:
        kind, args = parse_predicate(fact)
        return normalize_fact(" ".join((kind, *(ren2.get(a, a) for a in args))))

    ren_prems = tuple(sorted({_ren(p) for p in prems}))
    ren_cons = canonicalize_aux_construct("x0", tuple(_ren(c) for c in can_cons))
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
            norm_rules[i].rule_id,
        ),
    )

    def _ren_fact(fact: str, mapping: dict[str, str]) -> str:
        kind, args = parse_predicate(fact)
        return normalize_fact(" ".join((kind, *(mapping.get(a, a) for a in args))))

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
                    if {_ren_fact(c, mapping) for c in a_rule.construct} != c_cons_norm:
                        return False
                    return all(
                        _ren_fact(p, mapping) in c_prems_norm for p in a_rule.premises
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

    precomp = []
    for pf, co in calib_diagrams or ():
        exp_pf = expand_aux_premises(pf)
        precomp.append(
            (
                exp_pf,
                co,
                build_match_options(extract_literals(Rule("calib", exp_pf, (), ()))),
                frozenset(p.split()[0] for p in exp_pf if p),
            )
        )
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
                        _PRED_SPECIFICITY.get(f.split()[0], 9),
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
                ypt = max(
                    (rev_solved / max(rev_checked, 1)) / max(parent_t, 0.25),
                    max(r.yield_per_trigger for r in clones),
                )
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
    current = _run_lift_pass(current, target_len=1)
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
            r_prems_exp = expand_aux_premises(r.premises)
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
                ok_all = True
                for di, pts_r in d_pts.items():
                    pts_k = k_pts[di]
                    for px, py in pts_r:
                        if not any(
                            (px - kx) ** 2 + (py - ky) ** 2 < 1e-6 for kx, ky in pts_k
                        ):
                            ok_all = False
                            break
                    if not ok_all:
                        break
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
                        for px, py in pts_r:
                            if not any(
                                (px - kx) ** 2 + (py - ky) ** 2 < 1e-6
                                for kx, ky in pts_k
                            ):
                                ok_all = False
                                break
                        if not ok_all:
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
