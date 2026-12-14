"""Strict Tier-2 runtime orchestrator for isolated auxiliary-point branch search."""

from __future__ import annotations


from ...api import DDAR
from .geometry import solve_aux_coordinates
from .matching import (
    _compiled_aux_rule,
    _prepare_aux_bank,
    _rule_base_weight,
    generate_aux_candidates,
    match_aux_rule,
    match_multi_point_aux_rule,
)
from .model import AuxRule
from .search_stages import (
    _STEP4_DERIVED_KINDS,
    _BranchContext,
    _MultiBatch,
    _build_anchor_groups,
    _build_multi_point_batches,
    _build_symmetric_groups,
    _coord_key,
    _get_empty_ddar_bank,
    _next_aux_point_name,
    _next_aux_point_names,
    _rerank_candidates_by_deductive_gain,
    _run_step4_pair_sweep,
    _run_step4_sym_composition,
    _run_step5_synergy_beam,
)

__all__ = [
    "_STEP4_DERIVED_KINDS",
    "_compiled_aux_rule",
    "_get_empty_ddar_bank",
    "_next_aux_point_name",
    "_next_aux_point_names",
    "_prepare_aux_bank",
    "_rule_base_weight",
    "generate_aux_candidates",
    "match_aux_rule",
    "match_multi_point_aux_rule",
    "run_tier2_aux_branches",
    "solve_aux_coordinates",
]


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
    top_k: int = 512,
    per_rule_limit: int = 8,
    match_budget: int = 256,
    full_tier1_k: int = 240,
    baseline_branch_seconds: float = 0.12,
    branch_seconds: float = 0.12,
    skip_baseline: bool = False,
    enable_multi_point: bool = True,
    enable_two_step: bool = True,
) -> tuple[bool, str]:
    """Run staged isolated Tier-2 auxiliary branches ONLY after Tier-1 fails.

    Stages:
      1. Fast Baseline DDAR sweep across 1-pt candidates.
      2. Full Tier-1 DDAR on top ``full_tier1_k`` 1-pt candidates.
      3. Same-rule symmetric multi-point groups (2..10 pts).
      3.5. Native k-point (k >= 2) Tier-2 rules.
      4. Deductive-Gain beam reranking -> pair sweep (4A) -> sym composition (4B) -> C++ Synergy Beam (5).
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
    cand_pool_k = max(top_k, 2048) if (enable_two_step and top_k >= 256) else top_k
    candidates = (
        generate_aux_candidates(
            one_pt_rules,
            prem_strs,
            coords,
            goal_points=goal_pts,
            top_k=cand_pool_k,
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

    seed_prems = list(base_premises)
    base_prem_keys = {(k, tuple(args)) for k, args in seed_prems}
    if derived_premises:
        for k, args in derived_premises:
            key = (k, tuple(args))
            if key not in base_prem_keys:
                base_prem_keys.add(key)
                seed_prems.append((k, list(args)))

    aux_name = _next_aux_point_name(coords.keys())
    cpp_branches = []
    rule_ids = []
    for _, rule, pt_xy, inst_cons, inst_prems in candidates:
        extra_prems = [
            (k, list(args)) for k, args in inst_prems if (k, args) not in base_prem_keys
        ]
        cons_prems = [
            (k, [aux_name if a == rule.aux_point else a for a in args])
            for k, args in inst_cons
        ]
        rule_ids.append(rule.rule_id)
        cpp_branches.append(((aux_name, pt_xy[0], pt_xy[1]), extra_prems + cons_prems))

    branch_cfg = dict(config)
    branch_cfg["verdict_only"] = True
    for flag in (
        "export_goal_proofs_only",
        "custom_deduplicate_grounded_early",
        "custom_bound_checks_first",
        "custom_try_builtin_first",
        "custom_try_anchored",
        "custom_try_shortlist",
        "custom_try_fact_anchored",
        "custom_alpha_prefix",
        "custom_compact_prefix",
        "immutable_dependency_tokens",
    ):
        branch_cfg.setdefault(flag, True)

    ctx = _BranchContext(
        problem_name=problem_name,
        base_points=base_points,
        base_premises=base_premises,
        seed_prems=seed_prems,
        goals=goals,
        compiled_tier1=compiled_tier1,
        max_levels=max_levels,
        branch_cfg=branch_cfg,
        skip_baseline=skip_baseline,
        full_tier1_k=full_tier1_k,
        baseline_branch_seconds=baseline_branch_seconds,
        branch_seconds=branch_seconds,
    )

    # Phase 1: Ultra-fast Baseline DDAR sweep across 1-pt, symmetric groups, and k-pt
    if not skip_baseline and cpp_branches:
        ok, tag = ctx.run_single(
            cpp_branches,
            rule_ids,
            bank=_get_empty_ddar_bank(),
            timeout=baseline_branch_seconds,
        )
        if ok:
            return True, tag

    multi_batches: list[_MultiBatch] = []
    sym_scored_cache: list[
        tuple[tuple[int, int, int, int, float], _MultiBatch, set[int]]
    ] = []
    if enable_multi_point and len(candidates) >= 2:
        multi_batches = _build_symmetric_groups(
            sym_groups_raw, coords, base_prem_keys, max(1024, top_k)
        )
        if not skip_baseline and multi_batches:
            # Score ALL sym groups once in C++ (~0.2s), solving fast wins and filtering
            # active groups (nov_base > 0) for exact DDARSolver Baseline + Step 3 + Phase 5B!
            st_s, win_s, sc_s, ks_s = DDAR.score_ddar_multi_branches(
                base_points,
                seed_prems,
                goals,
                [(pts, ep) for _, _, pts, ep in multi_batches],
                6,
                timeout_seconds=0.015,
                return_keys=True,
            )
            if st_s == 1:
                wtag = (
                    multi_batches[win_s][1]
                    if 0 <= win_s < len(multi_batches)
                    else "sym_close"
                )
                return True, wtag
            if st_s == 0 and len(sc_s) == len(multi_batches):
                for batch, sc4, ks in zip(multi_batches, sc_s, ks_s):
                    ng_hi, ng, nb_hi, nb = sc4
                    sym_scored_cache.append(
                        ((ng_hi, ng, nb_hi, nb, batch[0]), batch, set(ks))
                    )
                sym_scored_cache.sort(key=lambda x: x[0], reverse=True)
                # Run exact Baseline DDAR on static top-128 + top active (nov_base > 0) groups across all 1024!
                exact_syms: list[_MultiBatch] = []
                seen_ex: set[str] = set()
                for b in multi_batches[:128]:
                    seen_ex.add(b[1])
                    exact_syms.append(b)
                for sc5, b, _ in sym_scored_cache:
                    if sc5[3] <= 0:
                        break
                    if b[1] not in seen_ex:
                        seen_ex.add(b[1])
                        exact_syms.append(b)
                    if len(exact_syms) >= 320:
                        break
                empty_bank = _get_empty_ddar_bank()
                exact_t = min(baseline_branch_seconds, 0.04)
                for _, stag, spts, sprems in exact_syms:
                    try:
                        ok_ex, _ = DDAR.run_ddar_with_compiled_theorems(
                            problem_name,
                            list(base_points) + spts,
                            seed_prems + sprems,
                            goals,
                            empty_bank,
                            max_levels,
                            branch_cfg,
                            timeout_seconds=exact_t,
                        )
                    except Exception:
                        continue
                    if ok_ex:
                        return True, stag
            else:
                ok, tag = ctx.run_multi(
                    multi_batches, t1_cap=0, run_baseline=True, run_tier1=False
                )
                if ok:
                    return True, tag

    anchor_batches: list[_MultiBatch] = []
    if enable_multi_point and len(candidates) >= 2:
        anchor_batches = _build_anchor_groups(
            candidates, coords, goal_pts, base_prem_keys, max_groups=128
        )
        ok, tag = ctx.run_multi(
            anchor_batches, t1_cap=0, run_baseline=True, run_tier1=False
        )
        if ok:
            return True, tag

    mp_batches: list[_MultiBatch] = []
    mp_t1_cap = 0
    if two_pt_rules:
        mp_batches, mp_t1_cap = _build_multi_point_batches(
            two_pt_rules,
            prem_strs,
            coords,
            goal_pts,
            base_prem_keys,
            top_k=top_k,
            match_budget=match_budget,
        )
        ok, tag = ctx.run_multi(
            mp_batches, t1_cap=0, run_baseline=True, run_tier1=False
        )
        if ok:
            return True, tag

    # Phase 2: Fast C++ Batch Deductive-Gain Probe (shared by Step 2, Step 3, Step 4, and Step 5)
    beam_candidates = candidates
    coord_gain: dict[tuple[int, int], tuple[int, int]] = {}
    coord_delta_keys: dict[tuple[int, int], set[int]] = {}
    need_gain_probe = len(candidates) >= 2 and (
        enable_two_step or (compiled_tier1 is not None and full_tier1_k > 0)
    )
    if need_gain_probe:
        gain_ok, gain_rid, beam_candidates = _rerank_candidates_by_deductive_gain(
            base_points,
            seed_prems,
            goals,
            candidates,
            max_levels,
            probe_limit=min(len(candidates), 640),
            probe_timeout=0.012,
            rerank_levels_cap=6,
            coord_gain_out=coord_gain,
            coord_delta_keys_out=coord_delta_keys,
        )
        if gain_ok:
            return True, f"gain_close:{gain_rid}"

    # Phase 3: Gain-guided Tier-1 DDAR (interleave static leaders with active gain leaders)
    if compiled_tier1 is not None and full_tier1_k > 0 and cpp_branches:
        t1_1pt_k = min(full_tier1_k, 144)
        if beam_candidates is not candidates and len(cpp_branches) > 32:
            cand_to_idx = {id(c): idx for idx, c in enumerate(candidates)}
            order_indices: list[int] = []
            seen_idx: set[int] = set()
            active_beam_idx = [
                cand_to_idx[id(c)]
                for c in beam_candidates
                if id(c) in cand_to_idx
                and (not coord_gain or coord_gain.get(_coord_key(c[2]), (0, 0))[1] > 0)
            ]
            # Interleave top static candidates (up to 96) with active gain-ranked leaders
            si = 0
            bi = 0
            while len(order_indices) < t1_1pt_k and (
                si < min(96, len(candidates)) or bi < len(active_beam_idx)
            ):
                if si < min(96, len(candidates)):
                    if si not in seen_idx:
                        seen_idx.add(si)
                        order_indices.append(si)
                    si += 1
                if len(order_indices) < t1_1pt_k and bi < len(active_beam_idx):
                    idx_b = active_beam_idx[bi]
                    bi += 1
                    if idx_b not in seen_idx:
                        seen_idx.add(idx_b)
                        order_indices.append(idx_b)
            if len(order_indices) < t1_1pt_k:
                for c in beam_candidates:
                    idx = cand_to_idx.get(id(c))
                    if idx is not None and idx not in seen_idx:
                        seen_idx.add(idx)
                        order_indices.append(idx)
                    if len(order_indices) >= t1_1pt_k:
                        break
            t1_branches = [cpp_branches[i] for i in order_indices]
            t1_rids = [rule_ids[i] for i in order_indices]
        else:
            t1_branches = cpp_branches[:t1_1pt_k]
            t1_rids = rule_ids[:t1_1pt_k]
        ok, tag = ctx.run_single(
            t1_branches,
            t1_rids,
            bank=compiled_tier1,
            timeout=branch_seconds,
        )
        if ok:
            return True, tag

    if multi_batches and compiled_tier1 is not None and full_tier1_k > 0:
        sym_t1_cap = max(32, min(64, top_k // 8))
        if sym_scored_cache:
            sym_t1_order: list[_MultiBatch] = []
            seen_sym_tags: set[str] = set()
            for b in multi_batches[:28]:
                seen_sym_tags.add(b[1])
                sym_t1_order.append(b)
            for sc5, b, _ in sym_scored_cache:
                if b[1] not in seen_sym_tags:
                    seen_sym_tags.add(b[1])
                    sym_t1_order.append(b)
                if len(sym_t1_order) >= sym_t1_cap:
                    break
        else:
            sym_t1_order = multi_batches[:sym_t1_cap]
        ok, tag = ctx.run_multi(
            sym_t1_order,
            t1_cap=len(sym_t1_order),
            run_baseline=False,
            run_tier1=True,
        )
        if ok:
            return True, tag

    # Phase 4 & 5: Unified Multi-step composition (4A pair2 -> 4B sym_comp -> 5 C++ Synergy Beam)
    if enable_two_step and (candidates or mp_batches or multi_batches):
        base_point_set = set(coords.keys())
        base_prem_str_set = set(prem_strs)
        if len(one_pt_rules) > 1500:
            ranked_1pt = sorted(one_pt_rules, key=_rule_base_weight, reverse=True)
            step4_seen = {r.rule_id for r in ranked_1pt[:1500]}
            step4_rules = ranked_1pt[:1500] + [
                r
                for r in ranked_1pt[1500:]
                if len(r.premises) <= 1 and r.rule_id not in step4_seen
            ]
        else:
            step4_rules = one_pt_rules
        if len(candidates) >= 2:
            ok, tag = _run_step4_pair_sweep(
                ctx, beam_candidates, base_point_set, base_prem_keys
            )
            if ok:
                return True, tag
        if enable_multi_point and multi_batches:
            ok, tag = _run_step4_sym_composition(
                ctx,
                multi_batches,
                step4_rules,
                prem_strs,
                coords,
                goal_pts,
                base_point_set,
                base_prem_keys,
                base_prem_str_set,
            )
            if ok:
                return True, tag
        ok, tag = _run_step5_synergy_beam(
            ctx,
            beam_candidates,
            multi_batches,
            step4_rules,
            prem_strs,
            coords,
            goal_pts,
            base_point_set,
            base_prem_keys,
            base_prem_str_set,
            coord_delta_keys,
            sym_scored_cache,
            budget_seconds=60.0,
        )
        if ok:
            return True, tag
        if anchor_batches and compiled_tier1 is not None and full_tier1_k > 0:
            ok, tag = ctx.run_multi(
                anchor_batches, t1_cap=12, run_baseline=False, run_tier1=True
            )
            if ok:
                return True, tag

    # Phase 4D: Tail Tier-1 check for native k-pt rules (Baseline already swept in Phase 1)
    if mp_batches and compiled_tier1 is not None and full_tier1_k > 0:
        ok, tag = ctx.run_multi(
            mp_batches,
            t1_cap=min(mp_t1_cap, 8),
            run_baseline=False,
            run_tier1=True,
        )
        if ok:
            return True, tag
    return False, ""
