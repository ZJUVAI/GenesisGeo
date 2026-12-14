"""Reverse-factor redundant long Tier-1 rules using calibrated Tier-2 aux rules."""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from ...api import DDAR
from ...configs import load_solver_config
from ..compression.model import Rule
from ..extraction import normalize_fact
from ..ray_backend import is_ray_enabled, ray_map_chunks
from ..rules import parse_predicate
from .miner import AuxRule
from .runtime import _STEP4_DERIVED_KINDS, run_tier2_aux_branches


_CLOSURE_KIND_CAPS = {"coll": 48, "eqangle": 64, "eqratio": 48}


def _extract_ddar_closure_facts(
    trace: list, seen_premises: set[str]
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Extract structural-arity-sorted derived facts from a 0-aux DDAR trace (zero priors)."""
    cands: list[tuple[tuple[int, bool, str], str, str, list[str]]] = []
    for entry in trace:
        if not entry or not isinstance(entry[0], (list, tuple)) or len(entry[0]) < 3:
            continue
        toks = entry[0]
        kind = toks[0]
        if kind not in _STEP4_DERIVED_KINDS:
            continue
        args_list = list(toks[1:])
        f_str = normalize_fact(" ".join((kind, *args_list)))
        if f_str in seen_premises:
            continue
        seen_premises.add(f_str)
        cands.append(((len(args_list), kind == "coll", f_str), f_str, kind, args_list))
    cands.sort(key=lambda x: x[0])
    kind_cnt: dict[str, int] = {}
    sel: list[tuple[str, str, list[str]]] = []
    for _, f_str, kind, args_list in cands:
        cap = _CLOSURE_KIND_CAPS.get(kind)
        if cap is not None and kind_cnt.get(kind, 0) >= cap:
            continue
        kind_cnt[kind] = kind_cnt.get(kind, 0) + 1
        sel.append((f_str, kind, args_list))
        if len(sel) >= 192:
            break
    match_extra = [f for f, _, _ in sel]
    derived_for_branch = [(k, a) for _, k, a in sel if len(a) <= 4 and k != "coll"][:80]
    return match_extra, derived_for_branch


def _factor_chunk(
    chunk: list[
        tuple[str, tuple[str, ...], tuple[str, ...], list[tuple[str, float, float]]]
    ],
    *,
    aux_rules: list[AuxRule],
    solver_cfg: dict,
    top_k: int,
    baseline_branch_seconds: float,
    compiled_core=None,
    empty_bank=None,
    full_tier1_k: int = 0,
    branch_seconds: float = 0.25,
    enable_multi_point: bool = False,
    enable_two_step: bool = False,
    use_ddar_closure: bool = True,
) -> list[tuple[str, str]]:
    factored: list[tuple[str, str]] = []
    closure_cfg = dict(
        solver_cfg,
        verdict_only=False,
        export_goal_proofs_only=False,
        goal_proofs_only=False,
        skip_unsolved_export=False,
    )
    for name, prems, concs, pts in chunk:
        p_prems = [(k, list(a)) for k, a in map(parse_predicate, prems)]
        p_goals = [(k, list(a)) for k, a in map(parse_predicate, concs)]
        match_prems = list(prems)
        derived_for_branch: list[tuple[str, list[str]]] | None = None
        if use_ddar_closure:
            bank0 = compiled_core if compiled_core is not None else empty_bank
            if bank0 is not None:
                solved0, trace = DDAR.run_ddar_with_compiled_theorems(
                    name,
                    pts,
                    p_prems,
                    p_goals,
                    bank0,
                    5,
                    closure_cfg,
                    timeout_seconds=0.04,
                )
                if solved0:
                    factored.append((name, "0aux_core"))
                    continue
                if isinstance(trace, list):
                    extra, derived_for_branch = _extract_ddar_closure_facts(
                        trace, set(match_prems)
                    )
                    match_prems.extend(extra)
        solved, winner = run_tier2_aux_branches(
            name,
            pts,
            p_prems,
            p_goals,
            compiled_core,
            solver_cfg,
            aux_rules,
            match_premises=match_prems,
            derived_premises=derived_for_branch,
            max_levels=4,
            top_k=top_k,
            per_rule_limit=2,
            match_budget=48,
            full_tier1_k=full_tier1_k if compiled_core is not None else 0,
            baseline_branch_seconds=baseline_branch_seconds,
            branch_seconds=branch_seconds,
            skip_baseline=False,
            enable_multi_point=enable_multi_point,
            enable_two_step=enable_two_step,
        )
        if solved:
            factored.append((name, winner))
    return factored


def _init_factor_ray_state(raw_state):
    (
        aux_rules,
        solver_cfg,
        top_k,
        baseline_branch_seconds,
        core_pipes,
        full_tier1_k,
        branch_seconds,
        enable_multi_point,
        enable_two_step,
        use_ddar_closure,
    ) = raw_state
    compiled_core = DDAR.compile_custom_theorems(core_pipes) if core_pipes else None
    empty_bank = (
        DDAR.compile_custom_theorems([])
        if (use_ddar_closure and compiled_core is None)
        else None
    )
    return (
        aux_rules,
        solver_cfg,
        top_k,
        baseline_branch_seconds,
        compiled_core,
        empty_bank,
        full_tier1_k,
        branch_seconds,
        enable_multi_point,
        enable_two_step,
        use_ddar_closure,
    )


def _factor_ray_batch(chunk, state) -> list[tuple[str, str]]:
    (
        aux_rules,
        solver_cfg,
        top_k,
        baseline_branch_seconds,
        compiled_core,
        empty_bank,
        full_tier1_k,
        branch_seconds,
        enable_multi_point,
        enable_two_step,
        use_ddar_closure,
    ) = state
    return _factor_chunk(
        chunk,
        aux_rules=aux_rules,
        solver_cfg=solver_cfg,
        top_k=top_k,
        baseline_branch_seconds=baseline_branch_seconds,
        compiled_core=compiled_core,
        empty_bank=empty_bank,
        full_tier1_k=full_tier1_k,
        branch_seconds=branch_seconds,
        enable_multi_point=enable_multi_point,
        enable_two_step=enable_two_step,
        use_ddar_closure=use_ddar_closure,
    )


def factor_tier1_with_aux_rules(
    bank: dict[str, Rule],
    coordinates: dict[str, list[tuple[str, float, float]]],
    aux_rules: list[AuxRule],
    *,
    min_premises: int = 6,
    top_k: int = 8,
    baseline_branch_seconds: float = 0.025,
    core_max_premises: int | None = None,
    full_tier1_k: int = 0,
    branch_seconds: float = 0.25,
    enable_multi_point: bool = False,
    enable_two_step: bool = False,
    use_ddar_closure: bool = True,
    workers: int = 1,
) -> tuple[dict[str, Rule], dict[str, str], float]:
    """Remove long Tier-1 rules already solved by Tier-2 (+ optional strictly-shorter Tier-1 core).

    When ``core_max_premises`` is set (must be ``< min_premises`` for acyclicity) and
    ``full_tier1_k > 0``, Step-2 branches also use compiled Tier-1 rules with
    ``len(premises) <= core_max_premises``.
    Returns (kept_bank, factored_rule_id_to_aux_id, elapsed_seconds).
    """
    started = monotonic()
    if not aux_rules or not bank:
        return dict(bank), {}, 0.0
    if core_max_premises is not None and core_max_premises >= min_premises:
        raise ValueError(
            f"core_max_premises ({core_max_premises}) must be < min_premises ({min_premises}) for acyclicity"
        )
    solver_cfg = dict(load_solver_config())
    core_pipes: list[str] = (
        [r.pipe() for r in bank.values() if len(r.premises) <= core_max_premises]
        if (core_max_premises is not None and full_tier1_k > 0)
        else []
    )
    if core_pipes and len(core_pipes) <= 4500:
        # Small <=5-premise Core bank with require_point=B: a single full-bank pass
        # avoids 3 redundant match_rules passes + prefix cache resets (1.21x faster, exact parity).
        solver_cfg["custom_try_anchored"] = False
        solver_cfg["custom_try_fact_anchored"] = False
        solver_cfg["custom_try_shortlist"] = False
    items = [
        (r.name, r.premises, r.conclusions, coordinates[r.name])
        for r in bank.values()
        if len(r.premises) >= min_premises and r.name in coordinates
    ]
    if not items:
        return dict(bank), {}, monotonic() - started
    # Sort longest-first, then round-robin interleave across chunks so every worker
    # gets an equal mix of hard (15-prem) and easy (8-prem) rules with zero stragglers.
    items.sort(key=lambda item: (-len(item[1]), item[0]))

    factored_map: dict[str, str] = {}
    if is_ray_enabled() and workers > 1 and len(items) > 16:
        num_chunks = min(len(items), max(workers * 4, (len(items) + 15) // 16))
        chunks = [items[i::num_chunks] for i in range(num_chunks)]
        state = (
            aux_rules,
            solver_cfg,
            top_k,
            baseline_branch_seconds,
            core_pipes,
            full_tier1_k,
            branch_seconds,
            enable_multi_point,
            enable_two_step,
            use_ddar_closure,
        )
        for res in ray_map_chunks(
            _factor_ray_batch,
            chunks,
            workers=workers,
            state=state,
            state_init=_init_factor_ray_state,
            pass_state=True,
            ordered=False,
        ):
            for name, winner in res:
                factored_map[name] = winner
    else:
        compiled_core = DDAR.compile_custom_theorems(core_pipes) if core_pipes else None
        empty_bank = (
            DDAR.compile_custom_theorems([])
            if (use_ddar_closure and compiled_core is None)
            else None
        )
        for name, winner in _factor_chunk(
            items,
            aux_rules=aux_rules,
            solver_cfg=solver_cfg,
            top_k=top_k,
            baseline_branch_seconds=baseline_branch_seconds,
            compiled_core=compiled_core,
            empty_bank=empty_bank,
            full_tier1_k=full_tier1_k,
            branch_seconds=branch_seconds,
            enable_multi_point=enable_multi_point,
            enable_two_step=enable_two_step,
            use_ddar_closure=use_ddar_closure,
        ):
            factored_map[name] = winner

    kept = {k: v for k, v in bank.items() if k not in factored_map}
    return kept, factored_map, monotonic() - started


def load_rule_coordinates(bank_dir: Path) -> dict[str, list[tuple[str, float, float]]]:
    """Load witness coordinates keyed by rule_id from certified-candidates.jsonl."""
    coords: dict[str, list[tuple[str, float, float]]] = {}
    fp = bank_dir / "certified-candidates.jsonl"
    if not fp.exists():
        return coords
    for line in fp.open():
        row = json.loads(line)
        rid = (row.get("rule") or "").split("|", 1)[0] or row.get("rule_id")
        pts = row.get("points")
        if rid and pts:
            coords[rid] = (
                [(p["name"], float(p["x"]), float(p["y"])) for p in pts]
                if isinstance(pts[0], dict)
                else [(p[0], float(p[1]), float(p[2])) for p in pts]
            )
    return coords
