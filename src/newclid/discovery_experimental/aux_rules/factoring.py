"""Reverse-factor redundant long Tier-1 rules using calibrated Tier-2 aux rules."""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from ...api import DDAR
from ...configs import load_solver_config
from ..compression.model import Rule
from ..ray_backend import is_ray_enabled, ray_map_chunks
from ..rules import parse_predicate
from .miner import AuxRule
from .runtime import run_tier2_aux_branches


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
    full_tier1_k: int = 0,
    branch_seconds: float = 0.25,
) -> list[tuple[str, str]]:
    factored: list[tuple[str, str]] = []
    for name, prems, concs, pts in chunk:
        p_prems = [(k, list(a)) for k, a in map(parse_predicate, prems)]
        p_goals = [(k, list(a)) for k, a in map(parse_predicate, concs)]
        solved, winner = run_tier2_aux_branches(
            name,
            pts,
            p_prems,
            p_goals,
            compiled_core,
            solver_cfg,
            aux_rules,
            match_premises=list(prems),
            max_levels=4,
            top_k=top_k,
            per_rule_limit=2,
            match_budget=48,
            full_tier1_k=full_tier1_k if compiled_core is not None else 0,
            baseline_branch_seconds=baseline_branch_seconds,
            branch_seconds=branch_seconds,
            skip_baseline=False,
            enable_multi_point=False,
            enable_two_step=False,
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
    ) = raw_state
    compiled_core = DDAR.compile_custom_theorems(core_pipes) if core_pipes else None
    return (
        aux_rules,
        solver_cfg,
        top_k,
        baseline_branch_seconds,
        compiled_core,
        full_tier1_k,
        branch_seconds,
    )


def _factor_ray_batch(chunk, state) -> list[tuple[str, str]]:
    (
        aux_rules,
        solver_cfg,
        top_k,
        baseline_branch_seconds,
        compiled_core,
        full_tier1_k,
        branch_seconds,
    ) = state
    return _factor_chunk(
        chunk,
        aux_rules=aux_rules,
        solver_cfg=solver_cfg,
        top_k=top_k,
        baseline_branch_seconds=baseline_branch_seconds,
        compiled_core=compiled_core,
        full_tier1_k=full_tier1_k,
        branch_seconds=branch_seconds,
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
    if core_pipes:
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
        for name, winner in _factor_chunk(
            items,
            aux_rules=aux_rules,
            solver_cfg=solver_cfg,
            top_k=top_k,
            baseline_branch_seconds=baseline_branch_seconds,
            compiled_core=compiled_core,
            full_tier1_k=full_tier1_k,
            branch_seconds=branch_seconds,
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
