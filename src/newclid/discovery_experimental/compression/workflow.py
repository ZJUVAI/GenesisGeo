"""Modular stage runner for bounded proof-based rule bank compression."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any

from ..ray_backend import is_ray_enabled, ray_map_chunks
from . import compress_rule_bank
from .algebra import prune_redundant_conclusions
from .body_merging import (
    merge_cross_body,
    merge_equivalent_renamed_guards,
    merge_shared_guards,
    shorten_directional_guards,
)
from .coverage import (
    merge_algebraic_antecedents_parallel,
)
from .guards import trim_native_guards
from .model import CompressionConfig, Rule, read_bank, write_bank
from .native_reduction import run_native_leave_one
from .parallel import frozen_fork_pool
from .premise_reduction import run_premise_reduction
from .registry import STAGE_BY_NAME, resolve_disabled_stages


def _count_conditions(bank: dict[str, Any]) -> tuple[int, int]:
    """Return total (premises, guards) across the active rule bank."""
    premises = sum(len(rule.premises) for rule in bank.values())
    guards = sum(len(rule.guards) for rule in bank.values())
    return premises, guards


_LOCAL_FORK_MAX_WORKERS = 36
_FORK_RULES: list[Any] | None = None


def _trim_rule_chunk(rules: list[Any]) -> list[Any]:
    return [
        trim_native_guards(prune_redundant_conclusions(rule), distance_chains=True)
        for rule in rules
    ]


def _prune_conclusions_span_worker(span: tuple[int, int]) -> list[Any]:
    start, end = span
    rules = _FORK_RULES
    return [prune_redundant_conclusions(rules[i]) for i in range(start, end)]


def _map_bank_cow(rules: list[Any], worker_fn, workers: int) -> list[Any]:
    global _FORK_RULES
    local_workers = min(workers, os.cpu_count() or 1, _LOCAL_FORK_MAX_WORKERS)
    n = len(rules)
    if local_workers <= 1 or n < 4096:
        _FORK_RULES = rules
        try:
            return worker_fn((0, n))
        finally:
            _FORK_RULES = None
    n_chunks = min(n, max(local_workers * 4, 1))
    chunk_size = (n + n_chunks - 1) // n_chunks
    spans = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
    _FORK_RULES = rules
    try:
        with frozen_fork_pool(min(local_workers, len(spans))) as pool:
            parts = list(pool.map(worker_fn, spans))
    finally:
        _FORK_RULES = None
    out: list[Any] = []
    for part in parts:
        out.extend(part)
    return out


@dataclass
class StageContext:
    """Shared mutable state threaded through proof-compression stages."""

    bank: dict[str, Any]
    output: Path
    workers: int
    training_coordinates: dict[str, Any] | None
    config: CompressionConfig
    disabled: frozenset[str]
    metrics: list[dict[str, Any]] = field(default_factory=list)

    def prune_active_coordinates(self) -> None:
        if self.training_coordinates is not None:
            self.training_coordinates = {
                k: self.training_coordinates[k]
                for k in self.bank
                if k in self.training_coordinates
            }

    def trim_bank_guards(self) -> None:
        rules = list(self.bank.values())
        if is_ray_enabled() and self.workers > 1 and len(rules) >= 1024:
            chunk_size = max(
                128, min(1024, len(rules) // max(self.workers * 2, 1) or 1)
            )
            chunks = [
                rules[i : i + chunk_size] for i in range(0, len(rules), chunk_size)
            ]
            for trimmed_chunk in ray_map_chunks(
                _trim_rule_chunk, chunks, workers=self.workers, ordered=False
            ):
                for rule in trimmed_chunk:
                    self.bank[rule.name] = rule
            return
        for name, rule in list(self.bank.items()):
            self.bank[name] = trim_native_guards(
                prune_redundant_conclusions(rule), distance_chains=True
            )

    def prune_bank_conclusions(self) -> None:
        rules = list(self.bank.values())
        for rule in _map_bank_cow(rules, _prune_conclusions_span_worker, self.workers):
            self.bank[rule.name] = rule

    def run_stage(self, name: str, fn) -> None:
        """Execute one named stage unless disabled, recording cost-vs-yield metrics."""
        if name in self.disabled:
            return
        ckpt_path = self.output / name / "rules_discovered.txt"
        if self.config.resume_checkpoints and ckpt_path.exists():
            started = monotonic()
            in_rules = len(self.bank)
            resumed_rules = read_bank(ckpt_path)
            self.bank.clear()
            self.bank.update(resumed_rules)
            elapsed = monotonic() - started
            out_prem, out_grd = _count_conditions(self.bank)
            entry = {
                "stage": name,
                "resumed": True,
                "input_rules": in_rules,
                "output_rules": len(self.bank),
                "output_premises": out_prem,
                "output_guards": out_grd,
                "seconds": round(elapsed, 3),
            }
            self.metrics.append(entry)
            print(json.dumps({"stage_summary": entry}), flush=True)
            return
        in_rules = len(self.bank)
        in_prem, in_grd = _count_conditions(self.bank)
        in_conds = in_prem + in_grd
        started = monotonic()
        fn(self)
        elapsed = monotonic() - started
        out_rules = len(self.bank)
        out_prem, out_grd = _count_conditions(self.bank)
        out_conds = out_prem + out_grd
        rules_removed = in_rules - out_rules
        conds_removed = in_conds - out_conds
        spec = STAGE_BY_NAME.get(name)
        entry = {
            "stage": name,
            "group": spec.group if spec else "unknown",
            "input_rules": in_rules,
            "output_rules": out_rules,
            "rules_removed": rules_removed,
            "input_conds": in_conds,
            "output_conds": out_conds,
            "conds_removed": conds_removed,
            "output_premises": out_prem,
            "output_guards": out_grd,
            "seconds": round(elapsed, 3),
            "rules_removed_per_sec": round(rules_removed / elapsed, 3)
            if elapsed > 0
            else 0.0,
            "conds_removed_per_sec": round(conds_removed / elapsed, 3)
            if elapsed > 0
            else 0.0,
        }
        self.metrics.append(entry)
        print(json.dumps({"stage_summary": entry}), flush=True)

    def write_metrics(self) -> None:
        """Persist per-stage cost-vs-yield telemetry to stage_metrics.json."""
        if not self.metrics:
            return
        total_seconds = round(sum(m["seconds"] for m in self.metrics), 3)
        payload = {
            "total_stage_seconds": total_seconds,
            "final_rules": len(self.bank),
            "final_premises": sum(len(r.premises) for r in self.bank.values()),
            "final_guards": sum(len(r.guards) for r in self.bank.values()),
            "stages": self.metrics,
        }
        (self.output.parent / "stage-metrics.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )


# ---------------------------------------------------------------------------
# Individual Stage Implementations
# ---------------------------------------------------------------------------


def _stage_equivalent(ctx: StageContext) -> None:
    run_premise_reduction(
        ctx.bank,
        None,
        ctx.output / "equivalent",
        "equivalent-length",
        ctx.workers,
        3,
        None,
        premise_attempts=None,
    )


def _stage_equivalent_linear_bodies(ctx: StageContext) -> None:
    _merge_antecedents(
        ctx.bank,
        ctx.output / "equivalent-linear-bodies",
        partial(merge_algebraic_antecedents_parallel, workers=ctx.workers),
    )


def _trim_and_compress_after_reprove_length(ctx: StageContext) -> None:
    ctx.trim_bank_guards()
    compressed = compress_rule_bank(
        list(ctx.bank.values()),
        allow_aliased_points=False,
        algebraic_compression=True,
        simplify_shared_pairs=True,
        workers=ctx.workers,
        disabled_stages=("trim_guards",),
    )
    ctx.bank.clear()
    ctx.bank.update({rule.name: rule for rule in compressed})
    ctx.prune_active_coordinates()


def _stage_reprove_length(ctx: StageContext) -> None:
    cfg = ctx.config
    run_premise_reduction(
        ctx.bank,
        None,
        ctx.output / "reprove-length",
        "reprove-length",
        ctx.workers,
        12,
        None,
        premise_attempts=cfg.reprove_length_premise_attempts,
        training_coordinates=ctx.training_coordinates,
        attempt_seconds=cfg.reprove_length_attempt_seconds,
        adaptive_budget=cfg.reprove_length_adaptive_budget,
        min_target_premises=cfg.reprove_length_min_premises,
    )
    if cfg.max_premises is None or "prune-complex-rules" in ctx.disabled:
        _trim_and_compress_after_reprove_length(ctx)


def _stage_prune_complex_rules(ctx: StageContext) -> None:
    if ctx.config.max_premises is not None:
        _prune_complex_rules(
            ctx.bank,
            ctx.output / "prune-complex-rules",
            max_premises=ctx.config.max_premises,
        )
        ctx.prune_active_coordinates()
        _trim_and_compress_after_reprove_length(ctx)


def _stage_factor_with_aux_rules(ctx: StageContext) -> None:
    cfg = ctx.config
    aux_path = cfg.factor_aux_rules_path
    if not ctx.training_coordinates:
        return
    if not aux_path and not cfg.mine_aux_rules:
        return
    from ..aux_rules import (
        factor_tier1_with_aux_rules,
        load_aux_rules,
        mine_aux_rules,
        save_aux_rules,
    )

    started = monotonic()
    mining_seconds = 0.0
    aux_rules = []
    if aux_path:
        aux_rules = load_aux_rules(Path(aux_path))
    elif cfg.mine_aux_rules and cfg.mine_aux_raw_proofs:
        raw_path = Path(cfg.mine_aux_raw_proofs)
        if raw_path.is_file():
            m0 = monotonic()
            mined = mine_aux_rules(
                ctx.output.parent,
                raw_path,
                source_candidates_dir=(
                    Path(cfg.mine_aux_source_dir) if cfg.mine_aux_source_dir else None
                ),
                include_long_tier1_min_premises=cfg.mine_aux_include_long_min_premises,
                min_support=cfg.mine_aux_min_support,
                complex_min_support=cfg.mine_aux_complex_min_support,
                max_candidates=cfg.mine_aux_max_candidates,
                max_avg_triggers=cfg.mine_aux_max_avg_triggers,
                short_max_avg_triggers=cfg.mine_aux_short_max_avg_triggers,
                min_reverse_solved=cfg.mine_aux_min_reverse_solved,
                set_cover_prune=cfg.mine_aux_set_cover_prune,
                workers=ctx.workers,
            )
            if cfg.mine_aux_max_rules and len(mined) > cfg.mine_aux_max_rules:
                max_zero = min(10, cfg.mine_aux_max_rules // 10)
                max_active = max(cfg.mine_aux_max_rules - max_zero, 0)
                aux_rules = (
                    [r for r in mined if r.avg_triggers > 0.0][:max_active]
                    + [r for r in mined if r.avg_triggers == 0.0][:max_zero]
                )[: cfg.mine_aux_max_rules]
            else:
                aux_rules = list(mined)
            # Sort selected <=300 rules by yield_per_trigger descending for optimal runtime ranking & B&B.
            aux_rules.sort(
                key=lambda r: (r.yield_per_trigger, r.reverse_solved, -r.avg_triggers),
                reverse=True,
            )
            save_aux_rules(aux_rules, ctx.output.parent / "aux_rules_tier2.json")
            mining_seconds = monotonic() - m0

    if not aux_rules:
        return

    input_rules = len(ctx.bank)
    factor_rules = (
        aux_rules[: cfg.factor_aux_max_rules]
        if cfg.factor_aux_max_rules and len(aux_rules) > cfg.factor_aux_max_rules
        else aux_rules
    )
    kept, factored, factor_seconds = factor_tier1_with_aux_rules(
        ctx.bank,
        ctx.training_coordinates,
        factor_rules,
        min_premises=cfg.factor_aux_min_premises,
        top_k=cfg.factor_aux_top_k,
        baseline_branch_seconds=cfg.factor_aux_branch_seconds,
        workers=ctx.workers,
    )
    if factored:
        ctx.bank.clear()
        ctx.bank.update(kept)
        ctx.prune_active_coordinates()
    stage = ctx.output / "factor-with-aux-rules"
    stage.mkdir(exist_ok=True)
    write_bank(
        stage,
        ctx.bank,
        {
            "aux_rules": len(aux_rules),
            "mining_seconds": mining_seconds,
            "factor_seconds": factor_seconds,
            "seconds": monotonic() - started,
            "input_rules": input_rules,
            "output_rules": len(ctx.bank),
            "factored": len(factored),
            "premises": sum(len(rule.premises) for rule in ctx.bank.values()),
            "guards": sum(len(rule.guards) for rule in ctx.bank.values()),
        },
    )


def _structural_compress_bank(
    ctx: StageContext,
    *,
    algebraic_compression: bool = True,
    simplify_shared_pairs: bool = True,
    disabled_stages: tuple[str, ...] = ("trim_guards",),
) -> None:
    """Run fast structural/algebraic deduplication and update ctx.bank in place."""
    compressed = compress_rule_bank(
        list(ctx.bank.values()),
        allow_aliased_points=False,
        algebraic_compression=algebraic_compression,
        simplify_shared_pairs=simplify_shared_pairs,
        workers=ctx.workers,
        disabled_stages=disabled_stages,
    )
    ctx.bank.clear()
    ctx.bank.update({rule.name: rule for rule in compressed})
    ctx.prune_active_coordinates()


def _stage_reproof_cross_body(ctx: StageContext) -> None:
    merge_cross_body(
        ctx.bank,
        ctx.training_coordinates,
        ctx.output / "reproof-cross-body",
        ctx.workers,
    )
    ctx.prune_active_coordinates()


def _stage_reproof_native_leave_one(ctx: StageContext) -> None:
    cfg = ctx.config
    # Fast lossless structural subsumption & conclusion merge right after guard minimization
    # removes newly equivalent/covered rules before expensive native DDAR leave-one-out.
    _structural_compress_bank(
        ctx,
        algebraic_compression=False,
        simplify_shared_pairs=False,
        disabled_stages=(
            "contract_points",
            "reduce_incidence_premises",
            "trim_guards",
            "pack_premises",
            "reduce_algebraic_premises",
        ),
    )

    # Fast strictly-lossless Core(p<=5) pre-filter before expensive leave-one-out:
    # removes ~40-50% of p>=6 rules at ~2,000 r/s using the newly shortened p<=5 core.
    if len(ctx.bank) > 5000 and ctx.training_coordinates:
        from .native_reduction import prefilter_rules_with_core

        core5 = [r for r in ctx.bank.values() if len(r.premises) <= 5]
        rest6 = [
            r
            for r in ctx.bank.values()
            if len(r.premises) > 5 and r.name in ctx.training_coordinates
        ]
        if core5 and rest6:
            core5.sort(key=lambda r: (len(r.premises), len(r.guards), r.name))
            core5_lines = [r.pipe() for r in core5[:16000]]
            items = [
                (
                    r.name,
                    list(r.premises),
                    list(r.conclusions),
                    ctx.training_coordinates[r.name],
                )
                for r in rest6
            ]
            survived_ids, _ = prefilter_rules_with_core(
                items,
                core5_lines,
                max_premises=5,
                timeout_seconds=0.05,
                workers=ctx.workers,
            )
            checked_ids = {it[0] for it in items}
            for rid in checked_ids - survived_ids:
                ctx.bank.pop(rid, None)
            ctx.prune_active_coordinates()

    run_native_leave_one(
        ctx.bank,
        ctx.training_coordinates,
        ctx.output / "reproof-native-leave-one",
        ctx.workers,
        max_levels=cfg.native_leave_one_max_levels,
        attempt_seconds=0.40,
        source_max_premises=None,
        source_rule_limit=96000,
        target_max_premises=cfg.native_leave_one_target_max_premises,
        exclude_orientation_sources=cfg.native_leave_one_exclude_orientation_sources,
        pass_configs=(
            {
                "max_levels": 4,
                "attempt_seconds": 0.40,
                "source_max_premises": None,
                "source_rule_limit": 96000,
                "exclude_orientation_sources": False,
                "prioritize_non_eqar": False,
                "diff_only_guards": False,
                "algebraic_seconds": 0.025,
                "algebraic_budget": 14,
            },
        ),
    )
    ctx.prune_active_coordinates()


def _stage_reproof_post_native_local_body(ctx: StageContext) -> None:
    merge_cross_body(
        ctx.bank,
        ctx.training_coordinates,
        ctx.output / "reproof-post-native-local-body",
        ctx.workers,
        local_index=True,
    )
    # Targeted post-native premise shortening on surviving rules (>= 6 premises)
    # to generalize medium/long rules into shorter, faster-firing theorems, followed
    # by fast guard minimization, structural dedup, and a final native leave-one-out sweep.
    long_exists = any(len(r.premises) >= 6 for r in ctx.bank.values())
    if long_exists and ctx.training_coordinates:
        run_premise_reduction(
            ctx.bank,
            None,
            ctx.output / "reprove-post-native-length",
            "reprove-length",
            ctx.workers,
            14,
            None,
            premise_attempts=16,
            training_coordinates=ctx.training_coordinates,
            attempt_seconds=0.16,
            adaptive_budget=True,
            min_target_premises=6,
        )
        cfg = ctx.config
        ctx.prune_bank_conclusions()
        ctx.trim_bank_guards()
        _structural_compress_bank(ctx)
        # Newly shortened rules can subsume surviving longer rules via native DDAR.
        # Pass 2 retries timeouts and budget-capped uncertified traces with a higher
        # algebraic verification budget (budget=36) on the smaller compiled bank.
        run_native_leave_one(
            ctx.bank,
            ctx.training_coordinates,
            ctx.output / "reproof-post-shortening-leave-one",
            ctx.workers,
            max_levels=4,
            attempt_seconds=0.40,
            source_max_premises=None,
            source_rule_limit=96000,
            target_max_premises=None,
            exclude_orientation_sources=False,
            prioritize_non_eqar=False,
            diff_only_guards=False,
            algebraic_seconds=0.025,
            algebraic_budget=20,
            pass_configs=(
                {
                    "attempt_seconds": 0.40,
                    "algebraic_seconds": 0.025,
                    "algebraic_budget": 24,
                },
                {
                    "attempt_seconds": 1.00,
                    "algebraic_seconds": 0.25,
                    "algebraic_budget": 48,
                    "retry_prev_timeout_only": True,
                },
            ),
        )
        ctx.prune_active_coordinates()
        # Final strictly-acyclic Tier-2 + shorter-core Tier-1 factoring:
        # Factors ONLY p >= factor_aux_min_premises (default p >= 8) using Core(p <= 7) + Tier-2,
        # preserving all shorter Tier-1 rules (p <= 7) untouched.
        aux_json = (
            Path(cfg.factor_aux_rules_path)
            if cfg.factor_aux_rules_path
            else (ctx.output.parent / "aux_rules_tier2.json")
        )
        if aux_json.is_file() and ctx.training_coordinates:
            from ..aux_rules import factor_tier1_with_aux_rules, load_aux_rules

            aux_rules = load_aux_rules(aux_json)
            min_p = max(cfg.factor_aux_min_premises, 2)
            # Use compact p<=5 core (3x faster compile & branch execution than p<=7) while
            # strictly factoring only p >= min_p (default p >= 8), leaving p <= 7 untouched.
            core_p = min(min_p - 1, 5)
            if aux_rules:
                kept, factored, _ = factor_tier1_with_aux_rules(
                    ctx.bank,
                    ctx.training_coordinates,
                    aux_rules,
                    min_premises=min_p,
                    core_max_premises=core_p,
                    top_k=32,
                    full_tier1_k=12,
                    baseline_branch_seconds=0.04,
                    branch_seconds=0.05,
                    workers=ctx.workers,
                )
                if factored:
                    ctx.bank.clear()
                    ctx.bank.update(kept)
                    ctx.prune_active_coordinates()


# ---------------------------------------------------------------------------
# Public Workflow Entrypoints
# ---------------------------------------------------------------------------


def compress_by_proof(
    bank,
    output,
    workers,
    *,
    training_coordinates=None,
    deep_proof_compression=False,
    disabled_stages=None,
    config: CompressionConfig | None = None,
):
    """Update the bank in place and keep the proof audit for each pass."""
    if deep_proof_compression and training_coordinates is None:
        raise ValueError("Deep proof compression requires training coordinates")
    cfg = config or CompressionConfig()
    disabled = resolve_disabled_stages(disabled_stages)
    output.mkdir(exist_ok=False)
    ctx = StageContext(
        bank=bank,
        output=output,
        workers=workers,
        training_coordinates=training_coordinates,
        config=cfg,
        disabled=disabled,
    )
    if deep_proof_compression:
        _run_deep_stages(ctx)
    else:
        ctx.run_stage("equivalent", _stage_equivalent)
        ctx.run_stage("equivalent-linear-bodies", _stage_equivalent_linear_bodies)
    ctx.write_metrics()


def _run_deep_stages(ctx: StageContext) -> None:
    """Execute the 6 ablation-verified core deep-compression stages."""
    ctx.run_stage("reprove-length", _stage_reprove_length)
    if ctx.config.max_premises is not None:
        ctx.run_stage("prune-complex-rules", _stage_prune_complex_rules)
    if ctx.config.factor_aux_rules_path or ctx.config.mine_aux_rules:
        ctx.run_stage("factor-with-aux-rules", _stage_factor_with_aux_rules)
    gc.collect()
    ctx.run_stage("reproof-cross-body", _stage_reproof_cross_body)
    gc.collect()
    ctx.trim_bank_guards()
    ctx.prune_active_coordinates()
    ctx.run_stage("reproof-native-leave-one", _stage_reproof_native_leave_one)
    ctx.run_stage(
        "reproof-post-native-local-body",
        _stage_reproof_post_native_local_body,
    )
    ctx.prune_bank_conclusions()


def compress_existing_bank_lossless(
    bank_dir: Path,
    output_dir: Path,
    workers: int,
    *,
    enable_rconst_bridges: bool = True,
) -> dict[str, Rule]:
    """Run strictly lossless deep post-compression on an existing certified bank."""
    from ..aux_rules.factoring import load_rule_coordinates

    bank_dir = Path(bank_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stages_dir = output_dir / "proof-compression"
    stages_dir.mkdir(parents=True, exist_ok=True)

    bank = read_bank(bank_dir / "rules_discovered.txt")
    all_coords = load_rule_coordinates(bank_dir)
    training_coordinates = {k: all_coords[k] for k in bank if k in all_coords}
    del all_coords

    ctx = StageContext(
        bank=bank,
        output=stages_dir,
        workers=workers,
        training_coordinates=training_coordinates,
        config=CompressionConfig(max_premises=None),
        disabled=frozenset(),
    )

    def _run_bridges(
        c: StageContext, *, subname: str = "reprove-builtin-bridges"
    ) -> None:
        run_premise_reduction(
            c.bank,
            None,
            c.output / subname,
            "reprove-builtin-bridges",
            c.workers,
            12,
            None,
            premise_attempts=8,
            training_coordinates=c.training_coordinates,
            attempt_seconds=0.35,
            drop_redundant_orientation=not enable_rconst_bridges,
        )
        c.trim_bank_guards()
        _structural_compress_bank(c)

    def _run_ext_pts(c: StageContext) -> None:
        run_premise_reduction(
            c.bank,
            None,
            c.output / "reprove-external-points",
            "reprove-external-points",
            c.workers,
            12,
            None,
            premise_attempts=8,
            training_coordinates=c.training_coordinates,
            attempt_seconds=0.20,
        )
        run_premise_reduction(
            c.bank,
            None,
            c.output / "reprove-external-groups",
            "reprove-external-groups",
            c.workers,
            12,
            None,
            premise_attempts=6,
            training_coordinates=c.training_coordinates,
            attempt_seconds=0.35,
        )

    def _run_len(c: StageContext) -> None:
        run_premise_reduction(
            c.bank,
            None,
            c.output / "reprove-length-unclamped",
            "reprove-length",
            c.workers,
            16,
            None,
            premise_attempts=10,
            training_coordinates=c.training_coordinates,
            attempt_seconds=0.15,
            adaptive_budget=False,
            min_target_premises=3,
        )
        c.prune_bank_conclusions()
        c.trim_bank_guards()

    def _run_guards(c: StageContext) -> None:
        shorten_directional_guards(
            c.bank, c.output / "shorten-directional-guards", c.workers
        )
        run_premise_reduction(
            c.bank,
            None,
            c.output / "reprove-minimal-guards",
            "reprove-minimal-guards",
            c.workers,
            12,
            None,
            premise_attempts=8,
            training_coordinates=c.training_coordinates,
            attempt_seconds=0.15,
            adaptive_budget=False,
            weaken_ncoll=True,
            drop_redundant_orientation=True,
        )
        c.trim_bank_guards()

    def _run_merges(c: StageContext) -> None:
        _structural_compress_bank(c)
        merge_equivalent_renamed_guards(
            c.bank, c.output / "merge-equivalent-guards", c.workers
        )
        merge_shared_guards(
            c.bank,
            c.training_coordinates,
            c.output / "merge-shared-guards",
            c.workers,
            runtime_domains=True,
            align_renamed=True,
            transfer_guards=True,
        )
        merge_cross_body(
            c.bank,
            c.training_coordinates,
            c.output / "merge-cross-body",
            c.workers,
            local_index=True,
        )
        c.prune_active_coordinates()

    def _run_native_pre(c: StageContext) -> None:
        run_native_leave_one(
            c.bank,
            c.training_coordinates,
            c.output / "native-leave-one-pre",
            c.workers,
            max_levels=4,
            attempt_seconds=0.20,
            source_max_premises=None,
            source_rule_limit=None,
            target_max_premises=None,
            exclude_orientation_sources=False,
            prioritize_non_eqar=False,
            diff_only_guards=True,
            algebraic_seconds=0.08,
            algebraic_budget=16,
            unlock_aa_builtins=True,
            prune_partial_heads=True,
            pass_configs=(
                {
                    "allowed_guard_kinds": frozenset({"diff"}),
                    "max_levels": 4,
                    "attempt_seconds": 0.20,
                    "algebraic_seconds": 0.08,
                    "algebraic_budget": 16,
                },
            ),
        )
        c.prune_active_coordinates()

    def _run_native(c: StageContext, *, subname: str = "native-leave-one") -> None:
        native_dir = c.output / subname
        run_native_leave_one(
            c.bank,
            c.training_coordinates,
            native_dir,
            c.workers,
            max_levels=6,
            attempt_seconds=0.65,
            source_max_premises=None,
            source_rule_limit=None,
            target_max_premises=None,
            exclude_orientation_sources=False,
            prioritize_non_eqar=False,
            diff_only_guards=False,
            algebraic_seconds=0.15,
            algebraic_budget=40,
            unlock_aa_builtins=True,
            prune_partial_heads=True,
            pass_configs=(
                {
                    "allowed_guard_kinds": frozenset(
                        {"diff", "npara", "nperp", "angle_defined"}
                    ),
                    "max_levels": 6,
                    "attempt_seconds": 0.45,
                    "algebraic_seconds": 0.12,
                    "algebraic_budget": 32,
                },
                {
                    "allowed_guard_kinds": None,
                    "exclude_orientation_sources": False,
                    "max_levels": 6,
                    "attempt_seconds": 0.65,
                    "algebraic_seconds": 0.15,
                    "algebraic_budget": 40,
                },
            ),
        )
        c.prune_active_coordinates()

    ctx.run_stage("reprove-builtin-bridges", _run_bridges)
    ctx.run_stage("native-leave-one-pre", _run_native_pre)
    ctx.run_stage("reprove-external-points", _run_ext_pts)
    ctx.run_stage("reprove-length-unclamped", _run_len)
    ctx.run_stage("minimize-guards", _run_guards)
    ctx.run_stage(
        "reprove-builtin-bridges-post-guard",
        lambda c: _run_bridges(c, subname="reprove-builtin-bridges-post-guard"),
    )
    ctx.run_stage("merge-equivalent-and-shared", _run_merges)
    ctx.run_stage("native-leave-one-stratified", _run_native)
    ctx.run_stage(
        "reproof-post-native-local-body",
        _stage_reproof_post_native_local_body,
    )
    ctx.prune_bank_conclusions()
    ctx.write_metrics()

    write_bank(
        output_dir,
        ctx.bank,
        {
            "input_bank": str(bank_dir),
            "output_rules": len(ctx.bank),
            "premises": sum(len(r.premises) for r in ctx.bank.values()),
            "guards": sum(len(r.guards) for r in ctx.bank.values()),
            "conclusions": sum(len(r.conclusions) for r in ctx.bank.values()),
            "enable_rconst_bridges": enable_rconst_bridges,
        },
    )
    return ctx.bank


# ---------------------------------------------------------------------------
# Stage Helpers
# ---------------------------------------------------------------------------


def _merge_antecedents(bank, stage, merge):
    started = monotonic()
    witnesses = {}
    merged = {
        rule.name: rule for rule in merge(list(bank.values()), witnesses=witnesses)
    }
    stage.mkdir()
    with (stage / "edits.jsonl").open("x") as audit:
        for original, (retained, mapping) in witnesses.items():
            audit.write(
                json.dumps(
                    {
                        "original": bank[original].pipe(),
                        "replacement": merged[retained].pipe(),
                        "point_mapping": mapping,
                    }
                )
                + "\n"
            )
    write_bank(
        stage,
        merged,
        {
            "input_rules": len(bank),
            "output_rules": len(merged),
            "merged": len(witnesses),
            "premises": sum(len(rule.premises) for rule in merged.values()),
            "guards": sum(len(rule.guards) for rule in merged.values()),
            "seconds": monotonic() - started,
        },
    )
    bank.clear()
    bank.update(merged)


def _prune_complex_rules(bank, stage, *, max_premises=12):
    """Drop irreducible rules exceeding the syntactic premise complexity bound."""
    started = monotonic()
    input_rules = len(bank)
    removed = [rule for rule in bank.values() if len(rule.premises) > max_premises]
    removed.sort(key=lambda rule: (-len(rule.premises), rule.name))
    stage.mkdir()
    with (stage / "edits.jsonl").open("x") as audit:
        for rule in removed:
            del bank[rule.name]
            audit.write(
                json.dumps(
                    {
                        "original": rule.pipe(),
                        "replacement": None,
                        "method": "max_premises_bound",
                        "max_premises": max_premises,
                    }
                )
                + "\n"
            )
    write_bank(
        stage,
        bank,
        {
            "max_premises": max_premises,
            "input_rules": input_rules,
            "output_rules": len(bank),
            "removed": len(removed),
            "premises": sum(len(rule.premises) for rule in bank.values()),
            "guards": sum(len(rule.guards) for rule in bank.values()),
            "seconds": monotonic() - started,
        },
    )
