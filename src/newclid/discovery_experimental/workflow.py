"""Plug-and-play end-to-end workflow for Tier-1 + Tier-2 rule discovery, compression, and evaluation."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Callable


@dataclass(frozen=True)
class StepSpec:
    name: str
    description: str
    default_enabled: bool = True


WORKFLOW_STEPS: tuple[StepSpec, ...] = (
    StepSpec(
        "tier1_discover",
        "Extract, pre-filter (<=15 prems), certify, and pre-compress Tier-1 rules from raw proofs.",
    ),
    StepSpec(
        "tier1_compress",
        "Run pure zero-prior lossless Tier-1 deep compression (bridges, guards, merges, native LOO).",
    ),
    StepSpec(
        "tier2_mine",
        "Mine 1-pt (+ sparse top-up) & k-pt Tier-2 rules, losslessly compress against Core, and merge premises.",
    ),
    StepSpec(
        "tier2_compress",
        "Re-run standalone lossless Tier-2 compression + premise merging on an existing aux bank.",
        default_enabled=False,
    ),
    StepSpec(
        "tier1_factor",
        "Run strictly acyclic cross-tier Tier-1 factoring (p >= 6) using Core + compressed Tier-2.",
    ),
    StepSpec(
        "soundness",
        "Run Deg-10K soundness gate on final Tier-1 bank (strictly 0 FP).",
        default_enabled=False,
    ),
    StepSpec(
        "eval",
        "Run 3-suite symbolic evaluation (IMO-30, JGEX-231, HAGeo-409) on final Tier-1 + Tier-2.",
        default_enabled=False,
    ),
)

STEP_NAMES: tuple[str, ...] = tuple(s.name for s in WORKFLOW_STEPS)
DEFAULT_STEPS: tuple[str, ...] = tuple(
    s.name for s in WORKFLOW_STEPS if s.default_enabled
)


def format_step_table() -> str:
    lines = ["Available workflow steps (in canonical order):"]
    for idx, step in enumerate(WORKFLOW_STEPS, 1):
        tag = "default" if step.default_enabled else "optional"
        lines.append(f"  {idx}. {step.name:<16} [{tag:<8}] {step.description}")
    return "\n".join(lines)


def resolve_steps(
    *,
    steps: list[str] | None = None,
    skip: list[str] | None = None,
    from_step: str | None = None,
    until_step: str | None = None,
) -> list[str]:
    """Resolve an ordered, validated list of workflow steps to execute."""
    valid = set(STEP_NAMES)

    def _split_tokens(raw: list[str] | None) -> list[str]:
        out: list[str] = []
        for item in raw or []:
            for tok in item.split(","):
                tok = tok.strip()
                if tok:
                    if tok not in valid:
                        raise ValueError(
                            f"Unknown step '{tok}'. Valid steps: {', '.join(STEP_NAMES)}"
                        )
                    out.append(tok)
        return out

    if steps:
        selected = _split_tokens(steps)
        # Preserve canonical order while deduplicating
        selected_set = set(selected)
        ordered = [name for name in STEP_NAMES if name in selected_set]
    else:
        ordered = list(DEFAULT_STEPS)

    if from_step is not None:
        if from_step not in valid:
            raise ValueError(
                f"Unknown --from step '{from_step}'. Valid steps: {', '.join(STEP_NAMES)}"
            )
        start_idx = STEP_NAMES.index(from_step)
        # If from_step is optional and not already selected, include steps from start_idx onward
        tail = set(STEP_NAMES[start_idx:])
        ordered = [name for name in ordered if name in tail]
        if from_step not in ordered:
            ordered = [from_step] + ordered

    if until_step is not None:
        if until_step not in valid:
            raise ValueError(
                f"Unknown --until step '{until_step}'. Valid steps: {', '.join(STEP_NAMES)}"
            )
        end_idx = STEP_NAMES.index(until_step)
        head = set(STEP_NAMES[: end_idx + 1])
        ordered = [name for name in ordered if name in head]
        if until_step not in ordered:
            ordered.append(until_step)

    skip_set = set(_split_tokens(skip))
    return [name for name in ordered if name not in skip_set]


def _require_path(path: Path | None, label: str) -> Path:
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"Required input '{label}' not found ({path}). "
            f"Either enable its producer step or pass the corresponding override flag."
        )
    return path


def _resolve_bank_file(path: Path) -> Path:
    return path / "rules_discovered.txt" if path.is_dir() else path


def _first_existing_bank(*paths: Path) -> Path | None:
    for cand in paths:
        p = _resolve_bank_file(cand)
        if p.exists():
            return p
    return None


def _run_json_subprocess(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    last = next(
        (ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{")),
        "{}",
    )
    return json.loads(last)


def run_discovery_workflow(
    output_dir: Path,
    *,
    raw_proofs: Path | None = None,
    steps: list[str] | None = None,
    workers: int = 16,
    use_ray: bool = False,
    ray_address: str = "auto",
    tier1_raw_dir: Path | None = None,
    tier1_pure_dir: Path | None = None,
    tier1_final_path: Path | None = None,
    aux_init_path: Path | None = None,
    aux_final_path: Path | None = None,
    deg_dir: Path | None = None,
    reuse_baseline: Path | None = None,
    eval_solve_seconds: int | None = None,
    core_max_premises: int = 5,
    factor_min_premises: int = 6,
    step_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Execute the requested subset of discovery/compression/eval stages in canonical order."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    active_steps = list(steps) if steps is not None else list(DEFAULT_STEPS)

    # Track live artifact paths across pluggable stages (auto-resolving existing defaults)
    state: dict[str, Any] = {
        "output_dir": output_dir,
        "raw_proofs": Path(raw_proofs) if raw_proofs is not None else None,
        "tier1_raw_dir": Path(tier1_raw_dir)
        if tier1_raw_dir is not None
        else output_dir / "t1_raw",
        "tier1_pure_dir": Path(tier1_pure_dir)
        if tier1_pure_dir is not None
        else output_dir / "tier1_pure",
        "tier1_final_path": Path(tier1_final_path)
        if tier1_final_path is not None
        else output_dir / "bank" / "rules_discovered.txt",
        "aux_init_path": Path(aux_init_path)
        if aux_init_path is not None
        else output_dir / "aux_init.json",
        "aux_final_path": Path(aux_final_path)
        if aux_final_path is not None
        else output_dir / "aux_rules_tier2.json",
        "deg_dir": Path(deg_dir)
        if deg_dir is not None
        else Path("archive/experiments/frozen-degeneracy-10k"),
        "reuse_baseline": Path(reuse_baseline) if reuse_baseline is not None else None,
        "eval_solve_seconds": eval_solve_seconds,
        "workers": workers,
        "use_ray": use_ray,
        "ray_address": ray_address,
        "core_max_premises": core_max_premises,
        "factor_min_premises": factor_min_premises,
    }

    def _run_tier1_discover(st: dict[str, Any]) -> dict[str, Any]:
        from .pipeline import run as run_t1

        raw = _require_path(st["raw_proofs"], "--raw-proofs")
        out = st["tier1_raw_dir"]
        # Pre-filter >15-premise candidates before algebraic certification (skips ~60% slow candidates
        # that prune-complex-rules drops anyway; candidates.jsonl still retains them for Tier-2 mining).
        # Also skip duplicate deep compression when tier1_compress runs right after.
        return run_t1(
            raw,
            out,
            workers=st["workers"],
            rule_timeout=2.5,
            singular_timeout=0.45,
            max_new_premises=15,
            max_premises=15,
            stage_candidates=True,
            deep_proof_compression="tier1_compress" not in active_steps,
        )

    def _run_tier2_mine(st: dict[str, Any]) -> dict[str, Any]:
        from .aux_rules import mine_tier2_aux_bank

        raw = _require_path(st["raw_proofs"], "--raw-proofs")
        bank_dir = st["tier1_raw_dir"] if st["tier1_raw_dir"].exists() else None
        t1_for_core = _first_existing_bank(
            st["tier1_pure_dir"], st["tier1_final_path"], st["tier1_raw_dir"]
        )
        out_path = (
            st["aux_init_path"]
            if "tier2_compress" in active_steps
            else st["aux_final_path"]
        )
        _, stats = mine_tier2_aux_bank(
            raw,
            bank_dir=bank_dir,
            tier1_rules_path=t1_for_core,
            core_max_premises=st["core_max_premises"],
            output_path=out_path,
            workers=st["workers"],
        )
        return stats

    def _run_tier1_compress(st: dict[str, Any]) -> dict[str, Any]:
        from .compression.workflow import compress_existing_bank_lossless

        src = _require_path(st["tier1_raw_dir"], "--tier1-raw")
        pure_bank = compress_existing_bank_lossless(
            src, st["tier1_pure_dir"], st["workers"], enable_rconst_bridges=True
        )
        return {
            "tier1_pure_rules": len(pure_bank),
            "tier1_pure_path": str(st["tier1_pure_dir"] / "rules_discovered.txt"),
        }

    def _run_tier2_compress(st: dict[str, Any]) -> dict[str, Any]:
        from .aux_rules import (
            compress_aux_rules_lossless,
            load_aux_rules,
            save_aux_rules,
        )
        from .compression.model import read_bank

        raw = _require_path(st["raw_proofs"], "--raw-proofs")
        aux_src = _require_path(st["aux_init_path"], "--aux-init")
        t1_src = _first_existing_bank(
            st["tier1_pure_dir"], st["tier1_final_path"], st["tier1_raw_dir"]
        )
        core_rules = None
        if t1_src is not None:
            t1_bank = read_bank(t1_src)
            core_rules = [
                r
                for r in t1_bank.values()
                if len(r.premises) <= st["core_max_premises"]
            ]
        aux_in = load_aux_rules(aux_src)
        _, joint_t2, stats = compress_aux_rules_lossless(
            aux_in,
            raw_proofs_path=raw,
            core_tier1_rules=core_rules,
            workers=st["workers"],
        )
        save_aux_rules(joint_t2, st["aux_final_path"], merge_premises=True)
        stats["aux_final_path"] = str(st["aux_final_path"])
        return stats

    def _run_tier1_factor(st: dict[str, Any]) -> dict[str, Any]:
        from .aux_rules import (
            factor_tier1_with_aux_rules,
            load_aux_rules,
            load_rule_coordinates,
        )
        from .compression.model import read_bank, write_bank

        pure_dir = _require_path(st["tier1_pure_dir"], "--tier1-pure")
        aux_path = (
            st["aux_final_path"]
            if st["aux_final_path"].exists()
            else _require_path(st["aux_init_path"], "--aux-final / --aux-init")
        )
        pure_bank = read_bank(_resolve_bank_file(pure_dir))
        coord_src = st["tier1_raw_dir"] if st["tier1_raw_dir"].exists() else pure_dir
        all_coords = load_rule_coordinates(coord_src)
        active_coords = {k: all_coords[k] for k in pure_bank if k in all_coords}
        aux_rules = load_aux_rules(aux_path)
        factored_bank, factored_map, factor_sec = factor_tier1_with_aux_rules(
            pure_bank,
            active_coords,
            aux_rules,
            min_premises=st["factor_min_premises"],
            core_max_premises=st["core_max_premises"],
            top_k=128,
            full_tier1_k=48,
            baseline_branch_seconds=0.04,
            branch_seconds=0.06,
            enable_multi_point=True,
            enable_two_step=False,
            use_ddar_closure=True,
            workers=st["workers"],
        )
        final_dir = st["tier1_final_path"].parent
        final_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "tier1_pure_rules": len(pure_bank),
            "tier1_final_rules": len(factored_bank),
            "tier1_factored_removed": len(factored_map),
            "factor_seconds": round(factor_sec, 2),
            "final_rules_path": str(st["tier1_final_path"]),
        }
        write_bank(final_dir, factored_bank, report)
        return report

    def _run_soundness(st: dict[str, Any]) -> dict[str, Any]:
        t1_file = _require_path(
            _first_existing_bank(
                st["tier1_final_path"], st["tier1_pure_dir"], st["tier1_raw_dir"]
            ),
            "--tier1-final",
        )
        deg_src = _require_path(st["deg_dir"], "--deg-dir")
        deg_out = st["output_dir"] / "deg"
        cmd = [
            sys.executable,
            "scripts/evaluation_degeneracy.py",
            str(t1_file),
            str(deg_src),
            str(deg_out),
            "--workers",
            str(st["workers"]),
        ]
        if st["use_ray"]:
            cmd.extend(["--use-ray", "--ray-address", st["ray_address"]])
        return _run_json_subprocess(cmd)

    def _run_eval(st: dict[str, Any]) -> dict[str, Any]:
        t1_file = _require_path(
            _first_existing_bank(
                st["tier1_final_path"], st["tier1_pure_dir"], st["tier1_raw_dir"]
            ),
            "--tier1-final",
        )
        aux_file = (
            st["aux_final_path"]
            if st["aux_final_path"].exists()
            else (st["aux_init_path"] if st["aux_init_path"].exists() else None)
        )
        eval_out = st["output_dir"] / "eval"
        cmd = [
            sys.executable,
            "scripts/evaluation_symbolic.py",
            "--additions",
            str(t1_file),
            "--output",
            str(eval_out),
            "--workers",
            str(st["workers"]),
        ]
        if aux_file is not None:
            cmd.extend(["--aux-rules", str(aux_file)])
        if st["reuse_baseline"] is not None:
            cmd.extend(["--reuse-baseline", str(st["reuse_baseline"])])
        if st["eval_solve_seconds"] is not None:
            cmd.extend(
                [
                    "--solve-seconds",
                    str(st["eval_solve_seconds"]),
                    "--wall-seconds",
                    str(st["eval_solve_seconds"] + 60),
                ]
            )
        if st["use_ray"]:
            cmd.extend(["--use-ray", "--ray-address", st["ray_address"]])
        return _run_json_subprocess(cmd)

    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "tier1_discover": _run_tier1_discover,
        "tier2_mine": _run_tier2_mine,
        "tier1_compress": _run_tier1_compress,
        "tier2_compress": _run_tier2_compress,
        "tier1_factor": _run_tier1_factor,
        "soundness": _run_soundness,
        "eval": _run_eval,
    }
    if step_handlers:
        handlers.update(step_handlers)

    started = monotonic()
    step_reports: dict[str, Any] = {}
    for step_name in active_steps:
        t0 = monotonic()
        print(f"[workflow] >>> starting step: {step_name}", flush=True)
        res = handlers[step_name](state)
        elapsed = round(monotonic() - t0, 2)
        step_reports[step_name] = {"elapsed_seconds": elapsed, "result": res}
        print(f"[workflow] <<< finished step: {step_name} ({elapsed}s)", flush=True)

    summary = {
        "steps_executed": active_steps,
        "total_seconds": round(monotonic() - started, 2),
        "artifacts": {
            "tier1_final": str(state["tier1_final_path"]),
            "aux_final": str(state["aux_final_path"]),
        },
        "steps": step_reports,
    }
    (output_dir / "workflow_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-proofs", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--steps",
        action="append",
        default=None,
        help="Comma-separated or repeatable steps to run (default: all 4 discovery/compression steps).",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=None,
        help="Comma-separated or repeatable steps to skip.",
    )
    parser.add_argument(
        "--from", dest="from_step", default=None, help="Start from this step."
    )
    parser.add_argument(
        "--until", dest="until_step", default=None, help="Stop after this step."
    )
    parser.add_argument(
        "--list-steps", action="store_true", help="Print steps and exit."
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--use-ray", action="store_true")
    parser.add_argument("--ray-address", default="auto")
    # Optional plug-in artifact overrides when skipping earlier steps
    parser.add_argument(
        "--tier1",
        type=Path,
        default=None,
        help="Existing Tier-1 bank dir or rules_discovered.txt to reuse when skipping earlier Tier-1 steps.",
    )
    parser.add_argument(
        "--aux",
        type=Path,
        default=None,
        help="Existing Tier-2 aux rules JSON to reuse when skipping tier2_mine.",
    )
    parser.add_argument("--reuse-baseline", type=Path, default=None)
    parser.add_argument(
        "--eval-solve-seconds",
        type=int,
        default=None,
        help="Optional per-problem solve timeout (seconds) forwarded to evaluation_symbolic.py.",
    )
    args = parser.parse_args(argv)

    if args.list_steps:
        print(format_step_table())
        return
    if args.output is None:
        parser.error("--output is required")
    try:
        active_steps = resolve_steps(
            steps=args.steps,
            skip=args.skip,
            from_step=args.from_step,
            until_step=args.until_step,
        )
    except ValueError as err:
        parser.error(str(err))

    t1_override = args.tier1
    t1_raw = (
        t1_override if (t1_override and "tier1_discover" not in active_steps) else None
    )
    t1_pure = (
        t1_override if (t1_override and "tier1_compress" not in active_steps) else None
    )
    t1_final = (
        t1_override
        if (
            t1_override
            and "tier1_factor" not in active_steps
            and "tier1_compress" not in active_steps
        )
        else None
    )
    aux_init = args.aux if (args.aux and "tier2_mine" not in active_steps) else None
    aux_final = (
        args.aux
        if (
            args.aux
            and "tier2_mine" not in active_steps
            and "tier2_compress" not in active_steps
        )
        else None
    )

    from .ray_backend import available_ray_cpus, ray_execution

    ctx = (
        ray_execution(True, address=args.ray_address) if args.use_ray else nullcontext()
    )
    with ctx:
        eff_workers = (
            args.workers
            if (
                not args.use_ray
                or "--workers" in (argv if argv is not None else sys.argv)
            )
            else available_ray_cpus()
        )
        summary = run_discovery_workflow(
            args.output,
            raw_proofs=args.raw_proofs,
            steps=active_steps,
            workers=eff_workers,
            use_ray=args.use_ray,
            ray_address=args.ray_address,
            tier1_raw_dir=t1_raw,
            tier1_pure_dir=t1_pure,
            tier1_final_path=t1_final,
            aux_init_path=aux_init,
            aux_final_path=aux_final,
            reuse_baseline=args.reuse_baseline,
            eval_solve_seconds=args.eval_solve_seconds,
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
