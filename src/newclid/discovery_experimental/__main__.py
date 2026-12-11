"""Discover DDAR rules from generated geometry proofs."""

import argparse
import json
import math
import sys
from pathlib import Path


def main():
    if sys.argv[1:2] == ["scaling"]:
        from .scaling import main as run_scaling

        run_scaling(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--use-ray",
        action="store_true",
        help="Run extraction, certification, and compression on the connected Ray cluster.",
    )
    parser.add_argument(
        "--ray-address",
        default="auto",
        help="Ray cluster address when --use-ray is set (default: auto).",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--min-proof-support",
        type=int,
        default=1,
        help="Require this many distinct generation seeds; proofs without a seed count by input row.",
    )
    parser.add_argument("--rule-timeout", type=float, default=6)
    parser.add_argument("--singular-timeout", type=float, default=1)
    parser.add_argument(
        "--bounded-coordinates",
        action="store_true",
        help="Drop implied diff guards for evaluation coordinates bounded by 1e100 in magnitude.",
    )
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument(
        "--candidate-input",
        action="store_true",
        help="Read already extracted candidates for a paired benchmark.",
    )
    input_mode.add_argument(
        "--certified-input",
        action="store_true",
        help="Compress a completed certification directory from a prior run.",
    )
    parser.add_argument(
        "--reuse-certification",
        type=Path,
        help="Reuse a completed certification for a byte-identical candidate prefix.",
    )
    parser.add_argument(
        "--reuse-certified-bank",
        type=Path,
        help="Reuse already certified rules by rule_id from a completed certification directory.",
    )
    parser.add_argument(
        "--max-new-premises",
        type=int,
        help="Only certify newly seen candidates with at most this many premises.",
    )
    parser.add_argument(
        "--max-premises",
        type=int,
        default=15,
        help="Premise-count cap for prune-complex-rules applied AFTER reprove-length (default: 15, i.e. <=15 premises; pass 0 to disable).",
    )
    parser.add_argument(
        "--factor-aux-rules",
        type=Path,
        default=None,
        help="Optional calibrated Tier-2 aux rules JSON for early reverse-factoring after prune-complex-rules.",
    )
    parser.add_argument(
        "--mine-aux-rules",
        action="store_true",
        help="Automatically mine Tier-2 aux rules right after prune-complex-rules and use them for early reverse-factoring.",
    )
    parser.add_argument(
        "--mine-aux-raw-proofs",
        type=Path,
        default=None,
        help="Raw proofs JSONL for --mine-aux-rules (optional; defaults to --input or staged candidates-manifest.json).",
    )
    parser.add_argument(
        "--resume-certification",
        action="store_true",
        help="Continue incomplete candidate certification in the same output directory.",
    )
    parser.add_argument(
        "--stage-candidates",
        action="store_true",
        help="Save extracted candidates and journal certification for a resumable proof run.",
    )
    parser.add_argument("--local-compositions", action="store_true")
    parser.add_argument("--shorten-frontiers", action="store_true")
    parser.add_argument("--shrink-dag-frontiers", action="store_true")
    parser.add_argument("--structural-names", action="store_true")
    parser.add_argument(
        "--deep-proof-compression",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run all certified deep compression passes (default).",
    )
    parser.add_argument(
        "--entailed-coverage",
        action="store_true",
        help="Apply a second coverage pass using certified consequences of premises.",
    )
    parser.add_argument(
        "--disable-stage",
        action="append",
        default=[],
        metavar="STAGE",
        help="Disable a compression stage or `group:<group>` (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="Print toggleable compression stages and groups, then exit.",
    )
    args = parser.parse_args()
    from .compression.registry import format_stage_table, resolve_disabled_stages

    if args.list_stages:
        print(format_stage_table())
        return
    if args.input is None or args.output is None:
        parser.error("--input and --output are required")
    try:
        disabled_stages = resolve_disabled_stages(args.disable_stage)
    except ValueError as error:
        parser.error(str(error))
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.min_proof_support < 1:
        parser.error("minimum proof support must be positive")
    if args.candidate_input and args.stage_candidates:
        parser.error("--stage-candidates requires source proofs")
    if args.certified_input and (
        args.reuse_certification is not None
        or args.reuse_certified_bank is not None
        or args.max_new_premises is not None
        or args.resume_certification
        or args.stage_candidates
    ):
        parser.error("Certification reuse and resume require proofs or candidates")
    if args.reuse_certified_bank is not None and args.reuse_certification is not None:
        parser.error(
            "--reuse-certified-bank cannot be combined with --reuse-certification"
        )
    if args.max_new_premises is not None and args.max_new_premises < 1:
        parser.error("--max-new-premises must be positive")
    if args.max_premises == 0:
        args.max_premises = None
    elif args.max_premises is not None and args.max_premises < 0:
        parser.error("--max-premises must be non-negative (0 to disable)")
    if args.candidate_input and args.local_compositions:
        parser.error("--local-compositions requires source proofs")
    if args.candidate_input and args.shorten_frontiers:
        parser.error("--shorten-frontiers requires source proofs")
    if args.candidate_input and args.shrink_dag_frontiers:
        parser.error("--shrink-dag-frontiers requires source proofs")
    if args.candidate_input and args.structural_names:
        parser.error("--structural-names requires source proofs")
    if args.candidate_input and args.min_proof_support > 1:
        parser.error("minimum proof support above 1 requires source proofs")
    if not math.isfinite(args.rule_timeout) or not math.isfinite(args.singular_timeout):
        parser.error("timeouts must be finite")
    if not 0 < args.singular_timeout < args.rule_timeout:
        parser.error("Singular timeout must be positive and below the rule timeout")
    from .ray_backend import available_ray_cpus, ray_execution

    if args.use_ray:
        with ray_execution(True, address=args.ray_address):
            effective_workers = (
                args.workers if "--workers" in sys.argv else available_ray_cpus()
            )
            _dispatch_cli(args, disabled_stages, effective_workers)
    else:
        _dispatch_cli(args, disabled_stages, args.workers)


def _dispatch_cli(args, disabled_stages, workers):
    if args.certified_input:
        if (
            args.limit is not None
            or args.min_proof_support != 1
            or args.local_compositions
            or args.shorten_frontiers
            or args.structural_names
        ):
            raise SystemExit(
                "extraction options require source proof or candidate input"
            )
        if not args.input.is_dir():
            raise SystemExit(
                "certified input must be a completed certification directory"
            )
        from .pipeline import compress_certification_checkpoint

        report = compress_certification_checkpoint(
            args.input,
            args.output,
            workers=workers,
            bounded_coordinates=args.bounded_coordinates,
            entailed_coverage=args.entailed_coverage,
            deep_proof_compression=args.deep_proof_compression,
            disabled_stages=disabled_stages,
            max_premises=args.max_premises,
            factor_aux_rules_path=str(args.factor_aux_rules.resolve())
            if args.factor_aux_rules is not None
            else None,
            mine_aux_rules=args.mine_aux_rules,
            mine_aux_raw_proofs=str(args.mine_aux_raw_proofs.resolve())
            if args.mine_aux_raw_proofs is not None
            else None,
        )
        print(json.dumps(report), flush=True)
        return
    if not args.input.is_file():
        raise SystemExit("input must be a JSONL file")

    from .pipeline import run

    report = run(
        args.input,
        args.output,
        workers=workers,
        limit=args.limit,
        rule_timeout=args.rule_timeout,
        singular_timeout=args.singular_timeout,
        candidate_input=args.candidate_input,
        reuse_certification=args.reuse_certification,
        reuse_certified_bank=args.reuse_certified_bank,
        max_new_premises=args.max_new_premises,
        resume_certification=args.resume_certification,
        stage_candidates=args.stage_candidates,
        bounded_coordinates=args.bounded_coordinates,
        min_proof_support=args.min_proof_support,
        include_local_compositions=args.local_compositions,
        entailed_coverage=args.entailed_coverage,
        shorten_frontiers=args.shorten_frontiers,
        shrink_dag_frontiers=args.shrink_dag_frontiers,
        structural_names=args.structural_names,
        deep_proof_compression=args.deep_proof_compression,
        disabled_stages=disabled_stages,
        max_premises=args.max_premises,
        factor_aux_rules_path=str(args.factor_aux_rules.resolve())
        if args.factor_aux_rules is not None
        else None,
        mine_aux_rules=args.mine_aux_rules,
        mine_aux_raw_proofs=str(args.mine_aux_raw_proofs.resolve())
        if args.mine_aux_raw_proofs is not None
        else None,
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
