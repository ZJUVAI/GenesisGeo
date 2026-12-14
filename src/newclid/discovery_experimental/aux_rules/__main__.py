"""CLI for unified zero-prior Tier-2 auxiliary rule mining and lossless compression."""

import argparse
from contextlib import nullcontext
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-proofs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, default=None)
    parser.add_argument("--tier1-rules", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--use-ray", action="store_true")
    parser.add_argument("--ray-address", default="auto")
    args = parser.parse_args()

    from ..ray_backend import available_ray_cpus, ray_execution
    from .miner import mine_tier2_aux_bank

    ctx = (
        ray_execution(True, address=args.ray_address) if args.use_ray else nullcontext()
    )
    with ctx:
        workers = (
            args.workers
            if (not args.use_ray or "--workers" in sys.argv)
            else available_ray_cpus()
        )
        _, stats = mine_tier2_aux_bank(
            args.raw_proofs,
            bank_dir=args.bank_dir,
            tier1_rules_path=args.tier1_rules,
            output_path=args.output,
            workers=workers,
        )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
