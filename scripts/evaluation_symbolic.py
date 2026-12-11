"""Compare DDAR with and without extra rules on the supplied problem lists."""

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import signal
import time
from contextlib import closing
from functools import partial
from pathlib import Path

from newclid.api import DDAR
from newclid.evaluation.symbolic_worker import solve
from newclid.formulations.problem import ProblemJGEX
from newclid.process_workers import Workers


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bounded_reused(workers, job):
    name, _, seed, variant, _, _, wall_seconds, *_ = job
    result = workers.call(solve, job, wall_seconds)
    if result["status"] == "ok":
        return result["output"]
    timed_out = result.get("exitcode") == -signal.SIGALRM
    return {
        "problem": name,
        "seed": seed,
        "variant": variant,
        "status": "timeout" if timed_out else result["status"],
        "seconds": result["wall"],
        "error": "native solve time limit"
        if timed_out
        else result.get("error", "process wall limit"),
        "proof_rules": "",
    }


def load_baseline(source, config, suites):
    baseline_config = json.loads((source / "config.json").read_text())
    for key in (
        "seeds",
        "solve_seconds",
        "wall_seconds",
        "build_max_attempts",
    ):
        if baseline_config[key] != config[key]:
            raise ValueError(f"Baseline {key} differs from the requested evaluation")
    records = {}
    for repeat, seed in enumerate(config["seeds"], 1):
        for path, problems in suites:
            if config["suites"][str(path)] not in baseline_config["suites"].values():
                raise ValueError(f"Baseline lacks the exact benchmark {path}")
            csv_path = source / f"repeat_{repeat}" / f"{path.stem}.csv"
            with csv_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            by_problem = {row["problem"]: row for row in rows}
            if (
                len(rows) != len(problems)
                or by_problem.keys() != problems.keys()
                or any(
                    int(row["seed"]) != seed or row["variant"] != "baseline"
                    for row in rows
                )
            ):
                raise ValueError(f"Invalid baseline records in {csv_path}")
            records[repeat, path] = (by_problem, digest(csv_path))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite", action="append", nargs=2, metavar=("PATH", "COUNT"), required=True
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--additions", type=Path)
    parser.add_argument("--aux-rules", type=Path, default=None)
    parser.add_argument("--aux-top-k", type=int, default=256)
    parser.add_argument("--aux-branch-seconds", type=float, default=1.0)
    mode.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--native-bank", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reuse-baseline",
        type=Path,
        help="Directory of baseline CSVs and configuration for the same suites and seeds.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[123, 124, 125])
    parser.add_argument("--solve-seconds", type=int, default=60)
    parser.add_argument("--wall-seconds", type=int, default=120)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tasks-per-worker", type=int, default=1)
    parser.add_argument("--build-attempts", type=int, default=64)
    parser.add_argument("--builtin-first", action="store_true")
    parser.add_argument("--early-dedup", action="store_true")
    parser.add_argument("--anchored-first", action="store_true")
    parser.add_argument("--shortlist-first", action="store_true")
    parser.add_argument("--fact-anchored-first", action="store_true")
    parser.add_argument(
        "--bound-checks-first",
        action="store_true",
        help="Check fully bound custom-rule premises before binding more points.",
    )
    parser.add_argument(
        "--use-ray",
        action="store_true",
        help="Distribute problem solving across the connected Ray cluster.",
    )
    parser.add_argument(
        "--ray-address",
        default="auto",
        help="Ray cluster address when --use-ray is set (default: auto).",
    )
    args = parser.parse_args()
    if (
        min(
            args.solve_seconds,
            args.wall_seconds,
            args.workers,
            args.build_attempts,
            args.tasks_per_worker,
        )
        <= 0
        or args.wall_seconds < args.solve_seconds
    ):
        parser.error("positive limits required and wall limit must cover solve limit")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("repeat seeds must be distinct")
    if args.baseline_only and args.reuse_baseline is not None:
        parser.error("--baseline-only cannot reuse a baseline")
    additions_bytes = b"" if args.baseline_only else args.additions.read_bytes()
    additions_digest = hashlib.sha256(additions_bytes).hexdigest()
    additions = additions_bytes.decode("utf-8")
    rule_lines = [line.strip() for line in additions.splitlines() if line.strip()]
    guarded = (
        args.baseline_only
        or args.native_bank
        or args.additions.name.endswith(".pipe.txt")
        or any("|" in line for line in rule_lines)
    )
    if args.fact_anchored_first and not guarded:
        parser.error("--fact-anchored-first requires a native rule bank")
    if args.bound_checks_first and not guarded:
        parser.error("--bound-checks-first requires a native rule bank")
    if args.shortlist_first and not guarded:
        parser.error("--shortlist-first requires a native rule bank")
    if args.anchored_first and not guarded:
        parser.error("--anchored-first requires a native rule bank")
    if args.early_dedup and not guarded:
        parser.error("--early-dedup requires a native rule bank")
    if args.builtin_first and not guarded:
        parser.error("--builtin-first requires a native DDAR rule bank")
    bank_size = None
    if guarded and not args.baseline_only:
        DDAR.compile_custom_theorems(rule_lines)
        fields = [line.split("|", 3) for line in rule_lines]

        def condition_count(text):
            return sum(bool(fact.strip()) for fact in text.split(","))

        premises = sum(condition_count(rule[1]) for rule in fields)
        guards = sum(condition_count(rule[3]) for rule in fields if len(rule) > 3)
        bank_size = {
            "discovered_rules": len(fields),
            "premises": premises,
            "guards": guards,
            "total_conditions": premises + guards,
        }
        additions = ""
    suites = []
    for filename, count in args.suite:
        path = Path(filename)
        lines = [line for line in path.read_text().splitlines() if line]
        expected = int(count)
        if len(lines) != 2 * expected:
            raise ValueError("Unexpected line count: " + str(path))
        problems = ProblemJGEX.parse_txt_file(path)
        if len(problems) != expected:
            raise ValueError("Unexpected unique problem count: " + str(path))
        suites.append((path, problems))
    config = {
        "builtin_first": args.builtin_first,
        "early_dedup": args.early_dedup,
        "anchored_first": args.anchored_first,
        "shortlist_first": args.shortlist_first,
        "fact_anchored_first": args.fact_anchored_first,
        "bound_checks_first": args.bound_checks_first,
        "seeds": args.seeds,
        "solve_seconds": args.solve_seconds,
        "wall_seconds": args.wall_seconds,
        "workers": args.workers,
        "tasks_per_worker": args.tasks_per_worker,
        "build_max_attempts": args.build_attempts,
        "evaluator_sha256": digest(Path(__file__)),
        "thread_env": {
            key: os.environ.get(key)
            for key in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "suites": {
            str(path): {"count": len(problems), "sha256": digest(path)}
            for path, problems in suites
        },
    }
    baseline = (
        load_baseline(args.reuse_baseline, config, suites)
        if args.reuse_baseline is not None
        else {}
    )
    if args.reuse_baseline is not None:
        config["reused_baseline"] = str(args.reuse_baseline.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    preload = ["newclid.api"]
    aux_bytes = b""
    aux_digest = ""
    if args.aux_rules is not None:
        aux_bytes = args.aux_rules.read_bytes()
        aux_digest = hashlib.sha256(aux_bytes).hexdigest()
        os.environ["NEWCLID_TIER2_AUX_RULES"] = str(args.aux_rules.resolve())
        os.environ["NEWCLID_TIER2_AUX_TOP_K"] = str(args.aux_top_k)
        os.environ["NEWCLID_TIER2_AUX_BRANCH_SECONDS"] = str(args.aux_branch_seconds)
    else:
        os.environ.pop("NEWCLID_TIER2_AUX_RULES", None)
    if guarded and not args.baseline_only:
        os.environ["NEWCLID_SYMBOLIC_RULE_BANK"] = str(args.additions.resolve())
        os.environ["NEWCLID_SYMBOLIC_RULE_BANK_SHA256"] = additions_digest
        preload.append("newclid.evaluation.symbolic_rule_bank")
    multiprocessing.set_forkserver_preload(preload)
    summary = {}
    for repeat, seed in enumerate(args.seeds, 1):
        out = args.output / ("repeat_" + str(repeat))
        out.mkdir()
        repeat_summary = {}
        for path, problems in suites:
            variants_to_run = [] if args.baseline_only else [("candidate", additions)]
            if not baseline:
                variants_to_run.insert(0, ("baseline", ""))
            tasks = [
                (
                    name,
                    str(problem),
                    seed,
                    variant,
                    rules,
                    args.solve_seconds,
                    args.wall_seconds,
                    args.build_attempts,
                    guarded,
                    args.builtin_first,
                    args.early_dedup,
                    args.anchored_first,
                    args.shortlist_first,
                    args.fact_anchored_first,
                    args.bound_checks_first,
                )
                for name, problem in problems.items()
                for variant, rules in variants_to_run
            ]
            paired_start = time.monotonic()
            if args.use_ray:
                import ray

                if not ray.is_initialized():
                    ray.init(
                        address=args.ray_address,
                        ignore_reinit_error=True,
                        log_to_driver=False,
                    )
                ray_cpus = max(1, int(ray.cluster_resources().get("CPU", args.workers)))
                eff_workers = (
                    args.workers if "--workers" in os.sys.argv else ray_cpus
                )
                rules_payload_ref = ray.put(
                    (
                        guarded and not args.baseline_only,
                        additions_bytes,
                        additions_digest,
                        args.tasks_per_worker,
                        aux_bytes,
                        aux_digest,
                        args.aux_top_k,
                        args.aux_branch_seconds,
                    )
                )
                chunk_size = max(1, min(32, len(tasks) // max(eff_workers * 4, 1) or 1))
                chunks = [
                    tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)
                ]

                @ray.remote(num_cpus=1, max_retries=4)
                def _run_ray_eval_chunk(chunk, payload):
                    (
                        use_bank,
                        raw_bytes,
                        bank_digest,
                        tpw,
                        raw_aux,
                        aux_dig,
                        aux_k,
                        aux_sec,
                    ) = payload
                    global _RAY_EVAL_CACHE
                    cache = globals().get("_RAY_EVAL_CACHE")
                    cache_key = (use_bank, bank_digest, tpw, aux_dig, aux_k, aux_sec)
                    if cache is None or cache[0] != cache_key:
                        if cache is not None:
                            cache[1].close()
                        preload_mods = ["newclid.api"]
                        if aux_dig:
                            tmp_aux = Path(f"/tmp/ray_tier2_aux_{aux_dig}.json")
                            if not tmp_aux.exists():
                                tmp_tmp = Path(
                                    f"/tmp/ray_tier2_aux_{aux_dig}.{os.getpid()}.tmp"
                                )
                                tmp_tmp.write_bytes(raw_aux)
                                tmp_tmp.replace(tmp_aux)
                            os.environ["NEWCLID_TIER2_AUX_RULES"] = str(tmp_aux)
                            os.environ["NEWCLID_TIER2_AUX_TOP_K"] = str(aux_k)
                            os.environ["NEWCLID_TIER2_AUX_BRANCH_SECONDS"] = str(aux_sec)
                        else:
                            os.environ.pop("NEWCLID_TIER2_AUX_RULES", None)
                        if use_bank:
                            tmp_bank = Path(f"/tmp/ray_sym_bank_{bank_digest}.pipe.txt")
                            if not tmp_bank.exists():
                                tmp_tmp = Path(
                                    f"/tmp/ray_sym_bank_{bank_digest}.{os.getpid()}.tmp"
                                )
                                tmp_tmp.write_bytes(raw_bytes)
                                tmp_tmp.replace(tmp_bank)
                            os.environ["NEWCLID_SYMBOLIC_RULE_BANK"] = str(tmp_bank)
                            os.environ["NEWCLID_SYMBOLIC_RULE_BANK_SHA256"] = bank_digest
                            preload_mods.append("newclid.evaluation.symbolic_rule_bank")
                        multiprocessing.set_forkserver_preload(preload_mods)
                        cache = (cache_key, Workers(tpw))
                        globals()["_RAY_EVAL_CACHE"] = cache
                    local_workers = cache[1]
                    return [bounded_reused(local_workers, job) for job in chunk]

                records = []
                max_in_flight = max(eff_workers * 2, 64)
                pending_chunks = iter(enumerate(chunks))
                in_flight = {}
                blocked_node_ids: set[str] = set()
                rr_counter = 0

                def _submit_chunk(chunk_idx: int, chunk_data):
                    nonlocal rr_counter
                    if blocked_node_ids:
                        from ray.util.scheduling_strategies import (
                            NodeAffinitySchedulingStrategy,
                        )

                        alive_ids = [
                            n["NodeID"]
                            for n in ray.nodes()
                            if n.get("Alive")
                            and n.get("Resources", {}).get("CPU", 0) > 0
                            and n["NodeID"] not in blocked_node_ids
                        ]
                        if alive_ids:
                            target_id = alive_ids[rr_counter % len(alive_ids)]
                            rr_counter += 1
                            return _run_ray_eval_chunk.options(
                                scheduling_strategy=NodeAffinitySchedulingStrategy(
                                    node_id=target_id, soft=False
                                )
                            ).remote(chunk_data, rules_payload_ref)
                    return _run_ray_eval_chunk.remote(chunk_data, rules_payload_ref)

                for _ in range(max_in_flight):
                    item = next(pending_chunks, None)
                    if item is None:
                        break
                    idx, ch = item
                    in_flight[_submit_chunk(idx, ch)] = idx
                ordered_chunks = [None] * len(chunks)
                completed_count = 0
                next_log = 1000
                while in_flight:
                    ready, _ = ray.wait(list(in_flight.keys()), num_returns=1)
                    for ref in ready:
                        idx = in_flight.pop(ref)
                        try:
                            chunk_res = ray.get(ref)
                        except ray.exceptions.OutOfMemoryError as exc:
                            msg = str(exc)
                            marker = "ID: "
                            pos = msg.find(marker)
                            if pos != -1:
                                end = msg.find(")", pos + len(marker))
                                if end != -1:
                                    nid = msg[pos + len(marker) : end].strip()
                                    if nid and nid not in blocked_node_ids:
                                        blocked_node_ids.add(nid)
                                        print(
                                            f"[Ray] Excluding OOM-pressured node {nid[:12]}... and rescheduling chunk {idx}",
                                            flush=True,
                                        )
                            in_flight[_submit_chunk(idx, chunks[idx])] = idx
                            continue
                        nxt = next(pending_chunks, None)
                        if nxt is not None:
                            n_idx, n_ch = nxt
                            in_flight[_submit_chunk(n_idx, n_ch)] = n_idx
                        ordered_chunks[idx] = chunk_res
                        completed_count += len(chunk_res)
                        while completed_count >= next_log:
                            rate = completed_count / (time.monotonic() - paired_start)
                            remaining = (len(tasks) - completed_count) / rate
                            print(
                                f"{path.stem} repeat {repeat}: {completed_count}/{len(tasks)} solver runs, "
                                f"{rate:.1f}/s, estimated {remaining:.0f}s remaining",
                                flush=True,
                            )
                            next_log += 1000
                for chunk_res in ordered_chunks:
                    records.extend(chunk_res)
            else:
                with (
                    closing(Workers(args.tasks_per_worker)) as workers,
                    concurrent.futures.ThreadPoolExecutor(
                        max_workers=args.workers
                    ) as pool,
                ):
                    records = []
                    for record in pool.map(partial(bounded_reused, workers), tasks):
                        records.append(record)
                        completed = len(records)
                        if completed % 1000 == 0:
                            rate = completed / (time.monotonic() - paired_start)
                            remaining = (len(tasks) - completed) / rate
                            print(
                                f"{path.stem} repeat {repeat}: {completed}/{len(tasks)} solver runs, "
                                f"{rate:.1f}/s, estimated {remaining:.0f}s remaining",
                                flush=True,
                            )
            paired_wall_seconds = time.monotonic() - paired_start
            if len(records) != len(tasks):
                raise RuntimeError("Incomplete result set: " + str(path))
            with (out / (path.stem + ".csv")).open("x", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "problem",
                        "seed",
                        "variant",
                        "status",
                        "seconds",
                        "error",
                        "proof_rules",
                    ],
                )
                writer.writeheader()
                writer.writerows(records)
            if args.baseline_only:
                repeat_summary[path.stem] = {
                    "total": len(problems),
                    "standalone_wall_seconds": paired_wall_seconds,
                    "variants": {
                        "baseline": dict(
                            collections.Counter(r["status"] for r in records)
                        )
                    },
                }
                continue
            wall_time = {"paired_wall_seconds": paired_wall_seconds}
            if baseline:
                baseline_rows, baseline_digest = baseline[repeat, path]
                pairs = [(baseline_rows[row["problem"]], row) for row in records]
                wall_time = {
                    "candidate_wall_seconds": paired_wall_seconds,
                    "baseline_csv_sha256": baseline_digest,
                }
            else:
                pairs = list(zip(records[::2], records[1::2], strict=True))
            variants = {
                variant: dict(collections.Counter(row["status"] for row in group))
                for variant, group in zip(
                    ("baseline", "candidate"), zip(*pairs, strict=True), strict=True
                )
            }
            if any(
                a["problem"] != b["problem"]
                or a["variant"] != "baseline"
                or b["variant"] != "candidate"
                for a, b in pairs
            ):
                raise RuntimeError("Paired records are misaligned: " + str(path))
            gains = collections.Counter(
                a["status"]
                for a, b in pairs
                if a["status"] != "solved" and b["status"] == "solved"
            )
            losses = collections.Counter(
                b["status"]
                for a, b in pairs
                if a["status"] == "solved" and b["status"] != "solved"
            )
            repeat_summary[path.stem] = {
                "total": len(problems),
                **wall_time,
                "candidate_seconds": sum(
                    r["seconds"] for r in records if r["variant"] == "candidate"
                ),
                "variants": variants,
                "gained": sum(gains.values()),
                "gained_by_baseline_status": dict(gains),
                "lost": sum(losses.values()),
                "lost_by_candidate_status": dict(losses),
            }
        (out / "summary.json").write_text(json.dumps(repeat_summary, indent=2) + "\n")
        summary["repeat_" + str(repeat)] = {"seed": seed, "suites": repeat_summary}
        print(
            json.dumps({"repeat": repeat, "seed": seed, "suites": repeat_summary}),
            flush=True,
        )
    aggregate = {}
    for path, _ in suites:
        per_repeat = [
            summary["repeat_" + str(i)]["suites"][path.stem]
            for i in range(1, len(args.seeds) + 1)
        ]
        aggregate[path.stem] = {}
        for variant in per_repeat[0]["variants"]:
            values = [item["variants"][variant].get("solved", 0) for item in per_repeat]
            aggregate[path.stem][variant] = {
                "scores": values,
                "mean": sum(values) / len(values),
                "minimum": min(values),
                "maximum": max(values),
            }
    (args.output / "summary.json").write_text(
        json.dumps(
            {"rule_bank": bank_size, "repeats": summary, "aggregate": aggregate},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
