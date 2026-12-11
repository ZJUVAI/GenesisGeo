"""Run raw-proof discovery, compression and symbolic evaluation in scale order."""

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

SUITES = (
    ("benchmarks/imo_30.txt", 30),
    ("benchmarks/jgex_231.txt", 231),
    ("benchmarks/hageo_409.txt", 409),
    ("archive/experiments/frozen-synthetic-10k/suite.txt", 10000),
)
BANK_NAMES = ("10K", "100K", "1M")
DEGENERACY = "archive/experiments/frozen-degeneracy-10k"


def _digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(path.read_text())


def _write(path, content):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def _attempt(path):
    if not path.exists():
        return path
    for index in range(2, sys.maxsize):
        candidate = path.with_name(f"{path.name}-{index}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find unused output path near {path}")


def _run(command, log, environment, address_limit):
    command = [sys.executable, "-u", *map(str, command)]
    if address_limit:
        command = ["prlimit", f"--as={address_limit}:{address_limit}", "--", *command]
    print(f"Running {log.relative_to(log.parents[1])}", flush=True)
    with (
        log.open("a") as stream,
        subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        ) as process,
    ):
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def _evaluate_run(run, output, suites, workers, seed, solve_seconds, wall_seconds):
    baseline = output / "baseline"
    baseline.mkdir(exist_ok=True)
    base = ["scripts/evaluation.py", "--symbolic"]
    for suite, count in suites:
        base.extend(("--suite", suite, count))
    base.extend(
        (
            "--workers",
            workers,
            "--seeds",
            seed,
            "--tasks-per-worker",
            64,
            "--solve-seconds",
            solve_seconds,
            "--wall-seconds",
            wall_seconds,
        )
    )

    def evaluate(directory, additions=None):
        target = directory / "evaluation"
        if not (target / "summary.json").is_file():
            scratch = _attempt(directory / "evaluation-attempt")
            mode = (
                ["--baseline-only"]
                if additions is None
                else [
                    "--additions",
                    additions,
                    "--native-bank",
                    "--reuse-baseline",
                    baseline / "evaluation",
                    "--builtin-first",
                    "--early-dedup",
                    "--bound-checks-first",
                ]
            )
            run([*base, *mode, "--output", scratch], directory / "evaluation.log")
            scratch.rename(target)
        return _json(target / "summary.json")

    return evaluate


def _publish(output, suites, reports):
    columns = ["规模", "规则", "前提", "守卫", "前提 + 守卫", "压缩秒", "发现总秒"]
    stems = [Path(path).stem for path, _ in suites]
    columns.extend(stems)
    table = [
        "| " + " | ".join(columns) + " |",
        "|---" + "|---:" * (len(columns) - 1) + "|",
    ]
    for scale, report in reports.items():
        original = scale == "baseline"
        discovery = report.get("discovery", {})
        evaluation = report["evaluation"]
        rule_bank = evaluation["rule_bank"] or {}
        row = [
            "原版 DDAR"
            if original
            else f"{int(scale):,}"
            if scale.isdecimal()
            else scale,
            *[
                f"{rule_bank.get(key, 0):,}"
                for key in (
                    "discovered_rules",
                    "premises",
                    "guards",
                    "total_conditions",
                )
            ],
            *[
                f"{discovery[key]:.2f}" if key in discovery else "—"
                for key in ("compression_seconds", "seconds")
            ],
        ]
        variant = "baseline" if original else "candidate"
        wall_key = "standalone_wall_seconds" if original else "candidate_wall_seconds"
        for stem in stems:
            result = evaluation["repeats"]["repeat_1"]["suites"][stem]
            solved = result["variants"][variant].get("solved", 0)
            row.append(f"{solved:,}/{result['total']:,} / {result[wall_key]:.2f}")
        table.append("| " + " | ".join(row) + " |")
    _write(output / "results.md", "\n".join(table) + "\n")
    _write(output / "scaling-summary.json", json.dumps(reports, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--banks", nargs=3, type=Path, metavar=BANK_NAMES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--limits", type=int, nargs="+", default=[10000, 100000, 1000000]
    )
    parser.add_argument("--suite", nargs=2, action="append", metavar=("PATH", "COUNT"))
    parser.add_argument("--degeneracy", type=Path, default=Path(DEGENERACY))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--solve-seconds", type=int, default=30)
    parser.add_argument("--wall-seconds", type=int, default=60)
    parser.add_argument("--address-limit-gb", type=float, default=2.7)
    args = parser.parse_args(argv)
    if (
        args.workers < 1
        or args.limits != sorted(set(args.limits))
        or args.limits[0] < 1
    ):
        parser.error(
            "Worker count and strictly ascending proof limits must be positive."
        )
    if args.banks and any(not bank.is_file() for bank in args.banks):
        parser.error("Each rule bank must be an existing file.")
    if args.input and not args.input.is_file():
        parser.error("Input must be an existing raw proof JSONL file.")
    if not (Path("scripts/evaluation.py").is_file() and args.degeneracy.is_dir()):
        parser.error("Run from the repository root with a frozen degeneracy directory.")
    suites = [
        (Path(path).resolve(), int(count)) for path, count in (args.suite or SUITES)
    ]
    if len({path.stem for path, _ in suites}) != len(suites):
        parser.error("Suite filenames must have distinct stems.")
    if (
        not 0 < args.solve_seconds <= args.wall_seconds
        or not math.isfinite(args.address_limit_gb)
        or args.address_limit_gb <= 0
    ):
        parser.error("Timeouts and address-space limit must be positive.")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The selected output already has an active run.")
        _execute(args, output, suites, parser)


def _execute(args, output, suites, parser):
    inputs = [
        *(args.banks or [args.input]),
        *(
            args.degeneracy / name
            for name in ("manifest.json", "sources.jsonl", "labels.jsonl")
        ),
        *(path for path, _ in suites),
        Path("scripts/evaluation_symbolic.py"),
    ]
    settings = {
        **vars(args),
        "files": {str(path.resolve()): _digest(path) for path in inputs},
    }
    manifest = output / "scaling-config.json"
    config = json.dumps(settings, default=str, indent=2) + "\n"
    if manifest.exists():
        if manifest.read_text() != config:
            parser.error(
                "Existing output uses other inputs or settings. Use a new directory."
            )
    else:
        with manifest.open("x") as stream:
            stream.write(config)
    environment = os.environ | {
        key: "1"
        for key in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    environment |= {"PYTHONHASHSEED": "0", "MALLOC_ARENA_MAX": "2"}
    address_limit = int(args.address_limit_gb * 1e9)

    def run(command, log):
        _run(command, log, environment, address_limit)

    evaluate = _evaluate_run(
        run,
        output,
        suites,
        args.workers,
        args.seed,
        args.solve_seconds,
        args.wall_seconds,
    )
    reports = {"baseline": {"evaluation": evaluate(output / "baseline")}}
    _publish(output, suites, reports)
    if args.banks:
        for name, rules in zip(BANK_NAMES, args.banks, strict=True):
            directory = output / name
            directory.mkdir(exist_ok=True)
            reports[name] = _assess(run, evaluate, directory, rules, args)
            _publish(output, suites, reports)
        return
    for limit in args.limits:
        directory = output / str(limit)
        directory.mkdir(exist_ok=True)
        bank = directory / "bank"
        discovery = bank / "discovery-summary.json"
        if not discovery.is_file():
            command = [
                "-m",
                "newclid.discovery_experimental",
                "--workers",
                args.workers,
                "--rule-timeout",
                12,
                "--singular-timeout",
                3,
            ]
            certified = bank / "certification-summary.json"
            if certified.is_file():
                checkpoint = bank
                bank = directory / "recompressed-bank"
                discovery = bank / "discovery-summary.json"
                command.extend(("--certified-input", "--input", checkpoint))
            else:
                command.extend(
                    (
                        "--input",
                        args.input.resolve(),
                        "--limit",
                        limit,
                        "--structural-names",
                        "--shorten-frontiers",
                        "--stage-candidates",
                    )
                )
                if (bank / "certification-progress.sqlite3").is_file():
                    command.append("--resume-certification")
                elif bank.exists():
                    bank.rename(_attempt(directory / "interrupted-extraction"))
            if not discovery.is_file():
                if certified.is_file() and bank.exists():
                    bank.rename(_attempt(directory / "interrupted-compression"))
                run([*command, "--output", bank], directory / "discovery.log")
        discovery_report = _json(discovery)
        raw_bank = directory / "bank"
        extracted = _json(raw_bank / "extraction-summary.json")["source"]["proofs"]
        if extracted != limit:
            raise ValueError(
                f"Requested {limit} source proofs but only read {extracted}"
            )
        rules = bank / "rules_discovered.txt"
        reports[str(limit)] = {
            "discovery": discovery_report,
            **_assess(run, evaluate, directory, rules, args),
        }
        _publish(output, suites, reports)


def _assess(run, evaluate, directory, rules, args):
    degeneracy = directory / "degeneracy"
    if not (degeneracy / "summary.json").is_file():
        scratch = _attempt(directory / "degeneracy-attempt")
        run(
            [
                "scripts/evaluation_degeneracy.py",
                rules,
                args.degeneracy,
                scratch,
                "--workers",
                args.workers,
                "--implicit-distance-guards",
                "--implicit-distance-chains",
            ],
            directory / "degeneracy.log",
        )
        scratch.rename(degeneracy)
    return {
        "degeneracy": _json(degeneracy / "summary.json"),
        "evaluation": evaluate(directory, rules),
    }
