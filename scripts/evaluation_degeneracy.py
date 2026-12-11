"""Score exact rule-boundary matches against the archived frozen labels."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from functools import partial
from itertools import islice
from pathlib import Path
from time import monotonic

from newclid.discovery_experimental import rules
from newclid.discovery_experimental.compression.guards import (
    entailed_distance_pairs,
    native_distance_pairs,
)
from newclid.discovery_experimental.runtime import check_statements


def canonical_form(premises, head):
    return rules.canonical_point_names(premises, head, all_mappings=True)


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def signature(premises, head):
    return tuple(sorted(fact.split()[0] for fact in premises)), head.split()[0]


def index_line(line, *, implicit_distance_guards=False, implicit_distance_chains=False):
    _, premises, heads, *tail = line.strip().split("|")
    premises = [v.strip() for v in premises.split(",") if v.strip()]
    guards = [
        v.strip().split() for column in tail for v in column.split(",") if v.strip()
    ]
    if implicit_distance_guards or implicit_distance_chains:
        pairs = (
            entailed_distance_pairs(
                premises, tuple(" ".join(guard) for guard in guards)
            )
            if implicit_distance_chains
            else native_distance_pairs(premises)
        )
        guards = sorted(
            {tuple(guard) for guard in guards} | {("diff", *pair) for pair in pairs}
        )
    matches = []
    missed = skipped = 0
    for head in heads.split(","):
        if signature(premises, head) not in TARGET_SIGNATURES:
            skipped += 1
            continue
        result = canonical_form(premises, head.strip())
        if result is None:
            missed += 1
            continue
        key, mappings = result
        if key in TARGET_KEYS:
            for mapping in mappings:
                group = tuple(
                    sorted(
                        " ".join((kind, *(mapping.get(p, p) for p in points)))
                        for kind, *points in guards
                    )
                )
                matches.append((key, group))
    return matches, missed, skipped


def normalize_source(line):
    item = json.loads(line)
    premises, head = rules.split_rule_text(item["candidate"]["rule_text"])
    return item["seed"], canonical_form(premises, head), signature(premises, head)


def _ordered_map(pool, function, values, workers, chunksize):
    while batch := list(islice(values, workers * chunksize * 16)):
        if pool is None:
            yield from map(function, batch)
        else:
            yield from pool.map(function, batch, chunksize=chunksize)


def _set_deg_targets(state):
    global TARGET_KEYS, TARGET_SIGNATURES
    TARGET_KEYS, TARGET_SIGNATURES = state
    return True


def main(
    bank,
    frozen,
    output,
    *,
    workers=32,
    implicit_distance_guards=False,
    implicit_distance_chains=False,
    use_ray=False,
    ray_address="auto",
):
    from collections import Counter, defaultdict
    from concurrent.futures import ProcessPoolExecutor

    start = monotonic()
    manifest = json.loads((frozen / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        assert digest(frozen / name) == expected
    sources = []
    global TARGET_KEYS, TARGET_SIGNATURES
    TARGET_KEYS = set()
    TARGET_SIGNATURES = set()

    def executor():
        return (
            ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        )

    if use_ray:
        from newclid.discovery_experimental.ray_backend import (
            available_ray_cpus,
            ensure_ray_initialized,
            ray_map_items,
        )

        ensure_ray_initialized(ray_address)
        eff_workers = workers if workers > 0 else available_ray_cpus()
        with (frozen / "sources.jsonl").open() as stream:
            raw_sources = list(stream)
        for seed, result, key in ray_map_items(
            normalize_source,
            raw_sources,
            workers=eff_workers,
            chunk_size=128,
            ordered=True,
        ):
            sources.append((seed, result))
            if result is not None:
                TARGET_KEYS.add(result[0])
                TARGET_SIGNATURES.add(key)
        assert len(sources) == manifest["count"]
        with bank.open() as stream:
            rule_lines = [line for line in stream if line.strip()]
        total = len(rule_lines)
        groups = defaultdict(set)
        missed = skipped = 0
        index_start = monotonic()
        index_rule = partial(
            index_line,
            implicit_distance_guards=implicit_distance_guards,
            implicit_distance_chains=implicit_distance_chains,
        )
        for index, (matches, unresolved, excluded) in enumerate(
            ray_map_items(
                index_rule,
                rule_lines,
                workers=eff_workers,
                chunk_size=max(32, min(256, total // max(eff_workers * 4, 1) or 1)),
                state=(TARGET_KEYS, TARGET_SIGNATURES),
                state_init=_set_deg_targets,
                ordered=False,
            ),
            1,
        ):
            missed += unresolved
            skipped += excluded
            for key, group in matches:
                groups[key].add(group)
            if index % 10000 == 0:
                elapsed = monotonic() - index_start
                print(
                    f"{bank.parent.name}: {index}/{total} rules, {index / elapsed:.1f}/s, {(total - index) * elapsed / index:.0f}s remaining",
                    flush=True,
                )
    else:
        with (
            (frozen / "sources.jsonl").open() as stream,
            executor() as pool,
        ):
            for seed, result, key in _ordered_map(
                pool, normalize_source, stream, workers, 32
            ):
                sources.append((seed, result))
                if result is not None:
                    TARGET_KEYS.add(result[0])
                    TARGET_SIGNATURES.add(key)
        assert len(sources) == manifest["count"]
        with bank.open() as stream:
            total = sum(1 for line in stream if line.strip())
        groups = defaultdict(set)
        missed = skipped = 0
        index_start = monotonic()
        index_rule = partial(
            index_line,
            implicit_distance_guards=implicit_distance_guards,
            implicit_distance_chains=implicit_distance_chains,
        )
        with bank.open() as stream, executor() as pool:
            for index, (matches, unresolved, excluded) in enumerate(
                _ordered_map(
                    pool,
                    index_rule,
                    (line for line in stream if line.strip()),
                    workers,
                    64,
                ),
                1,
            ):
                missed += unresolved
                skipped += excluded
                for key, group in matches:
                    groups[key].add(group)
                if index % 10000 == 0:
                    elapsed = monotonic() - index_start
                    print(
                        f"{bank.parent.name}: {index}/{total} rules, {index / elapsed:.1f}/s, {(total - index) * elapsed / index:.0f}s remaining",
                        flush=True,
                    )
    output.mkdir()
    stats = Counter()
    with (
        (frozen / "labels.jsonl").open() as labels,
        (output / "alignment.jsonl").open("w") as rows,
    ):
        for (seed, result), line in zip(sources, labels, strict=True):
            truth = json.loads(line)
            assert seed == truth["seed"]
            count = Counter()
            if result is None:
                status = "unresolved"
            elif result[0] not in groups:
                status = "unmatched"
            else:
                status = "matched"
                key, maps = result
                inverse = {canonical: point for point, canonical in maps[0].items()}
                guards = [
                    [
                        " ".join((kind, *(inverse.get(p, p) for p in points)))
                        for kind, *points in (fact.split() for fact in group)
                    ]
                    for group in groups[key]
                ]
                for example in truth["examples"]:
                    label = "positive" if example["label"] else "negative"
                    count[label + "_checked"] += 1
                    if any(
                        not group or all(check_statements(example, group))
                        for group in guards
                    ):
                        count[label + "_accepted"] += 1
                count["rules_rejecting_all_negatives"] += not count["negative_accepted"]
            stats[status] += 1
            stats.update(count)
            rows.write(json.dumps(dict(seed=seed, status=status, **count)) + "\n")
    summary = {
        "stats": stats,
        "bank_sha256": digest(bank),
        "bank_goals_unresolved": missed,
        "bank_goals_prefiltered": skipped,
        "workers": workers,
        "implicit_distance_guards": implicit_distance_guards,
        "implicit_distance_chains": implicit_distance_chains,
        "seconds": round(monotonic() - start, 2),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--implicit-distance-guards",
        action="store_true",
        help="Apply the noncoincidence checks supplied by native distance premises.",
    )
    parser.add_argument(
        "--implicit-distance-chains",
        action="store_true",
        help="Restore diff guards implied by native lengths and noncoincidence checks.",
    )
    parser.add_argument("--use-ray", action="store_true")
    parser.add_argument("--ray-address", default="auto")
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    main(
        arguments.bank,
        arguments.frozen,
        arguments.output,
        workers=arguments.workers,
        implicit_distance_guards=arguments.implicit_distance_guards,
        implicit_distance_chains=arguments.implicit_distance_chains,
        use_ray=arguments.use_ray,
        ray_address=arguments.ray_address,
    )
