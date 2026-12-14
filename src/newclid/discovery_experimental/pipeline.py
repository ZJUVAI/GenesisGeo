"""Stream, deduplicate, and certify rules with bounded worker queues."""

import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import closing
from functools import partial
from itertools import groupby, islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter

from newclid.configs import load_solver_config
from newclid.process_workers import Workers, configure_runtime

from .certification import certify
from .checkpoint_io import (
    file_digest,
    journaled_certification,
    read_certification_checkpoint,
    reuse_certified_prefix,
    write_certification_checkpoint,
)
from .compression import Rule, compress_rule_bank, split
from .compression.certificate import certify_entailed_coverage
from .compression.coverage import remove_renamed_covered_rules
from .compression.model import CompressionConfig, read_bank
from .compression.guards import (
    trim_native_angle_guards,
    trim_native_distance_guards,
    trim_native_ncoll_guards,
    trim_native_slope_guards,
)
from .compression.model import COMPRESSION_PRELOAD
from .compression.registry import resolve_disabled_stages
from .compression.workflow import compress_by_proof
from .extraction import extract
from .rules import split_rule_text

_read_certification_checkpoint = read_certification_checkpoint


def _log_structural_stage(name, metrics):
    print(
        json.dumps({"stage": "structural_compression", "pass": name, **metrics}),
        flush=True,
    )


def _prepare_certified_rules(certified, training_coordinates):
    # Compression tracks covered rules by name. Give colliding IDs unique
    # internal names so those rules participate in every pass as well.
    counts = Counter(rule.name for rule in certified)
    reserved = set(counts)
    original_names = {}
    rules = []
    coordinates = {} if training_coordinates is not None else None
    for index, rule in enumerate(certified):
        if counts[rule.name] > 1:
            name = f"{rule.name}#{index}"
            while name in reserved:
                name += "#"
            reserved.add(name)
            original_names[name] = rule.name
            rule = rule._replace(name=name)
        rules.append(rule)
        if coordinates is not None and training_coordinates[index]:
            coordinates[rule.name] = training_coordinates[index]
    return rules, coordinates, original_names


def publish_rules(
    output,
    certified,
    bounded_coordinates,
    *,
    statistics=None,
    entailed_coverage=False,
    workers=16,
    training_coordinates=None,
    deep_proof_compression=False,
    disabled_stages=None,
    compression_config: CompressionConfig | None = None,
):
    stage_options = {"disabled_stages": disabled_stages} if disabled_stages else {}
    rules, coordinates, original_names = _prepare_certified_rules(
        certified, training_coordinates
    )
    compressed = compress_rule_bank(
        rules,
        algebraic_compression=True,
        allow_aliased_points=load_solver_config()["allow_duplicate_points"],
        bounded_coordinates=bounded_coordinates,
        statistics=statistics,
        on_stage=_log_structural_stage,
        workers=workers,
        **stage_options,
    )
    coverage_audit = []
    if entailed_coverage:
        before = {rule.name: rule for rule in compressed}
        started = perf_counter()
        removed = set()
        rejected = set()

        def accept_cover(target, source, mapping):
            certificate = certify_entailed_coverage(
                before[target], before[source], mapping
            )
            if certificate is None:
                rejected.add(target)
                return False
            proof, guards = certificate
            removed.add(target)
            coverage_audit.append(
                {
                    "target": before[target].pipe(),
                    "source": before[source].pipe(),
                    "mapping": mapping,
                    "inferred_guards": guards,
                    "certificate": proof._asdict(),
                }
            )
            return True

        compressed = remove_renamed_covered_rules(
            compressed,
            entail_premises=True,
            entail_guards=True,
            accept=accept_cover,
        )
        if statistics is not None:
            statistics["entailed_coverage"] = {
                "rules": len(compressed),
                "premises": sum(len(rule.premises) for rule in compressed),
                "guards": sum(len(rule.guards) for rule in compressed),
                "conclusions": sum(len(rule.conclusions) for rule in compressed),
                "seconds": perf_counter() - started,
                "unverified": len(rejected - removed),
            }
    by_id = {rule.name: rule for rule in compressed}
    compress_by_proof(
        by_id,
        output / "proof-compression",
        workers,
        training_coordinates=coordinates,
        deep_proof_compression=deep_proof_compression,
        config=compression_config,
        **stage_options,
    )
    with TemporaryDirectory(prefix=".export-", dir=output) as scratch:
        pipe_path = Path(scratch) / "rules_discovered.txt"
        removed_distance_guards = 0
        removed_angle_guards = 0
        exported_guards = 0
        with pipe_path.open("w") as pipe:
            for original in rules:
                rule = by_id.get(original.name)
                if rule is not None:
                    no_ncoll = trim_native_slope_guards(trim_native_ncoll_guards(rule))
                    no_angle = trim_native_angle_guards(no_ncoll)
                    removed_angle_guards += len(no_ncoll.guards) - len(no_angle.guards)
                    rule = trim_native_distance_guards(no_angle, distance_chains=True)
                    removed_distance_guards += len(no_angle.guards) - len(rule.guards)
                    exported_guards += len(rule.guards)
                    if rule.name in original_names:
                        rule = rule._replace(name=original_names[rule.name])
                    pipe.write(rule.pipe() + "\n")
        if entailed_coverage:
            audit_path = Path(scratch) / "coverage-witnesses.jsonl"
            with audit_path.open("w") as stream:
                for entry in coverage_audit:
                    stream.write(json.dumps(entry) + "\n")
            audit_path.replace(output / "coverage-witnesses.jsonl")
        pipe_path.replace(output / "rules_discovered.txt")
    if statistics is not None:
        statistics["export"] = {
            "rules": len(by_id),
            "premises": sum(len(rule.premises) for rule in by_id.values()),
            "guards": exported_guards,
            "conclusions": sum(len(rule.conclusions) for rule in by_id.values()),
        }
        if removed_distance_guards:
            statistics["native_distance_guards"] = {"removed": removed_distance_guards}
        if removed_angle_guards:
            statistics["native_angle_guards"] = {"removed": removed_angle_guards}
    return len(by_id)


def extract_candidates(
    source,
    output,
    limit,
    stats,
    timing,
    proof_support=None,
    *,
    include_local_compositions=False,
    shorten_frontiers=False,
    shrink_dag_frontiers=False,
    structural_names=False,
    workers=1,
    max_premises_filter=None,
):
    transform = partial(
        _extract_proof,
        include_local_compositions=include_local_compositions,
        shorten_frontiers=shorten_frontiers,
        structural_names=structural_names,
        max_premises_filter=max_premises_filter,
        **({"shrink_dag_frontiers": True} if shrink_dag_frontiers else {}),
    )
    if proof_support is None:
        seen_texts: set[str] = set()
        with (
            source.open() as stream,
            closing(
                _extracted_proofs(
                    enumerate(islice(stream, limit), 1),
                    transform,
                    workers,
                    dedup_chunks=True,
                )
            ) as results,
        ):
            while True:
                started = perf_counter()
                result = next(results, None)
                if result is None:
                    break
                n_proofs, n_occ, rows = result
                stats["proofs"] += n_proofs
                stats["occurrences"] += n_occ
                fresh = []
                for row in rows:
                    txt = row["rule_text"]
                    if txt not in seen_texts:
                        seen_texts.add(txt)
                        stats["candidates"] += 1
                        fresh.append(row)
                timing["extraction_and_dedup"] += perf_counter() - started
                yield from fresh
        return

    with (
        TemporaryDirectory(prefix=".index-", dir=output) as scratch,
        closing(sqlite3.connect(f"{scratch}/dedup.sqlite")) as database,
        source.open() as stream,
        closing(
            _extracted_proofs(enumerate(islice(stream, limit), 1), transform, workers)
        ) as results,
    ):
        database.execute("CREATE TABLE rules (text TEXT PRIMARY KEY) WITHOUT ROWID")
        database.execute(
            "CREATE TABLE support (rule_id TEXT, seed TEXT, PRIMARY KEY (rule_id, seed)) WITHOUT ROWID"
        )
        while True:
            started = perf_counter()
            result = next(results, None)
            if result is None:
                break
            line, seed, rows = result
            stats["proofs"] += 1
            fresh = []
            for row in rows:
                stats["occurrences"] += 1
                if database.execute(
                    "INSERT OR IGNORE INTO rules VALUES (?)", (row["rule_text"],)
                ).rowcount:
                    stats["candidates"] += 1
                    fresh.append(row)
            proof_rules = {row["rule_id"] for row in rows}
            if seed is None:
                proof_support.update(proof_rules)
            else:
                seed_key = json.dumps(seed, sort_keys=True)
                for identifier in proof_rules:
                    if database.execute(
                        "INSERT OR IGNORE INTO support VALUES (?, ?)",
                        (identifier, seed_key),
                    ).rowcount:
                        proof_support[identifier] += 1
            if line % 4096 == 0:
                database.commit()
            timing["extraction_and_dedup"] += perf_counter() - started
            yield from fresh


def _extract_proof(item, max_premises_filter=None, **options):
    line, raw = item
    try:
        record = json.loads(raw)
        rows = extract(record, line, **options)
        if max_premises_filter is not None:
            rows = (
                r
                for r in rows
                if len(split_rule_text(r["rule_text"])[0]) <= max_premises_filter
            )
        return line, record.get("seed"), tuple(rows)
    except (ValueError, IndexError, KeyError) as error:
        raise ValueError(f"Invalid proof on line {line}: {error}") from error


def _extracted_proofs(inputs, transform, workers, *, dedup_chunks=False):
    if workers == 1:
        if dedup_chunks:
            for item in inputs:
                _, _, rows = transform(item)
                yield 1, len(rows), rows
        else:
            yield from map(transform, inputs)
        return
    from .ray_backend import is_ray_enabled, ray_map_chunks

    if is_ray_enabled():
        chunk_size = 2048 if dedup_chunks else 512

        def _chunk_stream():
            while batch := list(islice(inputs, chunk_size)):
                yield batch

        if dedup_chunks:

            def _extract_chunk_dedup(batch):
                local_seen: set[str] = set()
                unique_rows = []
                n_occ = 0
                for item in batch:
                    _, _, rows = transform(item)
                    n_occ += len(rows)
                    for row in rows:
                        txt = row["rule_text"]
                        if txt not in local_seen:
                            local_seen.add(txt)
                            unique_rows.append(row)
                return len(batch), n_occ, unique_rows

            for chunk_res in ray_map_chunks(
                _extract_chunk_dedup,
                _chunk_stream(),
                workers=workers,
                ordered=True,
                max_in_flight=max(workers * 2, 128),
            ):
                yield chunk_res
            return

        def _extract_chunk(batch):
            return [transform(item) for item in batch]

        for chunk_results in ray_map_chunks(
            _extract_chunk,
            _chunk_stream(),
            workers=workers,
            ordered=True,
            max_in_flight=max(workers * 2, 64),
        ):
            yield from chunk_results
        return
    # Keep only a bounded batch in flight and yield in source order, so first
    # occurrence of every candidate and its coordinates are preserved.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        while batch := tuple(islice(inputs, 32 * workers)):
            for res in pool.map(transform, batch, chunksize=8):
                if dedup_chunks:
                    _, _, rows = res
                    yield 1, len(rows), rows
                else:
                    yield res


def read_candidates(source, limit, stats, *, skip=0):
    with source.open() as stream:
        for line in islice(stream, skip, limit):
            stats["candidates"] += 1
            yield json.loads(line)


def supported_candidates(
    source,
    output,
    limit,
    stats,
    timing,
    minimum,
    *,
    include_local_compositions=False,
    shorten_frontiers=False,
    shrink_dag_frontiers=False,
    structural_names=False,
    workers=1,
):
    support = Counter()
    started = perf_counter()
    with TemporaryFile(mode="w+t", dir=output, encoding="utf-8") as spool:
        for row in extract_candidates(
            source,
            output,
            limit,
            stats,
            timing,
            support,
            include_local_compositions=include_local_compositions,
            shorten_frontiers=shorten_frontiers,
            shrink_dag_frontiers=shrink_dag_frontiers,
            structural_names=structural_names,
            workers=workers,
        ):
            spool.write(row["rule_id"] + "\t" + json.dumps(row) + "\n")
        timing["support_scan_and_spool"] = perf_counter() - started
        spool.seek(0)
        for line in spool:
            identifier, payload = line.split("\t", 1)
            if support[identifier] >= minimum:
                stats["supported_candidates"] += 1
                yield json.loads(payload)


def _batches(rows):
    def seed_key(row):
        return row["seed"] if row.get("seed") is not None else row["rule_id"]

    def antecedent(row):
        return row["rule_text"].split(" => ", 1)[0]

    for _, siblings in groupby(rows, key=seed_key):
        while window := sorted(islice(siblings, 48), key=antecedent):
            batch = []
            for _, same_body in groupby(window, key=antecedent):
                candidates = list(same_body)
                if batch and len(batch) + len(candidates) > 8:
                    yield batch
                    batch = []
                # Keep the same antecedent on one worker when possible so its
                # verified basis stays available for the remaining conclusions.
                for offset in range(0, len(candidates), 8):
                    chunk = candidates[offset : offset + 8]
                    if len(chunk) == 8:
                        yield chunk
                    else:
                        batch.extend(chunk)
            if batch:
                yield batch


def _schedule(rows, workers, rule_timeout, singular_timeout):
    from .ray_backend import is_ray_enabled, ray_timed_batches

    if is_ray_enabled() and workers > 1:
        pending = _batches(rows)
        try:
            batch_iter = (
                (batch, [(row, singular_timeout) for row in batch]) for batch in pending
            )
            for batch, results in ray_timed_batches(
                certify,
                batch_iter,
                rule_timeout,
                workers=workers,
                limit=128,
                ordered=False,
            ):
                for row, worker in zip(batch, results, strict=True):
                    if worker["status"] == "error":
                        raise RuntimeError(f"Rule {row['rule_id']}: {worker['error']}")
                    yield row["_source_order"], worker.get("output", worker)
        finally:
            pending.close()
        return

    children = Workers(limit=128)
    pending = _batches(rows)

    def run_batch(batch):
        return [
            children.call(certify, (row, singular_timeout), rule_timeout)
            for row in batch
        ]

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            active = {
                executor.submit(run_batch, batch): batch
                for batch in islice(pending, workers)
            }
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    batch = active.pop(future)
                    results = future.result()
                    following = next(pending, None)
                    if following is not None:
                        active[executor.submit(run_batch, following)] = following
                    for row, worker in zip(batch, results, strict=True):
                        if worker["status"] == "error":
                            raise RuntimeError(
                                f"Rule {row['rule_id']}: {worker['error']}"
                            )
                        yield row["_source_order"], worker.get("output", worker)
    finally:
        children.close()
        pending.close()


def _stage_candidates(source, output, settings, stats, timing, workers, resume):
    path = output / "candidates.jsonl"
    manifest = output / "extraction-summary.json"
    if resume:
        saved = json.loads(manifest.read_text())
        if saved["settings"] != settings:
            raise ValueError("Extraction settings differ from the saved candidate file")
        stats.update(saved["source"])
        timing.update(saved["timing"])
    else:
        started = perf_counter()
        with TemporaryDirectory(prefix=".extraction-", dir=output) as scratch:
            staged = Path(scratch) / path.name
            with staged.open("w") as stream:
                for row in extract_candidates(
                    source,
                    output,
                    settings["limit"],
                    stats,
                    timing,
                    include_local_compositions=settings["local_compositions"],
                    shorten_frontiers=settings["shorten_frontiers"],
                    shrink_dag_frontiers=settings.get("shrink_dag_frontiers", False),
                    structural_names=settings["structural_names"],
                    workers=workers,
                    max_premises_filter=settings.get("max_premises_filter"),
                ):
                    stream.write(json.dumps(row) + "\n")
            timing["extraction_and_dedup"] = perf_counter() - started
            staged.replace(path)
            saved = {
                "settings": settings,
                "source": dict(stats),
                "timing": dict(timing),
            }
            record = Path(scratch) / manifest.name
            record.write_text(json.dumps(saved, indent=2) + "\n")
            record.replace(manifest)
        print(json.dumps({"stage": "extraction_complete", **saved}), flush=True)
    return path


def _validate_run_options(
    *,
    min_proof_support,
    candidate_input,
    include_local_compositions,
    shorten_frontiers,
    shrink_dag_frontiers,
    structural_names,
    stage_candidates,
    reuse_certification,
    reuse_certified_bank,
    max_new_premises,
    resume_certification,
):
    if min_proof_support < 1:
        raise ValueError("minimum proof support must be positive")
    if reuse_certified_bank is not None and reuse_certification is not None:
        raise ValueError(
            "reuse_certified_bank cannot be combined with reuse_certification"
        )
    if max_new_premises is not None and max_new_premises < 1:
        raise ValueError("max_new_premises must be positive")
    if candidate_input and include_local_compositions:
        raise ValueError("local compositions require the source proofs")
    if candidate_input and shorten_frontiers:
        raise ValueError("frontier shortening requires the source proofs")
    if candidate_input and shrink_dag_frontiers:
        raise ValueError("DAG frontier shrinking requires the source proofs")
    if candidate_input and structural_names:
        raise ValueError("structural names require the source proofs")
    if candidate_input and min_proof_support > 1:
        raise ValueError("minimum proof support requires the source proofs")
    if candidate_input and stage_candidates:
        raise ValueError("staging requires the source proofs")
    staged_input = not candidate_input and (
        stage_candidates or reuse_certification is not None or resume_certification
    )
    if staged_input and min_proof_support > 1:
        raise ValueError("Staging proof candidates requires minimum support 1")
    return staged_input


def _open_candidate_stream(
    source,
    output,
    *,
    workers,
    limit,
    rule_timeout,
    singular_timeout,
    candidate_input,
    staged_input,
    reuse_certification,
    reuse_certified_bank=None,
    resume_certification,
    max_new_premises=None,
    min_proof_support,
    include_local_compositions,
    shorten_frontiers,
    shrink_dag_frontiers,
    structural_names,
    stats,
    timing,
    outcomes,
    backends,
):
    from .ray_backend import is_ray_enabled

    local_cpus = os.cpu_count() or 1
    if is_ray_enabled():
        extraction_workers = max(1, workers)
    elif staged_input:
        extraction_workers = min(32, local_cpus, max(1, workers))
    else:
        extraction_workers = min(24, local_cpus, max(1, workers // 5))
    candidate_source, candidate_limit = source, limit
    if staged_input:
        stage_settings = {
            "input": str(source.resolve()),
            "limit": limit,
            "local_compositions": include_local_compositions,
            "shorten_frontiers": shorten_frontiers,
            "structural_names": structural_names,
        }
        if shrink_dag_frontiers:
            stage_settings["shrink_dag_frontiers"] = True
        if (
            max_new_premises is not None
            and reuse_certification is None
            and reuse_certified_bank is None
        ):
            stage_settings["max_premises_filter"] = max_new_premises
        candidate_source = _stage_candidates(
            source,
            output,
            stage_settings,
            stats,
            timing,
            extraction_workers,
            resume_certification,
        )
        candidate_limit = stats["candidates"]
    reused = 0
    certified = []
    if reuse_certification is not None:
        reused, certified, prior = reuse_certified_prefix(
            reuse_certification,
            candidate_source,
            candidate_limit,
            rule_timeout,
            singular_timeout,
        )
        if candidate_input:
            stats["candidates"] = reused
        outcomes.update(prior["outcomes"])
        backends.update(prior["certified_backends"])
        print(
            json.dumps(
                {
                    "stage": "certification_prefix",
                    "reused_candidates": reused,
                    "reused_certified": len(certified),
                }
            ),
            flush=True,
        )
    certification_workers = workers
    journaled = candidate_input or staged_input
    if journaled:
        rows = read_candidates(
            candidate_source,
            candidate_limit,
            Counter() if staged_input else stats,
            skip=reused,
        )
    elif min_proof_support > 1:
        rows = supported_candidates(
            source,
            output,
            limit,
            stats,
            timing,
            min_proof_support,
            include_local_compositions=include_local_compositions,
            shorten_frontiers=shorten_frontiers,
            shrink_dag_frontiers=shrink_dag_frontiers,
            structural_names=structural_names,
            workers=extraction_workers,
        )
    else:
        if extraction_workers > 1:
            certification_workers -= extraction_workers
        rows = extract_candidates(
            source,
            output,
            limit,
            stats,
            timing,
            include_local_compositions=include_local_compositions,
            shorten_frontiers=shorten_frontiers,
            shrink_dag_frontiers=shrink_dag_frontiers,
            structural_names=structural_names,
            workers=extraction_workers,
        )
    return (
        rows,
        candidate_source,
        candidate_limit,
        extraction_workers,
        certification_workers,
        reused,
        certified,
        journaled,
    )


def _collect_certified_rules(
    output,
    *,
    rows,
    candidate_source,
    candidate_limit,
    certification_workers,
    rule_timeout,
    singular_timeout,
    reuse_certification,
    reuse_certified_bank,
    max_new_premises,
    staged_input,
    journaled,
    reused,
    certified,
    started,
    stats,
    outcomes,
    worker_timing,
    backends,
):
    prior_by_id = None
    if reuse_certified_bank is not None:
        prior_entries, _, _ = read_certification_checkpoint(reuse_certified_bank)
        prior_by_id = {}
        for _, rule, points in prior_entries:
            prior_by_id.setdefault(rule.name, (rule, points))
    reused_bank_count = 0

    def filtered_rows():
        nonlocal reused_bank_count
        for index, row in enumerate(rows, reused):
            if prior_by_id is not None:
                cached = prior_by_id.get(row["rule_id"])
                if cached is not None:
                    prior_rule, prior_points = cached
                    certified.append((index, prior_rule, prior_points))
                    reused_bank_count += 1
                    outcomes["certified"] += 1
                    backends["reused"] += 1
                    continue
            if (
                max_new_premises is not None
                and len(split_rule_text(row["rule_text"])[0]) > max_new_premises
            ):
                outcomes["skipped_complex"] += 1
                continue
            yield {**row, "_source_order": index}

    ordered_rows = filtered_rows()
    schedule = partial(
        _schedule,
        workers=certification_workers,
        rule_timeout=rule_timeout,
        singular_timeout=singular_timeout,
    )
    if journaled:
        settings = {
            "input_sha256": file_digest(candidate_source),
            "prefix_sha256": (
                file_digest(reuse_certification / "certified-candidates.jsonl")
                if reuse_certification is not None
                else None
            ),
            "bank_checkpoint": (
                str((reuse_certified_bank / "certified-candidates.jsonl").resolve())
                if reuse_certified_bank is not None
                else None
            ),
            "max_new_premises": max_new_premises,
            "reused": reused,
            "limit": candidate_limit,
            "rule_timeout": rule_timeout,
            "singular_timeout": singular_timeout,
            "workers": certification_workers,
        }
        events = journaled_certification(output, settings, schedule, ordered_rows)
    else:
        events = ((True, result) for _, result in schedule(ordered_rows))
    resumed = fresh = 0
    with closing(events) as jobs:
        for checked, (is_fresh, result) in enumerate(jobs, reused + 1):
            fresh += is_fresh
            resumed += not is_fresh
            status = result["status"]
            outcomes[status] += 1
            worker_timing.update(result.get("timings", {}))
            if status == "certified":
                row = result["rule"]
                backends[result["backend"]] += 1
                premises, conclusion = split_rule_text(row["rule_text"])
                certified.append(
                    (
                        row["_source_order"],
                        Rule(
                            row["rule_id"],
                            tuple(premises),
                            split(conclusion),
                            split(row["guards"]),
                        ),
                        [(p["name"], p["x"], p["y"]) for p in row.get("points", ())],
                    )
                )
            if is_fresh and fresh % 1024 == 0:
                elapsed = perf_counter() - started
                rate = fresh / elapsed
                progress = {
                    "stage": "certification",
                    "proofs_read": stats["proofs"],
                    "candidates_checked": checked + reused_bank_count,
                    "certified": outcomes["certified"],
                    "candidates_per_second": round(rate, 2),
                }
                if journaled and candidate_limit is not None:
                    progress["estimated_remaining_seconds"] = round(
                        max(0, candidate_limit - checked - reused_bank_count) / rate, 1
                    )
                print(json.dumps(progress), flush=True)
    certified.sort(key=lambda entry: entry[0])
    certification_wall_seconds = perf_counter() - started
    total_reused = reused + reused_bank_count
    certification_summary = {
        "input": str(candidate_source.resolve()),
        "source": {"candidates": stats["candidates"]} if staged_input else dict(stats),
        "certification_workers": certification_workers,
        "rule_timeout": rule_timeout,
        "singular_timeout": singular_timeout,
        "checkpoint": "certified-candidates.jsonl",
        "certified": len(certified),
        "reused_candidates": total_reused,
        "resumed_candidates": resumed,
        "outcomes": dict(outcomes),
        "certified_backends": dict(backends),
        "seconds": certification_wall_seconds,
    }
    checkpoint = write_certification_checkpoint(
        output, certified, certification_summary, journaled=journaled
    )
    print(
        json.dumps({"stage": "certification_complete", **certification_summary}),
        flush=True,
    )
    return checkpoint, resumed, total_reused, certification_wall_seconds


_UNSET = object()


def run(
    source,
    output,
    *,
    workers=16,
    limit=None,
    rule_timeout=6,
    singular_timeout=1,
    candidate_input=False,
    reuse_certification=None,
    reuse_certified_bank=None,
    max_new_premises=None,
    resume_certification=False,
    stage_candidates=False,
    bounded_coordinates=False,
    min_proof_support=1,
    include_local_compositions=False,
    entailed_coverage=False,
    shorten_frontiers=False,
    shrink_dag_frontiers=False,
    structural_names=False,
    deep_proof_compression=False,
    disabled_stages=None,
    max_premises=_UNSET,
    factor_aux_rules_path=None,
    mine_aux_rules=False,
    mine_aux_raw_proofs=None,
):
    disabled = resolve_disabled_stages(disabled_stages)
    staged_input = _validate_run_options(
        min_proof_support=min_proof_support,
        candidate_input=candidate_input,
        include_local_compositions=include_local_compositions,
        shorten_frontiers=shorten_frontiers,
        shrink_dag_frontiers=shrink_dag_frontiers,
        structural_names=structural_names,
        stage_candidates=stage_candidates,
        reuse_certification=reuse_certification,
        reuse_certified_bank=reuse_certified_bank,
        max_new_premises=max_new_premises,
        resume_certification=resume_certification,
    )
    started = perf_counter()
    stats, timing, outcomes, worker_timing, backends = (Counter() for _ in range(5))
    configure_runtime(
        "newclid.discovery_experimental.certification",
        "flint",
        *COMPRESSION_PRELOAD,
    )
    if resume_certification:
        if (output / "certification-summary.json").exists():
            raise ValueError("Certification already completed; use --certified-input")
        if not (output / "certification-progress.sqlite3").is_file():
            raise ValueError("No certification journal found in the output directory")
    else:
        output.mkdir(parents=True, exist_ok=False)
    (
        rows,
        candidate_source,
        candidate_limit,
        extraction_workers,
        certification_workers,
        reused,
        certified,
        journaled,
    ) = _open_candidate_stream(
        source,
        output,
        workers=workers,
        limit=limit,
        rule_timeout=rule_timeout,
        singular_timeout=singular_timeout,
        candidate_input=candidate_input,
        staged_input=staged_input,
        reuse_certification=reuse_certification,
        reuse_certified_bank=reuse_certified_bank,
        resume_certification=resume_certification,
        max_new_premises=max_new_premises,
        min_proof_support=min_proof_support,
        include_local_compositions=include_local_compositions,
        shorten_frontiers=shorten_frontiers,
        shrink_dag_frontiers=shrink_dag_frontiers,
        structural_names=structural_names,
        stats=stats,
        timing=timing,
        outcomes=outcomes,
        backends=backends,
    )
    checkpoint, resumed, total_reused, certification_wall_seconds = (
        _collect_certified_rules(
            output,
            rows=rows,
            candidate_source=candidate_source,
            candidate_limit=candidate_limit,
            certification_workers=certification_workers,
            rule_timeout=rule_timeout,
            singular_timeout=singular_timeout,
            reuse_certification=reuse_certification,
            reuse_certified_bank=reuse_certified_bank,
            max_new_premises=max_new_premises,
            staged_input=staged_input,
            journaled=journaled,
            reused=reused,
            certified=certified,
            started=started,
            stats=stats,
            outcomes=outcomes,
            worker_timing=worker_timing,
            backends=backends,
        )
    )
    report = {
        "input": str(source.resolve()),
        "workers": workers,
        "extraction_workers": None if candidate_input else extraction_workers,
        "certification_workers": certification_workers,
        "rule_timeout": rule_timeout,
        "singular_timeout": singular_timeout,
        "source": dict(stats),
        "extraction_seconds": timing["extraction_and_dedup"],
        "support_scan_and_spool_seconds": timing.get("support_scan_and_spool"),
        "worker_phase_seconds": dict(worker_timing),
        "certified": outcomes["certified"],
        "certification_checkpoint": checkpoint.name,
        "certification_wall_seconds": certification_wall_seconds,
        "reused_candidates": total_reused,
        "resumed_candidates": resumed,
        "min_proof_support": min_proof_support,
        "outcomes": dict(outcomes),
        "certified_backends": dict(backends),
    }
    cfg_kwargs = {}
    if max_premises is not _UNSET:
        cfg_kwargs["max_premises"] = max_premises
    if factor_aux_rules_path is not None:
        cfg_kwargs["factor_aux_rules_path"] = factor_aux_rules_path
    if mine_aux_rules:
        cfg_kwargs["mine_aux_rules"] = True
        cfg_kwargs["mine_aux_raw_proofs"] = mine_aux_raw_proofs or str(source.resolve())
        cfg_kwargs["mine_aux_source_dir"] = str(output.resolve())
    return _finish_discovery(
        output,
        certified,
        report,
        started,
        workers=workers,
        bounded_coordinates=bounded_coordinates,
        entailed_coverage=entailed_coverage,
        deep_proof_compression=deep_proof_compression,
        disabled_stages=disabled,
        compression_config=CompressionConfig(**cfg_kwargs) if cfg_kwargs else None,
    )


def compress_certification_checkpoint(
    source,
    output,
    *,
    workers=16,
    bounded_coordinates=False,
    entailed_coverage=False,
    deep_proof_compression=True,
    disabled_stages=None,
    max_premises=_UNSET,
    factor_aux_rules_path=None,
    mine_aux_rules=False,
    mine_aux_raw_proofs=None,
    prefilter_bank=None,
    prefilter_max_premises=5,
    prefilter_timeout_seconds=0.05,
    resume_checkpoints=False,
):
    """Replay compression from a completed, trusted discovery certification.

    When ``prefilter_bank`` (path to a previous compressed ``rules_discovered.txt``) is
    provided, losslessly eliminates incoming certified rules already proved by
    ``DDAR + Core(p <= prefilter_max_premises)`` and unions survivors with the previous
    bank before deep proof compression (P4 incremental scaling).
    """
    disabled = resolve_disabled_stages(disabled_stages)
    started = perf_counter()
    certified, summary, checkpoint = read_certification_checkpoint(source)
    output.mkdir(parents=True, exist_ok=True)
    prefilter_stats = None
    if prefilter_bank is not None:
        from .compression.native_reduction import prefilter_rules_with_core

        prev_path = Path(prefilter_bank)
        prev_lines = [
            line.strip() for line in prev_path.read_text().splitlines() if line.strip()
        ]
        prev_rules = list(read_bank(prev_path).values())
        coord_map = {}
        items = []
        no_coord_idx = set()
        for idx, (_order, rule, pts) in enumerate(certified):
            if pts:
                coord_map.setdefault(rule.name, pts)
                items.append(
                    (str(idx), list(rule.premises), list(rule.conclusions), pts)
                )
            else:
                no_coord_idx.add(idx)
        survived_ids, prefilter_stats = prefilter_rules_with_core(
            items,
            prev_lines,
            max_premises=prefilter_max_premises,
            timeout_seconds=prefilter_timeout_seconds,
            workers=workers,
        )
        print(json.dumps({"stage": "p4_core_prefilter", **prefilter_stats}), flush=True)
        prev_names = {r.name for r in prev_rules}
        merged = [(i, r, coord_map.get(r.name) or []) for i, r in enumerate(prev_rules)]
        next_order = len(merged)
        for idx, (_order, rule, pts) in enumerate(certified):
            if (
                str(idx) in survived_ids or idx in no_coord_idx
            ) and rule.name not in prev_names:
                merged.append((next_order, rule, pts))
                next_order += 1
        certified = merged
    report = {
        "input": summary["input"],
        "source": summary["source"],
        "workers": workers,
        "certified": len(certified),
        "certification_checkpoint": str(checkpoint.resolve()),
        "outcomes": summary["outcomes"],
        "certified_backends": summary["certified_backends"],
        **({"prefilter": prefilter_stats} if prefilter_stats is not None else {}),
    }
    cfg_kwargs = {"resume_checkpoints": bool(resume_checkpoints)}
    if max_premises is not _UNSET:
        cfg_kwargs["max_premises"] = max_premises
    if factor_aux_rules_path is not None:
        cfg_kwargs["factor_aux_rules_path"] = factor_aux_rules_path
    if mine_aux_rules:
        raw_proofs = mine_aux_raw_proofs or summary.get("input")
        manifest_path = Path(source) / "candidates-manifest.json"
        if (
            not mine_aux_raw_proofs
            and raw_proofs
            and str(raw_proofs).endswith("candidates.jsonl")
            and manifest_path.is_file()
        ):
            raw_proofs = (
                json.loads(manifest_path.read_text())
                .get("settings", {})
                .get("input", raw_proofs)
            )
        cfg_kwargs["mine_aux_rules"] = True
        cfg_kwargs["mine_aux_raw_proofs"] = raw_proofs
        cfg_kwargs["mine_aux_source_dir"] = str(Path(source).resolve())
    return _finish_discovery(
        output,
        certified,
        report,
        started,
        workers=workers,
        bounded_coordinates=bounded_coordinates,
        entailed_coverage=entailed_coverage,
        deep_proof_compression=deep_proof_compression,
        disabled_stages=disabled,
        compression_config=CompressionConfig(**cfg_kwargs) if cfg_kwargs else None,
    )


def _finish_discovery(
    output,
    certified,
    report,
    started,
    *,
    workers,
    bounded_coordinates,
    entailed_coverage,
    deep_proof_compression,
    disabled_stages=None,
    compression_config: CompressionConfig | None = None,
):
    disabled = resolve_disabled_stages(disabled_stages)
    compression_start = perf_counter()
    compression = {}
    stage_options = {"disabled_stages": disabled} if disabled else {}
    rules = [rule for _, rule, _ in certified]
    coordinates = [points for _, _, points in certified]
    certified.clear()
    extra_options = dict(stage_options)
    if compression_config is not None:
        extra_options["compression_config"] = compression_config
    exported = publish_rules(
        output,
        rules,
        bounded_coordinates,
        statistics=compression,
        entailed_coverage=entailed_coverage,
        workers=workers,
        training_coordinates=coordinates,
        deep_proof_compression=deep_proof_compression,
        **extra_options,
    )
    report.update(
        exported=exported,
        compression_seconds=perf_counter() - compression_start,
        compression=compression,
        entailed_coverage=entailed_coverage,
        deep_proof_compression=deep_proof_compression,
        seconds=perf_counter() - started,
    )
    if disabled:
        report["disabled_stages"] = sorted(disabled)
    report["proof_stage_summaries"] = {
        path.parent.name: str(path.relative_to(output))
        for path in sorted((output / "proof-compression").glob("*/summary.json"))
    }
    with (output / "discovery-summary.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report
