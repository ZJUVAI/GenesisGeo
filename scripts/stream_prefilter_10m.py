#!/usr/bin/env python3
"""Bounded-RAM streaming extract + global dedup + Core(p<=5) pre-filter for 3M->10M scaling."""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from newclid.discovery_experimental.compression.native_reduction import (
    prefilter_rules_with_core,
)
from newclid.discovery_experimental.ray_backend import (
    ensure_ray_initialized,
    ray_map_chunks,
    set_ray_enabled,
)


def _extract_chunk(chunk: list[tuple[int, str]]):
    import json as _json

    from newclid.discovery_experimental.extraction import extract
    from newclid.discovery_experimental.rules import split_rule_text

    out = []
    seen: set[str] = set()
    for line_no, raw in chunk:
        row = _json.loads(raw)
        for cand in extract(row, line_no):
            rid = cand["rule_id"]
            if rid in seen:
                continue
            pts = cand.get("points")
            if not pts:
                continue
            prems_raw, concs_raw = split_rule_text(cand["rule_text"])
            prems = [
                p.strip()
                for p in (prems_raw.split(",") if isinstance(prems_raw, str) else prems_raw)
                if p.strip()
            ]
            concs = [
                g.strip()
                for g in (concs_raw.split(",") if isinstance(concs_raw, str) else concs_raw)
                if g.strip()
            ]
            if not prems or not concs:
                continue
            seen.add(rid)
            if isinstance(pts, dict):
                pts_t = [(k, float(v[0]), float(v[1])) for k, v in pts.items()]
            elif isinstance(pts[0], dict):
                pts_t = [(p["name"], float(p["x"]), float(p["y"])) for p in pts]
            else:
                pts_t = [(p[0], float(p[1]), float(p[2])) for p in pts]
            out.append((rid, prems, concs, pts_t, cand))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--core-bank", type=pathlib.Path, required=True)
    ap.add_argument("--seen-certified", type=pathlib.Path, default=None)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--skip-lines", type=int, default=3_000_000)
    ap.add_argument("--max-lines", type=int, default=7_001_000)
    ap.add_argument("--chunk-lines", type=int, default=500_000)
    ap.add_argument("--max-premises", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=159)
    ap.add_argument("--ray-address", type=str, default="10.130.136.18:6379")
    args = ap.parse_args()

    set_ray_enabled(True, address=args.ray_address)
    ensure_ray_initialized(args.ray_address)

    t_start = time.perf_counter()
    core_lines = [
        l.strip() for l in args.core_bank.read_text().splitlines() if l.strip()
    ]
    global_seen: set[str] = set()
    if args.seen_certified and args.seen_certified.is_file():
        t0 = time.perf_counter()
        with args.seen_certified.open() as fh:
            for line in fh:
                idx_r = line.find('"rule": "')
                if idx_r != -1:
                    bar = line.find("|", idx_r + 9)
                    if bar != -1:
                        global_seen.add(line[idx_r + 9 : bar])
        print(
            f"Preloaded {len(global_seen):,} seen rule_ids from {args.seen_certified} in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tot_proofs = 0
    tot_extracted = 0
    tot_eliminated = 0
    tot_survived = 0

    with args.raw_jsonl.open() as fh, args.output.open("w") as out_fh:
        # Fast-forward past skip_lines
        if args.skip_lines > 0:
            t_sk = time.perf_counter()
            for _ in range(args.skip_lines):
                if not fh.readline():
                    break
            print(
                f"Skipped {args.skip_lines:,} lines in {time.perf_counter()-t_sk:.1f}s",
                flush=True,
            )

        line_no = args.skip_lines
        chunk_idx = 0
        while tot_proofs < args.max_lines:
            batch: list[tuple[int, str]] = []
            want = min(args.chunk_lines, args.max_lines - tot_proofs)
            for _ in range(want):
                line = fh.readline()
                if not line:
                    break
                line_no += 1
                batch.append((line_no, line))
            if not batch:
                break
            chunk_idx += 1
            tot_proofs += len(batch)
            t_c = time.perf_counter()

            # 1. Extract across 159 Ray CPUs
            sub_chunks = [batch[i :: args.workers] for i in range(args.workers)]
            ext_batches = ray_map_chunks(
                _extract_chunk, sub_chunks, workers=args.workers, ordered=False
            )
            items = []
            cand_by_id = {}
            for b in ext_batches:
                for rid, prems, concs, pts_t, cand in b:
                    if rid not in global_seen:
                        global_seen.add(rid)
                        items.append((rid, prems, concs, pts_t))
                        cand_by_id[rid] = cand
            dt_ext = time.perf_counter() - t_c
            tot_extracted += len(items)

            # 2. Pre-certification Core(p<=5) lossless filter
            survived_ids, pf_stats = prefilter_rules_with_core(
                items,
                core_lines,
                max_premises=args.max_premises,
                timeout_seconds=args.timeout,
                workers=args.workers,
            )
            tot_eliminated += pf_stats["eliminated"]
            tot_survived += pf_stats["survived"]

            for rid in survived_ids:
                out_fh.write(json.dumps(cand_by_id[rid]) + "\n")
            out_fh.flush()

            print(
                json.dumps(
                    {
                        "chunk": chunk_idx,
                        "proofs_done": tot_proofs,
                        "novel_extracted": len(items),
                        "extract_sec": round(dt_ext, 1),
                        "prefilter_sec": round(pf_stats["seconds"], 1),
                        "eliminated_pct": pf_stats["eliminated_pct"],
                        "survived_chunk": pf_stats["survived"],
                        "survived_total": tot_survived,
                        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                    }
                ),
                flush=True,
            )

    summary = {
        "proofs_processed": tot_proofs,
        "unique_novel_extracted": tot_extracted,
        "core_eliminated": tot_eliminated,
        "survived": tot_survived,
        "eliminated_pct": round(100.0 * tot_eliminated / max(tot_extracted, 1), 2),
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "output": str(args.output),
    }
    (args.output.parent / "prefilter_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("DONE 3M->10M STREAMING PREFILTER:", summary, flush=True)


if __name__ == "__main__":
    main()
