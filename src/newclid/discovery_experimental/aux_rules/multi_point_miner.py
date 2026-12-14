"""Mine, certify, and losslessly compress strictly minimal k-point (k >= 2) Tier-2 auxiliary rules."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from ...api import DDAR
from ...configs import load_solver_config
from ..extraction import _FACT, normalize_fact, point_names, section
from ..ray_backend import is_ray_enabled, ray_map_chunks
from ..rules import canonical_point_names, is_point, parse_predicate
from .geometry import (
    PointCoord,
    canonicalize_aux_construct,
    expand_aux_premises,
)
from .miner import (
    _SUPPORTED_AUX_PREDS,
    AuxRule,
    _extract_candidate_premise_sets,
    _extract_problem_facts_and_coords,
    _extract_raw_goal,
)

# Pattern key: (premises, ((x0, cons0), (x1, cons1), ..., (x_{k-1}, cons_{k-1})))
MultiAuxPattern = tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]]


def _parse_multi_aux_clauses(
    record: dict,
    *,
    min_aux: int = 2,
    max_aux: int = 4,
) -> list[tuple[str, list[str]]] | None:
    aux_text = section(record["llm_output_renamed"], "aux").strip()
    clauses = [c.strip() for c in aux_text.split(";") if ":" in c]
    if not (min_aux <= len(clauses) <= max_aux):
        return None
    parsed: list[tuple[str, list[str]]] = []
    seen_aux: set[str] = set()
    for clause in clauses:
        lhs, rhs = clause.split(":", 1)
        lhs_tokens = lhs.split()
        if len(lhs_tokens) != 2:
            return None
        aux_pt = lhs_tokens[1]
        if not is_point(aux_pt) or aux_pt in seen_aux:
            return None
        raw_preds = [" ".join(body.split()) for body, _ in _FACT.findall(rhs)]
        if not raw_preds or len(raw_preds) > 2:
            return None
        norm_preds = []
        for p in raw_preds:
            kind = p.split()[0]
            if kind not in _SUPPORTED_AUX_PREDS:
                return None
            if aux_pt not in point_names(p):
                return None
            norm_preds.append(normalize_fact(p))
        seen_aux.add(aux_pt)
        parsed.append((aux_pt, list(canonicalize_aux_construct(aux_pt, norm_preds))))
    # Enforce strict topological order: step i may only reference original points and aux[0..i].
    all_aux = {ax for ax, _ in parsed}
    allowed_aux: set[str] = set()
    for ax, cons in parsed:
        allowed_aux.add(ax)
        future_aux = all_aux - allowed_aux
        if future_aux and any(pt in future_aux for f in cons for pt in point_names(f)):
            return None
    return parsed


def _canonicalize_multi_point_pattern(
    local_premises: list[str],
    aux_chain: list[tuple[str, list[str]]],
) -> MultiAuxPattern | None:
    aux_set = {ax for ax, _ in aux_chain}
    anchor_pts = sorted(
        {
            pt
            for _, cons in aux_chain
            for f in cons
            for pt in point_names(f)
            if pt not in aux_set
        }
    )
    prem_pts = {pt for f in local_premises for pt in point_names(f)}
    if not set(anchor_pts) <= prem_pts:
        return None
    all_pts = sorted(prem_pts)
    if len(all_pts) > 12:
        return None
    rename = canonical_point_names(tuple(sorted(local_premises)), None)
    if rename is None:
        rename = {pt: f"p{i}" for i, pt in enumerate(all_pts)}
    rename_with_aux = dict(rename)
    for i, (ax, _) in enumerate(aux_chain):
        rename_with_aux[ax] = f"x{i}"

    def _ren(fact: str) -> str:
        kind, args = parse_predicate(fact)
        return normalize_fact(
            " ".join((kind, *(rename_with_aux.get(a, a) for a in args)))
        )

    ren_prems = tuple(sorted({_ren(f) for f in local_premises}))
    max_p = 6 if len(aux_chain) <= 2 else 8
    if not (2 <= len(ren_prems) <= max_p):
        return None
    ren_chain = tuple(
        (f"x{i}", tuple(sorted({_ren(f) for f in cons})))
        for i, (_, cons) in enumerate(aux_chain)
    )
    return ren_prems, ren_chain


def _mine_multi_point_chunk(
    raw_items: list[tuple[int, str]],
    *,
    min_aux: int = 2,
    max_aux: int = 4,
    include_target: bool = False,
) -> list[
    tuple[
        int,
        list[MultiAuxPattern],
        tuple[list[str], list[str], list[tuple[str, float, float]]] | None,
    ]
]:
    out = []
    for idx, line in raw_items:
        rec = json.loads(line)
        parsed = _parse_multi_aux_clauses(rec, min_aux=min_aux, max_aux=max_aux)
        if parsed is None:
            continue
        p_facts, coords = _extract_problem_facts_and_coords(rec)
        if not p_facts or (include_target and not coords):
            continue
        aux_set = {ax for ax, _ in parsed}
        anchor_pts = {
            pt
            for _, cons in parsed
            for f in cons
            for pt in point_names(f)
            if pt not in aux_set
        }
        if not anchor_pts:
            continue
        max_p = 6 if len(parsed) <= 2 else 8
        seen_pats: set[MultiAuxPattern] = set()
        for prem_set in _extract_candidate_premise_sets(
            p_facts, anchor_pts, max_prems=max_p
        ):
            if len(prem_set) < 2:
                continue
            pat = _canonicalize_multi_point_pattern(prem_set, parsed)
            if pat is not None:
                seen_pats.add(pat)
        if seen_pats:
            tgt = None
            if include_target:
                goals = _extract_raw_goal(rec)
                if not goals:
                    continue
                pts_list = [(n, float(xy[0]), float(xy[1])) for n, xy in coords.items()]
                tgt = (p_facts, goals, pts_list)
            out.append((idx, list(seen_pats), tgt))
    return out


def _mine_mp_ray_batch(chunk, state):
    min_aux, max_aux, include_target = state
    return _mine_multi_point_chunk(
        chunk, min_aux=min_aux, max_aux=max_aux, include_target=include_target
    )


def _dependency_closure_sets(
    aux_chain: tuple[tuple[str, tuple[str, ...]], ...],
) -> list[frozenset[int]]:
    """For each step i, return indices {i} U {j > i transitively depending on i}."""
    k = len(aux_chain)
    ax_to_idx = {ax: i for i, (ax, _) in enumerate(aux_chain)}
    direct_deps: list[set[int]] = [set() for _ in range(k)]
    for j, (_, cons) in enumerate(aux_chain):
        for f in cons:
            for pt in point_names(f):
                idx = ax_to_idx.get(pt)
                if idx is not None and idx < j:
                    direct_deps[j].add(idx)
    closures: list[frozenset[int]] = []
    for drop_i in range(k):
        dropped = {drop_i}
        for j in range(drop_i + 1, k):
            if direct_deps[j] & dropped:
                dropped.add(j)
        closures.append(frozenset(dropped))
    return closures


def _calibrate_multi_point_chunk(
    chunk: list[
        tuple[
            tuple[str, ...],
            tuple[tuple[str, tuple[str, ...]], ...],
            int,
            list[tuple[str, list[str], list[str], list[tuple[str, float, float]]]],
        ]
    ],
    *,
    precomp_calib: list[
        tuple[list[str], object, frozenset[str], dict[str, PointCoord]]
    ],
    max_avg_triggers: float,
    min_reverse_solved: int,
    solver_cfg: dict,
) -> list[AuxRule]:
    from .runtime import _next_aux_point_names, match_multi_point_aux_rule

    empty_bank = DDAR.compile_custom_theorems([])
    out: list[tuple[AuxRule, tuple[str, ...]]] = []
    for prems, aux_chain, sup, rev_targets in chunk:
        aux0, cons0 = aux_chain[0]
        extra_aux = aux_chain[1:]
        k_pts = len(aux_chain)
        tmp_rule = AuxRule(
            rule_id="tmp",
            premises=prems,
            aux_point=aux0,
            construct=cons0,
            extra_aux=extra_aux,
        )
        # 1. Selectivity calibration on random calibration diagrams (with early exit)
        total_trig = 0
        n_calib = max(len(precomp_calib), 1)
        max_total_trig = max_avg_triggers * n_calib
        for d_exp, d_tgt, d_kinds, d_coords in precomp_calib:
            hits = match_multi_point_aux_rule(
                tmp_rule,
                d_exp,
                d_coords,
                tgt_opts=d_tgt,
                prob_kinds=d_kinds,
                max_hits=8,
                match_budget=32,
            )
            total_trig += len(hits)
            if total_trig > max_total_trig:
                break
        avg_trig = total_trig / n_calib
        if avg_trig > max_avg_triggers:
            continue

        # 2. Strict minimality reverse-solve:
        #    full k-point chain MUST solve, AND dropping any point (with dependents) MUST fail.
        drop_closures = _dependency_closure_sets(aux_chain)
        unique_kept_subsets = sorted(
            {
                tuple(i for i in range(k_pts) if i not in dropped)
                for dropped in drop_closures
                if len(dropped) < k_pts
            },
            key=len,
            reverse=True,
        )
        aux_names = [ax for ax, _ in aux_chain]
        rev_solved = 0
        rev_checked = 0
        solved_rids: list[str] = []
        for target_rid, t_prems, t_concs, t_pts in rev_targets[:12]:
            rev_checked += 1
            coords = {n: (float(x), float(y)) for n, x, y in t_pts}
            exp_prems = expand_aux_premises(t_prems)
            hits = match_multi_point_aux_rule(
                tmp_rule,
                exp_prems,
                coords,
                max_hits=6,
                match_budget=32,
            )
            if not hits:
                continue
            base_prems = [
                (k, list(a)) for k, a in (parse_predicate(p) for p in t_prems)
            ]
            goals = [(k, list(a)) for k, a in (parse_predicate(c) for c in t_concs)]
            # Strict incremental check: baseline DDAR without any aux point MUST fail
            try:
                base_ok, _ = DDAR.run_ddar_with_compiled_theorems(
                    target_rid,
                    list(t_pts),
                    base_prems,
                    goals,
                    empty_bank,
                    500,
                    solver_cfg,
                    timeout_seconds=0.04,
                )
            except Exception:
                base_ok = False
            if base_ok:
                continue
            solved_strictly_kpt = False
            nm_list = _next_aux_point_names(coords.keys(), k_pts)
            nm_map = {ax: nm_list[i] for i, ax in enumerate(aux_names)}
            for pts_list, cons_list, _ in hits:
                step_pts = [
                    (nm_list[i], pts_list[i][0], pts_list[i][1]) for i in range(k_pts)
                ]
                step_prems = [
                    [(k, [nm_map.get(a, a) for a in args]) for k, args in cons_list[i]]
                    for i in range(k_pts)
                ]
                all_extra_prems = [p for sp in step_prems for p in sp]
                try:
                    full_ok, _ = DDAR.run_ddar_with_compiled_theorems(
                        target_rid,
                        list(t_pts) + step_pts,
                        base_prems + all_extra_prems,
                        goals,
                        empty_bank,
                        500,
                        solver_cfg,
                        timeout_seconds=0.06,
                    )
                except Exception:
                    full_ok = False
                if not full_ok:
                    continue
                # Strict minimality: every strict dependency-closed subset MUST fail
                strictly_minimal = True
                for kept_idx in unique_kept_subsets:
                    sub_pts = [step_pts[i] for i in kept_idx]
                    sub_prems = [p for i in kept_idx for p in step_prems[i]]
                    try:
                        sub_ok, _ = DDAR.run_ddar_with_compiled_theorems(
                            target_rid,
                            list(t_pts) + sub_pts,
                            base_prems + sub_prems,
                            goals,
                            empty_bank,
                            500,
                            solver_cfg,
                            timeout_seconds=0.04,
                        )
                    except Exception:
                        sub_ok = False
                    if sub_ok:
                        strictly_minimal = False
                        break
                if strictly_minimal:
                    solved_strictly_kpt = True
                    break
            if solved_strictly_kpt:
                rev_solved += 1
                solved_rids.append(target_rid)
        if rev_solved < min_reverse_solved:
            continue
        rid = f"aux{k_pts}_" + sha256(f"{prems}|{aux_chain}".encode()).hexdigest()[:12]
        ypt = (rev_solved * math.log1p(sup)) / (avg_trig + 0.05)
        out.append(
            (
                AuxRule(
                    rule_id=rid,
                    premises=prems,
                    aux_point=aux0,
                    construct=cons0,
                    support=sup,
                    avg_triggers=round(avg_trig, 4),
                    reverse_solved=rev_solved,
                    reverse_checked=rev_checked,
                    yield_per_trigger=round(ypt, 4),
                    extra_aux=extra_aux,
                ),
                tuple(solved_rids),
            )
        )
    return out


def _build_precomp_calib(calib_diagrams):
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule

    out = []
    for d_facts, d_coords in calib_diagrams:
        d_exp = expand_aux_premises(d_facts)
        tgt = build_match_options(extract_literals(Rule("p", tuple(d_exp), (), ())))
        out.append((d_exp, tgt, frozenset(f.split()[0] for f in d_exp), d_coords))
    return out


def _init_calib_mp_ray_state(state):
    calib_diagrams, max_avg_triggers, min_reverse_solved, solver_cfg = state
    precomp_calib = _build_precomp_calib(calib_diagrams)
    return precomp_calib, max_avg_triggers, min_reverse_solved, solver_cfg


def _calib_mp_ray_batch(chunk, state):
    precomp_calib, max_avg_triggers, min_reverse_solved, solver_cfg = state
    return _calibrate_multi_point_chunk(
        chunk,
        precomp_calib=precomp_calib,
        max_avg_triggers=max_avg_triggers,
        min_reverse_solved=min_reverse_solved,
        solver_cfg=solver_cfg,
    )


def mine_multi_point_aux_rules(
    bank_dir: Path | None,
    raw_proofs_path: Path,
    *,
    min_aux_points: int = 2,
    max_aux_points: int = 4,
    min_support: int = 3,
    max_candidates: int | None = None,
    max_avg_triggers: float = 0.35,
    min_reverse_solved: int = 1,
    set_cover_prune: bool = False,
    workers: int = 1,
) -> list[AuxRule]:
    """Mine strictly minimal k-point (min_aux_points..max_aux_points) Tier-2 aux rules.

    When ``bank_dir`` is None, mines directly across all multi-point raw proofs in
    ``raw_proofs_path`` (unlocking all 2/3/4-point proofs regardless of Tier-1 pruning).
    """
    calib_problems = 300
    use_raw_directly = bank_dir is None
    pruned_ids: set[str] = set()
    pruned_rules_by_id: dict[str, tuple[list[str], list[str]]] = {}
    line_to_rids: dict[int, list[str]] = defaultdict(list)
    rid_coords: dict[str, list[tuple[str, float, float]]] = {}

    if not use_raw_directly:
        assert bank_dir is not None
        pruned_edits = (
            bank_dir / "proof-compression" / "prune-complex-rules" / "edits.jsonl"
        )
        if pruned_edits.exists():
            for line in pruned_edits.open():
                row = json.loads(line)
                orig = row.get("original") or ""
                parts = orig.split("|")
                if len(parts) >= 3:
                    rid = parts[0]
                    pruned_ids.add(rid)
                    prems = [p.strip() for p in parts[1].split(",") if p.strip()]
                    concs = [c.strip() for c in parts[2].split(",") if c.strip()]
                    pruned_rules_by_id[rid] = (prems, concs)

        for fname in ("certified-candidates.jsonl", "candidates.jsonl"):
            if len(line_to_rids) >= len(pruned_ids) and len(rid_coords) >= len(
                pruned_ids
            ):
                break
            fp = bank_dir / fname
            if not fp.exists():
                continue
            for line in fp.open():
                fast_rid = None
                if line.startswith('{"rule_id": "'):
                    end = line.find('"', 13)
                    if end != -1:
                        fast_rid = line[13:end]
                else:
                    idx_r = line.find('"rule": "')
                    if idx_r != -1:
                        bar = line.find("|", idx_r + 9)
                        if bar != -1:
                            fast_rid = line[idx_r + 9 : bar]
                if fast_rid is not None and fast_rid not in pruned_ids:
                    continue
                row = json.loads(line)
                rid = (row.get("rule") or "").split("|", 1)[0] or row.get("rule_id")
                if rid in pruned_ids:
                    if "line" in row and rid not in line_to_rids.get(row["line"], ()):
                        line_to_rids[int(row["line"])].append(rid)
                    if "points" in row and rid not in rid_coords:
                        pts = row["points"]
                        rid_coords[rid] = (
                            [(p["name"], float(p["x"]), float(p["y"])) for p in pts]
                            if (pts and isinstance(pts[0], dict))
                            else [(p[0], float(p[1]), float(p[2])) for p in pts]
                        )

    calib_diagrams: list[tuple[list[str], dict[str, PointCoord]]] = []
    needed_lines = set(line_to_rids.keys())
    pattern_counts: Counter = Counter()
    pattern_rids: dict = defaultdict(list)

    def _flush_raw_batch(batch_items: list[tuple[int, str]]) -> None:
        if not batch_items:
            return
        if is_ray_enabled() and workers > 1 and len(batch_items) > 500:
            n_chunks = min(workers * 2, max(1, len(batch_items) // 250))
            chunks = [batch_items[i::n_chunks] for i in range(n_chunks)]
            batches = list(
                ray_map_chunks(
                    _mine_mp_ray_batch,
                    chunks,
                    workers=workers,
                    state=(min_aux_points, max_aux_points, use_raw_directly),
                    pass_state=True,
                    ordered=False,
                )
            )
        else:
            batches = [
                _mine_multi_point_chunk(
                    batch_items,
                    min_aux=min_aux_points,
                    max_aux=max_aux_points,
                    include_target=use_raw_directly,
                )
            ]
        for batch in batches:
            for idx, pats, tgt in batch:
                if use_raw_directly:
                    if tgt is None:
                        continue
                    rid = f"raw_{idx}"
                    for pat in pats:
                        pattern_counts[pat] += 1
                        if pattern_counts[pat] >= 2 and len(pattern_rids[pat]) < 8:
                            pattern_rids[pat].append((rid, tgt[0], tgt[1], tgt[2]))
                else:
                    rids = line_to_rids[idx]
                    for pat in pats:
                        pattern_counts[pat] += len(rids)
                        if len(pattern_rids[pat]) < 24:
                            pattern_rids[pat].extend(
                                rids[: max(0, 24 - len(pattern_rids[pat]))]
                            )

    needed_raw: list[tuple[int, str]] = []
    stream_batch_size = 40000
    with raw_proofs_path.open() as fh:
        for idx, line in enumerate(fh, 1):
            if (
                len(calib_diagrams) < calib_problems
                and (use_raw_directly or idx not in needed_lines)
                and idx <= calib_problems * 3
            ):
                rec = json.loads(line)
                pf, co = _extract_problem_facts_and_coords(rec)
                if pf and co:
                    calib_diagrams.append((pf, co))
            if use_raw_directly:
                aux_start = line.find("<aux>")
                if aux_start != -1:
                    aux_end = line.find("</aux>", aux_start)
                    if aux_end != -1 and ";" in line[aux_start:aux_end]:
                        needed_raw.append((idx, line))
            elif idx in needed_lines:
                needed_raw.append((idx, line))
            if len(needed_raw) >= stream_batch_size:
                _flush_raw_batch(needed_raw)
                needed_raw.clear()
    _flush_raw_batch(needed_raw)
    needed_raw.clear()

    # Balanced per-k AND construction-signature-diverse candidate selection so high-support
    # k=2 or midp-heavy patterns do not crowd out k=3,4 or circle/line intersection patterns.
    def _chain_construct_sig(pat: MultiAuxPattern) -> tuple[tuple[str, ...], ...]:
        return tuple(
            sorted(tuple(sorted(c.split()[0] for c in cons if c)) for _, cons in pat[1])
        )

    def _select_diverse(
        items: list[tuple[MultiAuxPattern, int]], quota: int
    ) -> list[tuple[MultiAuxPattern, int]]:
        if len(items) <= quota:
            return list(items)
        # 50% top-support (preserving high-yield core) + 50% round-robin across construction families
        top_half = quota // 2
        out_sel: list[tuple[MultiAuxPattern, int]] = list(items[:top_half])
        seen_top = {p for p, _ in out_sel}
        by_sig: dict[tuple[tuple[str, ...], ...], list[tuple[MultiAuxPattern, int]]] = (
            defaultdict(list)
        )
        for item in items[top_half:]:
            if item[0] not in seen_top:
                by_sig[_chain_construct_sig(item[0])].append(item)
        families = sorted(by_sig.values(), key=lambda fam: fam[0][1], reverse=True)
        idx = 0
        while len(out_sel) < quota:
            progressed = False
            for fam in families:
                if idx < len(fam):
                    out_sel.append(fam[idx])
                    progressed = True
                    if len(out_sel) >= quota:
                        break
            if not progressed:
                break
            idx += 1
        return out_sel

    if max_candidates is None:
        ranked_pats = [
            (pat, sup)
            for pat, sup in pattern_counts.most_common()
            if sup >= min_support
        ]
    else:
        by_k_pats: dict[int, list[tuple[MultiAuxPattern, int]]] = defaultdict(list)
        for pat, sup in pattern_counts.most_common():
            if sup >= min_support:
                by_k_pats[len(pat[1])].append((pat, sup))
        ranked_pats = []
        n_ks = max(len(by_k_pats), 1)
        if n_ks == 1:
            for items in by_k_pats.values():
                ranked_pats.extend(_select_diverse(items, max_candidates))
        else:
            # Reserve 60% for k=2, 28% for k=3, 12% for k>=4 (or evenly split remaining)
            quotas = {2: int(max_candidates * 0.60), 3: int(max_candidates * 0.28)}
            used = 0
            for k_val in sorted(by_k_pats):
                q = quotas.get(k_val, max(max_candidates - used, max_candidates // 8))
                take = _select_diverse(by_k_pats[k_val], q)
                ranked_pats.extend(take)
                used += len(take)
            if len(ranked_pats) < max_candidates:
                seen_sel = {p for p, _ in ranked_pats}
                for pat, sup in pattern_counts.most_common():
                    if sup < min_support or pat in seen_sel:
                        continue
                    ranked_pats.append((pat, sup))
                    if len(ranked_pats) >= max_candidates:
                        break

    if not ranked_pats:
        return []

    solver_cfg = dict(load_solver_config())
    calib_items = []
    for (prems, aux_chain), sup in ranked_pats:
        if use_raw_directly:
            rev_targets = pattern_rids[(prems, aux_chain)]
        else:
            rev_targets = [
                (
                    target_rid,
                    pruned_rules_by_id[target_rid][0],
                    pruned_rules_by_id[target_rid][1],
                    rid_coords[target_rid],
                )
                for target_rid in pattern_rids[(prems, aux_chain)]
                if target_rid in pruned_rules_by_id and target_rid in rid_coords
            ]
        if rev_targets:
            calib_items.append((prems, aux_chain, sup, rev_targets))

    calibrated_pairs: list[tuple[AuxRule, tuple[str, ...]]] = []
    if is_ray_enabled() and workers > 1 and len(calib_items) > 8:
        n_chunks = min(workers, len(calib_items))
        chunks = [calib_items[i::n_chunks] for i in range(n_chunks)]
        cal_state = (calib_diagrams, max_avg_triggers, min_reverse_solved, solver_cfg)
        for res in ray_map_chunks(
            _calib_mp_ray_batch,
            chunks,
            workers=workers,
            state=cal_state,
            state_init=_init_calib_mp_ray_state,
            pass_state=True,
            ordered=False,
        ):
            calibrated_pairs.extend(res)
    else:
        precomp_calib = _build_precomp_calib(calib_diagrams)
        calibrated_pairs.extend(
            _calibrate_multi_point_chunk(
                calib_items,
                precomp_calib=precomp_calib,
                max_avg_triggers=max_avg_triggers,
                min_reverse_solved=min_reverse_solved,
                solver_cfg=solver_cfg,
            )
        )

    solved_by_rid = {r.rule_id: set(s_ids) for r, s_ids in calibrated_pairs}
    calibrated = [r for r, _ in calibrated_pairs]
    calibrated.sort(
        key=lambda r: (r.yield_per_trigger, r.reverse_solved, -r.avg_triggers),
        reverse=True,
    )
    compressed = compress_multi_point_aux_rules(calibrated)
    # Optional Pass 2: greedy set-cover pruning over sampled witnesses (off by default to stay strictly lossless)
    if set_cover_prune and len(compressed) > 1:
        uncovered: set[str] = set()
        for r in compressed:
            uncovered.update(solved_by_rid.get(r.rule_id, ()))
        if uncovered:
            selected: list[AuxRule] = []
            remaining = list(compressed)
            while uncovered and remaining:
                best_idx = -1
                best_key = None
                best_gain: set[str] = set()
                for idx_r, r in enumerate(remaining):
                    gain = solved_by_rid.get(r.rule_id, set()) & uncovered
                    if not gain:
                        continue
                    key = (
                        len(gain) / (r.avg_triggers + 0.05),
                        len(gain),
                        r.yield_per_trigger,
                        -len(r.premises),
                        r.rule_id,
                    )
                    if best_key is None or key > best_key:
                        best_key = key
                        best_idx = idx_r
                        best_gain = gain
                if best_idx < 0:
                    break
                selected.append(remaining.pop(best_idx))
                uncovered -= best_gain
            if selected:
                selected.sort(
                    key=lambda r: (
                        r.yield_per_trigger,
                        r.reverse_solved,
                        -r.avg_triggers,
                    ),
                    reverse=True,
                )
                return selected
    return compressed


def _is_subsumed_by_1pt_sym(
    cand: AuxRule,
    r1_index: list[tuple[AuxRule, tuple, frozenset[str]]],
) -> bool:
    """Return True if an independent k-pt rule is 100% covered by one 1-pt rule's sym: expansion."""
    from ..compression.matching import build_match_options, extract_literals, find_match
    from ..compression.model import Rule

    if not cand.extra_aux or not r1_index:
        return False
    seen_ax = {cand.aux_point}
    steps = [(cand.aux_point, cand.construct)] + list(cand.extra_aux)
    for ax, cons in cand.extra_aux:
        if ({pt for c in cons for pt in point_names(c)} - {ax}) & seen_ax:
            return False
        seen_ax.add(ax)
    # Two steps with identical anchor predicates up to aux_i <-> aux_j represent
    # two intersection roots of the same locus; a 1-pt rule only picks one root.
    canon_step_sigs = [
        frozenset(
            normalize_fact(
                " ".join(
                    (
                        parse_predicate(c)[0],
                        *("_AUX_" if x == ax_s else x for x in parse_predicate(c)[1]),
                    )
                )
            )
            for c in cons
        )
        for ax_s, cons in steps
    ]
    if len(set(canon_step_sigs)) < len(steps):
        return False
    c_exp = expand_aux_premises(cand.premises)
    c_kinds = frozenset(f.split()[0] for f in c_exp)
    c_tgt = build_match_options(extract_literals(Rule("t", tuple(c_exp), (), ())))
    step_sets = [frozenset(normalize_fact(c) for c in cons) for _, cons in steps]
    for a_rule, a_lits, a_kinds in r1_index:
        if not (a_kinds <= c_kinds):
            continue
        covered_steps: set[int] = set()
        used_anchors: set[tuple[tuple[str, str], ...]] = set()

        def _accept(mapping: dict[str, str]) -> bool:
            anchor_sig = tuple(sorted(mapping.items()))
            if anchor_sig in used_anchors:
                return False
            for idx_s, (ax_s, _) in enumerate(steps):
                if idx_s in covered_steps:
                    continue
                m2 = dict(mapping)
                m2[a_rule.aux_point] = ax_s
                mapped_cons = frozenset(
                    normalize_fact(
                        " ".join(
                            (
                                parse_predicate(c)[0],
                                *(m2.get(x, x) for x in parse_predicate(c)[1]),
                            )
                        )
                    )
                    for c in a_rule.construct
                )
                if mapped_cons == step_sets[idx_s]:
                    covered_steps.add(idx_s)
                    used_anchors.add(anchor_sig)
                    break
            return len(covered_steps) == len(steps)

        find_match(a_lits, c_tgt, remaining=128, accept=_accept, charge_skipped=False)
        if len(covered_steps) == len(steps):
            return True
    return False


def compress_multi_point_aux_rules(
    rules: list[AuxRule],
    *,
    one_point_rules: list[AuxRule] | None = None,
) -> list[AuxRule]:
    """Strictly lossless premise-subsumption compression for k-point (k >= 2) AuxRules.

    Removes rule B if:
    1) B has independent parallel steps 100% covered by a single 1-pt rule's sym: expansion, or
    2) an already-kept rule A with the same k has expand_aux_premises(A.premises)
       isomorphically embedded in expand_aux_premises(B.premises) while producing the identical
       k-point construction chain under any valid permutation of (x0, ..., x_{k-1}).
    """
    if not rules:
        return []
    from itertools import permutations
    from ..compression.matching import build_match_options, extract_literals, find_match
    from ..compression.model import Rule

    r1_index: list[tuple[AuxRule, tuple, frozenset[str]]] = []
    if one_point_rules:
        for a in one_point_rules:
            if not a.extra_aux:
                r1_index.append(
                    (
                        a,
                        tuple(extract_literals(Rule(a.rule_id, a.premises, (), ()))),
                        frozenset(p.split()[0] for p in a.premises),
                    )
                )

    order = sorted(
        rules,
        key=lambda r: (
            len(expand_aux_premises(r.premises)),
            len(r.premises),
            -r.yield_per_trigger,
            -r.reverse_solved,
            -r.support,
            r.rule_id,
        ),
    )
    kept: list[AuxRule] = []
    kept_meta_by_k: dict[
        int,
        list[
            tuple[
                AuxRule,
                frozenset[str],
                list,
                tuple[str, ...],
                tuple[list[tuple[str, tuple[str, ...]]], ...],
            ]
        ],
    ] = defaultdict(list)

    for cand in order:
        if not cand.extra_aux:
            kept.append(cand)
            continue
        if r1_index and _is_subsumed_by_1pt_sym(cand, r1_index):
            continue
        k_pts = 1 + len(cand.extra_aux)
        c_exp = expand_aux_premises(cand.premises)
        c_kinds = frozenset(f.split()[0] for f in c_exp)
        c_tgt = build_match_options(extract_literals(Rule("t", tuple(c_exp), (), ())))
        c_ax_names = (cand.aux_point,) + tuple(ax for ax, _ in cand.extra_aux)
        c_cons_sets = (frozenset(normalize_fact(c) for c in cand.construct),) + tuple(
            frozenset(normalize_fact(c) for c in cs) for _, cs in cand.extra_aux
        )
        subsumed = False
        perms = (
            tuple(permutations(range(k_pts))) if k_pts <= 4 else (tuple(range(k_pts)),)
        )

        for k_rule, k_kinds, k_lits, k_ax_names, k_parsed_steps in kept_meta_by_k[
            k_pts
        ]:
            if not (k_kinds <= c_kinds):
                continue
            found = False

            def _check(mapping: dict[str, str]) -> bool:
                nonlocal found
                for perm in perms:
                    pmap = dict(mapping)
                    for i, ka in enumerate(k_ax_names):
                        pmap[ka] = c_ax_names[perm[i]]
                    if all(
                        frozenset(
                            normalize_fact(
                                " ".join((k, *(pmap.get(a, a) for a in args)))
                            )
                            for k, args in step_pc
                        )
                        == c_cons_sets[perm[i]]
                        for i, step_pc in enumerate(k_parsed_steps)
                    ):
                        found = True
                        return True
                return False

            find_match(k_lits, c_tgt, remaining=64, accept=_check, charge_skipped=False)
            if found:
                subsumed = True
                break
        if not subsumed:
            kept.append(cand)
            k_lits = extract_literals(Rule("k", tuple(cand.premises), (), ()))
            k_parsed_steps = ([parse_predicate(c) for c in cand.construct],) + tuple(
                [parse_predicate(c) for c in cs] for _, cs in cand.extra_aux
            )
            kept_meta_by_k[k_pts].append(
                (
                    cand,
                    frozenset(f.split()[0] for f in cand.premises),
                    k_lits,
                    c_ax_names,
                    k_parsed_steps,
                )
            )
    kept.sort(
        key=lambda r: (r.yield_per_trigger, r.reverse_solved, -r.avg_triggers),
        reverse=True,
    )
    return kept
