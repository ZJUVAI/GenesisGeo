"""Mine and calibrate high-precision Tier-2 auxiliary-point construction rules."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from ...api import DDAR
from ...configs import load_solver_config
from ..extraction import _COORDINATE, _FACT, facts, normalize_fact, point_names, section
from ..ray_backend import is_ray_enabled, ray_map_chunks
from ..rules import canonical_point_names, is_point, parse_predicate
from .compression import compress_aux_rules
from .geometry import (
    PointCoord,
    canonicalize_aux_construct,
    expand_aux_premises,
    solve_aux_coordinates,
)
from .model import (
    AuxRule as AuxRule,
    load_aux_rules as load_aux_rules,
    merge_aux_rules_by_premises as merge_aux_rules_by_premises,
    save_aux_rules as save_aux_rules,
)

_SUPPORTED_AUX_PREDS = frozenset(
    {"midp", "coll", "perp", "para", "cong", "cyclic", "circle", "eqangle"}
)
_SUPPORTED_PREMISE_PREDS = frozenset(
    {"coll", "cyclic", "para", "perp", "cong", "eqangle", "eqratio", "midp", "circle"}
)


def _parse_single_aux_clause(record: dict) -> tuple[str, list[str]] | None:
    aux_text = section(record["llm_output_renamed"], "aux").strip()
    clauses = [c.strip() for c in aux_text.split(";") if ":" in c]
    if not clauses:
        return None
    lhs, rhs = clauses[0].split(":", 1)
    lhs_tokens = lhs.split()
    if len(lhs_tokens) != 2:
        return None
    aux_pt = lhs_tokens[1]
    if not is_point(aux_pt):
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
    return aux_pt, list(canonicalize_aux_construct(aux_pt, norm_preds))


def _canonicalize_aux_pattern(
    local_premises: list[str], aux_pt: str, construct: list[str]
) -> tuple[tuple[str, ...], str, tuple[str, ...]] | None:
    anchor_pts = sorted(
        {pt for f in construct for pt in point_names(f) if pt != aux_pt}
    )
    prem_pts = {pt for f in local_premises for pt in point_names(f)}
    if not set(anchor_pts) <= prem_pts:
        return None
    # Deterministic canonical renaming of non-aux points via premises + anchor marker
    all_pts = sorted(prem_pts)
    if len(all_pts) > 10:
        return None
    rename = canonical_point_names(tuple(sorted(local_premises)), None)
    if rename is None:
        rename = {pt: f"p{i}" for i, pt in enumerate(all_pts)}
    rename_with_aux = dict(rename)
    rename_with_aux[aux_pt] = "x0"

    def _ren(fact: str) -> str:
        kind, args = parse_predicate(fact)
        return normalize_fact(
            " ".join((kind, *(rename_with_aux.get(a, a) for a in args)))
        )

    ren_prems = tuple(sorted({_ren(f) for f in local_premises}))
    ren_cons = tuple(sorted({_ren(f) for f in construct}))
    if not (1 <= len(ren_prems) <= 6):
        return None
    return ren_prems, "x0", ren_cons


def _extract_problem_facts_and_coords(
    record: dict,
) -> tuple[list[str], dict[str, PointCoord]]:
    problem_text = section(record["llm_input_renamed"], "problem").partition("?")[0]
    p_facts = [
        normalize_fact(f)
        for f in facts(problem_text).values()
        if f.split()[0] in _SUPPORTED_PREMISE_PREDS
    ]
    coords = {
        name: (float(x), float(y))
        for name, x, y in _COORDINATE.findall(record["fl_problem"])
    }
    return sorted(set(p_facts)), coords


def _extract_candidate_premise_sets(
    p_facts: list[str], anchor_pts: set[str], max_prems: int = 6
) -> list[list[str]]:
    strict = [f for f in p_facts if point_names(f) <= anchor_pts]
    pool2 = [f for f in p_facts if len(point_names(f) & anchor_pts) >= 2]
    results: list[list[str]] = []
    seen_sets: set[frozenset[str]] = set()

    def _add(cands: list[str]) -> bool:
        key = frozenset(cands)
        if key in seen_sets:
            return False
        seen_sets.add(key)
        results.append(cands)
        return True

    # 0. Selective 1-premise candidates that already cover all anchor points
    # (including 5-6 pt predicates in pool2 that carry 1-2 spectator points,
    # strictly gated by max_avg_triggers during calibration).
    one_prem_added = 0
    for f in sorted(
        pool2,
        key=lambda x: (
            len(point_names(x) - anchor_pts),
            -len(point_names(x) & anchor_pts),
            len(point_names(x)),
            x,
        ),
    ):
        pts = point_names(f)
        if anchor_pts <= pts and len(pts) <= 7:
            if _add([f]):
                one_prem_added += 1
                if one_prem_added >= 3:
                    break

    if len(pool2) < 2:
        return results

    # 1a. Anchor-only connected 2-premise pairs (when strict has >= 2 facts)
    if len(strict) >= 2:
        strict_ranked = sorted(
            strict,
            key=lambda f: (-len(point_names(f) & anchor_pts), len(point_names(f)), f),
        )[:5]
        s_count = 0
        for i in range(len(strict_ranked)):
            for j in range(i + 1, len(strict_ranked)):
                pair = [strict_ranked[i], strict_ranked[j]]
                p0, p1 = point_names(pair[0]), point_names(pair[1])
                if anchor_pts <= (p0 | p1) and (p0 & p1):
                    if _add(pair):
                        s_count += 1
                        if s_count >= 4:
                            break
            if s_count >= 4:
                break

    # 1b. General pool2 connected 2-premise pairs (never locked out by strict,
    # so 2-circle reflection and line+parallel circle rules with 1-2 spectator points are mined).
    pool2_ranked = sorted(
        pool2,
        key=lambda f: (
            len(point_names(f) - anchor_pts),
            -len(point_names(f) & anchor_pts),
            len(point_names(f)),
            f,
        ),
    )[:12]
    p2_count = 0
    for i in range(len(pool2_ranked)):
        for j in range(i + 1, len(pool2_ranked)):
            pair = [pool2_ranked[i], pool2_ranked[j]]
            p0, p1 = point_names(pair[0]), point_names(pair[1])
            if anchor_pts <= (p0 | p1) and (p0 & p1) and len(p0 | p1) <= 8:
                if _add(pair):
                    p2_count += 1
                    if p2_count >= 32:
                        break
        if p2_count >= 32:
            break

    # 2. Progressive on-demand complex-premise enrichment (3..max_prems, <= 10 pts)
    search_ranked = sorted(
        pool2,
        key=lambda f: (
            -len(point_names(f) & anchor_pts),
            len(point_names(f)),
            f,
        ),
    )
    if len(search_ranked) >= 3:
        chosen: list[str] = []
        chosen_set: set[str] = set()
        covered: set[str] = set()
        # Phase A: cover all anchor_pts
        for f in search_ranked:
            if len(chosen) >= max_prems:
                break
            pts = point_names(f)
            if (pts & anchor_pts) - covered or len(chosen) < 2:
                if len(covered | pts) <= 10:
                    chosen.append(f)
                    chosen_set.add(f)
                    covered |= pts
                    if anchor_pts <= covered:
                        break
        if anchor_pts <= covered:
            if len(chosen) >= 3:
                _add(list(chosen))
            # Phase B: progressively enrich up to max_prems with local constraints
            while len(chosen) < max_prems:
                best_f = None
                best_key = None
                for f in p_facts:
                    if f in chosen_set:
                        continue
                    pts = point_names(f)
                    overlap = len(pts & covered)
                    if overlap < 2:
                        continue
                    new_pts = len(pts - covered)
                    if len(covered) + new_pts > 10:
                        continue
                    # Prefer 0 new points (pure internal constraint), then max overlap
                    key = (new_pts > 0, new_pts, -overlap, len(pts), f)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_f = f
                if best_f is None:
                    break
                chosen.append(best_f)
                chosen_set.add(best_f)
                covered |= point_names(best_f)
                if len(chosen) >= 3:
                    _add(list(chosen))
    return results


def _extract_raw_goal(record: dict) -> list[str]:
    _, _, goal_text = section(record["llm_input_renamed"], "problem").partition("?")
    goals = [normalize_fact(" ".join(b.split())) for b, _ in _FACT.findall(goal_text)]
    if not goals and goal_text.strip():
        goals = [normalize_fact(" ".join(goal_text.strip().split()))]
    return [g for g in goals if g]


def _mine_patterns_chunk(
    chunk: list[tuple[int, str]],
    *,
    include_target: bool = False,
) -> list:
    out = []
    for idx, line in chunk:
        rec = json.loads(line)
        parsed_aux = _parse_single_aux_clause(rec)
        if parsed_aux is None:
            continue
        aux_pt, construct = parsed_aux
        anchor_pts = {pt for f in construct for pt in point_names(f) if pt != aux_pt}
        p_facts, coords = _extract_problem_facts_and_coords(rec)
        if (include_target and not p_facts) or not anchor_pts <= coords.keys():
            continue
        goals = _extract_raw_goal(rec) if include_target else None
        if include_target and not goals:
            continue
        prem_sets = _extract_candidate_premise_sets(p_facts, anchor_pts, max_prems=6)
        if not prem_sets:
            continue
        cons_parsed = [parse_predicate(c) for c in construct]
        if not solve_aux_coordinates(aux_pt, cons_parsed, coords):
            continue
        seen_pats = set()
        pats = []
        for local_prems in prem_sets:
            pat = _canonicalize_aux_pattern(local_prems, aux_pt, construct)
            if pat is None or pat in seen_pats:
                continue
            seen_pats.add(pat)
            pats.append(pat)
        if pats:
            if include_target:
                pts_list = [(n, float(xy[0]), float(xy[1])) for n, xy in coords.items()]
                out.append((idx, pats, (p_facts, goals, pts_list)))
            else:
                out.append((idx, pats))
    return out


def _mine_patterns_with_target_chunk(
    chunk: list[tuple[int, str]],
) -> list[
    tuple[
        int,
        list[tuple[tuple[str, ...], str, tuple[str, ...]]],
        tuple[list[str], list[str], list[tuple[str, float, float]]],
    ]
]:
    return _mine_patterns_chunk(chunk, include_target=True)


def _calibrate_aux_chunk(
    chunk,
    *,
    calib_diagrams,
    max_avg_triggers: float,
    short_max_avg_triggers: float | None = None,
    min_reverse_solved: int,
    solver_cfg: dict,
    precomp_calib=None,
    compiled=None,
) -> list[tuple[AuxRule, frozenset[str]]]:
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule
    from .runtime import _next_aux_point_name, match_aux_rule

    if compiled is None:
        compiled = DDAR.compile_custom_theorems([])
    if precomp_calib is None:
        # Precompute MatchOptions + predicate kinds once per chunk (avoids 750K+ rebuilds).
        precomp_calib = []
        for pf, co in calib_diagrams:
            exp_pf = expand_aux_premises(pf)
            precomp_calib.append(
                (
                    exp_pf,
                    co,
                    build_match_options(
                        extract_literals(Rule("calib", exp_pf, (), ()))
                    ),
                    frozenset(p.split()[0] for p in exp_pf if p),
                )
            )
    n_calib = max(len(precomp_calib), 1)
    max_total_triggers_default = max_avg_triggers * n_calib
    max_total_triggers_short = (
        short_max_avg_triggers * n_calib
        if short_max_avg_triggers is not None
        else max_total_triggers_default
    )
    out: list[tuple[AuxRule, frozenset[str]]] = []
    for prems, aux_pt, cons, sup, rev_targets in chunk:
        max_total_triggers = (
            max_total_triggers_short if len(prems) <= 2 else max_total_triggers_default
        )
        rid_hash = sha256(
            f"{','.join(prems)}=>{aux_pt}:{','.join(cons)}".encode()
        ).hexdigest()[:16]
        cand_rule = AuxRule(
            rule_id=f"aux_{rid_hash}",
            premises=prems,
            aux_point=aux_pt,
            construct=cons,
            support=sup,
        )
        total_triggers = 0
        exceeded = False
        for pf, co, tgt_opts, prob_kinds in precomp_calib:
            hits = match_aux_rule(
                cand_rule,
                pf,
                co,
                tgt_opts=tgt_opts,
                prob_kinds=prob_kinds,
                max_hits=16,
            )
            total_triggers += len(hits)
            if total_triggers > max_total_triggers:
                exceeded = True
                break
        if exceeded:
            continue
        avg_trig = total_triggers / n_calib

        rev_solved = 0
        rev_checked = 0
        solved_rids: list[str] = []
        n_rev = len(rev_targets)
        for rev_idx, (target_rid, t_prems, t_concs, t_pts) in enumerate(rev_targets):
            # Exact early-break: impossible to reach min_reverse_solved with remaining targets.
            if rev_solved + (n_rev - rev_idx) < min_reverse_solved:
                break
            is_raw_tgt = target_rid.startswith("raw_")
            t_coords = {n: (x, y) for n, x, y in t_pts}
            t_match_prems = expand_aux_premises(t_prems) if is_raw_tgt else t_prems
            hits = match_aux_rule(
                cand_rule,
                t_match_prems,
                t_coords,
                max_hits=16 if is_raw_tgt else 4,
            )
            if not hits:
                continue
            parsed_prems = [(k, list(a)) for k, a in map(parse_predicate, t_prems)]
            parsed_goals = [(k, list(a)) for k, a in map(parse_predicate, t_concs)]
            if is_raw_tgt:
                try:
                    base_ok, _ = DDAR.run_ddar_with_compiled_theorems(
                        f"base_{target_rid}",
                        t_pts,
                        parsed_prems,
                        parsed_goals,
                        compiled,
                        500,
                        solver_cfg,
                        timeout_seconds=0.04,
                    )
                except Exception:
                    base_ok = False
                if base_ok:
                    continue
            rev_checked += 1
            aux_name = _next_aux_point_name(t_coords.keys())
            cpp_branches = [
                (
                    (aux_name, pt_xy[0], pt_xy[1]),
                    [
                        (k, [aux_name if a == aux_pt else a for a in args])
                        for k, args in inst_cons
                    ],
                )
                for pt_xy, inst_cons, _ in hits
            ]
            try:
                solved, _ = DDAR.run_ddar_aux_branches(
                    f"rev_{target_rid}",
                    t_pts,
                    parsed_prems,
                    parsed_goals,
                    cpp_branches,
                    compiled,
                    500 if is_raw_tgt else 4,
                    solver_cfg,
                    timeout_seconds=0.08 if is_raw_tgt else 0.06,
                )
            except Exception:
                solved = False
            if solved:
                rev_solved += 1
                solved_rids.append(target_rid)

        if rev_solved < min_reverse_solved:
            continue
        yield_rate = rev_solved / max(rev_checked, 1)
        # Smooth denominator (0.25) prevents 0-trigger over-specialized rules from
        # getting artificial 20x score spikes over clean general rules.
        ypt = yield_rate / max(avg_trig, 0.25)
        out.append(
            (
                AuxRule(
                    rule_id=cand_rule.rule_id,
                    premises=prems,
                    aux_point=aux_pt,
                    construct=cons,
                    support=sup,
                    avg_triggers=round(avg_trig, 4),
                    reverse_solved=rev_solved,
                    reverse_checked=rev_checked,
                    yield_per_trigger=round(ypt, 4),
                ),
                frozenset(solved_rids),
            )
        )
    return out


def _init_calibrate_ray_state(raw_state):
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule

    (
        calib_diagrams,
        max_avg_triggers,
        short_max_avg_triggers,
        min_reverse_solved,
        solver_cfg,
    ) = raw_state
    precomp_calib = []
    for pf, co in calib_diagrams:
        exp_pf = expand_aux_premises(pf)
        precomp_calib.append(
            (
                exp_pf,
                co,
                build_match_options(extract_literals(Rule("calib", exp_pf, (), ()))),
                frozenset(p.split()[0] for p in exp_pf if p),
            )
        )
    compiled = DDAR.compile_custom_theorems([])
    return (
        precomp_calib,
        compiled,
        max_avg_triggers,
        short_max_avg_triggers,
        min_reverse_solved,
        solver_cfg,
    )


def _calibrate_ray_batch(chunk, state) -> list[tuple[AuxRule, frozenset[str]]]:
    (
        precomp_calib,
        compiled,
        max_avg_triggers,
        short_max_avg_triggers,
        min_reverse_solved,
        solver_cfg,
    ) = state
    return _calibrate_aux_chunk(
        chunk,
        calib_diagrams=None,
        precomp_calib=precomp_calib,
        compiled=compiled,
        max_avg_triggers=max_avg_triggers,
        short_max_avg_triggers=short_max_avg_triggers,
        min_reverse_solved=min_reverse_solved,
        solver_cfg=solver_cfg,
    )


def mine_aux_rules(
    bank_dir: Path | None,
    raw_proofs_path: Path,
    *,
    source_candidates_dir: Path | None = None,
    include_long_tier1_min_premises: int | None = None,
    min_support: int = 8,
    complex_min_support: int | None = None,
    max_candidates: int | None = None,
    max_avg_triggers: float = 0.8,
    short_max_avg_triggers: float | None = None,
    min_reverse_solved: int = 2,
    set_cover_prune: bool = False,
    run_compress: bool = True,
    workers: int = 1,
) -> list[AuxRule]:
    """Mine, selectivity-calibrate, and yield-rank Tier-2 1-pt aux rules.

    When ``bank_dir`` is None, streams directly across all 1-aux raw proofs in
    ``raw_proofs_path`` (unlocking 1-pt rules even when single-copy Tier-1 rules compressed away).
    """
    calib_problems = 300
    reverse_samples_per_rule = 25
    use_raw_directly = bank_dir is None
    pruned_ids: set[str] = set()
    pruned_rules_by_id: dict[str, tuple[list[str], list[str]]] = {}
    line_to_rids: dict[int, list[str]] = defaultdict(list)
    seen_line_rids: set[str] = set()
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
        if not pruned_ids and (bank_dir / "candidates.jsonl").exists():
            min_p = include_long_tier1_min_premises or 16
            for line in (bank_dir / "candidates.jsonl").open():
                row = json.loads(line)
                rid = row.get("rule_id")
                rtxt = row.get("rule_text") or ""
                if not rid or "=>" not in rtxt:
                    continue
                lhs, rhs = rtxt.split("=>", 1)
                prems = [p.strip() for p in lhs.split(",") if p.strip()]
                if len(prems) >= min_p:
                    concs = [c.strip() for c in rhs.split(",") if c.strip()]
                    pruned_ids.add(rid)
                    pruned_rules_by_id[rid] = (prems, concs)
        if include_long_tier1_min_premises is not None:
            final_bank = bank_dir / "rules_discovered.txt"
            if not final_bank.exists():
                final_bank = (
                    bank_dir
                    / "proof-compression"
                    / "prune-complex-rules"
                    / "rules_discovered.txt"
                )
            if final_bank.exists():
                for line in final_bank.read_text().splitlines():
                    parts = line.strip().split("|")
                    if len(parts) >= 3:
                        rid = parts[0]
                        prems = [p.strip() for p in parts[1].split(",") if p.strip()]
                        concs = [c.strip() for c in parts[2].split(",") if c.strip()]
                        if (
                            len(prems) >= include_long_tier1_min_premises
                            and rid not in pruned_ids
                        ):
                            pruned_ids.add(rid)
                            pruned_rules_by_id[rid] = (prems, concs)

        cand_dirs = [bank_dir] + (
            [source_candidates_dir] if source_candidates_dir else []
        )
        for cdir in cand_dirs:
            for fname in ("candidates.jsonl", "certified-candidates.jsonl"):
                if len(seen_line_rids) >= len(pruned_ids) and len(rid_coords) >= len(
                    pruned_ids
                ):
                    break
                fp = cdir / fname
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
                        if "line" in row:
                            seen_line_rids.add(rid)
                            if rid not in line_to_rids.get(row["line"], ()):
                                line_to_rids[int(row["line"])].append(rid)
                        if "points" in row and rid not in rid_coords:
                            pts = row["points"]
                            rid_coords[rid] = (
                                [(p["name"], float(p["x"]), float(p["y"])) for p in pts]
                                if (pts and isinstance(pts[0], dict))
                                else [(p[0], float(p[1]), float(p[2])) for p in pts]
                            )

    pattern_counts: Counter[tuple[tuple[str, ...], str, tuple[str, ...]]] = Counter()
    pattern_rids: dict[tuple[tuple[str, ...], str, tuple[str, ...]], list[str]] = (
        defaultdict(list)
    )
    calib_diagrams: list[tuple[list[str], dict[str, PointCoord]]] = []
    needed_lines = set(line_to_rids.keys())

    if use_raw_directly:
        raw_cap = min(reverse_samples_per_rule, 16)

        def _flush_raw_1pt(batch_items: list[tuple[int, str]]) -> None:
            if not batch_items:
                return
            if is_ray_enabled() and workers > 1 and len(batch_items) > 256:
                n_ch = min(workers * 2, max(1, len(batch_items) // 250))
                chunks = [batch_items[i::n_ch] for i in range(n_ch)]
                batches = ray_map_chunks(
                    _mine_patterns_with_target_chunk,
                    chunks,
                    workers=workers,
                    ordered=False,
                )
            else:
                batches = [_mine_patterns_with_target_chunk(batch_items)]
            for batch in batches:
                for idx_b, pats_b, tgt_b in batch:
                    raw_rid = f"raw_{idx_b}"
                    saved_tgt = False
                    for pat in pats_b:
                        pattern_counts[pat] += 1
                        if (
                            pattern_counts[pat] >= 2
                            and len(pattern_rids[pat]) < raw_cap
                        ):
                            pattern_rids[pat].append(raw_rid)
                            saved_tgt = True
                    if saved_tgt and raw_rid not in pruned_rules_by_id:
                        pruned_rules_by_id[raw_rid] = (tgt_b[0], tgt_b[1])
                        rid_coords[raw_rid] = tgt_b[2]

        stream_buf: list[tuple[int, str]] = []
        with raw_proofs_path.open() as fh:
            for idx, line in enumerate(fh, 1):
                if len(calib_diagrams) < calib_problems and idx <= calib_problems * 3:
                    rec = json.loads(line)
                    pf, co = _extract_problem_facts_and_coords(rec)
                    if pf and co:
                        calib_diagrams.append((pf, co))
                aux_s = line.find("<aux>")
                if aux_s != -1:
                    aux_e = line.find("</aux>", aux_s)
                    if aux_e != -1 and line.count(":", aux_s, aux_e) == 1:
                        stream_buf.append((idx, line))
                        if len(stream_buf) >= 40000:
                            _flush_raw_1pt(stream_buf)
                            stream_buf.clear()
        _flush_raw_1pt(stream_buf)
        stream_buf.clear()
    else:
        needed_raw: list[tuple[int, str]] = []
        with raw_proofs_path.open() as fh:
            for idx, line in enumerate(fh, 1):
                if (
                    idx <= calib_problems * 2
                    and len(calib_diagrams) < calib_problems
                    and idx not in needed_lines
                ):
                    rec = json.loads(line)
                    pf, co = _extract_problem_facts_and_coords(rec)
                    if pf and co:
                        calib_diagrams.append((pf, co))
                    continue
                if idx in needed_lines:
                    needed_raw.append((idx, line))

        if is_ray_enabled() and workers > 1 and len(needed_raw) > 64:
            p_chunk_size = max(
                16, min(128, len(needed_raw) // max(workers * 2, 1) or 1)
            )
            p_chunks = [
                needed_raw[i : i + p_chunk_size]
                for i in range(0, len(needed_raw), p_chunk_size)
            ]
            mined_batches = ray_map_chunks(
                _mine_patterns_chunk, p_chunks, workers=workers, ordered=False
            )
        else:
            mined_batches = [_mine_patterns_chunk(needed_raw)]

        for batch in mined_batches:
            for idx, pats in batch:
                for pat in pats:
                    pattern_counts[pat] += 1
                    for rid in line_to_rids[idx]:
                        if len(pattern_rids[pat]) < reverse_samples_per_rule:
                            pattern_rids[pat].append(rid)

    solver_cfg = dict(
        load_solver_config(),
        verdict_only=True,
        export_goal_proofs_only=True,
    )
    eff_min_sup = (
        min(min_support, complex_min_support)
        if complex_min_support is not None
        else min_support
    )
    # Pre-calibration lossless syntactic subset pre-reduction: drop 3+-premise patterns
    # whose premises are a strict superset of an existing 1..2-premise pattern with identical construct.
    short_by_cons: dict[tuple[str, tuple[str, ...]], list[frozenset[str]]] = (
        defaultdict(list)
    )
    for pat, sup in pattern_counts.items():
        if sup >= min_support and len(pat[0]) <= 2:
            short_by_cons[(pat[1], pat[2])].append(frozenset(pat[0]))
    if short_by_cons:
        for pat in list(pattern_counts):
            if len(pat[0]) >= 3:
                shorter = short_by_cons.get((pat[1], pat[2]))
                if shorter:
                    p_set = frozenset(pat[0])
                    if any(sp < p_set for sp in shorter):
                        del pattern_counts[pat]

    if max_candidates is None:
        # Never truncate general 1..2-premise patterns; bound long 3+-premise tail (99%+ pruned by set-cover).
        short_pats = [
            (pat, sup)
            for pat, sup in pattern_counts.most_common()
            if sup >= min_support and len(pat[0]) <= 2
        ]
        long_pats = [
            (pat, sup)
            for pat, sup in pattern_counts.most_common()
            if len(pat[0]) >= 3
            and sup
            >= (complex_min_support if complex_min_support is not None else min_support)
        ][:5000]
        selected_pats = short_pats + long_pats
    else:
        # Reserve 85% of max_candidates for short (1..2-premise) general rules when capped.
        short_quota = int(max_candidates * 0.85)
        short_pats = [
            (pat, sup)
            for pat, sup in pattern_counts.most_common()
            if sup >= min_support and len(pat[0]) <= 2
        ][:short_quota]
        selected_pats = list(short_pats)
        seen_sel = {pat for pat, _ in selected_pats}
        for pat, sup in pattern_counts.most_common():
            if len(selected_pats) >= max_candidates:
                break
            if sup < eff_min_sup:
                break
            if pat in seen_sel:
                continue
            req_sup = (
                complex_min_support
                if (complex_min_support is not None and len(pat[0]) >= 3)
                else min_support
            )
            if sup < req_sup:
                continue
            seen_sel.add(pat)
            selected_pats.append((pat, sup))

    calib_items = []
    for (prems, aux_pt, cons), sup in selected_pats:
        rev_targets = [
            (
                target_rid,
                pruned_rules_by_id[target_rid][0],
                pruned_rules_by_id[target_rid][1],
                rid_coords[target_rid],
            )
            for target_rid in pattern_rids[(prems, aux_pt, cons)]
            if target_rid in pruned_rules_by_id and target_rid in rid_coords
        ]
        calib_items.append((prems, aux_pt, cons, sup, rev_targets))

    calibrated_pairs: list[tuple[AuxRule, frozenset[str]]] = []
    if is_ray_enabled() and workers > 1 and len(calib_items) > 8:
        # One candidate per worker when len(calib_items) <= workers so all 159 CPUs stay busy.
        n_chunks = min(workers, len(calib_items))
        chunks = [calib_items[i::n_chunks] for i in range(n_chunks)]
        cal_state = (
            calib_diagrams,
            max_avg_triggers,
            short_max_avg_triggers,
            min_reverse_solved,
            solver_cfg,
        )
        for res in ray_map_chunks(
            _calibrate_ray_batch,
            chunks,
            workers=workers,
            state=cal_state,
            state_init=_init_calibrate_ray_state,
            pass_state=True,
            ordered=False,
        ):
            calibrated_pairs.extend(res)
    else:
        calibrated_pairs.extend(
            _calibrate_aux_chunk(
                calib_items,
                calib_diagrams=calib_diagrams,
                max_avg_triggers=max_avg_triggers,
                short_max_avg_triggers=short_max_avg_triggers,
                min_reverse_solved=min_reverse_solved,
                solver_cfg=solver_cfg,
            )
        )

    # 3-pass strictly lossless compression: syntactic+DDAR-entailed subsumption,
    # cost-aware 1-prem & 2-prem parent lifting, and witness-backed geometric-point dedup.
    if run_compress and len(calibrated_pairs) > 1:
        rids_by_id = {r.rule_id: s for r, s in calibrated_pairs}
        witness_diags_by_id: dict[
            str, list[tuple[list[str], dict[str, PointCoord]]]
        ] = {}
        for r, s_rids in calibrated_pairs:
            wlist = []
            for target_rid in s_rids:
                if target_rid in pruned_rules_by_id and target_rid in rid_coords:
                    w_prems = pruned_rules_by_id[target_rid][0]
                    w_co = {n: (x, y) for n, x, y in rid_coords[target_rid]}
                    wlist.append((w_prems, w_co))
                    if len(wlist) >= 3:
                        break
            if wlist:
                witness_diags_by_id[r.rule_id] = wlist
        compressed_rules = compress_aux_rules(
            [r for r, _ in calibrated_pairs],
            calib_diagrams=calib_diagrams,
            witness_diags_by_id=witness_diags_by_id,
            rids_by_id=rids_by_id,
        )
        calibrated_pairs = [
            (r, rids_by_id.get(r.rule_id, frozenset())) for r in compressed_rules
        ]

    # Submodular lazy-greedy (CELF) set-cover ordering: exact same result as O(N^2) greedy
    # in O(N log N) time since marginal coverage is monotonically non-increasing.
    import heapq

    covered: set[str] = set()
    ordered: list[AuxRule] = []
    heap: list[tuple[float, int]] = []
    for idx, (r, s_rids) in enumerate(calibrated_pairs):
        yr = r.reverse_solved / max(r.reverse_checked, 1)
        init_score = (r.support * yr) / (r.avg_triggers + 0.12)
        heapq.heappush(heap, (-init_score, idx))

    while heap:
        _, idx = heapq.heappop(heap)
        r, s_rids = calibrated_pairs[idx]
        new_cov = len(s_rids - covered) if s_rids else 0
        if new_cov == 0 and set_cover_prune and len(r.premises) >= 3 and s_rids:
            continue
        yr = r.reverse_solved / max(r.reverse_checked, 1)
        novelty = (1.0 + new_cov) / (1.0 + len(s_rids))
        cur_score = (r.support * yr * novelty) / (r.avg_triggers + 0.12)
        if not heap or cur_score >= -heap[0][0] - 1e-12:
            if s_rids:
                covered |= s_rids
            ordered.append(r)
        else:
            heapq.heappush(heap, (-cur_score, idx))
    return ordered


def mine_tier2_aux_bank(
    raw_proofs_path: Path,
    *,
    bank_dir: Path | None = None,
    tier1_rules_path: Path | None = None,
    core_max_premises: int = 5,
    output_path: Path | None = None,
    workers: int = 1,
) -> tuple[list[AuxRule], dict]:
    """Unified zero-prior Tier-2 pipeline: 1-pt + sparse-family top-up + k-pt + lossless compression.

    Requires only ``raw_proofs_path`` (and optionally ``bank_dir`` / ``tier1_rules_path``).
    """
    from time import monotonic

    from ..compression.model import read_bank
    from .compression import (
        compress_aux_rules_lossless,
        top_up_sparse_aux_families,
    )
    from .multi_point_miner import mine_multi_point_aux_rules

    raw_proofs_path = Path(raw_proofs_path)
    t_s = monotonic()
    # 1. Single-pass direct-stream 1-pt mining (skip redundant inner compress; lossless compress runs in step 4)
    direct_1pt = mine_aux_rules(
        None,
        raw_proofs_path,
        min_support=4,
        max_candidates=22000,
        max_avg_triggers=0.8,
        short_max_avg_triggers=0.75,
        min_reverse_solved=2,
        set_cover_prune=True,
        run_compress=False,
        workers=workers,
    )
    print(
        f"[tier2_mine] direct_1pt={len(direct_1pt)} ({monotonic() - t_s:.1f}s)",
        flush=True,
    )
    # 2. Only run bank-linked 1-pt + sparse top-up when prune-complex-rules/edits.jsonl exists
    pruned_edits = (
        Path(bank_dir) / "proof-compression" / "prune-complex-rules" / "edits.jsonl"
        if bank_dir is not None
        else None
    )
    if pruned_edits is not None and pruned_edits.exists():
        t_b = monotonic()
        bank_1pt = mine_aux_rules(
            Path(bank_dir),
            raw_proofs_path,
            include_long_tier1_min_premises=15,
            min_support=4,
            max_candidates=22000,
            max_avg_triggers=0.8,
            short_max_avg_triggers=0.75,
            min_reverse_solved=2,
            set_cover_prune=True,
            workers=workers,
        )
        direct_short = [
            r for r in direct_1pt if len(r.premises) <= 2 and r.avg_triggers <= 0.55
        ]
        direct_1pt_strict, _, _ = compress_aux_rules_lossless(
            direct_short,
            raw_proofs_path=raw_proofs_path,
            core_tier1_rules=None,
            workers=workers,
        )
        one_pt_rules = top_up_sparse_aux_families(bank_1pt, direct_1pt_strict)
        print(
            f"[tier2_mine] bank_1pt={len(bank_1pt)}, merged_1pt={len(one_pt_rules)} ({monotonic() - t_b:.1f}s)",
            flush=True,
        )
    else:
        one_pt_rules = direct_1pt

    # 3. Direct-stream k=2..4 multi-point mining
    t_k = monotonic()
    kpt_rules = mine_multi_point_aux_rules(
        None,
        raw_proofs_path,
        min_aux_points=2,
        max_aux_points=4,
        min_support=3,
        max_candidates=8000,
        max_avg_triggers=0.35,
        min_reverse_solved=1,
        set_cover_prune=True,
        workers=workers,
    )
    print(f"[tier2_mine] kpt={len(kpt_rules)} ({monotonic() - t_k:.1f}s)", flush=True)

    # 4. Joint lossless compression (with optional Tier-1 Core obsolescence)
    core_rules = None
    if tier1_rules_path is not None:
        t1_path = Path(tier1_rules_path)
        if t1_path.is_dir():
            t1_path = t1_path / "rules_discovered.txt"
        t1_bank = read_bank(t1_path)
        core_rules = [
            r for r in t1_bank.values() if len(r.premises) <= core_max_premises
        ]
    _, joint_rules, stats = compress_aux_rules_lossless(
        one_pt_rules + kpt_rules,
        raw_proofs_path=raw_proofs_path,
        core_tier1_rules=core_rules,
        workers=workers,
    )
    stats["one_pt_final"] = sum(1 for r in joint_rules if not r.extra_aux)
    stats["kpt_final"] = sum(1 for r in joint_rules if r.extra_aux)
    stats["total_final"] = len(joint_rules)
    if output_path is not None:
        save_aux_rules(joint_rules, Path(output_path))
    return joint_rules, stats
