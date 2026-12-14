"""Recheck premise deletions and proofs using only the built-in DDAR rules."""

import json
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from functools import partial
from itertools import combinations, islice
from time import monotonic

from ...process_workers import Workers, configure_runtime
from ..rules import canonical, is_point, parse_predicate
from ..runtime import check_runtime, check_statements
from .algebra import LINEAR_CONCLUSIONS, check_linear_conclusion
from .guard_minimization import (
    MINIMIZABLE_GUARDS as MINIMIZABLE_GUARDS,
    guard_cost as guard_cost,
    reprove_minimal_guards as reprove_minimal_guards,
    select_guard_anchor as select_guard_anchor,
)
from .certificate import (
    certify_algebraic_rule_status,
    certify_algebraic_shortening,
    certify_algebraic_shortening_status,
    is_valid_shortening,
    shortening_obligation,
)
from .guards import trim_guards
from .model import COMPRESSION_PRELOAD, is_point_rule, write_bank
from .numerical_filter import (
    RuleCounterexampleFilter,
    essential_premises,
    has_counterexample,
)
from .parallel import dispatch_chunks, search_before_deadline
from ..ray_backend import is_ray_enabled, ray_map_chunks

_DEFAULT_CERTIFY_SHORTENING = certify_algebraic_shortening
_DEFAULT_CERTIFY_SHORTENING_STATUS = certify_algebraic_shortening_status
_DEFAULT_ESSENTIAL_PREMISES = essential_premises
_DEFAULT_HAS_COUNTEREXAMPLE = has_counterexample


def _reprove_length_budget(
    n_in, attempts, attempt_seconds, max_consecutive_timeouts, adaptive_budget
):
    if not adaptive_budget:
        return attempt_seconds, attempts, max_consecutive_timeouts, 1, None
    if n_in <= 8:
        cap, secs, mct, max_passes = 10, 0.20, 2, 2
    elif n_in <= 12:
        cap, secs, mct, max_passes = 8, 0.12, 2, 2
    elif n_in <= 16:
        cap, secs, mct, max_passes = 6, 0.11, 2, 1
    else:
        cap, secs, mct, max_passes = 6, 0.10, 2, 1
    if attempt_seconds is not None:
        secs = min(secs, attempt_seconds)
    capped_attempts = min(attempts, cap) if attempts is not None else cap
    return secs, capped_attempts, mct, 1, max_passes


def _project_premises(base, dropped):
    retained = tuple(fact for fact in base.premises if fact not in dropped)
    bound = {
        point
        for fact in retained
        for point in parse_predicate(fact)[1]
        if is_point(point)
    }
    return base._replace(
        premises=retained,
        guards=tuple(
            guard
            for guard in base.guards
            if bound.issuperset(pt for pt in parse_predicate(guard)[1] if is_point(pt))
        ),
    )


def _rank_drop_premises(rule, essential):
    conc_points = {
        pt
        for fact in rule.conclusions
        for pt in parse_predicate(fact)[1]
        if is_point(pt)
    }
    point_degrees = Counter(
        pt
        for fact in rule.premises
        for pt in set(parse_predicate(fact)[1])
        if is_point(pt)
    )

    def _drop_priority(fact):
        kind, args = parse_predicate(fact)
        pts = {pt for pt in args if is_point(pt)}
        ext = pts - conc_points
        min_ext_deg = min((point_degrees[p] for p in ext), default=999)
        return (
            kind not in {"eqangle", "eqratio"},
            min_ext_deg,
            -len(ext),
            -len(pts),
        )

    return sorted(
        (fact for fact in rule.premises if fact not in essential),
        key=_drop_priority,
    )


def _verify_runtime_steps(steps, points):
    pts_list = [{"name": name, "x": x, "y": y} for name, x, y in points]
    for idx in range(len(steps) - 1, -1, -1):
        cand = steps[idx]
        runtime_row = {
            "points": pts_list,
            "guards": ", ".join(cand.guards),
            "rule_text": (
                ", ".join(cand.premises) + " => " + ", ".join(cand.conclusions)
            ),
        }
        if (
            all(
                check_statements(
                    runtime_row, (*cand.premises, *cand.guards, *cand.conclusions)
                )
            )
            and check_runtime(runtime_row)["passed"]
        ):
            return steps[: idx + 1]
    return []


def _reprove_length(
    rule,
    points,
    attempts,
    timeout,
    *,
    attempt_seconds=0.10,
    max_consecutive_timeouts=2,
    adaptive_budget=False,
):
    """Try dropping groups of premises, retaining only independently re-proved rules."""
    (
        attempt_seconds,
        attempts,
        max_consecutive_timeouts,
        greedy_nl,
        max_greedy_passes,
    ) = _reprove_length_budget(
        len(rule.premises),
        attempts,
        attempt_seconds,
        max_consecutive_timeouts,
        adaptive_budget,
    )
    use_status = certify_algebraic_shortening is _DEFAULT_CERTIFY_SHORTENING
    fast_certify = (
        use_status
        and certify_algebraic_shortening_status is _DEFAULT_CERTIFY_SHORTENING_STATUS
        and bool(points)
    )
    if fast_certify and not rule.conclusions:
        return None, False
    current = rule
    steps = []
    checked = 0
    consecutive_timeouts = 0
    use_cached_filter = (
        essential_premises is _DEFAULT_ESSENTIAL_PREMISES
        and has_counterexample is _DEFAULT_HAS_COUNTEREXAMPLE
    )
    cx_filter = RuleCounterexampleFilter(rule, points) if use_cached_filter else None
    essential = (
        cx_filter.essential_premises()
        if cx_filter is not None
        else essential_premises(current, points)
    )

    def _has_cx(base, proposal, *, nonlinear_directions=0):
        if cx_filter is not None:
            return cx_filter.has_counterexample(
                proposal, nonlinear_directions=nonlinear_directions
            )
        return has_counterexample(base, proposal, points)

    def try_drop(facts):
        nonlocal current, checked, consecutive_timeouts
        if (
            not facts
            or (attempts is not None and checked >= attempts)
            or (
                max_consecutive_timeouts is not None
                and consecutive_timeouts >= max_consecutive_timeouts
            )
        ):
            return
        proposal = _project_premises(current, set(facts))
        replacement = None
        timed_out = False
        if is_valid_shortening(current, proposal) and not _has_cx(
            current, proposal, nonlinear_directions=1
        ):
            checked += 1
            if adaptive_budget and len(facts) > 1 and len(proposal.premises) <= 10:
                probe_seconds = attempt_seconds * 0.65
            else:
                probe_seconds = attempt_seconds * (0.40 if len(facts) > 1 else 0.55)
            if fast_certify:
                replacement, timed_out = certify_algebraic_shortening_status(
                    current,
                    proposal,
                    points,
                    seconds=probe_seconds,
                    skip_runtime_check=True,
                )
            elif use_status:
                replacement, timed_out = certify_algebraic_shortening_status(
                    current, proposal, points, seconds=probe_seconds
                )
            else:
                replacement = certify_algebraic_shortening(
                    current, proposal, points, seconds=probe_seconds
                )
        if replacement is not None:
            consecutive_timeouts = 0
            current = replacement
            steps.append(replacement)
            return
        if timed_out:
            consecutive_timeouts += 1
        if len(facts) > 1 and (
            max_consecutive_timeouts is None
            or consecutive_timeouts < max_consecutive_timeouts
        ):
            middle = len(facts) // 2
            try_drop(facts[:middle])
            try_drop(facts[middle:])

    def search():
        ranked = _rank_drop_premises(rule, essential)
        if len(ranked) > 1 and points:
            drop_all = _project_premises(current, set(ranked))
            if not is_valid_shortening(current, drop_all) or _has_cx(
                current, drop_all, nonlinear_directions=1
            ):
                untried = list(ranked)
                greedy_passes = 0
                while (
                    untried
                    and (max_greedy_passes is None or greedy_passes < max_greedy_passes)
                    and (attempts is None or checked < attempts)
                    and (
                        max_consecutive_timeouts is None
                        or consecutive_timeouts < max_consecutive_timeouts
                    )
                ):
                    greedy_passes += 1
                    tentative = current
                    batch = []
                    for fact in untried:
                        prop = _project_premises(tentative, {fact})
                        if is_valid_shortening(current, prop) and not _has_cx(
                            current, prop, nonlinear_directions=greedy_nl
                        ):
                            tentative = prop
                            batch.append(fact)
                    if not batch:
                        break
                    batch_set = set(batch)
                    try_drop(batch)
                    untried = [
                        f
                        for f in untried
                        if f in current.premises and f not in batch_set
                    ]
                    if len(current.premises) == len(tentative.premises):
                        break
                return
        try_drop(ranked)

    _, expired = search_before_deadline(search, timeout)
    if fast_certify and steps:
        steps = _verify_runtime_steps(steps, points)
    return steps or None, expired


def _has_eligible_external_point(rule) -> bool:
    if not is_point_rule(rule):
        return False
    heads = {
        p for head in rule.conclusions for p in parse_predicate(head)[1] if is_point(p)
    }
    degrees = Counter(
        point
        for fact in rule.premises
        for point in frozenset(parse_predicate(fact)[1])
        if is_point(point)
    )
    return any(deg <= 4 for point, deg in degrees.items() if point not in heads)


def _reprove_external_points(rule, coordinates, *, attempt_seconds=0.15):
    """Try eliminating auxiliary points together with their binding conditions."""
    if not is_point_rule(rule):
        return None

    def points(fact):
        return frozenset(pt for pt in parse_predicate(fact)[1] if is_point(pt))

    body = {fact: points(fact) for fact in rule.premises}
    guards = {fact: points(fact) for fact in rule.guards}
    heads = frozenset().union(*map(points, rule.conclusions))
    use_cached_filter = has_counterexample is _DEFAULT_HAS_COUNTEREXAMPLE and bool(
        coordinates
    )
    cx_filter = (
        RuleCounterexampleFilter(rule, coordinates) if use_cached_filter else None
    )
    steps = []
    attempted = set()
    while True:
        degrees = Counter(point for fact in rule.premises for point in body[fact])
        candidates = sorted(
            (
                point
                for point in degrees.keys() - heads - attempted
                if degrees[point] <= 4
            ),
            key=lambda point: (degrees[point], point),
        )
        for point in candidates:
            attempted.add(point)
            retained = tuple(fact for fact in rule.premises if point not in body[fact])
            bound = frozenset().union(*(body[fact] for fact in retained))
            proposal = rule._replace(
                premises=retained,
                guards=tuple(fact for fact in rule.guards if guards[fact] <= bound),
            )
            if not is_valid_shortening(rule, proposal):
                continue
            refuted = (
                cx_filter.has_counterexample(proposal)
                if cx_filter is not None
                else has_counterexample(rule, proposal, coordinates)
            )
            if refuted:
                continue
            replacement = certify_algebraic_shortening(
                rule, proposal, coordinates, seconds=attempt_seconds
            )
            if replacement is not None:
                rule = replacement
                steps.append(rule)
                if use_cached_filter:
                    cx_filter = RuleCounterexampleFilter(rule, coordinates)
                # Removing one point can make an adjacent point eligible.
                break
        else:
            return steps or None


def _external_point_groups(rule):
    """Prefer adjacent auxiliary points whose combined deletion removes facts."""
    heads = {
        point
        for head in rule.conclusions
        for point in parse_predicate(head)[1]
        if is_point(point)
    }
    incident = defaultdict(set)
    neighbors = defaultdict(set)
    for i, fact in enumerate(rule.premises):
        external = {pt for pt in parse_predicate(fact)[1] if is_point(pt)} - heads
        for point in external:
            incident[point].add(i)
        for a, b in combinations(sorted(external), 2):
            neighbors[a].add(b)
            neighbors[b].add(a)

    groups = {frozenset((a, b)) for a, nodes in neighbors.items() for b in nodes}
    pending = set(neighbors)
    while pending:
        component = set()
        queue = [pending.pop()]
        while queue:
            point = queue.pop()
            component.add(point)
            new = neighbors[point] & pending
            pending.difference_update(new)
            queue.extend(new)
        if len(component) > 2:
            groups.add(frozenset(component))
    candidates = [
        (group, len(set().union(*(incident[point] for point in group))))
        for group in groups
    ]
    return sorted(
        candidates, key=lambda entry: (entry[1], -len(entry[0]), sorted(entry[0]))
    )


def _reprove_external_groups(rule, coordinates, attempts, *, attempt_seconds=0.5):
    if not is_point_rule(rule):
        return None
    current = rule
    chain = []
    use_cached_filter = has_counterexample is _DEFAULT_HAS_COUNTEREXAMPLE and bool(
        coordinates
    )
    cx_filter = (
        RuleCounterexampleFilter(current, coordinates) if use_cached_filter else None
    )
    for group, _ in _external_point_groups(rule)[:attempts]:
        retained = tuple(
            premise
            for premise in current.premises
            if group.isdisjoint(
                pt for pt in parse_predicate(premise)[1] if is_point(pt)
            )
        )
        bound = {
            point
            for premise in retained
            for point in parse_predicate(premise)[1]
            if is_point(point)
        }
        proposal = current._replace(
            premises=retained,
            guards=tuple(
                guard
                for guard in current.guards
                if bound.issuperset(
                    pt for pt in parse_predicate(guard)[1] if is_point(pt)
                )
            ),
        )
        if not is_valid_shortening(current, proposal):
            continue
        refuted = (
            cx_filter.has_counterexample(proposal)
            if cx_filter is not None
            else has_counterexample(current, proposal, coordinates)
        )
        if refuted:
            continue
        replacement = certify_algebraic_shortening(
            current, proposal, coordinates, seconds=attempt_seconds
        )
        if replacement is not None:
            current = replacement
            chain.append(replacement)
            if use_cached_filter:
                cx_filter = RuleCounterexampleFilter(current, coordinates)
    return chain or None


def _ddar_local_projection_candidates(
    q: str,
    plist: list[str],
    guards: tuple[str, ...],
    coordinates: list[tuple[str, float, float]],
    *,
    enable_rconst: bool = True,
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Derive q-free local built-in consequences purely from local witness geometry (zero priors)."""
    ndg_guards = [g for g in guards if parse_predicate(g)[0] != "diff"]
    q_ndg = [g for g in ndg_guards if q in parse_predicate(g)[1]]
    if any(parse_predicate(g)[0] not in {"ncoll", "npara", "nperp"} for g in q_ndg):
        return []

    coord_map = {n: (x, y) for n, x, y in coordinates}
    local_pts = {pt for f in plist for pt in parse_predicate(f)[1] if is_point(pt)}
    if not (local_pts <= coord_map.keys()) or q not in local_pts:
        return []
    q_free_pts = sorted(local_pts - {q})
    if len(q_free_pts) > 8:
        return []

    def _d2(a: str, b: str) -> float:
        ax, ay = coord_map[a]
        bx, by = coord_map[b]
        return (ax - bx) ** 2 + (ay - by) ** 2

    def _cross(a: str, b: str, c: str) -> float:
        ax, ay = coord_map[a]
        bx, by = coord_map[b]
        cx, cy = coord_map[c]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _is_coll(a: str, b: str, c: str) -> bool:
        scale = max(_d2(a, b), _d2(b, c), _d2(a, c), 1.0)
        return abs(_cross(a, b, c)) <= 1e-7 * scale

    rewritten_q_guards: list[str] = []
    if q_ndg:
        collinear_lines = [
            (u, v)
            for i, u in enumerate(q_free_pts)
            for v in q_free_pts[i + 1 :]
            if _is_coll(u, v, q)
        ]
        if not collinear_lines:
            return []
        for g in q_ndg:
            gk, ga = parse_predicate(g)
            rewritten = None
            for u, v in collinear_lines:
                if gk == "ncoll" and len(ga) == 3 and q in ga:
                    rem = [pt for pt in ga if pt != q]
                    if len(rem) == 2 and any(pt in (u, v) for pt in rem):
                        other_w = next((pt for pt in rem if pt not in (u, v)), None)
                        if other_w is not None:
                            rewritten = f"ncoll {other_w} {u} {v}"
                            break
                elif gk in ("npara", "nperp") and len(ga) == 4:
                    segs = ((ga[0], ga[1]), (ga[2], ga[3]))
                    q_segs = [seg for seg in segs if q in seg]
                    if len(q_segs) == 1:
                        other_in = q_segs[0][1] if q_segs[0][0] == q else q_segs[0][0]
                        if other_in in (u, v):
                            other_seg = segs[1] if q in segs[0] else segs[0]
                            rewritten = f"{gk} {other_seg[0]} {other_seg[1]} {u} {v}"
                            break
            if rewritten is None:
                return []
            rewritten_q_guards.append(rewritten)

    derived: dict[str, str] = {}
    segs = [
        (q_free_pts[i], q_free_pts[j])
        for i in range(len(q_free_pts))
        for j in range(i + 1, len(q_free_pts))
    ]
    for i, a in enumerate(q_free_pts):
        for j in range(i + 1, len(q_free_pts)):
            b = q_free_pts[j]
            for k in range(j + 1, len(q_free_pts)):
                c = q_free_pts[k]
                if _is_coll(a, b, c):
                    derived.setdefault(
                        canonical(f"coll {a} {b} {c}"), f"coll {a} {b} {c}"
                    )
                    for m, u, v in ((a, b, c), (b, a, c), (c, a, b)):
                        mx, my = coord_map[m]
                        ux, uy = coord_map[u]
                        vx, vy = coord_map[v]
                        if (2 * mx - ux - vx) ** 2 + (
                            2 * my - uy - vy
                        ) ** 2 <= 1e-12 * max(_d2(u, v), 1.0):
                            s = f"midp {m} {u} {v}"
                            derived.setdefault(canonical(s), s)

    for i, (a, b) in enumerate(segs):
        ax, ay = coord_map[a]
        bx, by = coord_map[b]
        ux, uy = bx - ax, by - ay
        lu2 = ux * ux + uy * uy
        for j in range(i + 1, len(segs)):
            c, d = segs[j]
            cx, cy = coord_map[c]
            dx, dy = coord_map[d]
            vx, vy = dx - cx, dy - cy
            lv2 = vx * vx + vy * vy
            scale = max(lu2 * lv2, 1e-12)
            if (ux * vy - uy * vx) ** 2 <= 1e-12 * scale:
                s = f"para {a} {b} {c} {d}"
                derived.setdefault(canonical(s), s)
            if (ux * vx + uy * vy) ** 2 <= 1e-12 * scale:
                s = f"perp {a} {b} {c} {d}"
                derived.setdefault(canonical(s), s)
            if abs(lu2 - lv2) <= 1e-7 * max(lu2, lv2, 1.0):
                s = f"cong {a} {b} {c} {d}"
                derived.setdefault(canonical(s), s)
            if enable_rconst:
                if abs(lu2 - 4.0 * lv2) <= 1e-7 * max(lu2, 1.0):
                    s = f"rconst {a} {b} {c} {d} 2/1"
                    derived.setdefault(canonical(s), s)
                elif abs(lv2 - 4.0 * lu2) <= 1e-7 * max(lv2, 1.0):
                    s = f"rconst {c} {d} {a} {b} 2/1"
                    derived.setdefault(canonical(s), s)

    for a, b, c, d in combinations(q_free_pts, 4):
        for o in (a, b, c, d):
            others = [pt for pt in (a, b, c, d) if pt != o]
            d0 = _d2(o, others[0])
            if abs(d0 - _d2(o, others[1])) <= 1e-7 * max(d0, 1.0) and abs(
                d0 - _d2(o, others[2])
            ) <= 1e-7 * max(d0, 1.0):
                s = f"circle {o} {others[0]} {others[1]} {others[2]}"
                derived.setdefault(canonical(s), s)
        u = (coord_map[b][0] - coord_map[a][0], coord_map[b][1] - coord_map[a][1])
        v = (coord_map[c][0] - coord_map[a][0], coord_map[c][1] - coord_map[a][1])
        w = (coord_map[d][0] - coord_map[a][0], coord_map[d][1] - coord_map[a][1])
        du = u[0] ** 2 + u[1] ** 2
        dv = v[0] ** 2 + v[1] ** 2
        dw = w[0] ** 2 + w[1] ** 2
        det = (
            du * (v[0] * w[1] - v[1] * w[0])
            - dv * (u[0] * w[1] - u[1] * w[0])
            + dw * (u[0] * v[1] - u[1] * v[0])
        )
        if abs(det) <= 1e-7 * max(du * dv, dv * dw, du * dw, 1.0):
            s = f"cyclic {a} {b} {c} {d}"
            derived.setdefault(canonical(s), s)

    # Pure structural sort by arity (zero human predicate preference).
    singles = sorted(
        derived.values(),
        key=lambda f: (len(parse_predicate(f)[1]), f),
    )
    out: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    if not q_ndg:
        out.append(((), ()))
    for f in singles[:12]:
        out.append(((f,), tuple(rewritten_q_guards)))
    if len(plist) >= 2 and len(singles) >= 2:
        for i in range(min(4, len(singles))):
            for j in range(i + 1, min(4, len(singles))):
                out.append(((singles[i], singles[j]), tuple(rewritten_q_guards)))
    return out


def _has_builtin_bridge_candidate(rule) -> bool:
    if not is_point_rule(rule):
        return False
    heads = {
        pt
        for head in rule.conclusions
        for pt in parse_predicate(head)[1]
        if is_point(pt)
    }
    deg = Counter(
        pt
        for fact in rule.premises
        for pt in {a for a in parse_predicate(fact)[1] if is_point(a)}
    )
    return any(cnt in (1, 2, 3) and pt not in heads for pt, cnt in deg.items())


def _reprove_ddar_point_projection(
    rule,
    coordinates,
    *,
    attempt_seconds=0.35,
    enable_rconst=True,
):
    """Iteratively project out external points (deg 1..3) via 0-prior C++ DDAR closure."""
    if not is_point_rule(rule) or not coordinates:
        return None
    current = rule
    chain = []
    attempted_sigs: set[tuple[str, tuple[str, ...]]] = set()
    use_cached_filter = has_counterexample is _DEFAULT_HAS_COUNTEREXAMPLE
    cx_filter = (
        RuleCounterexampleFilter(current, coordinates) if use_cached_filter else None
    )
    while True:
        heads = {
            pt
            for head in current.conclusions
            for pt in parse_predicate(head)[1]
            if is_point(pt)
        }
        pt_prems = defaultdict(list)
        for fact in current.premises:
            for pt in {a for a in parse_predicate(fact)[1] if is_point(a)}:
                pt_prems[pt].append(fact)

        progress = False
        for q in sorted(pt_prems, key=lambda pt: (len(pt_prems[pt]), pt)):
            if q in heads or len(pt_prems[q]) not in (1, 2, 3):
                continue
            plist = pt_prems[q]
            sig = (q, tuple(sorted(plist)))
            if sig in attempted_sigs:
                continue
            attempted_sigs.add(sig)
            cands = _ddar_local_projection_candidates(
                q, plist, current.guards, coordinates, enable_rconst=enable_rconst
            )
            if not cands:
                continue
            cur_pts = {
                pt
                for fact in current.premises
                for pt in parse_predicate(fact)[1]
                if is_point(pt)
            }
            for new_preds, extra_guards in cands:
                retained = [fact for fact in current.premises if fact not in plist]
                existing_canon = {canonical(fact) for fact in retained}
                for np in new_preds:
                    cn = canonical(np)
                    if cn not in existing_canon:
                        retained.append(np)
                        existing_canon.add(cn)
                bound = {
                    pt
                    for fact in retained
                    for pt in parse_predicate(fact)[1]
                    if is_point(pt)
                }
                if len(bound) >= len(cur_pts) and len(retained) >= len(
                    current.premises
                ):
                    continue
                kept_guards = [
                    guard
                    for guard in current.guards
                    if bound.issuperset(
                        pt for pt in parse_predicate(guard)[1] if is_point(pt)
                    )
                ]
                for eg in extra_guards:
                    if bound.issuperset(
                        pt for pt in parse_predicate(eg)[1] if is_point(pt)
                    ):
                        kept_guards.append(eg)
                proposal = trim_guards(
                    current._replace(
                        premises=tuple(retained),
                        guards=tuple(dict.fromkeys(kept_guards)),
                    ),
                    True,
                )
                if not is_point_rule(proposal):
                    continue
                refuted = (
                    cx_filter.has_counterexample(proposal)
                    if cx_filter is not None
                    else has_counterexample(current, proposal, coordinates)
                )
                if refuted:
                    continue
                if (
                    certify_algebraic_rule_status(
                        proposal,
                        coordinates,
                        seconds=attempt_seconds,
                        skip_runtime_check=False,
                    )
                    != "certified"
                ):
                    continue
                current = proposal
                chain.append(proposal)
                if use_cached_filter:
                    cx_filter = RuleCounterexampleFilter(current, coordinates)
                progress = True
                break
            if progress:
                break
        if not progress:
            return chain or None


def _recheck(
    task,
    *,
    timeout=None,
    attempt_seconds=0.8,
    adaptive_budget=False,
    weaken_ncoll=False,
    drop_redundant_orientation=False,
):
    rule, points, _proposal, mode, attempts = task
    if mode == "reprove-length":
        return _reprove_length(
            rule,
            points,
            attempts,
            timeout,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
        )
    if mode == "reprove-external-points":
        return _reprove_external_points(rule, points, attempt_seconds=attempt_seconds)
    if mode == "reprove-external-groups":
        return _reprove_external_groups(
            rule, points, attempts, attempt_seconds=attempt_seconds
        )
    if mode == "reprove-builtin-bridges":
        return _reprove_ddar_point_projection(
            rule,
            points,
            attempt_seconds=attempt_seconds,
            enable_rconst=not drop_redundant_orientation,
        )
    if mode == "reprove-minimal-guards":
        return reprove_minimal_guards(
            rule,
            points,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
            weaken_ncoll=weaken_ncoll,
            drop_redundant_orientation=drop_redundant_orientation,
        )

    priority = []
    for fact in rule.premises:
        kind, args = parse_predicate(fact)
        if kind in LINEAR_CONCLUSIONS:
            priority.append((fact, len(set(args))))
    priority.sort(key=lambda entry: -entry[1])
    chain = []
    for premise, _ in priority[:attempts]:
        shorter = rule._replace(
            premises=tuple(fact for fact in rule.premises if fact != premise)
        )
        obligation = shortening_obligation(rule, shorter)
        if obligation is not None and check_linear_conclusion(obligation):
            chain.append(shorter)
            rule = shorter
    return chain or None


def read_coordinates(path, needed):
    """Read only the needed rule coordinates from a JSONL file."""
    coordinates = {}
    if needed:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                name = row["rule_id"]
                if name in needed:
                    coordinates[name] = [
                        (p["name"], p["x"], p["y"]) for p in row["points"]
                    ]
                    needed.remove(name)
                    if not needed:
                        break
    return coordinates


_EQUIVALENT_MIN_PARALLEL = 256


def _equivalent_length_chunk(chunk_and_attempts):
    rules_chunk, attempts = chunk_and_attempts
    return [
        (rule.name, _recheck((rule, None, None, "equivalent-length", attempts)))
        for rule in rules_chunk
    ]


def _select_reduction_targets(
    bank,
    mode,
    budget,
    drop_redundant_orientation,
    max_target_premises=None,
    min_target_premises=None,
):
    ordered = sorted(
        bank.values(),
        key=(
            (lambda rule: (-len(rule.guards), rule.name))
            if mode == "reprove-minimal-guards"
            else (lambda rule: (-len(rule.premises), rule.name))
        ),
    )
    eligible = iter(ordered)
    if max_target_premises is not None and mode == "reprove-length":
        eligible = (
            rule for rule in eligible if len(rule.premises) <= max_target_premises
        )
    if min_target_premises is not None and mode == "reprove-length":
        eligible = (
            rule for rule in eligible if len(rule.premises) >= min_target_premises
        )
    if mode == "reprove-external-groups":
        eligible = (rule for rule in eligible if _external_point_groups(rule))
    elif mode == "reprove-external-points":
        eligible = (rule for rule in eligible if _has_eligible_external_point(rule))
    elif mode == "reprove-builtin-bridges":
        eligible = (rule for rule in eligible if _has_builtin_bridge_candidate(rule))
    elif mode == "reprove-minimal-guards":
        target_guards = (
            MINIMIZABLE_GUARDS | {"sameclock", "sameside"}
            if drop_redundant_orientation
            else MINIMIZABLE_GUARDS
        )
        eligible = (
            rule
            for rule in eligible
            if any(parse_predicate(guard)[0] in target_guards for guard in rule.guards)
        )
    return ordered, list(islice(eligible, budget))


def _build_reduction_worker(
    mode,
    timeout,
    attempt_seconds,
    adaptive_budget,
    weaken_ncoll,
    drop_redundant_orientation,
):
    if mode == "reprove-length":
        return partial(
            _recheck,
            timeout=timeout,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
        )
    if mode in {
        "reprove-minimal-guards",
        "reprove-external-points",
        "reprove-external-groups",
        "reprove-builtin-bridges",
    }:
        return partial(
            _recheck,
            attempt_seconds=attempt_seconds,
            adaptive_budget=adaptive_budget,
            weaken_ncoll=weaken_ncoll,
            drop_redundant_orientation=drop_redundant_orientation,
        )
    return _recheck


def _build_work_items(targets, needed, mode):
    work_items = [(rule, mode, None) for rule in targets if rule.name not in needed]
    if work_items:
        configure_runtime(*COMPRESSION_PRELOAD)
    return work_items


def _record_reduction_edit(
    bank,
    rule,
    edit,
    chain_mode,
    algebraic_chain,
    stats,
    audit,
):
    replacement = edit[-1] if chain_mode else edit
    bank[rule.name] = replacement
    stats["premises_removed"] += len(rule.premises) - len(replacement.premises)
    stats["guards_removed"] += len(rule.guards) - len(replacement.guards)
    event = {"replacement": replacement.pipe()}
    if chain_mode:
        event.update(
            method="direct_algebra_and_ddar"
            if algebraic_chain
            else "exact_linear_implication",
            steps=[step.pipe() for step in edit],
        )
    else:
        event["method"] = "exact_algebra_and_ddar"
    stats["accepted"] += 1
    audit.write(json.dumps({"original": rule.pipe(), **event}) + "\n")


def _run_direct_reduction_batch(args_batch, *, worker):
    results = []
    for task in args_batch:
        rule = task[0]
        try:
            results.append((rule.name, {"status": "ok", "output": worker(task)}))
        except Exception as exc:
            results.append(
                (
                    rule.name,
                    {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                )
            )
    return results


def _iter_worker_results(
    work_items, coordinates, worker, premise_attempts, worker_timeout, workers
):
    if is_ray_enabled() and workers > 1 and len(work_items) > 1:
        chunk_size = max(4, min(32, len(work_items) // max(workers * 6, 1) or 1))
        num_batches = max(1, (len(work_items) + chunk_size - 1) // chunk_size)
        by_name = {item[0].name: item[0] for item in work_items}

        def _make_batches():
            # Strided slicing spreads longest/hardest rules evenly across batches.
            for offset in range(num_batches):
                sub = work_items[offset::num_batches]
                yield [
                    (
                        rule,
                        coordinates.get(rule.name),
                        task_proposal,
                        task_mode,
                        premise_attempts,
                    )
                    for rule, task_mode, task_proposal in sub
                ]

        # Run directly inside Ray workers (preserving warm per-worker Singular
        # sessions and eliminating nested multiprocessing + double Rule pickling).
        for batch_results in ray_map_chunks(
            partial(_run_direct_reduction_batch, worker=worker),
            _make_batches(),
            workers=workers,
            ordered=False,
        ):
            for name, result in batch_results:
                yield by_name[name], result
        return

    with (
        closing(Workers(2048)) as processes,
        ThreadPoolExecutor(workers) as pool,
    ):

        def investigate(item):
            rule, task_mode, task_proposal = item
            task = (
                rule,
                coordinates.get(rule.name),
                task_proposal,
                task_mode,
                premise_attempts,
            )
            return processes.call(worker, task, worker_timeout)

        pending = iter(work_items)
        # Each proof uses only its target, so edits can be audited as jobs finish.
        active = {
            pool.submit(investigate, item): item[0] for item in islice(pending, workers)
        }
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                rule = active.pop(future)
                following = next(pending, None)
                if following is not None:
                    active[pool.submit(investigate, following)] = following[0]
                yield rule, future.result()


def run_premise_reduction(
    bank,
    coordinates_path,
    output,
    mode,
    workers,
    timeout,
    budget,
    premise_attempts=12,
    training_coordinates=None,
    attempt_seconds=0.8,
    adaptive_budget=False,
    weaken_ncoll=False,
    drop_redundant_orientation=False,
    max_target_premises: int | None = None,
    min_target_premises: int | None = None,
):
    """Run one premise- or guard-reduction pass and write audit logs."""
    output.mkdir(parents=True, exist_ok=False)
    ordered, targets = _select_reduction_targets(
        bank,
        mode,
        budget,
        drop_redundant_orientation,
        max_target_premises=max_target_premises,
        min_target_premises=min_target_premises,
    )
    needed = {rule.name for rule in targets} if mode != "equivalent-length" else set()
    if training_coordinates is None:
        coordinates = read_coordinates(coordinates_path, needed)
    else:
        coordinates = {
            name: training_coordinates[name]
            for name in needed
            if name in training_coordinates
        }
        needed.difference_update(coordinates)
    stats = Counter(missing_coordinates=len(needed))
    started = monotonic()
    reprove = mode == "reprove-length"
    worker = _build_reduction_worker(
        mode,
        timeout,
        attempt_seconds,
        adaptive_budget,
        weaken_ncoll,
        drop_redundant_orientation,
    )
    worker_timeout = timeout + 2 if reprove else timeout
    algebraic_chain = reprove or mode in {
        "reprove-external-points",
        "reprove-external-groups",
        "reprove-builtin-bridges",
        "reprove-minimal-guards",
    }
    chain_mode = algebraic_chain or mode == "equivalent-length"
    fork_equivalent = (
        mode == "equivalent-length"
        and workers > 1
        and len(targets) >= _EQUIVALENT_MIN_PARALLEL
    )
    work_items = None if fork_equivalent else _build_work_items(targets, needed, mode)
    total_work = len(targets) - len(needed) if work_items is None else len(work_items)

    def _emit_audit_rows(completed_iter, audit, unresolved):
        for processed, (rule, result) in enumerate(completed_iter, 1):
            if processed % 512 == 0:
                elapsed = monotonic() - started
                rate = processed / elapsed
                print(
                    json.dumps(
                        {
                            "checked": processed,
                            "eligible_targets": total_work,
                            "rules_per_second": rate,
                            "estimated_remaining": (total_work - processed) / rate,
                            "accepted": stats["accepted"],
                        }
                    ),
                    flush=True,
                )
            if result["status"] != "ok":
                stats[result["status"]] += 1
                unresolved.write(json.dumps({"original": rule.pipe(), **result}) + "\n")
                continue
            edit = result["output"]
            if reprove:
                edit, expired = edit
                if expired:
                    stats["proof_deadline"] += 1
            if edit is None:
                stats["no_certificate"] += 1
                continue
            _record_reduction_edit(
                bank, rule, edit, chain_mode, algebraic_chain, stats, audit
            )

    with (
        (output / "edits.jsonl").open("x") as audit,
        (output / "unresolved.jsonl").open("x") as unresolved,
    ):
        for rule in targets:
            if rule.name in needed:
                unresolved.write(
                    json.dumps(
                        {"original": rule.pipe(), "status": "missing_coordinates"}
                    )
                    + "\n"
                )
        if fork_equivalent:
            # Targets are sorted longest-first; strided slicing across workers*4 chunks
            # balances heavy rules across all 159 Ray CPUs while returning only (name, edit).
            num_chunks = min(len(targets), max(workers * 4, 1))
            chunks = [
                (targets[offset::num_chunks], premise_attempts)
                for offset in range(num_chunks)
            ]
            chunk_results = dispatch_chunks(
                _equivalent_length_chunk, chunks, workers, ordered=False
            )
            by_name = {rule.name: rule for rule in targets}
            completed = (
                (by_name[name], {"status": "ok", "output": edit})
                for chunk_rows in chunk_results
                for name, edit in chunk_rows
            )
            _emit_audit_rows(completed, audit, unresolved)
        elif work_items:
            _emit_audit_rows(
                _iter_worker_results(
                    work_items,
                    coordinates,
                    worker,
                    premise_attempts,
                    worker_timeout,
                    workers,
                ),
                audit,
                unresolved,
            )

    report = {
        "mode": mode,
        "input_rules": len(ordered),
        "output_rules": len(bank),
        "premises": sum(len(rule.premises) for rule in bank.values()),
        "guards": sum(len(rule.guards) for rule in bank.values()),
        "targets": len(targets),
        "premise_attempts": premise_attempts,
        "seconds": monotonic() - started,
        "counts": dict(stats),
    }
    if reprove:
        report["attempt_seconds"] = attempt_seconds
    write_bank(output, bank, report)
    print(json.dumps(report))
