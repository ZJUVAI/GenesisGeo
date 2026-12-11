"""Remove guards already provided by another check."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

from ..rules import parse_predicate
from .model import Rule

SEGMENT_ARITIES = {
    "cong": 4,
    "para": 4,
    "perp": 4,
    "npara": 4,
    "nperp": 4,
    "eqangle": 8,
    "eqratio": 8,
    "angle_defined": 8,
    "neqangle": 8,
}


def native_distance_pairs(premises):
    """Return pairs whose diff check follows from a single native premise."""
    pairs = set()
    for kind, points in map(parse_predicate, premises):
        if kind == "midp" and len(set(points)) == len(points) == 3:
            # Native midpoint checks all three separations. Its two finite
            # squared half-lengths also bound the full length below overflow.
            pairs.update(combinations(sorted(points), 2))
        if (kind == "cong" and len(points) == 4) or (
            kind == "eqratio" and len(points) == 8
        ):
            pairs.update(
                tuple(sorted((a, b)))
                for a, b in zip(points[::2], points[1::2], strict=True)
                if a != b
            )
    return pairs


def entailed_distance_pairs(premises, guards):
    pairs = native_distance_pairs(premises)
    if not pairs:
        return pairs

    # Each native length uses a finite sum of squared coordinate differences.
    # A chain of such lengths bounds the endpoint norm below double overflow
    # even for 2**32 vertices. Noncoincidence still needs a separate check.
    parent = {}

    def root(point):
        while parent[point] != point:
            parent[point] = parent[parent[point]]
            point = parent[point]
        return point

    for a, b in pairs:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[root(a)] = root(b)
    if len(parent) > 2**32:
        return pairs

    distinct = distinct_pairs(Rule("", premises, (), guards))
    for kind, points in map(parse_predicate, (*premises, *guards)):
        if kind == "cyclic" and len(points) == 4:
            distinct.update(combinations(sorted(points), 2))
        elif kind == "sameside" and len(points) == 6:
            for triple in (points[:3], points[3:]):
                distinct.update(combinations(sorted(triple), 2))
    pairs.update(
        (a, b)
        for a, b in distinct
        if a != b and a in parent and b in parent and root(a) == root(b)
    )
    return pairs


def with_native_distance_guards(rule: Rule) -> Rule:
    """Expose proven native distance domains to symbolic matching."""
    pairs = native_distance_pairs(rule.premises)
    if not pairs:
        return rule
    existing = {
        tuple(sorted(points))
        for kind, points in map(parse_predicate, rule.guards)
        if kind == "diff"
    }
    added = tuple("diff " + " ".join(pair) for pair in sorted(pairs - existing))
    return rule._replace(guards=rule.guards + added) if added else rule


def with_entailed_distance_guards(rule: Rule) -> Rule:
    """Expose distance-chain-entailed diff guards for algebraic saturation."""
    pairs = entailed_distance_pairs(rule.premises, rule.guards)
    if not pairs:
        return rule
    existing = {
        tuple(sorted(points))
        for kind, points in map(parse_predicate, rule.guards)
        if kind == "diff" and len(points) == 2
    }
    added = tuple("diff " + " ".join(pair) for pair in sorted(pairs - existing))
    return rule._replace(guards=rule.guards + added) if added else rule


def trim_native_distance_guards(rule: Rule, *, distance_chains: bool = False) -> Rule:
    """Omit implied diff guards, optionally using several mandatory checks."""
    pairs = (
        entailed_distance_pairs(rule.premises, rule.guards)
        if distance_chains
        else native_distance_pairs(rule.premises)
    )
    guards = tuple(
        guard
        for guard in rule.guards
        if not (
            (parsed := parse_predicate(guard))[0] == "diff"
            and tuple(sorted(parsed[1])) in pairs
        )
    )
    return rule._replace(guards=guards)


_TRIPLE_DISTINCT_KINDS = frozenset({"coll", "ncoll", "midp"})
_QUAD_DISTINCT_KINDS = frozenset({"ncyclic", "cyclic", "circle"})


@lru_cache(maxsize=65536)
def _literal_distinct_pairs(literal: str) -> tuple[tuple[str, str], ...]:
    kind, points = parse_predicate(literal)
    n = len(points)
    if kind in _TRIPLE_DISTINCT_KINDS and n == 3:
        a, b, c = points
        return (
            (a, b) if a <= b else (b, a),
            (a, c) if a <= c else (c, a),
            (b, c) if b <= c else (c, b),
        )
    if kind in _QUAD_DISTINCT_KINDS and n == 4:
        a, b, c, d = points
        return (
            (a, b) if a <= b else (b, a),
            (a, c) if a <= c else (c, a),
            (a, d) if a <= d else (d, a),
            (b, c) if b <= c else (c, b),
            (b, d) if b <= d else (d, b),
            (c, d) if c <= d else (d, c),
        )
    if SEGMENT_ARITIES.get(kind) == n:
        return tuple(
            (points[i], points[i + 1])
            if points[i] <= points[i + 1]
            else (points[i + 1], points[i])
            for i in range(0, n, 2)
        )
    return ()


def distinct_pairs(rule: Rule) -> set[tuple[str, ...]]:
    pairs = set()
    update = pairs.update
    for literal in rule.premises:
        p = _literal_distinct_pairs(literal)
        if p:
            update(p)
    for literal in rule.guards:
        p = _literal_distinct_pairs(literal)
        if p:
            update(p)
    return pairs


def angle_guard_slopes(points):
    return tuple(tuple(sorted(points[i : i + 2])) for i in range(0, 8, 2))


def angle_defined_by_slope_classes(premises, guards, args) -> bool:
    """Return True when nonparallel slope classes imply angle_defined(*args)."""
    if len(args) != 8:
        return False
    representative, _ = _parallel_classes(premises)

    def _pair(a, b):
        return (a, b) if a <= b else (b, a)

    goal_classes = {representative(seg) for seg in angle_guard_slopes(args)}
    if len(goal_classes) < 2:
        return False
    for kind, pts in (*map(parse_predicate, premises), *map(parse_predicate, guards)):
        if kind in {"eqangle", "angle_defined", "neqangle"} and len(pts) == 8:
            if {representative(seg) for seg in angle_guard_slopes(pts)} <= goal_classes:
                return True
        elif kind in {"perp", "npara"} and len(pts) == 4:
            if (
                representative(_pair(pts[0], pts[1])) in goal_classes
                and representative(_pair(pts[2], pts[3])) in goal_classes
            ):
                return True
        elif kind == "ncoll" and len(set(pts)) == 3:
            if (
                sum(
                    representative(_pair(a, b)) in goal_classes
                    for a, b in combinations(pts, 2)
                )
                >= 2
            ):
                return True
        elif kind == "cyclic" and len(set(pts)) == 4:
            for tri in combinations(pts, 3):
                if (
                    sum(
                        representative(_pair(a, b)) in goal_classes
                        for a, b in combinations(tri, 2)
                    )
                    >= 2
                ):
                    return True
        elif kind == "circle" and len(set(pts)) == 4:
            if (
                sum(
                    representative(_pair(a, b)) in goal_classes
                    for a, b in combinations(pts[1:], 2)
                )
                >= 2
            ):
                return True
        elif kind in {"simtri", "simtrir", "contri", "contrir"} and len(pts) == 6:
            for tri in (pts[:3], pts[3:]):
                if (
                    len(set(tri)) == 3
                    and sum(
                        representative(_pair(a, b)) in goal_classes
                        for a, b in combinations(tri, 2)
                    )
                    >= 2
                ):
                    return True
    for tri in entailed_ncoll_triples(premises, guards, include_ncoll_guards=True):
        if (
            sum(
                representative(_pair(a, b)) in goal_classes
                for a, b in combinations(tri, 2)
            )
            >= 2
        ):
            return True
    return False


def trim_native_angle_guards(rule: Rule) -> Rule:
    """Drop checks whose anchored or slope-class nonparallel witness is already mandatory."""
    angles = [
        guard for guard in rule.guards if parse_predicate(guard)[0] == "angle_defined"
    ]
    if not angles:
        return rule

    def angle_key(points):
        anchor, *others = angle_guard_slopes(points)
        return anchor, frozenset(others) - {anchor}

    witnesses = {}
    for kind, points in map(parse_predicate, rule.premises):
        if kind == "eqangle" and len(points) == 8:
            anchor, segments = angle_key(points)
            witnesses.setdefault(anchor, []).append(segments)
        elif kind == "cyclic" and len(points) == 4:
            a, b, c, d = points
            # Cyclic::check_nondegen directly calls these two EqAngle checks.
            for args in ((a, c, a, d, b, c, b, d), (a, b, a, d, c, b, c, d)):
                anchor, segments = angle_key(args)
                witnesses.setdefault(anchor, []).append(segments)

    non_angle_guards = tuple(g for g in rule.guards if g not in angles)
    base = rule._replace(guards=non_angle_guards)
    domain = angle_domain(base)
    representative, _ = _parallel_classes(rule.premises)
    removed = set()
    checks = []
    for guard in dict.fromkeys(angles):
        _, points = parse_predicate(guard)
        if len(points) == 8:
            anchor, segments = angle_key(points)
            n_classes = len({representative(seg) for seg in angle_guard_slopes(points)})
            checks.append((n_classes, len(segments), guard, points, anchor, segments))

    kept_angles = []
    for _, _, guard, points, anchor, segments in sorted(checks):
        if any(
            known <= segments and segments - known <= domain
            for known in witnesses.get(anchor, ())
        ):
            removed.add(guard)
        else:
            witnesses.setdefault(anchor, []).append(segments)
            kept_angles.append(guard)

    if kept_angles:
        final_kept = []
        for idx, guard in enumerate(kept_angles):
            _, points = parse_predicate(guard)
            seg_set = set(angle_guard_slopes(points))
            other_kept = [
                g for j, g in enumerate(kept_angles) if j != idx and g not in removed
            ]
            kept_domain = set(domain)
            for og in other_kept:
                _, opts = parse_predicate(og)
                kept_domain.update(angle_guard_slopes(opts))
            if seg_set <= kept_domain and angle_defined_by_slope_classes(
                rule.premises, (*non_angle_guards, *other_kept), points
            ):
                removed.add(guard)
            else:
                final_kept.append(guard)

    return rule._replace(guards=tuple(g for g in rule.guards if g not in removed))


def _parallel_classes(premises):
    parent = {}
    evidence = []
    evidence_seen = set()

    def representative(segment):
        while segment in parent:
            segment = parent[segment]
        return segment

    def equal_direction(left, right):
        a, b = representative(left), representative(right)
        if a == b or left[0] == left[1] or right[0] == right[1]:
            return False
        parent[max(a, b)] = min(a, b)
        return True

    def record(fact):
        if fact not in evidence_seen:
            evidence_seen.add(fact)
            evidence.append(fact)

    parsed = [(fact, *parse_predicate(fact)) for fact in premises]
    changed = True
    while changed:
        changed = False
        perp_partner = {}
        for fact, kind, points in parsed:
            if kind == "para" and len(points) == 4:
                left, right = (tuple(sorted(points[i : i + 2])) for i in (0, 2))
                if equal_direction(left, right):
                    record(fact)
                    changed = True
            elif kind in {"coll", "midp"} and len(points) == len(set(points)) == 3:
                a, b, c = combinations(sorted(points), 2)
                first = equal_direction(a, b)
                second = equal_direction(a, c)
                if first or second:
                    record(fact)
                    changed = True
            elif (
                kind == "perp"
                and len(points) == 4
                and points[0] != points[1]
                and points[2] != points[3]
            ):
                u = tuple(sorted(points[:2]))
                v = tuple(sorted(points[2:]))
                ru, rv = representative(u), representative(v)
                if ru in perp_partner:
                    pw, pf = perp_partner[ru]
                    if equal_direction(rv, pw):
                        record(pf)
                        record(fact)
                        changed = True
                else:
                    perp_partner[ru] = (rv, fact)
                rv = representative(v)
                if rv in perp_partner:
                    pw, pf = perp_partner[rv]
                    if equal_direction(ru, pw):
                        record(pf)
                        record(fact)
                        changed = True
                else:
                    perp_partner[rv] = (ru, fact)
            elif kind == "eqangle" and len(points) == 8:
                a, b, c, d = (representative(seg) for seg in angle_guard_slopes(points))
                coefficients = Counter((a, d))
                coefficients.subtract((b, c))
                residual = {
                    segment: weight
                    for segment, weight in coefficients.items()
                    if weight
                }
                # Multiples other than one do not establish equality modulo pi.
                if sorted(residual.values()) == [-1, 1] and equal_direction(*residual):
                    record(fact)
                    changed = True
    return representative, tuple(evidence)


def angle_domain(base):
    domain = distinct_pairs(base)
    for fact in (*base.premises, *base.guards):
        kind, points = parse_predicate(fact)
        if kind == "diff" and len(points) == 2:
            domain.add(tuple(sorted(points)))
        elif kind == "midp" and len(points) == len(set(points)) == 3:
            domain.update(combinations(sorted(points), 2))
    return domain


def angle_guard_aliases(rule: Rule):
    """Canonicalize directions only when every slope has an independent domain."""
    guards = tuple(g for g in rule.guards if parse_predicate(g)[0] == "angle_defined")
    if not guards:
        return {}, ()
    domain = angle_domain(
        rule._replace(guards=tuple(g for g in rule.guards if g not in guards))
    )
    representative, evidence = _parallel_classes(sorted(rule.premises))
    aliases = {}
    for guard in guards:
        _, points = parse_predicate(guard)
        if len(points) != 8:
            continue
        segments = set(angle_guard_slopes(points))
        if segments <= domain and all(a != b for a, b in segments):
            classes = set(map(representative, segments))
            if len(classes) >= 2:
                aliases[guard] = tuple(sorted(classes))
    return aliases, evidence


def implied_angle_guards(rule: Rule) -> dict[str, str | tuple[str, ...]]:
    """Find a nonparallel witness and head-independent domains for each guard."""
    guards = tuple(
        guard for guard in rule.guards if parse_predicate(guard)[0] == "angle_defined"
    )
    if not guards:
        return {}
    base = rule._replace(
        guards=tuple(guard for guard in rule.guards if guard not in guards)
    )
    domain = angle_domain(base)
    triangles = {}
    directions = {}
    for fact in (*base.premises, *base.guards):
        kind, points = parse_predicate(fact)
        if kind == "ncoll" and len(points) == len(set(points)) == 3:
            triangles[frozenset(points)] = fact
        elif kind == "cyclic" and len(points) == len(set(points)) == 4:
            triangles[frozenset(points[:3])] = fact
        elif kind in {"perp", "npara"} and len(points) == 4:
            directions[
                frozenset((tuple(sorted(points[:2])), tuple(sorted(points[2:]))))
            ] = fact
    for tri in entailed_ncoll_triples(
        base.premises, base.guards, include_ncoll_guards=True
    ):
        triangles.setdefault(tri, "ncoll " + " ".join(sorted(tri)))

    representative, parallel = _parallel_classes(base.premises)
    transported = {}
    if parallel:
        for pair, fact in directions.items():
            key = frozenset(map(representative, pair))
            if len(key) == 2:
                transported[key] = fact
        for triangle, fact in triangles.items():
            sides = [representative(side) for side in combinations(sorted(triangle), 2)]
            for a, b in combinations(sides, 2):
                if a != b:
                    transported[frozenset((a, b))] = fact

    witnesses = {}
    for guard in guards:
        _, points = parse_predicate(guard)
        if len(points) != 8:
            continue
        segments = set(angle_guard_slopes(points))
        if not segments <= domain or any(a == b for a, b in segments):
            continue
        for left, right in combinations(sorted(segments), 2):
            witness = directions.get(frozenset((left, right))) or triangles.get(
                frozenset((*left, *right))
            )
            if witness is not None:
                witnesses[guard] = witness
                break
        else:
            for left, right in combinations(sorted(segments), 2):
                witness = transported.get(
                    frozenset((representative(left), representative(right)))
                )
                if witness is not None:
                    witnesses[guard] = (witness, *parallel)
                    break
    return witnesses


def native_ncoll_triples(premises) -> set[frozenset[str]]:
    """Return 3-point sets whose ncoll check is natively enforced by a premise."""
    triples: set[frozenset[str]] = set()
    for kind, points in map(parse_predicate, premises):
        if kind == "cyclic" and len(points) == 4 and len(set(points)) == 4:
            for tri in combinations(points, 3):
                triples.add(frozenset(tri))
        elif kind == "circle" and len(points) == 4 and len(set(points[1:])) == 3:
            triples.add(frozenset(points[1:]))
        elif kind in {"simtri", "simtrir", "contri", "contrir"} and len(points) == 6:
            if len(set(points[:3])) == 3:
                triples.add(frozenset(points[:3]))
            if len(set(points[3:])) == 3:
                triples.add(frozenset(points[3:]))
    return triples


def _equilateral_ncoll_triples(premises) -> set[frozenset[str]]:
    """Return 3-point sets forced non-collinear by equal-length triangle sides."""
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(seg: tuple[str, str]) -> tuple[str, str]:
        while parent.get(seg, seg) != seg:
            parent[seg] = parent.get(parent[seg], parent[seg])
            seg = parent[seg]
        return seg

    def union(s1: tuple[str, str], s2: tuple[str, str]) -> None:
        r1, r2 = find(s1), find(s2)
        if r1 != r2:
            parent[max(r1, r2)] = min(r1, r2)

    for fact in premises:
        kind, args = parse_predicate(fact)
        if kind == "cong" and len(args) == 4:
            a, b, c, d = args
            if a != b and c != d:
                s1 = (a, b) if a <= b else (b, a)
                s2 = (c, d) if c <= d else (d, c)
                parent.setdefault(s1, s1)
                parent.setdefault(s2, s2)
                union(s1, s2)
        elif kind == "midp" and len(args) == 3 and len(set(args)) == 3:
            m, u, v = args
            s1 = (m, u) if m <= u else (u, m)
            s2 = (m, v) if m <= v else (v, m)
            parent.setdefault(s1, s1)
            parent.setdefault(s2, s2)
            union(s1, s2)

    if len(parent) < 3:
        return set()

    classes: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for seg in parent:
        classes.setdefault(find(seg), []).append(seg)

    triples: set[frozenset[str]] = set()
    for segs in classes.values():
        if len(segs) < 3:
            continue
        adj: dict[str, set[str]] = {}
        for u, v in segs:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
        for u, nbrs in adj.items():
            for v in nbrs:
                if v <= u:
                    continue
                for w in nbrs & adj.get(v, ()):
                    if w > v:
                        triples.add(frozenset((u, v, w)))
    return triples


def entailed_ncoll_and_npara(
    premises,
    guards=(),
    *,
    include_ncoll_guards: bool = False,
) -> tuple[set[frozenset[str]], set[tuple[tuple[str, str], tuple[str, str]]]]:
    """Return non-collinear triples and non-parallel slope pairs entailed by premises and guards."""
    lines: list[set[str]] = []
    for fact in premises:
        kind, args = parse_predicate(fact)
        if kind in {"coll", "midp"} and len(set(args)) == 3:
            lines.append(set(args))
    if lines:
        changed = True
        while changed:
            changed = False
            merged: list[set[str]] = []
            for pts in lines:
                for group in merged:
                    if len(pts & group) >= 2:
                        group |= pts
                        changed = True
                        break
                else:
                    merged.append(set(pts))
            lines = merged

    non_ncoll_guards = tuple(g for g in guards if parse_predicate(g)[0] != "ncoll")
    dp = distinct_pairs(Rule("", tuple(premises), (), non_ncoll_guards))
    for fact in (*premises, *non_ncoll_guards):
        kind, args = parse_predicate(fact)
        if kind == "diff" and len(args) == 2 and args[0] != args[1]:
            dp.add((args[0], args[1]) if args[0] <= args[1] else (args[1], args[0]))

    def _pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    rep, _ = _parallel_classes(premises)
    ncoll = set(native_ncoll_triples(premises)) | _equilateral_ncoll_triples(premises)
    npara: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    eqangles: list[tuple[tuple[str, str], ...]] = []

    def _add_npara(x: tuple[str, str], y: tuple[str, str]) -> bool:
        if x == y:
            return False
        key = (x, y) if x <= y else (y, x)
        if key in npara:
            return False
        npara.add(key)
        return True

    for fact in premises:
        kind, args = parse_predicate(fact)
        if (
            kind in {"perp", "npara"}
            and len(args) == 4
            and args[0] != args[1]
            and args[2] != args[3]
        ):
            if len(set(args)) == 3:
                ncoll.add(frozenset(args))
            _add_npara(rep(_pair(args[0], args[1])), rep(_pair(args[2], args[3])))
        elif kind == "ncoll" and len(set(args)) == 3:
            ncoll.add(frozenset(args))
        elif kind == "eqangle" and len(args) == 8:
            slopes = angle_guard_slopes(args)
            if all(a != b for a, b in slopes):
                eqangles.append(slopes)

    for guard in guards:
        kind, args = parse_predicate(guard)
        if (
            kind == "npara"
            and len(args) == 4
            and args[0] != args[1]
            and args[2] != args[3]
        ):
            if len(set(args)) == 3:
                ncoll.add(frozenset(args))
            _add_npara(rep(_pair(args[0], args[1])), rep(_pair(args[2], args[3])))
        elif include_ncoll_guards and kind == "ncoll" and len(set(args)) == 3:
            ncoll.add(frozenset(args))

    if not ncoll and not npara:
        return ncoll, npara

    def _add_ncoll(tri: frozenset[str]) -> bool:
        if tri in ncoll:
            return False
        ncoll.add(tri)
        return True

    # Seed npara from initial ncoll before entering fixed-point loop.
    for tri in ncoll:
        a, b, c = tuple(tri)
        s0, s1, s2 = rep(_pair(a, b)), rep(_pair(a, c)), rep(_pair(b, c))
        _add_npara(s0, s1)
        _add_npara(s0, s2)
        _add_npara(s1, s2)

    changed = True
    while changed:
        changed = False
        if lines:
            for tri in list(ncoll):
                for line in lines:
                    if len(tri & line) == 2:
                        [z] = tri - line
                        for u, v in combinations(line, 2):
                            if _pair(u, v) in dp and _add_ncoll(frozenset((u, v, z))):
                                a, b, c = u, v, z
                                s0, s1, s2 = (
                                    rep(_pair(a, b)),
                                    rep(_pair(a, c)),
                                    rep(_pair(b, c)),
                                )
                                _add_npara(s0, s1)
                                _add_npara(s0, s2)
                                _add_npara(s1, s2)
                                changed = True
        for s0, s1, s2, s3 in eqangles:
            c0, c1, c2, c3 = rep(s0), rep(s1), rep(s2), rep(s3)
            for (a1, a2, sa, sb), (b1, b2, sc, sd) in (
                ((c0, c1, s0, s1), (c2, c3, s2, s3)),
                ((c0, c2, s0, s2), (c1, c3, s1, s3)),
            ):
                ka = (a1, a2) if a1 <= a2 else (a2, a1)
                kb = (b1, b2) if b1 <= b2 else (b2, b1)
                if ka in npara:
                    if _add_npara(b1, b2):
                        changed = True
                    pts = set(sc) | set(sd)
                    if len(pts) == 3 and _add_ncoll(frozenset(pts)):
                        a, b, c = tuple(pts)
                        _add_npara(rep(_pair(a, b)), rep(_pair(a, c)))
                        _add_npara(rep(_pair(a, b)), rep(_pair(b, c)))
                        _add_npara(rep(_pair(a, c)), rep(_pair(b, c)))
                        changed = True
                if kb in npara:
                    if _add_npara(a1, a2):
                        changed = True
                    pts = set(sa) | set(sb)
                    if len(pts) == 3 and _add_ncoll(frozenset(pts)):
                        a, b, c = tuple(pts)
                        _add_npara(rep(_pair(a, b)), rep(_pair(a, c)))
                        _add_npara(rep(_pair(a, b)), rep(_pair(b, c)))
                        _add_npara(rep(_pair(a, c)), rep(_pair(b, c)))
                        changed = True
            # Bisector case: c0 == c3 and npara(c1, c2) => npara(c0, c1) and npara(c0, c2).
            if c0 == c3 and ((c1, c2) if c1 <= c2 else (c2, c1)) in npara:
                if _add_npara(c0, c1):
                    changed = True
                if _add_npara(c0, c2):
                    changed = True
                for sa, sb in ((s0, s1), (s3, s2)):
                    pts = set(sa) | set(sb)
                    if len(pts) == 3 and _add_ncoll(frozenset(pts)):
                        changed = True
            if c1 == c2 and ((c0, c3) if c0 <= c3 else (c3, c0)) in npara:
                if _add_npara(c1, c0):
                    changed = True
                if _add_npara(c1, c3):
                    changed = True
                for sa, sb in ((s1, s0), (s2, s3)):
                    pts = set(sa) | set(sb)
                    if len(pts) == 3 and _add_ncoll(frozenset(pts)):
                        changed = True

    return ncoll, npara


def entailed_ncoll_triples(
    premises,
    guards=(),
    *,
    include_ncoll_guards: bool = False,
) -> set[frozenset[str]]:
    """Return non-collinear triples entailed by premises, guards, and collinear line closure."""
    return entailed_ncoll_and_npara(
        premises, guards, include_ncoll_guards=include_ncoll_guards
    )[0]


def trim_native_ncoll_guards(rule: Rule) -> Rule:
    """Drop ncoll guards enforced natively or by collinear line closure."""
    from_prems = entailed_ncoll_triples(
        rule.premises, rule.guards, include_ncoll_guards=False
    )
    if (
        not from_prems
        and sum(1 for g in rule.guards if parse_predicate(g)[0] == "ncoll") < 2
    ):
        return rule

    kept = []
    for guard in rule.guards:
        kind, args = parse_predicate(guard)
        if kind == "ncoll" and len(set(args)) == 3 and frozenset(args) in from_prems:
            continue
        kept.append(guard)

    ncoll_indices = [
        idx
        for idx, g in enumerate(kept)
        if parse_predicate(g)[0] == "ncoll" and len(set(parse_predicate(g)[1])) == 3
    ]
    if len(ncoll_indices) >= 2:
        active = list(kept)
        for guard in kept:
            kind, args = parse_predicate(guard)
            if kind != "ncoll" or len(set(args)) != 3:
                continue
            others = tuple(g for g in active if g != guard)
            if frozenset(args) in entailed_ncoll_triples(
                rule.premises, others, include_ncoll_guards=True
            ):
                active = list(others)
        kept = active

    new_guards = tuple(kept)
    return rule if new_guards == rule.guards else rule._replace(guards=new_guards)


def _slope_entailment_context(premises, guards, domain=None):
    def _pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    rep, _ = _parallel_classes(premises)
    dp = (
        set(domain)
        if domain is not None
        else distinct_pairs(Rule("", tuple(premises), (), tuple(guards)))
    )
    for fact in (*premises, *guards):
        kind, args = parse_predicate(fact)
        if kind == "diff" and len(args) == 2 and args[0] != args[1]:
            dp.add(_pair(args[0], args[1]))

    _, npara_pairs = entailed_ncoll_and_npara(
        premises, guards, include_ncoll_guards=True
    )
    perp_pairs: dict[tuple[str, str], tuple[str, str]] = {}
    for fact in premises:
        kind, args = parse_predicate(fact)
        if (
            kind == "perp"
            and len(args) == 4
            and args[0] != args[1]
            and args[2] != args[3]
        ):
            s1, s2 = rep(_pair(args[0], args[1])), rep(_pair(args[2], args[3]))
            if s1 != s2:
                perp_pairs[s1] = s2
                perp_pairs[s2] = s1
    return rep, dp, npara_pairs, perp_pairs


def _check_slope_guard(rep, dp, npara_pairs, perp_pairs, kind: str, args) -> bool:
    if kind not in {"npara", "nperp"} or len(args) != 4:
        return False
    a, b, c, d = args
    if a == b or c == d:
        return False
    p1 = (a, b) if a <= b else (b, a)
    p2 = (c, d) if c <= d else (d, c)
    if p1 not in dp or p2 not in dp:
        return False
    s1, s2 = rep(p1), rep(p2)
    if kind == "npara":
        key = (s1, s2) if s1 <= s2 else (s2, s1)
        return s1 != s2 and key in npara_pairs
    if s1 == s2:
        return True
    if s1 in perp_pairs:
        ps1 = perp_pairs[s1]
        if ((ps1, s2) if ps1 <= s2 else (s2, ps1)) in npara_pairs:
            return True
    if s2 in perp_pairs:
        ps2 = perp_pairs[s2]
        if ((ps2, s1) if ps2 <= s1 else (s1, ps2)) in npara_pairs:
            return True
    return False


def slope_guard_entailed(
    premises,
    guards,
    kind: str,
    args: tuple[str, ...],
    *,
    domain: set[tuple[str, str]] | None = None,
) -> bool:
    """Return True when npara/nperp follows from slope classes, perp, and ncoll."""
    if kind not in {"npara", "nperp"} or len(args) != 4:
        return False
    rep, dp, npara_pairs, perp_pairs = _slope_entailment_context(
        premises, guards, domain
    )
    return _check_slope_guard(rep, dp, npara_pairs, perp_pairs, kind, args)


def trim_native_slope_guards(rule: Rule) -> Rule:
    """Drop npara/nperp guards entailed by parallel slope classes, perp, and ncoll."""
    if not any(
        parse_predicate(guard)[0] in {"npara", "nperp"} for guard in rule.guards
    ):
        return rule

    non_slope_guards = tuple(
        guard
        for guard in rule.guards
        if parse_predicate(guard)[0] not in {"npara", "nperp"}
    )
    rep, dp, npara_pairs, perp_pairs = _slope_entailment_context(
        rule.premises, non_slope_guards
    )

    kept = []
    for guard in rule.guards:
        kind, args = parse_predicate(guard)
        if _check_slope_guard(rep, dp, npara_pairs, perp_pairs, kind, args):
            continue
        kept.append(guard)
    new_guards = tuple(kept)
    return rule if new_guards == rule.guards else rule._replace(guards=new_guards)


def trim_native_guards(rule: Rule, *, distance_chains: bool = True) -> Rule:
    """Drop natively implied ncoll, slope, angle, and distance guards in acyclic order."""
    return trim_native_distance_guards(
        trim_native_angle_guards(
            trim_native_slope_guards(trim_native_ncoll_guards(rule))
        ),
        distance_chains=distance_chains,
    )


def trim_guards(rule: Rule, bounded_coordinates: bool) -> Rule:
    pairs = distinct_pairs(rule) if bounded_coordinates else set()
    premises = set(rule.premises)
    # DDAR's cyclic check explicitly tests the first three points using the
    # same collinearity equation as ncoll, and checks all involved segments.
    cyclic_triples = {
        points[:3]
        for kind, points in map(parse_predicate, rule.premises)
        if kind == "cyclic" and len(points) == 4
    }
    kept = []
    seen = set()
    for guard in rule.guards:
        kind, points = parse_predicate(guard)
        redundant = (
            guard in seen
            or (kind == "angle_defined" and f"eqangle {' '.join(points)}" in premises)
            or (kind == "ncoll" and points in cyclic_triples)
            or (kind == "diff" and tuple(sorted(points)) in pairs)
        )
        if not redundant:
            kept.append(guard)
            seen.add(guard)
    return rule._replace(guards=tuple(kept))
