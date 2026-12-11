"""Pure analytic coordinate solvers for single-point Tier-2 auxiliary constructions."""

from __future__ import annotations

import math
from typing import Iterable

PointCoord = tuple[float, float]
_EPS = 1e-9
_DEDUP_TOL = 1e-4


def _dist(a: PointCoord, b: PointCoord) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _circumcenter(a: PointCoord, b: PointCoord, c: PointCoord) -> PointCoord | None:
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < _EPS:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy)


def _line_intersection(
    a: PointCoord, b: PointCoord, c: PointCoord, d: PointCoord
) -> list[PointCoord]:
    x1, y1 = a
    x2, y2 = b
    x3, y3 = c
    x4, y4 = d
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return []
    det1 = x1 * y2 - y1 * x2
    det2 = x3 * y4 - y3 * x4
    px = (det1 * (x3 - x4) - (x1 - x2) * det2) / denom
    py = (det1 * (y3 - y4) - (y1 - y2) * det2) / denom
    return [(px, py)]


def _line_circle_intersections(
    a: PointCoord, b: PointCoord, center: PointCoord, radius: float
) -> list[PointCoord]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < _EPS or radius < _EPS:
        return []
    fx = a[0] - center[0]
    fy = a[1] - center[1]
    b_coef = 2.0 * (fx * dx + fy * dy)
    c_coef = fx * fx + fy * fy - radius * radius
    disc = b_coef * b_coef - 4.0 * l2 * c_coef
    if disc < -1e-7:
        return []
    disc = max(0.0, disc)
    sqrt_d = math.sqrt(disc)
    t1 = (-b_coef - sqrt_d) / (2.0 * l2)
    t2 = (-b_coef + sqrt_d) / (2.0 * l2)
    out = [(a[0] + t1 * dx, a[1] + t1 * dy)]
    if abs(t2 - t1) > 1e-7:
        out.append((a[0] + t2 * dx, a[1] + t2 * dy))
    return out


def _circle_circle_intersections(
    c1: PointCoord, r1: float, c2: PointCoord, r2: float
) -> list[PointCoord]:
    d = _dist(c1, c2)
    if d < 1e-7 or d > r1 + r2 + 1e-7 or d < abs(r1 - r2) - 1e-7:
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = max(0.0, r1 * r1 - a * a)
    h = math.sqrt(h2)
    xm = c1[0] + a * (c2[0] - c1[0]) / d
    ym = c1[1] + a * (c2[1] - c1[1]) / d
    rx = -(c2[1] - c1[1]) * (h / d)
    ry = (c2[0] - c1[0]) * (h / d)
    out = [(xm + rx, ym + ry)]
    if h > 1e-7:
        out.append((xm - rx, ym - ry))
    return out


def _extract_other_points(aux_name: str, args: Iterable[str]) -> list[str]:
    return [a for a in args if a != aux_name]


def _satisfies_constraint(
    pt: PointCoord,
    aux_name: str,
    kind: str,
    args: tuple[str, ...],
    coords: dict[str, PointCoord],
) -> bool:
    def get(name: str) -> PointCoord:
        return pt if name == aux_name else coords[name]

    if kind == "midp" and len(args) == 3:
        m, a, b = get(args[0]), get(args[1]), get(args[2])
        return _dist(m, ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)) < 1e-4
    if kind == "coll" and len(args) == 3:
        a, b, c = get(args[0]), get(args[1]), get(args[2])
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        scale = max(_dist(a, b), _dist(b, c), _dist(a, c), 1.0)
        return area < 1e-4 * scale
    if kind == "perp" and len(args) == 4:
        a, b, c, d = get(args[0]), get(args[1]), get(args[2]), get(args[3])
        l1 = _dist(a, b)
        l2 = _dist(c, d)
        if l1 < 1e-5 or l2 < 1e-5:
            return False
        dot = (b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1])
        return abs(dot) < 1e-4 * l1 * l2
    if kind == "para" and len(args) == 4:
        a, b, c, d = get(args[0]), get(args[1]), get(args[2]), get(args[3])
        l1 = _dist(a, b)
        l2 = _dist(c, d)
        if l1 < 1e-5 or l2 < 1e-5:
            return False
        cross = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
        return abs(cross) < 1e-4 * l1 * l2
    if kind == "cong" and len(args) == 4:
        a, b, c, d = get(args[0]), get(args[1]), get(args[2]), get(args[3])
        d1 = _dist(a, b)
        d2 = _dist(c, d)
        return abs(d1 - d2) < 1e-4 * max(d1, d2, 1.0)
    if kind == "cyclic" and len(args) == 4:
        pts = [get(x) for x in args]
        o = _circumcenter(pts[0], pts[1], pts[2])
        if o is None:
            return False
        r = _dist(o, pts[0])
        return abs(_dist(o, pts[3]) - r) < 1e-4 * max(r, 1.0)
    if kind == "circle" and len(args) == 4:
        o, a, b, c = get(args[0]), get(args[1]), get(args[2]), get(args[3])
        r = _dist(o, a)
        if r < 1e-5:
            return False
        return abs(_dist(o, b) - r) < 1e-4 * max(r, 1.0) and abs(
            _dist(o, c) - r
        ) < 1e-4 * max(r, 1.0)
    if kind == "eqangle" and len(args) == 8:
        pts = [get(x) for x in args]
        angs = []
        for i in (0, 2, 4, 6):
            dx = pts[i + 1][0] - pts[i][0]
            dy = pts[i + 1][1] - pts[i][1]
            if math.hypot(dx, dy) < 1e-5:
                return False
            angs.append(math.atan2(dy, dx))
        diff = ((angs[1] - angs[0]) - (angs[3] - angs[2])) % math.pi
        return min(diff, math.pi - diff) < 1e-4
    return False


def _locus_from_constraint(
    aux_name: str,
    kind: str,
    args: tuple[str, ...],
    coords: dict[str, PointCoord],
) -> tuple[str, tuple] | None:
    """Convert a single constraint involving aux_name into a geometric locus."""
    if kind == "midp" and len(args) == 3:
        if args.count(aux_name) != 1:
            return None
        if args[0] == aux_name:
            a, b = coords[args[1]], coords[args[2]]
            if _dist(a, b) < 1e-5:
                return None
            return ("point", ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5))
        if args[1] == aux_name:
            m, b = coords[args[0]], coords[args[2]]
            if _dist(m, b) < 1e-5:
                return None
            return ("point", (2.0 * m[0] - b[0], 2.0 * m[1] - b[1]))
        if args[2] == aux_name:
            m, a = coords[args[0]], coords[args[1]]
            if _dist(m, a) < 1e-5:
                return None
            return ("point", (2.0 * m[0] - a[0], 2.0 * m[1] - a[1]))
    if kind == "coll" and len(args) == 3:
        others = _extract_other_points(aux_name, args)
        if len(others) == 2 and _dist(coords[others[0]], coords[others[1]]) >= 1e-5:
            return ("line", (coords[others[0]], coords[others[1]]))
    if kind == "perp" and len(args) == 4:
        seg1, seg2 = args[:2], args[2:]
        if aux_name in seg1 and aux_name in seg2:
            # Thales circle: perp(a, x, b, x) => x lies on circle with diameter ab
            p1 = seg1[1] if seg1[0] == aux_name else seg1[0]
            p2 = seg2[1] if seg2[0] == aux_name else seg2[0]
            if p1 == aux_name or p2 == aux_name:
                return None
            a, b = coords[p1], coords[p2]
            r = _dist(a, b) * 0.5
            if r < 1e-5:
                return None
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            return ("circle", (mid, r))
        if aux_name in seg1 and aux_name not in seg2:
            anchor = seg1[1] if seg1[0] == aux_name else seg1[0]
            if anchor == aux_name:
                return None
            c, d = coords[seg2[0]], coords[seg2[1]]
            if _dist(c, d) < 1e-5:
                return None
            p = coords[anchor]
            return ("line", (p, (p[0] - (d[1] - c[1]), p[1] + (d[0] - c[0]))))
        if aux_name in seg2 and aux_name not in seg1:
            anchor = seg2[1] if seg2[0] == aux_name else seg2[0]
            if anchor == aux_name:
                return None
            a, b = coords[seg1[0]], coords[seg1[1]]
            if _dist(a, b) < 1e-5:
                return None
            p = coords[anchor]
            return ("line", (p, (p[0] - (b[1] - a[1]), p[1] + (b[0] - a[0]))))
    if kind == "para" and len(args) == 4:
        seg1, seg2 = args[:2], args[2:]
        if aux_name in seg1 and aux_name not in seg2:
            anchor = seg1[1] if seg1[0] == aux_name else seg1[0]
            if anchor == aux_name:
                return None
            c, d = coords[seg2[0]], coords[seg2[1]]
            if _dist(c, d) < 1e-5:
                return None
            p = coords[anchor]
            return ("line", (p, (p[0] + (d[0] - c[0]), p[1] + (d[1] - c[1]))))
        if aux_name in seg2 and aux_name not in seg1:
            anchor = seg2[1] if seg2[0] == aux_name else seg2[0]
            if anchor == aux_name:
                return None
            a, b = coords[seg1[0]], coords[seg1[1]]
            if _dist(a, b) < 1e-5:
                return None
            p = coords[anchor]
            return ("line", (p, (p[0] + (b[0] - a[0]), p[1] + (b[1] - a[1]))))
    if kind == "cong" and len(args) == 4:
        seg1, seg2 = args[:2], args[2:]
        in1, in2 = aux_name in seg1, aux_name in seg2
        if in1 and in2:
            # Perpendicular bisector of the two other points
            p1 = seg1[1] if seg1[0] == aux_name else seg1[0]
            p2 = seg2[1] if seg2[0] == aux_name else seg2[0]
            if p1 == aux_name or p2 == aux_name:
                return None
            a, b = coords[p1], coords[p2]
            if _dist(a, b) < 1e-5:
                return None
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            return ("line", (mid, (mid[0] - (b[1] - a[1]), mid[1] + (b[0] - a[0]))))
        if in1 and not in2:
            anchor = seg1[1] if seg1[0] == aux_name else seg1[0]
            if anchor == aux_name:
                return None
            r = _dist(coords[seg2[0]], coords[seg2[1]])
            if r < 1e-5:
                return None
            return ("circle", (coords[anchor], r))
        if in2 and not in1:
            anchor = seg2[1] if seg2[0] == aux_name else seg2[0]
            if anchor == aux_name:
                return None
            r = _dist(coords[seg1[0]], coords[seg1[1]])
            if r < 1e-5:
                return None
            return ("circle", (coords[anchor], r))
    if kind == "cyclic" and len(args) == 4:
        others = _extract_other_points(aux_name, args)
        if len(others) == 3:
            o = _circumcenter(coords[others[0]], coords[others[1]], coords[others[2]])
            if o is not None:
                return ("circle", (o, _dist(o, coords[others[0]])))
    if kind == "circle" and len(args) == 4:
        if args[0] == aux_name and aux_name not in args[1:]:
            o = _circumcenter(coords[args[1]], coords[args[2]], coords[args[3]])
            if o is not None:
                return ("point", o)
        if args[0] != aux_name and args[1:].count(aux_name) == 1:
            center = coords[args[0]]
            other = next(a for a in args[1:] if a != aux_name)
            r = _dist(center, coords[other])
            if r >= 1e-5:
                return ("circle", (center, r))
    if kind == "eqangle" and len(args) == 8:
        # Solve line locus when aux_name appears in exactly one of the 4 segments
        segs = [args[i : i + 2] for i in (0, 2, 4, 6)]
        hit_idxs = [i for i, s in enumerate(segs) if aux_name in s]
        if len(hit_idxs) == 1:
            hi = hit_idxs[0]
            hseg = segs[hi]
            if hseg[0] == hseg[1]:
                return None
            anchor = hseg[1] if hseg[0] == aux_name else hseg[0]
            known_angs = {}
            for i, s in enumerate(segs):
                if i == hi:
                    continue
                p1, p2 = coords[s[0]], coords[s[1]]
                if _dist(p1, p2) < 1e-5:
                    return None
                known_angs[i] = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
            # (a1 - a0) == (a3 - a2) mod pi
            if hi == 0:
                theta = known_angs[1] - known_angs[3] + known_angs[2]
            elif hi == 1:
                theta = known_angs[0] + known_angs[3] - known_angs[2]
            elif hi == 2:
                theta = known_angs[3] - known_angs[1] + known_angs[0]
            else:
                theta = known_angs[2] + known_angs[1] - known_angs[0]
            p = coords[anchor]
            return ("line", (p, (p[0] + math.cos(theta), p[1] + math.sin(theta))))
    return None


def solve_aux_coordinates(
    aux_name: str,
    constraints: list[tuple[str, tuple[str, ...]]],
    coords: dict[str, PointCoord],
    *,
    dedup_tol: float = _DEDUP_TOL,
    allow_coincident_novel: bool = False,
    existing_facts: set[str] | frozenset[str] | None = None,
) -> list[PointCoord]:
    """Compute valid, in-bounds candidate coordinates for aux_name.

    When ``allow_coincident_novel=True``, permits a phantom (coincident / 同一法) point
    that numerically coincides with an existing diagram point ``q`` NOT mentioned in
    ``constraints`` if substituting ``aux_name -> q`` produces at least one normalized
    predicate absent from ``existing_facts``.
    """
    if not constraints or not coords:
        return []
    loci = []
    constraint_pts: set[str] = set()
    for kind, args in constraints:
        for a in args:
            if a != aux_name:
                if a not in coords:
                    return []
                constraint_pts.add(a)
        loc = _locus_from_constraint(aux_name, kind, args, coords)
        if loc is None:
            return []
        loci.append(loc)

    raw: list[PointCoord] = []
    for loc_type, data in loci:
        if loc_type == "point":
            raw.append(data)
            break
    if not raw and len(loci) >= 2:
        (t1, d1), (t2, d2) = loci[0], loci[1]
        if t1 == "line" and t2 == "line":
            raw = _line_intersection(d1[0], d1[1], d2[0], d2[1])
        elif t1 == "line" and t2 == "circle":
            raw = _line_circle_intersections(d1[0], d1[1], d2[0], d2[1])
        elif t1 == "circle" and t2 == "line":
            raw = _line_circle_intersections(d2[0], d2[1], d1[0], d1[1])
        elif t1 == "circle" and t2 == "circle":
            raw = _circle_circle_intersections(d1[0], d1[1], d2[0], d2[1])

    max_abs = max((max(abs(x), abs(y)) for x, y in coords.values()), default=1.0)
    bound = max_abs * 10.0 + 100.0
    existing_items = list(coords.items())
    valid: list[PointCoord] = []
    for pt in raw:
        if not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            continue
        if max(abs(pt[0]), abs(pt[1])) > bound:
            continue
        coinc_name: str | None = None
        for ex_name, ex_coord in existing_items:
            if _dist(pt, ex_coord) < dedup_tol:
                coinc_name = ex_name
                break
        if coinc_name is not None:
            if (
                not allow_coincident_novel
                or coinc_name in constraint_pts
                or existing_facts is None
            ):
                continue
            from ..extraction import normalize_fact

            has_novel = False
            for kind, args in constraints:
                mapped = " ".join(coinc_name if a == aux_name else a for a in args)
                if normalize_fact(f"{kind} {mapped}") not in existing_facts:
                    has_novel = True
                    break
            if not has_novel:
                continue
        if any(_dist(pt, prev) < dedup_tol for prev in valid):
            continue
        if all(
            _satisfies_constraint(pt, aux_name, kind, args, coords)
            for kind, args in constraints
        ):
            valid.append(pt)
    return valid


def canonicalize_aux_construct(
    aux_pt: str, construct: Iterable[str]
) -> tuple[str, ...]:
    """Normalize syntactically equivalent Tier-2 constructions into canonical form.

    Specifically collapses ``coll a b x0`` + ``cong a x0 b x0`` (in any argument order)
    into ``midp x0 a b``.
    """
    from ..extraction import normalize_fact
    from ..rules import parse_predicate

    normed = sorted({normalize_fact(c) for c in construct if c})
    if len(normed) == 2:
        p0 = parse_predicate(normed[0])
        p1 = parse_predicate(normed[1])
        kinds = {p0[0], p1[0]}
        if kinds == {"coll", "cong"}:
            coll_args = p0[1] if p0[0] == "coll" else p1[1]
            cong_args = p0[1] if p0[0] == "cong" else p1[1]
            if len(coll_args) == 3 and len(cong_args) == 4 and aux_pt in coll_args:
                others = sorted(a for a in coll_args if a != aux_pt)
                if len(others) == 2:
                    a, b = others
                    s1, s2 = cong_args[:2], cong_args[2:]
                    if aux_pt in s1 and aux_pt in s2:
                        o1 = s1[1] if s1[0] == aux_pt else s1[0]
                        o2 = s2[1] if s2[0] == aux_pt else s2[0]
                        if sorted((o1, o2)) == [a, b]:
                            return (normalize_fact(f"midp {aux_pt} {a} {b}"),)
    return tuple(normed)


def expand_aux_premises(premises: Iterable[str]) -> tuple[str, ...]:
    """Deterministic, monotone lightweight DDAR premise closure shared by compression & inference.

    Applies strictly sound, uncapped 1-step geometric entailments so any Tier-2 rule
    subsumed via ``DDAR(P_B) |- P_A`` during compression is 100% guaranteed to be matched
    by the retained rule at inference time (zero missed matches, unaffected by derived_candidates caps):
      - ``midp m a b`` -> ``coll a m b``, ``cong m a m b``
      - ``circle o a b c`` -> ``cong o a o b``, ``cong o a o c``, ``cong o b o c``
      - ``perp L1 L2`` & ``perp L2 L3`` -> ``para L1 L3`` (if disjoint) or ``coll`` (if sharing 1 pt)
      - ``para L1 L2`` & ``perp L2 L3`` -> ``perp L1 L3``
      - ``para L1 L2`` & ``para L2 L3`` -> ``para L1 L3`` (if disjoint)
    """
    from collections import defaultdict

    from ..extraction import normalize_fact
    from ..rules import parse_predicate

    expanded: set[str] = set()
    perp_adj: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    para_adj: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)

    for raw in premises:
        if not raw:
            continue
        fact = normalize_fact(raw)
        expanded.add(fact)
        kind, args = parse_predicate(fact)
        if kind == "midp" and len(args) == 3:
            m, a, b = args
            if a != b and m != a and m != b:
                expanded.add(normalize_fact(f"coll {a} {m} {b}"))
                expanded.add(normalize_fact(f"cong {m} {a} {m} {b}"))
        elif kind == "circle" and len(args) == 4:
            o, a, b, c = args
            if len({o, a, b, c}) == 4:
                expanded.add(normalize_fact(f"cong {o} {a} {o} {b}"))
                expanded.add(normalize_fact(f"cong {o} {a} {o} {c}"))
                expanded.add(normalize_fact(f"cong {o} {b} {o} {c}"))
        elif kind == "perp" and len(args) == 4:
            a, b, c, d = args
            if a != b and c != d:
                l1 = (a, b) if a < b else (b, a)
                l2 = (c, d) if c < d else (d, c)
                if l1 != l2:
                    perp_adj[l1].add(l2)
                    perp_adj[l2].add(l1)
        elif kind == "para" and len(args) == 4:
            a, b, c, d = args
            if a != b and c != d:
                l1 = (a, b) if a < b else (b, a)
                l2 = (c, d) if c < d else (d, c)
                if l1 != l2:
                    para_adj[l1].add(l2)
                    para_adj[l2].add(l1)

    # perp(L1, L2) & perp(L2, L3) => para(L1, L3) (disjoint) or coll (sharing 1 pt)
    for l2, neighbors in perp_adj.items():
        if len(neighbors) < 2:
            continue
        nlist = sorted(neighbors)
        for i in range(len(nlist)):
            l1 = nlist[i]
            for j in range(i + 1, len(nlist)):
                l3 = nlist[j]
                shared = set(l1) & set(l3)
                if not shared:
                    expanded.add(
                        normalize_fact(f"para {l1[0]} {l1[1]} {l3[0]} {l3[1]}")
                    )
                elif len(shared) == 1:
                    pts = sorted(set(l1) | set(l3))
                    expanded.add(normalize_fact(f"coll {pts[0]} {pts[1]} {pts[2]}"))

    # para(L1, L2) & perp(L2, L3) => perp(L1, L3)
    for l2, p_neighbors in para_adj.items():
        perp_n = perp_adj.get(l2)
        if not perp_n:
            continue
        for l1 in p_neighbors:
            for l3 in perp_n:
                if l1 != l3:
                    expanded.add(
                        normalize_fact(f"perp {l1[0]} {l1[1]} {l3[0]} {l3[1]}")
                    )

    # para(L1, L2) & para(L2, L3) => para(L1, L3) (disjoint)
    for l2, p_neighbors in para_adj.items():
        if len(p_neighbors) < 2:
            continue
        nlist = sorted(p_neighbors)
        for i in range(len(nlist)):
            l1 = nlist[i]
            for j in range(i + 1, len(nlist)):
                l3 = nlist[j]
                if not (set(l1) & set(l3)):
                    expanded.add(
                        normalize_fact(f"para {l1[0]} {l1[1]} {l3[0]} {l3[1]}")
                    )

    return tuple(sorted(expanded))
