"""Remove premises using exact geometric identities over existing points."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

from ..rules import canonical, is_point, parse_predicate
from .guards import (
    angle_defined_by_slope_classes,
    distinct_pairs,
    entailed_distance_pairs,
    slope_guard_entailed,
    trim_native_angle_guards,
)
from .model import Rule

LENGTH = {"cong", "eqratio"}
DIRECTION = {"para", "perp", "eqangle"}
LINEAR_CONCLUSIONS = LENGTH | DIRECTION | {"coll", "cyclic"}
HALF_TURN = ("", "")
_LOG_TWO = ("", "log(2)")


def _pair(a, b):
    return tuple(sorted((a, b)))


def linear_row(terms):
    coefficients = Counter()
    for key, value in terms:
        coefficients[key] += value
    return {key: value for key, value in coefficients.items() if value}


class LinearBasis:
    def __init__(self, *, modular=False, integer_pivots=False):
        self.rows = {}
        self.support = {}
        self.modular = modular
        self.integer_pivots = integer_pivots
        self._ordered_pivots = None

    @staticmethod
    def _subtract(row, pivot, scale):
        for key, value in pivot.items():
            remaining = row.get(key, 0) - scale * value
            if remaining:
                row[key] = remaining
            else:
                row.pop(key, None)

    def reduce(self, equation):
        return self.reduce_with_support(equation)[0]

    def reduce_with_support(self, equation, support=0):
        row = dict(equation)
        if self._ordered_pivots is None:
            self._ordered_pivots = tuple(sorted(self.rows, reverse=self.modular))
        for key in self._ordered_pivots:
            if key in row:
                pivot = self.rows[key]
                scale = row[key] // pivot[key] if self.integer_pivots else row[key]
                if scale:
                    self._subtract(row, pivot, scale)
                    support |= self.support.get(key, 0)
        if self.modular and HALF_TURN in row:
            row[HALF_TURN] %= 2
            if not row[HALF_TURN]:
                del row[HALF_TURN]
        return row, support

    def add(self, equation, support=0):
        if self.integer_pivots:
            self._add_integer_direction(equation, support)
            return
        row, support = self.reduce_with_support(equation, support)
        if not row:
            return
        pivot = max(row) if self.modular else min(row)
        if self.modular:
            # Direction equations are modulo pi. Dividing by 2 would pick an
            # unjustified branch, so eliminate only with unit pivots.
            if pivot == HALF_TURN or abs(row[pivot]) != 1:
                return
            multiplier = 1 if row[pivot] == 1 else -1
        elif row[pivot] == 1:
            multiplier = 1
        elif row[pivot] == -1:
            multiplier = -1
        else:
            multiplier = Fraction(1, row[pivot])
        self.rows[pivot] = (
            row
            if multiplier == 1
            else {key: value * multiplier for key, value in row.items()}
        )
        self._ordered_pivots = None
        if support:
            self.support[pivot] = support

    def _add_integer_direction(self, equation, support):
        # Integer row swaps and subtractions preserve every solution modulo pi.
        # Never divide an equation by a pivot larger than one.
        row = dict(equation)
        while row:
            pivot = max(row)
            if pivot == HALF_TURN:
                return
            previous = self.rows.get(pivot)
            if previous is not None:
                scale = row[pivot] // previous[pivot]
                if scale:
                    self._subtract(row, previous, scale)
                    support |= self.support.get(pivot, 0)
                if pivot not in row:
                    continue
            elif row[pivot] < 0:
                row = {key: -value for key, value in row.items()}
            self.rows[pivot] = row
            if previous is None:
                self._ordered_pivots = None
            support, self.support[pivot] = self.support.get(pivot, 0), support
            row = dict(previous) if previous is not None else {}


def segment_equation(kind, args):
    if kind not in LENGTH | DIRECTION:
        return None
    segments = tuple(_pair(a, b) for a, b in zip(args[::2], args[1::2]))
    if any(a == b for a, b in segments):
        return None
    weights = (1, -1) if len(segments) == 2 else (1, -1, -1, 1)
    equation = linear_row(zip(segments, weights, strict=True))
    if kind == "perp":
        equation[HALF_TURN] = -1
    return segments, equation


def cancel_repeated_ratio_segments(rule: Rule) -> Rule:
    """Write a ratio that cancels to two segments as an equal-length premise.

    Keep every original variable bound and require the cancelled segment to be
    nonzero independently of the ratio. Preserve guard and premise order.
    """
    premises = [parse_predicate(fact) for fact in rule.premises]
    uses = Counter(
        point for _, args in premises for point in set(args) if is_point(point)
    )
    distance_domains = []
    for kind, args in premises:
        encoded = segment_equation(kind, args) if kind in LENGTH else None
        distance_domains.append(set(encoded[0]) if encoded else set())
    domain = Counter(pair for segments in distance_domains for pair in segments)
    guarded = {
        _pair(*args)
        for kind, args in map(parse_predicate, rule.guards)
        if kind == "diff" and len(args) == 2
    }
    rewritten = []
    replaced = False
    for i, (kind, args) in enumerate(premises):
        fact = rule.premises[i]
        if kind == "eqratio" and distance_domains[i]:
            segments, row = segment_equation(kind, args)
            # Both lengths are positive, so equality of their squares
            # is equivalent to equality of the lengths themselves.
            if sorted(row.values()) in ([-1, 1], [-2, 2]):
                retained = set(row)
                removed_points = set(args) - set().union(*retained)
                if all(uses[p] >= 2 for p in removed_points) and all(
                    pair in guarded or domain[pair] >= 2
                    for pair in set(segments) - retained
                ):
                    for point in removed_points:
                        uses[point] -= 1
                    for pair in set(segments) - retained:
                        domain[pair] -= 1
                    left, right = sorted(retained)
                    fact = " ".join(("cong", *left, *right))
                    replaced = True
        rewritten.append(fact)
    if not replaced:
        return rule
    unique = {}
    for fact in rewritten:
        unique.setdefault(canonical(fact), fact)
    return rule._replace(premises=tuple(unique.values()))


def cancel_repeated_angle_segments(rule: Rule) -> Rule:
    """Write cancellable angles at one vertex as an equivalent collinearity."""
    guards = [parse_predicate(guard) for guard in rule.guards]
    defined = {
        canonical(" ".join(("eqangle", *args)))
        for kind, args in guards
        if kind == "angle_defined" and len(args) == 8
    }
    independent = [
        (kind, args)
        for kind, args in map(parse_predicate, rule.premises)
        if kind in {"cong", "eqratio", "perp", "npara"}
    ]
    distinct = {
        _pair(*args) for kind, args in guards if kind == "diff" and len(args) == 2
    }
    for kind, args in independent:
        if kind in LENGTH:
            encoded = segment_equation(kind, args)
            if encoded is not None:
                distinct.update(encoded[0])
    nonparallel = {
        frozenset((_pair(*args[:2]), _pair(*args[2:])))
        for kind, args in (*independent, *guards)
        if kind in {"perp", "npara"} and len(args) == 4
    }
    noncollinear = {
        frozenset(args)
        for kind, args in guards
        if kind == "ncoll" and len(set(args)) == 3
    }
    if not (defined or nonparallel or noncollinear):
        return rule
    uses = Counter(
        point
        for fact in rule.premises
        for point in set(parse_predicate(fact)[1])
        if is_point(point)
    )
    rewritten = []
    for fact in rule.premises:
        kind, args = parse_predicate(fact)
        if kind == "eqangle":
            equation = segment_equation(kind, args)
            if equation is not None:
                segments, row = equation
                if sorted(row.values()) == [-1, 1]:
                    left, right = sorted(row)
                    points = set(left) | set(right)
                    removed_points = set(args) - points
                    if len(points) == 3 and all(uses[p] >= 2 for p in removed_points):
                        endpoints = tuple(sorted(set(left) ^ set(right)))
                        # The cancelled line must be nonzero and the original
                        # angle must still have at least two nonparallel slopes.
                        angle_defined = canonical(fact) in defined or any(
                            frozenset((cancelled, retained)) in nonparallel
                            or frozenset(cancelled + retained) in noncollinear
                            for cancelled in set(segments) - set(row)
                            for retained in row
                        )
                        if endpoints in distinct and angle_defined:
                            fact = " ".join(("coll", *sorted(points)))
                            for point in removed_points:
                                uses[point] -= 1
        rewritten.append(fact)
    if tuple(rewritten) == rule.premises:
        return rule
    unique = {}
    for fact in rewritten:
        unique.setdefault(canonical(fact), fact)
    return rule._replace(premises=tuple(unique.values()))


def point_equation(kind, args):
    if kind == "cong":
        a, b, c, d = args
        return "square", linear_row(((_pair(a, b), 1), (_pair(c, d), -1)))
    if kind == "perp":
        a, b, c, d = args
        return "square", linear_row(
            (_pair(x, y), weight)
            for x, y, weight in ((b, c, 1), (a, d, 1), (b, d, -1), (a, c, -1))
            if x != y
        )
    if kind in {"coll", "para"}:
        if kind == "coll":
            a, b, d = args
            c = a
        else:
            a, b, c, d = args
        return "area", linear_row(
            (_pair(x, y), weight if x < y else -weight)
            for x, y, weight in ((b, d, 1), (b, c, -1), (a, d, -1), (a, c, 1))
            if x != y
        )
    return None


def _midpoint_area_rows(m, a, b, points):
    for point in points:
        yield linear_row(
            (_pair(vertex, point), weight if vertex < point else -weight)
            for vertex, weight in ((m, 2), (a, -1), (b, -1))
            if vertex != point
        )


def midpoint_length_rows(m, a, b):
    # Each half-segment has log length log(|AB|) - log(2).
    for endpoint in (a, b):
        yield {_pair(m, endpoint): 1, _pair(a, b): -1, _LOG_TWO: 1}


def equal_orientation_support(left, right, facts):
    """Find an exact positive ratio between two signed triangle areas."""
    parsed = tuple(map(parse_predicate, facts))
    points = sorted(
        {*left, *right, *(p for _, args in parsed for p in args if is_point(p))}
    )
    basis = LinearBasis()
    for index, (kind, args) in enumerate(parsed):
        if kind in {"coll", "para"}:
            basis.add(point_equation(kind, args)[1], 1 << index)
        elif kind == "midp" and len(set(args)) == 3:
            for row in _midpoint_area_rows(*args, points):
                basis.add(row, 1 << index)

    a, used_a = basis.reduce_with_support(point_equation("coll", left)[1])
    b, used_b = basis.reduce_with_support(point_equation("coll", right)[1])
    if not a or a.keys() != b.keys():
        return None
    anchor = next(iter(a))
    scale = Fraction(a[anchor], b[anchor])
    if scale <= 0 or any(a[key] != scale * b[key] for key in a):
        return None
    return tuple(fact for i, fact in enumerate(facts) if (used_a | used_b) & (1 << i))


def build_geometry_basis(kind, args):
    if (
        kind in {"simtri", "simtrir", "contri", "contrir"}
        and len(args) == 6
        and len(set(args[:3])) == 3
        and len(set(args[3:])) == 3
    ):
        a, b, c, p, q, r = args
        if kind in {"simtri", "contri"}:
            yield "eqangle", (a, b, a, c, p, q, p, r)
            yield "eqangle", (b, c, b, a, q, r, q, p)
            yield "eqangle", (c, a, c, b, r, p, r, q)
        else:
            yield "eqangle", (a, b, a, c, p, r, p, q)
            yield "eqangle", (b, c, b, a, q, p, q, r)
            yield "eqangle", (c, a, c, b, r, q, r, p)
        if kind in {"contri", "contrir"}:
            yield "cong", (a, b, p, q)
            yield "cong", (b, c, q, r)
            yield "cong", (c, a, r, p)
        return
    if len(set(args)) != len(args):
        return
    if kind in {"coll", "midp"}:
        a, b, c = args
        yield "para", (a, b, a, c)
        yield "para", (a, b, b, c)
        if kind == "midp":
            yield "cong", (a, b, a, c)
            yield "coll", args
    elif kind == "cyclic":
        for a, b in combinations(args, 2):
            p, q = (point for point in args if point not in (a, b))
            yield "eqangle", (p, a, p, b, q, a, q, b)
    elif kind == "circle":
        a, b, c, d = args
        yield "cong", (a, b, a, c)
        yield "cong", (a, b, a, d)


def _equations(kind, args):
    equation = segment_equation(kind, args)
    if equation is not None:
        yield ("length" if kind in LENGTH else "direction"), equation[1]
    equation = point_equation(kind, args)
    if equation is not None:
        yield equation


def triangle_guards(rule):
    triangles = {
        args
        for kind, args in map(parse_predicate, rule.guards)
        if kind == "ncoll" and len(set(args)) == 3
    }
    triangles.update(
        args[:3]
        for kind, args in map(parse_predicate, rule.premises)
        if kind == "cyclic" and len(set(args)) == 4
    )
    return triangles


def triangle_ratio_premises(rule, *, domain=None):
    """Expand side equations when both triangles have defined side lengths."""
    for kind, points in map(parse_predicate, rule.premises):
        if kind not in {"simtri", "simtrir", "contri", "contrir"} or len(points) != 6:
            continue
        if domain is None:
            domain = conclusion_domain(rule)
        left, right = points[:3], points[3:]
        sides = tuple(zip(combinations(left, 2), combinations(right, 2), strict=True))
        if not all(
            _pair(*side) in domain and side[0] != side[1]
            for pair in sides
            for side in pair
        ):
            continue
        if kind in {"contri", "contrir"}:
            for a, b in sides:
                yield " ".join(("cong", *a, *b))
        else:
            for (a, b), (c, d) in combinations(sides, 2):
                yield " ".join(("eqratio", *a, *c, *b, *d))


def _sine_equations(triangles, direction):
    """On a noncollinear triangle, each side is proportional to the sine opposite."""

    def angle(a, b):
        row = direction.reduce(linear_row(((a, 1), (b, -1))))
        constant = row.pop(HALF_TURN, 0)
        forward = tuple(sorted(row.items()))
        reverse = tuple((key, -value) for key, value in forward)
        return min(forward, reverse), constant

    for a, b, c in sorted(triangles):
        sides = (_pair(b, c), _pair(a, c), _pair(a, b))
        angles = [angle(sides[(i + 1) % 3], sides[(i + 2) % 3]) for i in range(3)]
        for i in (1, 2):
            yield linear_row(
                (
                    ((0, sides[0]), 1),
                    ((0, sides[i]), -1),
                    ((1, angles[0]), -1),
                    ((1, angles[i]), 1),
                )
            )


@lru_cache(maxsize=64)
def _sine_direction_equations(non_length_premises, triangles):
    direction = conclusion_basis(non_length_premises, "direction", True, False, ())
    return tuple(_sine_equations(triangles, direction))


@lru_cache(maxsize=64)
def _sine_length_basis(premises, triangles):
    non_length = tuple(
        fact for fact in premises if parse_predicate(fact)[0] not in LENGTH
    )
    base_len = conclusion_basis(premises, "length", True, False, ())
    lengths = LinearBasis()
    for pivot, row in base_len.rows.items():
        lengths.rows[(0, pivot)] = {(0, key): value for key, value in row.items()}
    for row in _sine_direction_equations(non_length, triangles):
        lengths.add(row)
    return lengths


def _sine_ratio_holds(rule, kind, args):
    triangles = frozenset(triangle_guards(rule))
    if not triangles:
        return False
    goal = segment_equation(kind, args)
    if goal is None:
        return False
    lengths = _sine_length_basis(rule.premises, triangles)
    return not lengths.reduce(
        {(0, segment): weight for segment, weight in goal[1].items()}
    )


def _priority(fact):
    kind, args = parse_predicate(fact)
    return kind in LENGTH | DIRECTION | {"coll"}, len(set(args))


def _conclusion_support(
    rule: Rule,
    *,
    native_ar: bool = False,
    direction_perp: bool = False,
    integer_pivots: bool = False,
    midpoint_identities: bool = False,
) -> tuple[str, ...] | None:
    """Find a linear witness for the equation, independently of its domain."""
    if len(rule.conclusions) != 1:
        return None
    goal = rule.conclusions[0]
    kind, args = parse_predicate(goal)
    if kind == "para" and not native_ar:
        return None
    if kind in {"eqratio", "eqangle"} or (
        native_ar
        and (
            (kind == "para" and not midpoint_identities)
            or (kind == "perp" and direction_perp)
        )
    ):
        encoded = segment_equation(kind, args)
        target = (
            ("length" if kind == "eqratio" else "direction", encoded[1])
            if encoded is not None
            else None
        )
    else:
        target = point_equation(kind, args)
    if target is None:
        return None
    if not target[1]:
        return () if native_ar else None
    family, equation = target
    points = (
        tuple(
            sorted(
                set(args).union(*(parse_predicate(fact)[1] for fact in rule.premises))
            )
        )
        if midpoint_identities and family in {"square", "area"}
        else ()
    )
    basis = conclusion_basis(rule.premises, family, native_ar, integer_pivots, points)
    remainder, support = basis.reduce_with_support(equation)
    if remainder:
        return None
    return tuple(fact for i, fact in enumerate(rule.premises) if support & (1 << i))


@lru_cache(maxsize=4096)
def _premise_equations(fact, family, native_ar):
    """Share sparse premise rows between different leave-one bases."""
    predicate = parse_predicate(fact)
    if family in {"length", "direction"}:
        rows = []
        if (
            native_ar
            and family == "length"
            and predicate[0] == "midp"
            and len(set(predicate[1])) == 3
        ):
            rows.extend(midpoint_length_rows(*predicate[1]))
        candidates = (
            (predicate, *build_geometry_basis(*predicate))
            if native_ar
            and predicate[0]
            in {
                "coll",
                "midp",
                "cyclic",
                "circle",
                "simtri",
                "simtrir",
                "contri",
                "contrir",
            }
            else (predicate,)
        )
        kinds = LENGTH if family == "length" else DIRECTION
        for candidate in candidates:
            if candidate[0] in kinds:
                encoded = segment_equation(*candidate)
                if encoded is not None:
                    rows.append(encoded[1])
        return tuple(rows)
    return tuple(
        equation[1]
        for candidate in (predicate, *build_geometry_basis(*predicate))
        if (equation := point_equation(*candidate)) is not None
        and equation[0] == family
    )


@lru_cache(maxsize=64)
def conclusion_basis(premises, family, native_ar, integer_pivots, points):
    # Reduction reads these rows without mutating them, so adjacent goals
    # can reuse the basis while retaining their own support and domain checks.
    basis = LinearBasis(
        modular=family == "direction",
        integer_pivots=integer_pivots and family == "direction",
    )
    for index, fact in enumerate(premises):
        for equation in _premise_equations(fact, family, native_ar):
            basis.add(equation, 1 << index)
        if points:
            kind, midpoint = parse_predicate(fact)
            if kind != "midp" or len(set(midpoint)) != 3:
                continue
            m, a, b = midpoint
            if family == "area":
                for row in _midpoint_area_rows(m, a, b, points):
                    basis.add(row, 1 << index)
                continue
            for point in points:
                # Apollonius's identity for squared distances to a midpoint.
                terms = ((m, point, 4), (a, point, -2), (b, point, -2), (a, b, 1))
                basis.add(
                    linear_row((_pair(x, y), scale) for x, y, scale in terms if x != y),
                    1 << index,
                )
    return basis


def conclusion_domain(rule):
    domain = distinct_pairs(rule)
    domain.update(
        _pair(a, b)
        for predicate, points in map(parse_predicate, rule.premises)
        if predicate == "midp" and len(points) == 3
        for a, b in combinations(points, 2)
    )
    domain.update(
        _pair(*points)
        for predicate, points in map(parse_predicate, rule.guards)
        if predicate == "diff" and len(points) == 2
    )
    domain.update(entailed_distance_pairs(rule.premises, rule.guards))
    return domain


def _inscribed_angles_prove_cyclic(rule, points):
    if len(points) != 4 or len(set(points)) != 4:
        return False
    domain = conclusion_domain(rule)
    for predicate, args in map(parse_predicate, rule.premises):
        if predicate == "cyclic" and len(set(args)) == 4:
            domain.update(combinations(sorted(args), 2))
    if not set(combinations(sorted(points), 2)) <= domain:
        return False
    for triangle in sorted(triangle_guards(rule)):
        if not set(triangle) <= set(points):
            continue
        [other] = set(points) - set(triangle)
        for a, b in combinations(triangle, 2):
            [vertex] = set(triangle) - {a, b}
            angle = f"eqangle {vertex} {a} {vertex} {b} {other} {a} {other} {b}"
            obligation = rule._replace(conclusions=(angle,))
            if (
                _conclusion_support(obligation, native_ar=True, integer_pivots=True)
                is not None
            ):
                return True
    return False


def _has_slope_guard(rule: Rule, kind: str, args: tuple[str, ...], domain) -> bool:
    if len(args) != 4:
        return False
    u, v = _pair(args[0], args[1]), _pair(args[2], args[3])
    if u not in domain or v not in domain:
        return False
    target_pair = tuple(sorted((u, v)))
    for guard in rule.guards:
        gkind, gargs = parse_predicate(guard)
        if gkind == kind and len(gargs) == 4:
            gu, gv = _pair(gargs[0], gargs[1]), _pair(gargs[2], gargs[3])
            if tuple(sorted((gu, gv))) == target_pair:
                return True
    return slope_guard_entailed(
        rule.premises,
        rule.guards,
        kind,
        args,
        domain=domain,
    )


def check_linear_conclusion(rule: Rule, *, allow_sine: bool = True) -> bool:
    """Check an AR step against its stated facts and explicit conditions."""
    if len(rule.conclusions) != 1:
        return False
    goal = rule.conclusions[0]
    kind, args = parse_predicate(goal)
    if kind == "cyclic":
        return _inscribed_angles_prove_cyclic(rule, args)
    domain = conclusion_domain(rule)
    requirement = distinct_pairs(rule._replace(premises=rule.conclusions, guards=()))
    if not (requirement <= domain):
        return False
    support = _conclusion_support(rule, native_ar=True)
    if support is None and kind in DIRECTION:
        support = _conclusion_support(
            rule,
            native_ar=True,
            direction_perp=kind == "perp",
            integer_pivots=True,
        )
    if support is None and kind in {"para", "perp"} and len(args) == 4:
        u, v = _pair(args[0], args[1]), _pair(args[2], args[3])
        if u != v:
            basis = conclusion_basis(rule.premises, "direction", True, True, ())
            if not basis.reduce({u: 2, v: -2}) and _has_slope_guard(
                rule,
                "npara" if kind == "perp" else "nperp",
                args,
                domain,
            ):
                support = ()
    if support is None and kind == "cong":
        # Congruence is also equality of positive segment lengths, so ratios
        # can prove it even when the squared-length equations cannot.
        target = segment_equation(kind, args)
        if target is not None:
            lengths = conclusion_basis(rule.premises, "length", False, False, ())
            if not lengths.reduce(target[1]):
                support = ()
    if support is None and kind == "coll" and len(set(args)) == 3:
        a, b, c = args
        # Parallel nonzero segments that share a point lie on the same line.
        parallel = rule._replace(conclusions=(f"para {a} {b} {a} {c}",))
        support = _conclusion_support(parallel, native_ar=True, integer_pivots=True)
        if support is None:
            basis = conclusion_basis(rule.premises, "direction", True, True, ())
            for s1, s2 in (
                ((a, b), (a, c)),
                ((a, b), (b, c)),
                ((a, c), (b, c)),
            ):
                if not basis.reduce(
                    {_pair(*s1): 2, _pair(*s2): -2}
                ) and _has_slope_guard(
                    rule,
                    "nperp",
                    (*s1, *s2),
                    domain,
                ):
                    support = ()
                    break
    if (
        support is None
        and kind in {"coll", "cong", "para", "perp"}
        and any(fact.startswith("midp ") for fact in rule.premises)
    ):
        support = _conclusion_support(rule, native_ar=True, midpoint_identities=True)
    if (
        support is None
        and allow_sine
        and kind in LENGTH
        and _sine_ratio_holds(rule, kind, args)
    ):
        support = ()
    if support is None and kind == "eqratio":
        side_equations = tuple(triangle_ratio_premises(rule, domain=domain))
        if side_equations:
            support = _conclusion_support(
                rule._replace(premises=(*rule.premises, *side_equations)),
                native_ar=True,
            )
    if support is None:
        return False
    if kind == "eqangle":
        segments = {_pair(a, b) for a, b in zip(args[::2], args[1::2], strict=True)}
        for predicate, points in map(parse_predicate, (*rule.premises, *rule.guards)):
            if predicate in {"eqangle", "angle_defined"} and (
                canonical(" ".join(("eqangle", *points))) == canonical(goal)
            ):
                break
            if (
                predicate in {"perp", "npara"}
                and len(points) == 4
                and {
                    _pair(a, b) for a, b in zip(points[::2], points[1::2], strict=True)
                }
                <= segments
            ):
                break
            if (
                predicate == "ncoll"
                and len(set(points)) == 3
                and sum(_pair(a, b) in segments for a, b in combinations(points, 2))
                >= 2
            ):
                break
            if (
                predicate == "cyclic"
                and len(set(points)) == 4
                and any(
                    sum(_pair(a, b) in segments for a, b in combinations(tri, 2)) >= 2
                    for tri in combinations(points, 3)
                )
            ):
                break
            if (
                predicate == "circle"
                and len(points) == 4
                and len(set(points[1:])) == 3
                and sum(_pair(a, b) in segments for a, b in combinations(points[1:], 2))
                >= 2
            ):
                break
            if (
                predicate in {"simtri", "simtrir", "contri", "contrir"}
                and len(points) == 6
                and any(
                    len(set(tri)) == 3
                    and sum(_pair(a, b) in segments for a, b in combinations(tri, 2))
                    >= 2
                    for tri in (points[:3], points[3:])
                )
            ):
                break
        else:
            guard = " ".join(("angle_defined", *args))
            guarded = rule._replace(guards=(*rule.guards, guard))
            if guard in trim_native_angle_guards(guarded).guards and not (
                angle_defined_by_slope_classes(rule.premises, rule.guards, args)
            ):
                return False
    return True


def reduce_premises(rule: Rule) -> Rule:
    bases = {
        "direction": LinearBasis(modular=True),
        "length": LinearBasis(),
        "square": LinearBasis(),
        "area": LinearBasis(),
    }
    defined = set(rule.guards)
    kept, bound = set(), set()
    domain = distinct_pairs(rule._replace(premises=()))
    for guard in rule.guards:
        kind, args = parse_predicate(guard)
        if kind == "diff" and len(args) == 2:
            domain.add(_pair(*args))

    for literal in sorted(rule.premises, key=_priority):
        kind, args = parse_predicate(literal)
        equations = list(_equations(kind, args))
        required = (
            {_pair(a, b) for a, b in combinations(args, 2)}
            if kind in {"coll", "para"}
            else {_pair(a, b) for a, b in zip(args[::2], args[1::2])}
        )
        can_remove = (
            set(args) <= bound
            and required <= domain
            and (kind != "eqangle" or f"angle_defined {' '.join(args)}" in defined)
            and (kind != "para" or f"ncoll {' '.join(args[:3])}" in defined)
        )
        if can_remove and any(not bases[name].reduce(row) for name, row in equations):
            continue
        kept.add(literal)
        bound.update(args)
        domain.update(distinct_pairs(rule._replace(premises=(literal,), guards=())))
        for name, row in equations:
            bases[name].add(row)
        for derived in build_geometry_basis(kind, args):
            for name, row in _equations(*derived):
                if name != "length" or row.keys() <= domain:
                    bases[name].add(row)

    # Direction premises are now fixed. Sine equations can consequently
    # witness length deletions without circular proofs across the two bases.
    reduced = rule._replace(premises=tuple(p for p in rule.premises if p in kept))
    triangles = triangle_guards(reduced)
    if not triangles:
        return reduced
    lengths = LinearBasis()
    for row in _sine_equations(triangles, bases["direction"]):
        lengths.add(row)
    domain = distinct_pairs(
        reduced._replace(
            premises=tuple(
                p for p in reduced.premises if parse_predicate(p)[0] not in LENGTH
            )
        )
    )
    bound = {
        point
        for p in reduced.premises
        if parse_predicate(p)[0] not in LENGTH
        for point in parse_predicate(p)[1]
    }
    for literal in reduced.premises:
        kind, args = parse_predicate(literal)
        if kind not in LENGTH:
            continue
        encoded = segment_equation(kind, args)
        if encoded is None:
            continue
        segments, coefficients = encoded
        row = {(0, key): value for key, value in coefficients.items()}
        if set(segments) <= domain and set(args) <= bound and not lengths.reduce(row):
            kept.remove(literal)
        else:
            lengths.add(row)
            domain.update(segments)
            bound.update(args)
    return rule._replace(premises=tuple(p for p in rule.premises if p in kept))


_CONCL_PRUNE_LINEAR = frozenset({"cong", "eqratio", "para", "perp", "eqangle", "coll"})


def prune_redundant_conclusions(rule: Rule) -> Rule:
    """Drop eqpoint-transfer-redundant and pure-AR-redundant conclusions."""
    if len(rule.conclusions) <= 1:
        return rule

    conclusions = list(rule.conclusions)
    # Step A: drop non-eqpoint conclusions that equal a premise under eqpoint conclusions.
    eqpoint_pairs = [
        tuple(args)
        for kind, args in map(parse_predicate, conclusions)
        if kind == "eqpoint" and len(args) == 2
    ]
    if eqpoint_pairs:
        parent = {}

        def _find(x: str) -> str:
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x

        for a, b in eqpoint_pairs:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        def _subst_fact(fact: str) -> str:
            kind, args = parse_predicate(fact)
            return " ".join((kind, *(_find(a) for a in args)))

        def _subst_canon(fact: str) -> str:
            return canonical(_subst_fact(fact))

        prem_subst = {_subst_canon(p) for p in rule.premises}
        subst_prems = tuple(dict.fromkeys(_subst_fact(p) for p in rule.premises))
        subst_guards = tuple(dict.fromkeys(_subst_fact(g) for g in rule.guards))
        lines: list[set[str]] = []
        for p in subst_prems:
            p_kind, p_args = parse_predicate(p)
            if p_kind in {"coll", "midp"} and len(set(p_args)) == 3:
                lines.append(set(p_args))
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

        def _eqpoint_redundant(conc: str) -> bool:
            if _subst_canon(conc) in prem_subst:
                return True
            sc = _subst_fact(conc)
            sk, sa = parse_predicate(sc)
            if sk == "coll" and (
                len(set(sa)) <= 2 or any(set(sa) <= line for line in lines)
            ):
                return True
            return bool(
                check_linear_conclusion(
                    rule._replace(
                        premises=subst_prems, guards=subst_guards, conclusions=(sc,)
                    )
                )
            )

        filtered = [
            c
            for c in conclusions
            if parse_predicate(c)[0] == "eqpoint" or not _eqpoint_redundant(c)
        ]
        if filtered:
            conclusions = filtered

    if len(conclusions) <= 1:
        return rule._replace(conclusions=tuple(conclusions))

    # Step B: drop pure-linear-AR-redundant conclusions (no Law of Sines).
    def _conc_rank(item):
        idx, fact = item
        kind = parse_predicate(fact)[0]
        if kind == "eqpoint" or kind not in _CONCL_PRUNE_LINEAR:
            tier = 0
        elif kind in {"eqangle", "eqratio"}:
            tier = 2
        else:
            tier = 1
        return (tier, idx)

    ordered = sorted(enumerate(conclusions), key=_conc_rank)
    cur_prems = list(rule.premises)
    kept_indices = set()
    for idx, conc in ordered:
        kind = parse_predicate(conc)[0]
        if (
            kept_indices
            and kind in _CONCL_PRUNE_LINEAR
            and check_linear_conclusion(
                Rule(rule.name, tuple(cur_prems), (conc,), rule.guards),
                allow_sine=False,
            )
        ):
            continue
        kept_indices.add(idx)
        cur_prems.append(conc)

    surviving = tuple(c for idx, c in enumerate(conclusions) if idx in kept_indices)
    if surviving == rule.conclusions:
        return rule
    return rule._replace(conclusions=surviving)
