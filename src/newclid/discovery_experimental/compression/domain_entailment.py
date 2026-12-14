"""Domain, guard-entailment, and rowspace helpers for algebraic rule merging."""

from functools import lru_cache
from itertools import combinations

from ..algebra.predicate_encodings import domain_guards
from ..rules import canonical, is_point, parse_predicate
from .algebra import (
    LENGTH,
    LINEAR_CONCLUSIONS,
    LinearBasis,
    build_geometry_basis,
    check_linear_conclusion,
    conclusion_domain,
    midpoint_length_rows,
    segment_equation,
    triangle_guards,
    triangle_ratio_premises,
)
from .guards import (
    angle_guard_aliases,
    angle_guard_slopes,
    implied_angle_guards,
    slope_guard_entailed,
    with_entailed_distance_guards,
)
from .matching import (
    direction_guard_by_contradiction,
    distinct_by_collision,
    entailed_guards,
    geometric_domain,
    guard_key,
)


def explicit_domain_available(rule, goal):
    kind, args = parse_predicate(goal)
    if kind not in LINEAR_CONCLUSIONS:
        return False
    domain = conclusion_domain(rule)
    triangles = {frozenset(points) for points in triangle_guards(rule)}
    for requirement in domain_guards(goal):
        predicate, points = parse_predicate(requirement)
        if predicate == "diff" and (
            points[0] == points[1] or tuple(sorted(points)) not in domain
        ):
            return False
        if predicate == "ncoll" and frozenset(points) not in triangles:
            return False
    if kind != "eqangle":
        return True
    guard = "angle_defined " + " ".join(args)
    known = tuple(g for g in rule.guards if parse_predicate(g)[0] == "angle_defined")
    known += tuple(
        "angle_defined " + " ".join(points)
        for predicate, points in map(parse_predicate, rule.premises)
        if predicate == "eqangle"
    )
    if any(guard_key(fact) == guard_key(guard) for fact in known):
        return True
    extended = rule._replace(guards=(*rule.guards, *known, guard))
    aliases, _ = angle_guard_aliases(extended)
    key = aliases.get(guard)
    if key is not None:
        directions = set(key)
        if any(fact in aliases and set(aliases[fact]) <= directions for fact in known):
            return True
    return guard in implied_angle_guards(rule._replace(guards=(*rule.guards, guard)))


@lru_cache(maxsize=65536)
def domain_evidence(rule, goal):
    if explicit_domain_available(rule, goal):
        return ()
    kind, args = parse_predicate(goal)
    if kind not in LINEAR_CONCLUSIONS:
        return None
    inferred = geometric_domain(rule)
    domain = conclusion_domain(inferred)
    required = tuple(domain_guards(goal))
    extra = []
    for guard in required:
        predicate, points = parse_predicate(guard)
        if predicate != "diff":
            continue
        pair = tuple(sorted(points))
        if pair[0] == pair[1]:
            return None
        if pair not in domain:
            if not distinct_by_collision(inferred, pair):
                return None
            extra.append(guard)
    if extra:
        inferred = inferred._replace(guards=(*inferred.guards, *extra))
    if explicit_domain_available(inferred, goal):
        return required
    if kind == "eqangle" and len(args) == 8:
        for a, b in combinations(sorted(set(angle_guard_slopes(args))), 2):
            perpendicular = "perp " + " ".join((*a, *b))
            if check_linear_conclusion(inferred._replace(conclusions=(perpendicular,))):
                return required
        if direction_guard_by_contradiction(
            inferred, "angle_defined " + " ".join(args)
        ):
            return required
    if kind == "cyclic" and all(
        direction_guard_by_contradiction(inferred, guard)
        for guard in required
        if guard.startswith("ncoll ")
    ):
        return required
    return None


def unproved_premises(source, target):
    known = {canonical(fact) for fact in source.premises}

    def proved(fact):
        return canonical(fact) in known or check_linear_conclusion(
            source._replace(conclusions=(fact,))
        )

    def implied(fact):
        if proved(fact):
            return True
        kind, points = parse_predicate(fact)
        if kind != "midp" or len(points) != 3 or len(set(points)) != 3:
            return False
        midpoint, left, right = points
        required = {tuple(sorted(pair)) for pair in combinations(points, 2)}
        return required <= conclusion_domain(source) and all(
            map(
                proved,
                (
                    f"coll {midpoint} {left} {right}",
                    f"cong {midpoint} {left} {midpoint} {right}",
                ),
            )
        )

    return tuple(fact for fact in target.premises if not implied(fact))


def basis_signature(basis):
    return tuple(
        (
            pivot,
            tuple(
                sorted(
                    basis.reduce(
                        {key: value for key, value in row.items() if key != pivot}
                    ).items()
                )
            ),
        )
        for pivot, row in sorted(basis.rows.items())
    )


def rowspace_key(
    rule, *, projection=None, triangle_sides=False, midpoint_lengths=False
):
    """Group candidates by length and direction equations over the named points.

    Rational reduction of direction rows is only an index. The proof
    checker still treats angles modulo pi and checks the required domains.
    """
    lengths, directions = LinearBasis(), LinearBasis()
    points = set()
    for kind, args in map(parse_predicate, rule.premises):
        points.update(pt for pt in args if is_point(pt))
        if (
            midpoint_lengths
            and projection in (None, "length")
            and kind == "midp"
            and len(set(args)) == len(args) == 3
        ):
            for row in midpoint_length_rows(*args):
                lengths.add(row)
        for predicate, operands in ((kind, args), *build_geometry_basis(kind, args)):
            equation = segment_equation(predicate, operands)
            if equation is not None:
                if predicate in LENGTH:
                    if projection in (None, "length"):
                        lengths.add(equation[1])
                elif projection in (None, "direction"):
                    directions.add(equation[1])
    if triangle_sides and projection in (None, "length"):
        for fact in triangle_ratio_premises(rule):
            _, row = segment_equation(*parse_predicate(fact))
            lengths.add(row)

    return frozenset(points), basis_signature(lengths), basis_signature(directions)


@lru_cache(maxsize=32768)
def available_guard_keys(rule):
    return frozenset(map(guard_key, (*rule.guards, *entailed_guards(rule))))


@lru_cache(maxsize=32768)
def distinct_domain(rule):
    return conclusion_domain(geometric_domain(rule))


def entails_guards(source, target):
    if not target.guards:
        return True
    available = available_guard_keys(source)
    missing = [
        (guard, *parse_predicate(guard))
        for guard in target.guards
        if guard_key(guard) not in available
    ]
    # DDAR checks angles using absolute tolerances relative to the first
    # segment. An unrecognized angle guard cannot be recovered by algebra.
    if any(kind == "angle_defined" for _, kind, _ in missing):
        return False
    for guard, kind, points in missing:
        if kind == "diff":
            pair = tuple(sorted(points))
            if pair[0] != pair[1] and (
                pair in distinct_domain(source) or distinct_by_collision(source, pair)
            ):
                continue
        if (
            kind in {"npara", "nperp"}
            and len(points) == 4
            and slope_guard_entailed(
                source.premises,
                source.guards,
                kind,
                points,
                domain=distinct_domain(source),
            )
        ):
            continue
        if not direction_guard_by_contradiction(source, guard):
            return False
    return True


def prove_pair(task):
    from ..algebra.search import prove

    first, second, obligations = task
    jobs = []
    for source, goals in zip((first, second), obligations, strict=True):
        guards = tuple(
            guard
            for guard in with_entailed_distance_guards(source).guards
            if parse_predicate(guard)[0] not in {"sameclock", "sameside"}
        )
        orientation_guards = tuple(
            guard
            for guard in source.guards
            if parse_predicate(guard)[0] in {"sameclock", "sameside"}
        )
        available = available_guard_keys(source) if orientation_guards else frozenset()
        premises = ", ".join(source.premises)
        for fact in goals:
            domains = domain_evidence(source, fact)
            if domains is None:
                return "missing_domain", []
            conditions = tuple(dict.fromkeys((*guards, *domains)))
            jobs.append(
                (
                    source.name,
                    fact,
                    premises,
                    conditions,
                    domains,
                    orientation_guards,
                    available,
                )
            )
    evidence = []
    for (
        name,
        fact,
        premises,
        conditions,
        domains,
        orientation_guards,
        available,
    ) in jobs:
        try:
            status, added, backend = prove(
                f"{premises} => {fact}",
                conditions,
                lambda o=orientation_guards: o,
                seconds=0.10,
                timings={},
            )
        except (KeyError, ValueError, NotImplementedError):
            return "unsupported", []
        if status != "certified" or (
            added and not all(guard_key(g) in available for g in added)
        ):
            return "unproved" if added else status, []
        evidence.append((name, fact, backend, domains))
    return "certified", evidence
