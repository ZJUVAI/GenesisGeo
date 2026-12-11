"""Literal symmetry matching, binding options, and structural entailment."""

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from hashlib import blake2b
from itertools import combinations, permutations, product
from math import comb
from random import Random

from ...process_workers import bounded_ordered_map
from ..rules import canonical, is_point, orbit, parse_predicate
from .algebra import (
    DIRECTION,
    HALF_TURN,
    LinearBasis,
    build_geometry_basis,
    conclusion_domain,
    linear_row,
    point_equation,
    segment_equation,
)
from .guards import (
    angle_guard_slopes,
    distinct_pairs,
    entailed_distance_pairs,
    entailed_ncoll_triples,
)
from .model import Rule

# These symmetries preserve one predicate's equation. Circle radius comparisons
# and numerical guards keep their argument order.
SYMMETRIC_PREDICATES = {
    "coll",
    "cong",
    "para",
    "perp",
    "eqangle",
    "eqratio",
    "rconst",
    "cyclic",
    "circle",
    "midp",
    "contri",
    "contrir",
    "simtri",
    "simtrir",
    "eqpoint",
    "ncoll",
    "ncyclic",
    "diff",
    "npara",
    "nperp",
}
_POINT = re.compile(r"p[0-9]+\Z")
_SYMMETRIC_GUARDS = {"diff", "ncoll", "ncyclic", "npara", "nperp"}


@lru_cache(maxsize=1024)
def anchored_angle_variants(slopes):
    return tuple(
        sorted(
            {
                first + second + third + fourth
                for order in permutations(slopes[1:])
                for first, second, third, fourth in product(
                    *((slope, slope[::-1]) for slope in (slopes[0], *order))
                )
            }
        )
    )


def fact_variants(literal, field):
    kind, args = parse_predicate(literal)
    if field == 2 and len(args) == 6:
        if kind == "sameclock":
            # Swapping whole triangles leaves both area calculations unchanged.
            return args, args[3:] + args[:3]
        if kind == "sameside":
            left = (args[:3], (args[0], args[2], args[1]))
            right = (args[3:], (args[3], args[5], args[4]))
            return tuple(
                order for a, b in product(left, right) for order in (a + b, b + a)
            )
    if field != 2 and kind == "sameclock" and len(args) == 6:
        even = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        odd = ((0, 2, 1), (2, 1, 0), (1, 0, 2))
        left = args[:3]
        right = args[3:]
        ordered = [
            tuple(left[i] for i in p) + tuple(right[i] for i in q)
            for group in (even, odd)
            for p in group
            for q in group
        ]
        return tuple(sorted(set(ordered + [v[3:] + v[:3] for v in ordered])))
    if field == 2 and kind == "angle_defined" and len(args) == 8:
        # DDAR sorts each slope's endpoints and compares the first slope to
        # each of the others. Preserve that first slope for numerical tolerance.
        slopes = angle_guard_slopes(args)
        return anchored_angle_variants((slopes[0], *sorted(slopes[1:])))
    symmetric = _SYMMETRIC_GUARDS if field == 2 else SYMMETRIC_PREDICATES
    return orbit(literal) if kind in symmetric else (args,)


@lru_cache(maxsize=65536)
def guard_key(literal):
    kind, args = parse_predicate(literal)
    if kind == "angle_defined" and len(args) == 8:
        anchor, *others = angle_guard_slopes(args)
        return kind, (anchor, *sorted(others))
    return kind, min(fact_variants(literal, 2))


@lru_cache(maxsize=65536)
def argument_pattern(args):
    names = {}
    return tuple(names.setdefault(arg, len(names)) for arg in args)


@lru_cache(maxsize=32768)
def shape_pattern(kind, field, pattern):
    # Literal symmetries preserve equality of arguments under a point renaming.
    literal = " ".join((kind, *map(str, pattern)))
    return min(map(argument_pattern, fact_variants(literal, field)))


@lru_cache(maxsize=65536)
def predicate_shape(literal, field):
    kind, args = parse_predicate(literal)
    return kind, shape_pattern(kind, field, argument_pattern(args))


def extract_literals(rule):
    return [
        (field, predicate_shape(literal, field), literal)
        for field, items in enumerate((rule.conclusions, rule.premises, rule.guards))
        for literal in items
    ]


def find_match(
    source,
    target_options,
    remaining=2048,
    *,
    witness=None,
    accept=None,
    charge_skipped=True,
    known_domains=None,
    injective=True,
):
    indexed_budget = not charge_skipped and isinstance(target_options, MatchOptions)
    if indexed_budget:
        source = tuple(source)
    tasks = []
    for field, key, literal in source:
        if injective:
            option_key = field, key
            variants = target_options.get(option_key)
        else:
            kind, args = parse_predicate(literal)
            option_key = field, (kind, len(args))
            merged = set()
            for (opt_field, opt_key), entries in target_options.items():
                if (
                    opt_field == field
                    and opt_key[0] == kind
                    and len(opt_key[1]) == len(args)
                ):
                    merged.update(entries)
            variants = tuple(sorted(merged))
        if not variants:
            return False
        tasks.append((option_key, parse_predicate(literal)[1], variants))
    tasks.sort(key=lambda task: (task[0][0] != 0, len(task[2])))
    bound_options = getattr(target_options, "by_position", None)
    if bound_options is None:
        bound_options = {}
    domains = known_domains if indexed_budget and injective else None
    if indexed_budget and injective and domains is None:
        domains = target_options.binding_domains(source)
    if indexed_budget and injective and domains is None:
        return False
    point_bits = target_options.point_bits if domains is not None else None
    bound = {}
    used = set()
    for _, task_args, _ in tasks:
        for arg in task_args:
            if not is_point(arg):
                bound[arg] = arg
                used.add(arg)
    added = []

    def search(index):
        nonlocal remaining
        if index == len(tasks):
            result = bound.copy() if accept is not None else bound
            if accept is not None and not accept(result):
                return False
            if witness is not None:
                witness.update(result)
            return True
        option_key, args, candidates = tasks[index]
        if (
            indexed_budget
            and len(candidates) > 8
            and all(point in bound for point in args)
        ):
            # A fully bound literal has only one possible tuple. The options
            # are sorted, so a membership check replaces indexed enumeration.
            binding = tuple(bound[point] for point in args)
            position = bisect_left(candidates, binding)
            if position == len(candidates) or candidates[position] != binding:
                return False
            if remaining is not None:
                if remaining == 0:
                    return False
                remaining -= 1
            return search(index + 1)
        choices = enumerate(candidates)
        if len(candidates) > 8:
            for position, point in enumerate(args):
                if point not in bound:
                    continue
                if indexed_budget:
                    second = next(
                        (i for i in range(position + 1, len(args)) if args[i] in bound),
                        None,
                    )
                    if second is not None:
                        key = option_key, position, second
                        by_pair = bound_options.get(key)
                        if by_pair is None:
                            by_pair = defaultdict(list)
                            for offset, candidate in enumerate(candidates):
                                by_pair[candidate[position], candidate[second]].append(
                                    (offset, candidate)
                                )
                            bound_options[key] = by_pair
                        choices = by_pair.get((bound[point], bound[args[second]]), ())
                        break
                key = option_key, position
                by_point = bound_options.get(key)
                if by_point is None:
                    by_point = defaultdict(list)
                    for offset, candidate in enumerate(candidates):
                        by_point[candidate[position]].append((offset, candidate))
                    bound_options[key] = by_point
                choices = by_point.get(bound[point], ())
                break
        next_offset = 0
        for offset, candidate in choices:
            if remaining is not None:
                cost = offset - next_offset + 1 if charge_skipped else 1
                if remaining < cost:
                    remaining = 0
                    return False
                remaining -= cost
                next_offset = offset + 1
            # Reuse the mapping and undo bindings made by this candidate.
            checkpoint = len(added)
            for a, b in zip(args, candidate, strict=True):
                if a in bound:
                    if bound[a] != b:
                        break
                elif (injective and b in used) or (
                    domains is not None and not domains[a] & point_bits[b]
                ):
                    break
                else:
                    bound[a] = b
                    if injective:
                        used.add(b)
                    added.append(a)
            else:
                if search(index + 1):
                    return True
            while len(added) > checkpoint:
                removed = bound.pop(added.pop())
                if injective:
                    used.remove(removed)
        if remaining is not None and charge_skipped:
            remaining = max(0, remaining - (len(candidates) - next_offset))
        return False

    return search(0)


class MatchOptions(dict):
    """Reuse positional indexes while matching rules against the same facts."""

    __slots__ = ("by_position", "point_bits", "point_masks")

    def __init__(self, options):
        super().__init__(options)
        self.by_position = {}
        self.point_bits = {}
        self.point_masks = {}

    def supports_bindings(self, source):
        """Check necessary point domains before trying an injective match."""
        return self.binding_domains(source) is not None

    def add_literal(self, literal):
        field, shape, fact = literal
        key = field, shape
        previous = self.get(key, ())
        variants = tuple(sorted(set(previous).union(fact_variants(fact, field))))
        if variants == previous:
            return False
        self[key] = variants
        self.by_position = {
            slot: index for slot, index in self.by_position.items() if slot[0] != key
        }
        for position in range(len(variants[0])):
            self.point_masks.pop((field, shape, position), None)
        return True

    def binding_domains(self, source):
        roles = binding_roles(tuple(source))
        domains = {}
        available = 0
        forced = 0
        for variable, required in roles:
            domain = -1
            for role in required:
                mask = self.point_masks.get(role)
                if mask is None:
                    field, shape, position = role
                    mask = 0
                    for candidate in self.get((field, shape), ()):
                        point = candidate[position]
                        mask |= self.point_bits.setdefault(
                            point, 1 << len(self.point_bits)
                        )
                    self.point_masks[role] = mask
                domain &= mask
                if not domain:
                    return None
            # Two distinct variables cannot both require the same point.
            if domain & (domain - 1) == 0:
                if forced & domain:
                    return None
                forced |= domain
            available |= domain
            domains[variable] = domain
        return domains if available.bit_count() >= len(roles) else None


@lru_cache(maxsize=16384)
def binding_roles(source):
    roles = defaultdict(set)
    for field, shape, literal in source:
        for position, point in enumerate(parse_predicate(literal)[1]):
            roles[point].add((field, shape, position))
    return tuple(
        sorted(
            (
                (variable, tuple(sorted(required)))
                for variable, required in roles.items()
            ),
            key=lambda item: len(item[1]),
            reverse=True,
        )
    )


def build_match_options(literals):
    options = defaultdict(set)
    for field, key, literal in literals:
        options[field, key].update(fact_variants(literal, field))
    return MatchOptions((key, tuple(sorted(values))) for key, values in options.items())


def joined_incidence(sets, anchor_size, anchors):
    """Join incidences that share a certified line or circle anchor."""
    joined = []
    for points in sets:
        current = set(points)
        index = 0
        while index < len(joined):
            shared = current & joined[index]
            if any(
                anchor in anchors
                for anchor in combinations(sorted(shared), anchor_size)
            ):
                current.update(joined.pop(index))
                index = 0
            else:
                index += 1
        joined.append(current)
    return joined


def direction_closure(parallel, perpendicular, distinct, proper_triangles):
    """Derive directions along chains with an even or odd number of right turns."""
    graph = defaultdict(list)
    for segment, neighbors in parallel.items():
        graph[segment].extend((other, 0) for other in neighbors)
    for left, right in perpendicular:
        if left[0] != left[1] and right[0] != right[1]:
            graph[left].append((right, 1))
            graph[right].append((left, 1))
    visited = set()
    for start in graph:
        if start in visited:
            continue
        turns = {start: 0}
        pending = [start]
        consistent = True
        while pending:
            segment = pending.pop()
            for neighbor, turn in graph[segment]:
                parity = turns[segment] ^ turn
                if neighbor not in turns:
                    turns[neighbor] = parity
                    pending.append(neighbor)
                elif turns[neighbor] != parity:
                    consistent = False
        visited.update(turns)
        if not consistent or len(turns) > 16:
            continue
        for left, right in combinations(sorted(turns), 2):
            points = (*left, *right)
            if turns[left] != turns[right]:
                yield "perp", points
            elif (
                len(set(points)) == 4
                and all(pair in distinct for pair in combinations(sorted(points), 2))
                and any(
                    frozenset(triple) in proper_triangles
                    for triple in combinations(points, 3)
                )
            ):
                yield "para", points


def entailed_premises(premises, guards=()):
    """Add bounded consequences of collinearity, lengths and directions."""
    equal = defaultdict(set)
    parallel = defaultdict(set)
    perpendicular = []
    collinear = []
    concyclic = []
    circle_pairs = set()
    found = {canonical(fact) for fact in premises}
    extra = []
    proper_triangles = {
        frozenset(points)
        for kind, points in map(parse_predicate, (*premises, *guards))
        if kind == "ncoll" and len(set(points)) == 3
    }

    def add(kind, args):
        literal = " ".join((kind, *args))
        key = canonical(literal)
        if key not in found:
            found.add(key)
            extra.append(literal)

    def segment_pair(args):
        return tuple(sorted(args[:2])), tuple(sorted(args[2:]))

    def connect(graph, left, right):
        if left[0] != left[1] and right[0] != right[1]:
            graph[left].add(right)
            graph[right].add(left)

    for fact in premises:
        kind, args = parse_predicate(fact)
        if kind == "cong" and len(args) == 4:
            connect(equal, *segment_pair(args))
        if kind == "midp" and len(args) == len(set(args)) == 3:
            a, b, c = args
            add("coll", args)
            connect(equal, *segment_pair((a, b, a, c)))
            collinear.append(args)
        if kind == "coll" and len(args) == len(set(args)) == 3:
            collinear.append(args)
        if kind == "para" and len(args) == 4:
            connect(parallel, *segment_pair(args))
        if kind == "perp" and len(args) == 4:
            perpendicular.append(segment_pair(args))
        if kind == "cyclic" and len(args) == len(set(args)) == 4:
            concyclic.append(args)
            circle_pairs.update(combinations(sorted(args), 2))
            # Both angles subtend the same chord, with directions interpreted modulo pi.
            for a, b in combinations(args, 2):
                p, q = (point for point in args if point not in (a, b))
                add("eqangle", (p, a, p, b, q, a, q, b))
        if kind == "circle" and len(args) == len(set(args)) == 4:
            center, a, b, c = args
            if frozenset((a, b, c)) in proper_triangles:
                connect(equal, *segment_pair((center, a, center, b)))
                connect(equal, *segment_pair((center, a, center, c)))
        if kind in {"simtri", "simtrir", "contri", "contrir"} and len(args) == 6:
            a, b, c, x, y, z = args
            if {frozenset((a, b, c)), frozenset((x, y, z))} <= proper_triangles:
                sides = (((a, b), (x, y)), ((b, c), (y, z)), ((a, c), (x, z)))
                for (left, left_match), (right, right_match) in combinations(sides, 2):
                    add("eqratio", (*left, *right, *left_match, *right_match))
                if kind in {"contri", "contrir"}:
                    for left, right in sides:
                        connect(equal, *segment_pair((*left, *right)))

    def components(graph):
        visited = set()
        for segment in graph:
            if segment in visited:
                continue
            component = {segment}
            pending = [segment]
            while pending:
                newly_seen = graph[pending.pop()] - component
                component.update(newly_seen)
                pending.extend(newly_seen)
            visited.update(component)
            if len(component) <= 12:
                yield tuple(sorted(component))

    length_groups = {}
    for component in components(equal):
        for segment in component:
            length_groups[segment] = component
        for left, right in combinations(component, 2):
            add("cong", (*left, *right))
    direction_groups = {
        segment: set(component)
        for component in components(parallel)
        for segment in component
    }
    domain = distinct_pairs(Rule("", premises, (), guards))
    domain.update(
        tuple(sorted(args))
        for kind, args in map(parse_predicate, guards)
        if kind == "diff" and len(args) == 2
    )
    for line in joined_incidence(collinear, 2, domain):
        if len(line) > 8:
            continue
        for points in combinations(sorted(line), 3):
            if ("coll", points) not in found and all(
                pair in domain for pair in combinations(points, 2)
            ):
                add("coll", points)
                collinear.append(points)
        segments = [pair for pair in combinations(sorted(line), 2) if pair in domain]
        # Use same-line directions as witnesses, without emitting degenerate para facts.
        for segment in segments[1:]:
            connect(parallel, segments[0], segment)

    if len(concyclic) > 1:
        circle_pairs.update(domain)
        anchors = {tuple(sorted(triangle)) for triangle in proper_triangles}
        for circle in joined_incidence(concyclic, 3, anchors):
            if len(circle) <= 8:
                for points in combinations(sorted(circle), 4):
                    if all(pair in circle_pairs for pair in combinations(points, 2)):
                        add("cyclic", points)

    for points in collinear:
        for a in points:
            b, c = (point for point in points if point != a)
            left, right = segment_pair((a, b, a, c))
            if left in length_groups and right in length_groups[left]:
                add("midp", (a, b, c))

    for component in components(parallel):
        for segment in component:
            direction_groups.setdefault(segment, set()).update(component)
    for left, right in perpendicular:
        if left[0] == left[1] or right[0] == right[1]:
            continue
        for a in sorted(direction_groups.get(left, (left,))):
            for b in sorted(direction_groups.get(right, (right,))):
                add("perp", (*a, *b))
    for kind, points in direction_closure(
        parallel, perpendicular, domain, proper_triangles
    ):
        add(kind, points)
    return tuple(extra)


def entailed_guards(rule):
    existing = {canonical(guard) for guard in rule.guards}
    dist_pairs = entailed_distance_pairs(rule.premises, rule.guards)
    candidates = [" ".join(("diff", *pair)) for pair in sorted(dist_pairs)]
    circles = []
    for fact in rule.premises:
        kind, points = parse_predicate(fact)
        if kind in {"perp", "npara"} and len(points) == 4 and len(set(points)) == 3:
            if points[0] != points[1] and points[2] != points[3]:
                candidates.append(" ".join(("ncoll", *sorted(set(points)))))
        elif kind == "cyclic" and len(points) == 4 and len(set(points)) == 4:
            for triple in combinations(sorted(points), 3):
                candidates.append(" ".join(("ncoll", *triple)))
            circles.append(set(points))
        elif kind == "eqangle" and len(points) == 8:
            candidates.append(" ".join(("angle_defined", *points)))
    for tri in entailed_ncoll_triples(
        rule.premises, rule.guards, include_ncoll_guards=True
    ):
        candidates.append(" ".join(("ncoll", *sorted(tri))))
    if len(circles) > 1:
        merged = []
        while circles:
            current = circles.pop()
            for index, other in enumerate(circles):
                if len(current & other) >= 3:
                    circles[index] = current | other
                    circles.extend(merged)
                    merged.clear()
                    break
            else:
                merged.append(current)
        known_distinct = {tuple(sorted(pair)) for pair in dist_pairs}
        for guard in rule.guards:
            kind, points = parse_predicate(guard)
            if kind == "diff" and len(points) == 2 and points[0] != points[1]:
                known_distinct.add(tuple(sorted(points)))
            elif kind == "ncoll" and len(set(points)) == 3:
                known_distinct.update(combinations(sorted(set(points)), 2))
        for group in merged:
            if len(group) < 5:
                continue
            for a, b, c in combinations(sorted(group), 3):
                if (
                    (a, b) in known_distinct
                    and (a, c) in known_distinct
                    and (b, c) in known_distinct
                ):
                    candidates.append(f"ncoll {a} {b} {c}")
    result = []
    for literal in candidates:
        key = canonical(literal)
        if key not in existing:
            existing.add(key)
            result.append(literal)
    return tuple(result)


def supported_literals(rule, literals, entail_premises, entail_guards):
    result = list(literals)
    if entail_premises:
        result.extend(
            (1, predicate_shape(fact, 1), fact)
            for fact in entailed_premises(rule.premises, rule.guards)
        )
    if entail_guards:
        result.extend(
            (2, predicate_shape(fact, 2), fact) for fact in entailed_guards(rule)
        )
    return result


@lru_cache(maxsize=65536)
def _is_point_literal(literal: str) -> bool:
    return all(_POINT.fullmatch(arg) for arg in parse_predicate(literal)[1])


def point_literals_only(rule):
    return (
        all(map(_is_point_literal, rule.premises))
        and all(map(_is_point_literal, rule.conclusions))
        and all(map(_is_point_literal, rule.guards))
    )


def incidence_signature(literals, *, require_point_ids=True):
    incidence = defaultdict(Counter)
    for field, shape, literal in literals:
        for point, multiplicity in Counter(parse_predicate(literal)[1]).items():
            incidence[point][field, shape, multiplicity] += 1
    if require_point_ids and not all(map(_POINT.fullmatch, incidence)):
        return None
    literal_counts = Counter((field, shape) for field, shape, _ in literals)
    point_counts = Counter(frozenset(counts.items()) for counts in incidence.values())
    return frozenset(literal_counts.items()), frozenset(point_counts.items())


class PremisePrefixIndex:
    """Use globally ordered prefixes to find pairs with a large intersection."""

    def __init__(self, bodies, max_missing):
        self.max_missing = max_missing
        frequency = Counter(fact for body in bodies.values() for fact in body)
        self.ordered = {
            name: tuple(sorted(body, key=lambda fact: (frequency[fact], fact)))
            for name, body in bodies.items()
        }
        postings = defaultdict(list)
        for name, body in self.ordered.items():
            for fact in body[: max_missing + 1]:
                postings[len(body), fact].append(name)
        self.postings = postings
        self.sizes = sorted({len(body) for body in self.ordered.values()})

    def candidates(self, name, *, max_size, min_size=1, max_source_missing=None):
        """Return possible supports that share at least one premise."""
        body = self.ordered[name]
        size = len(body)
        candidates = set()
        for support_size in self.sizes:
            if support_size > max_size:
                break
            if support_size < min_size:
                continue
            if (
                max_source_missing is not None
                and size - support_size > max_source_missing
            ):
                continue
            # The first shared fact has at most max_missing nonshared facts
            # before it in the support. Its position in the source is bounded
            # by the source's excess size plus the support's missing facts.
            prefix = size - support_size + self.max_missing + 1
            if max_source_missing is not None:
                prefix = min(prefix, max_source_missing + 1)
            for fact in body[: max(0, prefix)]:
                candidates.update(self.postings.get((support_size, fact), ()))
        return candidates


_MASK = (1 << 128) - 1


def _packed(value):
    return (value & _MASK).to_bytes(16, "big")


@lru_cache(maxsize=32768)
def _signature(value):
    return int.from_bytes(blake2b(repr(value).encode(), digest_size=16).digest(), "big")


@lru_cache(maxsize=32768)
def _point_signature(value):
    return int.from_bytes(blake2b(_packed(value), digest_size=16).digest(), "big")


def _project_rule(rule, max_missing, minimum_shared):
    facts = {canonical(fact): fact for fact in rule.premises}
    if len(facts) <= minimum_shared:
        return
    required = {p for head in rule.conclusions for p in parse_predicate(head)[1]}
    degrees, point_values = Counter(), Counter()
    instances = []
    for key, fact in facts.items():
        kind = predicate_shape(fact, 1)
        contribution = {
            point: _signature((kind, multiplicity))
            for point, multiplicity in Counter(parse_predicate(fact)[1]).items()
        }
        point_values.update(contribution)
        degrees.update(contribution.keys())
        instances.append((_signature(kind), _signature(key), contribution))

    literal_total = sum(row[0] for row in instances)
    raw_total = sum(row[1] for row in instances)
    point_hashes = {
        point: _point_signature(value) for point, value in point_values.items()
    }
    point_total = sum(point_hashes.values())
    for count in range(1, min(max_missing, len(instances) - minimum_shared) + 1):
        for omitted in combinations(range(len(instances)), count):
            removed_values, removed_degrees = Counter(), Counter()
            literals, raw = literal_total, raw_total
            for index in omitted:
                literal, raw_key, contribution = instances[index]
                literals -= literal
                raw -= raw_key
                removed_values.update(contribution)
                removed_degrees.update(contribution.keys())
            if any(removed_degrees[point] == degrees[point] for point in required):
                continue
            points = point_total
            for point, value in removed_values.items():
                points -= point_hashes[point]
                if removed_degrees[point] < degrees[point]:
                    points += _point_signature(point_values[point] - value)
            key = blake2b(_packed(literals) + _packed(points), digest_size=16).digest()
            yield key, _packed(raw), rule.name, omitted


def _project_batch(batch, *, max_missing, minimum_shared):
    return [
        projection
        for rule in batch
        for projection in _project_rule(rule, max_missing, minimum_shared)
    ]


def _projection_batches(rules, max_missing, minimum_shared):
    batch = []
    projected = 0
    for rule in rules:
        size = len(rule.premises)
        weight = sum(
            comb(size, count)
            for count in range(1, min(max_missing, size - minimum_shared) + 1)
        )
        if batch and (len(batch) == 256 or projected + weight > 20_000):
            yield batch
            batch = []
            projected = 0
        batch.append(rule)
        projected += weight
    if batch:
        yield batch


def iter_renamed_body_projections(rules, *, max_missing, minimum_shared=5, workers=1):
    """Stream fingerprints in input order with a bounded number of queued batches.

    Fingerprints shortlist candidates. Confirm the actual point map separately.
    """
    if workers <= 1:
        for rule in rules:
            yield from _project_rule(rule, max_missing, minimum_shared)
        return

    batches = _projection_batches(rules, max_missing, minimum_shared)
    project = partial(
        _project_batch, max_missing=max_missing, minimum_shared=minimum_shared
    )
    from ..ray_backend import is_ray_enabled, ray_map_chunks

    if is_ray_enabled():
        for result in ray_map_chunks(project, batches, workers=workers, ordered=True):
            yield from result
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in bounded_ordered_map(pool, project, batches, max_pending=workers):
            yield from result


def schedule_distinct_rule_pairs(projections, *, limit, seed):
    """Schedule one projection per rule pair from rows or a repeatable reader."""
    random = Random(seed)
    if callable(projections):
        # For a file-backed stream, store all pair names but keep the
        # point mappings only for the pairs selected by the scheduler.
        pairs = sorted({(left, right) for left, right, *_ in projections()})
    else:
        projections = tuple(projections)
        pairs = sorted({(left, right) for left, right, *_ in projections})
    random.shuffle(pairs)
    pairs = pairs[:limit]
    by_pair = {pair: {} for pair in pairs}
    rows = projections() if callable(projections) else projections
    for left, right, left_omitted, right_omitted, mapping in rows:
        alternatives = by_pair.get((left, right))
        if alternatives is not None:
            alternatives.setdefault((left_omitted, right_omitted), mapping)
    for left, right in pairs:
        alternatives = by_pair[left, right]
        omitted = random.choice(sorted(alternatives))
        yield left, right, *omitted, alternatives[omitted]


@lru_cache(maxsize=32768)
def geometric_domain(rule):
    inferred = list(entailed_guards(rule))
    for kind, args in map(parse_predicate, rule.premises):
        if kind == "cyclic" and len(args) == len(set(args)) == 4:
            vertices = sorted(args)
            inferred.extend(
                "diff " + " ".join(pair) for pair in combinations(vertices, 2)
            )
            inferred.extend(
                "ncoll " + " ".join(triangle) for triangle in combinations(vertices, 3)
            )
    return rule._replace(guards=tuple(dict.fromkeys((*rule.guards, *inferred))))


def _direction_relation(kind, left, right):
    return segment_equation(kind, (*left, *right))[1]


def _parallel_rows(segments):
    first, *rest = sorted(set(segments))
    return tuple(_direction_relation("para", first, segment) for segment in rest)


@lru_cache(maxsize=4096)
def _direction_context(rule):
    basis = LinearBasis(modular=True, integer_pivots=True)
    contradiction = False
    for kind, args in map(parse_predicate, rule.premises):
        for predicate, points in ((kind, args), *build_geometry_basis(kind, args)):
            if predicate in DIRECTION:
                equation = segment_equation(predicate, points)
                if equation is not None:
                    if basis.reduce(equation[1]) == {HALF_TURN: 1}:
                        contradiction = True
                    basis.add(equation[1])

    forbidden = []
    for kind, args in map(
        parse_predicate, (*rule.premises, *geometric_domain(rule).guards)
    ):
        if (
            kind in {"npara", "perp", "nperp"}
            and len(args) == 4
            and args[0] != args[1]
            and args[2] != args[3]
        ):
            opposite = "perp" if kind == "nperp" else "para"
            forbidden.append((_direction_relation(opposite, args[:2], args[2:]),))
        elif kind == "ncoll" and len(args) == len(set(args)) == 3:
            forbidden.append((_direction_relation("para", args[:2], args[1:]),))
        elif kind in {"angle_defined", "eqangle"} and len(args) == 8:
            segments = angle_guard_slopes(args)
            if len(set(segments)) > 1 and all(a != b for a, b in segments):
                forbidden.append(_parallel_rows(segments))
    return basis.rows, forbidden, contradiction


def direction_guard_by_contradiction(rule, guard):
    """Prove a nondegeneracy guard by ruling out its direction equations."""
    kind, args = parse_predicate(guard)
    if kind in {"npara", "nperp"} and len(args) == 4:
        segments = (args[:2], args[2:])
    elif kind == "ncoll" and len(args) == len(set(args)) == 3:
        segments = tuple(combinations(args, 2))
    elif kind == "angle_defined" and len(args) == 8:
        segments = angle_guard_slopes(args)
    else:
        return False

    domain = conclusion_domain(geometric_domain(rule))
    for a, b in segments:
        pair = tuple(sorted((a, b)))
        if a == b or (pair not in domain and not distinct_by_collision(rule, pair)):
            return False
    if kind == "angle_defined":
        assumed = _parallel_rows(segments)
    else:
        opposite = "perp" if kind == "nperp" else "para"
        assumed = (_direction_relation(opposite, *segments[:2]),)
    if not assumed:
        return False

    rows, forbidden, _ = _direction_context(rule)
    basis = LinearBasis(modular=True, integer_pivots=True)
    basis.rows = rows.copy()
    for row in assumed:
        if basis.reduce(row) == {HALF_TURN: 1}:
            return True
        basis.add(row)
    return any(all(not basis.reduce(row) for row in group) for group in forbidden)


@lru_cache(maxsize=16384)
def _squared_equations(rule):
    domain = conclusion_domain(rule)
    points = {point for pair in domain for point in pair}
    rows = []
    ratios = []
    for kind, args in map(parse_predicate, rule.premises):
        if kind == "eqratio" and len(args) == 8:
            ratios.append(tuple(zip(args[::2], args[1::2], strict=True)))
        for predicate in ((kind, args), *build_geometry_basis(kind, args)):
            equation = point_equation(*predicate)
            if equation is not None and equation[0] == "square":
                rows.append(equation[1])
        if kind == "midp" and len(args) == len(set(args)) == 3:
            m, a, b = args
            for point in sorted(points):
                # Four times the squared median length.
                terms = ((m, point, 4), (a, point, -2), (b, point, -2), (a, b, 1))
                rows.append(
                    linear_row(
                        (tuple(sorted((x, y))), c) for x, y, c in terms if x != y
                    )
                )
    return rows, ratios, domain


@lru_cache(maxsize=65536)
def distinct_by_collision(rule, pair):
    """Reject a hypothetical point coincidence using exact valid equations."""
    first, second = pair

    def identify(points):
        return tuple(first if point == second else point for point in points)

    def segment(points):
        return tuple(sorted(identify(points)))

    positive, negative = set(), set()
    complement = {"ncoll": "coll", "npara": "para", "nperp": "perp"}
    for fact in (*rule.premises, *rule.guards):
        kind, points = parse_predicate(fact)
        if (
            kind in {"perp", "npara"}
            and len(points) == 4
            and segment(points[:2]) == segment(points[2:])
        ):
            return True
        if (
            kind in {"eqangle", "angle_defined"}
            and len(points) == 8
            and len(set(angle_guard_slopes(identify(points)))) == 1
        ):
            return True
        if kind in complement:
            negative.add(canonical(" ".join((complement[kind], *identify(points)))))
        elif kind in complement.values():
            positive.add(canonical(" ".join((kind, *identify(points)))))
    if positive & negative:
        return True

    rows, ratios, domain = _squared_equations(rule)
    positive_pairs = {segment(other) for other in domain}
    if any(a == b for a, b in positive_pairs):
        return True

    basis = LinearBasis()
    for row in rows:
        basis.add(
            linear_row(
                (term, weight)
                for args, weight in row.items()
                if (term := segment(args))[0] != term[1]
            )
        )
    for ratio in ratios:
        # All four lengths are positive under the original premise. If
        # cancellation leaves two equal exponents, their lengths are equal.
        terms = linear_row(zip(map(segment, ratio), (1, -1, -1, 1), strict=True))
        if len(terms) == 2 and len(set(map(abs, terms.values()))) == 1:
            basis.add(terms)
    for other in positive_pairs:
        remainder = basis.reduce({other: 1})
        if not remainder or all(value < 0 for value in remainder.values()):
            return True

    # With mandatory segments still nonzero, coinciding points can also
    # make the remaining direction equations inconsistent modulo pi.
    def collapsed(fact):
        kind, points = parse_predicate(fact)
        return " ".join((kind, *identify(points)))

    reduced = rule._replace(
        premises=tuple(map(collapsed, rule.premises)),
        guards=tuple(map(collapsed, rule.guards)),
    )
    direction_rows, forbidden, contradiction = _direction_context(reduced)
    if contradiction:
        return True
    direction = LinearBasis(modular=True, integer_pivots=True)
    direction.rows = direction_rows
    return any(all(not direction.reduce(row) for row in group) for group in forbidden)
