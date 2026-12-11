"""Read generated DDAR proofs and extract their auxiliary-free boundaries."""

import math
import re
from functools import lru_cache
from hashlib import sha256

from .rules import canonical, canonical_point_names, is_point, orbit

_FACT = re.compile(r"([^\[\];:]+?)\s*\[(\d+)\]")
_ID = re.compile(r"\[(\d+)\]")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_COORDINATE = re.compile(rf"\b([A-Za-z][A-Za-z0-9_]*)@({_NUMBER})_({_NUMBER})")
SUPPORTED = frozenset(
    {
        "coll",
        "cyclic",
        "para",
        "perp",
        "cong",
        "eqangle",
        "eqratio",
        "rconst",
        "midp",
        "circle",
        "contri",
        "contrir",
        "simtri",
        "simtrir",
        "eqpoint",
        "diff",
        "ncoll",
        "npara",
        "nperp",
        "sameclock",
    }
)


def section(text, tag):
    return text.partition(f"<{tag}>")[2].partition(f"</{tag}>")[0]


@lru_cache(maxsize=16384)
def point_names(fact):
    return frozenset(token for token in fact.split()[1:] if is_point(token))


def facts(text):
    return {
        identifier: " ".join(body.split()) for body, identifier in _FACT.findall(text)
    }


@lru_cache(maxsize=16384)
def normalize_fact(fact):
    kind, *args = fact.split()
    if (
        kind == "para"
        and len(set(args)) == 3
        and len(args) == 4
        and all(a != b for a, b in zip(args[::2], args[1::2]))
    ):
        fact = "coll " + " ".join(sorted(set(args)))
    kind, args = canonical(fact)
    return " ".join((kind, *args))


def rewrite_angle(fact, coordinates):
    if not fact.startswith("eqangle "):
        return fact
    args = fact.split()[1:]
    if len(args) != 8 or len(set(args)) not in {3, 4}:
        return fact
    for a, b, c, d, e, f, g, h in orbit(fact):
        if a == e and b == d and c == g and f == h and len({a, b, c, f}) == 4:
            return f"cyclic {a} {b} {c} {f}"
        if (
            a == g
            and b == c == e
            and d == f == h
            and len({a, b, d}) == 3
            and {a, b, d} <= coordinates.keys()
            and math.isclose(
                math.dist(coordinates[a], coordinates[b]),
                math.dist(coordinates[a], coordinates[d]),
                rel_tol=1e-6,
                abs_tol=1e-9,
            )
        ):
            return f"cong {a} {b} {a} {d}"
    return fact


@lru_cache(maxsize=16384)
def _structural_names(premises, goal):
    return canonical_point_names(premises, goal)


def normalize(premises, goal, coordinates, *, structural_names=False):
    if any(f.split()[0] not in SUPPORTED for f in (*premises, goal)):
        return None
    premises = sorted(
        {normalize_fact(rewrite_angle(fact, coordinates)) for fact in premises}
    )
    goal = normalize_fact(rewrite_angle(goal, coordinates))
    if goal in premises:
        return None
    names = dict.fromkeys(
        token for f in premises for token in f.split()[1:] if is_point(token)
    )
    if not point_names(goal) <= names.keys() or not names.keys() <= coordinates.keys():
        return None
    rename = _structural_names(tuple(premises), goal) if structural_names else None
    if rename is None:
        rename = {name: f"p{i}" for i, name in enumerate(names)}

    def renamed(fact):
        kind, *args = fact.split()
        return normalize_fact(" ".join((kind, *(rename.get(arg, arg) for arg in args))))

    text = ", ".join(sorted(map(renamed, premises))) + " => " + renamed(goal)
    points = [
        {"name": name, "x": coordinates[old][0], "y": coordinates[old][1]}
        for old, name in rename.items()
    ]
    return text, points, rename


def _candidate(
    known, root, frontier, checks, coordinates, seed, line, *, structural_names=False
):
    normalized = normalize(
        [known[node] for node in sorted(frontier)],
        known[root],
        coordinates,
        structural_names=structural_names,
    )
    if normalized is None:
        return None
    text, points, rename = normalized
    hints = []
    for node in sorted(checks):
        kind, *args = known[node].split()
        if kind in {"diff", "ncoll", "npara", "nperp", "sameclock", "sameside"} and all(
            arg in rename for arg in args
        ):
            hints.append(" ".join((kind, *(rename[arg] for arg in args))))
    return {
        "rule_id": sha256(text.encode()).hexdigest()[:24],
        "rule_text": text,
        "points": points,
        "seed": seed,
        "line": line,
        "proof_step": root,
        "source_guards": hints,
    }


def _local_compositions(
    known, dependencies, internal, numerical, trivial, roots, *, steps
):
    """Expand a bounded number of documented steps, retaining external facts."""
    for root in roots:
        states = [(dict.fromkeys(dependencies[root]), {root})]
        seen = set()
        for depth in range(1, steps):
            next_states = []
            for inputs, expanded in states:
                for middle in inputs:
                    parents = dependencies.get(middle)
                    if middle in internal or middle in expanded or not parents:
                        continue
                    boundary = (set(inputs) - {middle}) | set(parents)
                    composed = expanded | {middle}
                    if (
                        boundary & composed
                        or boundary & internal
                        or not boundary <= known.keys()
                    ):
                        continue
                    if depth + 1 < steps:
                        next_states.append((dict.fromkeys(sorted(boundary)), composed))
                    if steps > 2:
                        key = frozenset(boundary)
                        if depth > 1 and key in seen:
                            continue
                        seen.add(key)
                    frontier = boundary.difference(numerical, trivial)
                    if not 2 <= len(frontier) <= 5:
                        continue
                    points = set().union(
                        *(point_names(known[node]) for node in frontier)
                    )
                    if len(points) <= 7:
                        yield (
                            len(frontier),
                            len(points),
                            root,
                            frontier,
                            boundary & numerical.keys(),
                        )
            states = next_states


def _grounded_in(node, available, dependencies, excluded):
    """Check that every dependency path ends in an available fact."""
    proven = set()
    active = set()
    pending = [(node, False)]
    while pending:
        fact, leaving = pending.pop()
        if leaving:
            active.remove(fact)
            proven.add(fact)
        elif fact in available or fact in proven:
            continue
        else:
            inputs = dependencies.get(fact)
            if fact in excluded or fact in active or not inputs:
                return False
            active.add(fact)
            pending.append((fact, True))
            pending.extend((parent, False) for parent in inputs)
    return True


def _shorten_frontier(frontier, dependencies, known, assumed, *, excluded=()):
    """Drop facts whose recorded proof traces back to retained assumptions."""
    retained = set(frontier)
    point_counts = {}
    for node in retained:
        for point in point_names(known[node]):
            point_counts[point] = point_counts.get(point, 0) + 1
    for node in sorted(frontier):
        if not dependencies.get(node):
            continue
        points = point_names(known[node])
        if any(point_counts[point] == 1 for point in points):
            continue
        if not _grounded_in(
            node, (retained - {node}) | assumed, dependencies, excluded
        ):
            continue
        retained.remove(node)
        for point in points:
            point_counts[point] -= 1
    return retained


def _shrink_dag_frontier(
    frontier,
    checks,
    dependencies,
    problem_facts,
    internal,
    numerical,
    trivial,
    known,
):
    cur = set(frontier)
    cur_checks = set(checks)
    expanded = set()
    changed = True
    while changed:
        changed = False
        for node in sorted(cur):
            if node in problem_facts or node in expanded:
                continue
            parents = dependencies.get(node)
            if not parents:
                continue
            parent_set = set(parents)
            if parent_set & internal or not parent_set <= known.keys():
                continue
            add_num = parent_set & numerical.keys()
            add_real = parent_set - numerical.keys() - trivial.keys()
            if not add_real:
                continue
            new_cur = (cur - {node}) | add_real
            if len(new_cur) <= len(cur):
                cur = new_cur
                cur_checks |= add_num
                expanded.add(node)
                changed = True
                break
    return cur, cur_checks


def _build_candidate(
    known,
    root,
    frontier,
    checks,
    coordinates,
    seed,
    line,
    dependencies,
    trivial,
    internal,
    *,
    shorten_frontiers,
    structural_names,
):
    row = _candidate(
        known,
        root,
        frontier,
        checks,
        coordinates,
        seed,
        line,
        structural_names=structural_names,
    )
    if row is not None and shorten_frontiers:
        shortened = _shorten_frontier(
            frontier,
            dependencies,
            known,
            checks | trivial.keys(),
            excluded=internal | {root},
        )
        if shortened != frontier:
            candidate = _candidate(
                known,
                root,
                shortened,
                checks,
                coordinates,
                seed,
                line,
                structural_names=structural_names,
            )
            if candidate is not None:
                row = candidate
    return row


def extract(
    record,
    line,
    *,
    include_local_compositions=False,
    shorten_frontiers=False,
    structural_names=False,
    local_fragments_only=False,
    goal_directed=False,
    composition_steps=2,
    fragment_ancestor_steps=None,
    shrink_dag_frontiers=False,
    max_dag_shrink_premises=10,
):
    problem, _, goal_text = section(record["llm_input_renamed"], "problem").partition(
        "?"
    )
    output = record["llm_output_renamed"]
    aux = section(output, "aux")
    coordinates = {
        name: (float(x), float(y))
        for name, x, y in _COORDINATE.findall(record["fl_problem"])
    }
    auxiliaries = {
        token
        for part in aux.split(";")
        if ":" in part
        for token in part.split(":", 1)[0].split()[1:]
    } - coordinates.keys()
    if not auxiliaries and not (include_local_compositions or local_fragments_only):
        return
    problem_facts = facts(problem)
    numerical = facts(section(output, "numerical_check"))
    trivial = facts(section(output, "trivial"))
    known = dict(problem_facts)
    known.update(facts(aux))
    known.update(numerical)
    known.update(trivial)
    dependencies = {}
    algebra_roots = []
    for step in section(output, "proof").split(";"):
        match = _ID.search(step)
        if match is None:
            continue
        root = match.group(1)
        known[root] = " ".join(step[: match.start()].split())
        description = step[match.end() :].strip()
        dependencies[root] = _ID.findall(description)
        if include_local_compositions and description.startswith("AR "):
            algebra_roots.append(root)

    internal = {key for key, fact in known.items() if point_names(fact) & auxiliaries}
    if goal_directed:
        goals = {
            normalize_fact(goal)
            for text in goal_text.split(";")
            if (goal := text.strip())
        }
    for root, inputs in () if local_fragments_only else dependencies.items():
        if root in internal or not inputs:
            continue
        frontier, checks, visited = set(), set(), set()
        pending = list(inputs)
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            if node in internal:
                pending.extend(dependencies.get(node, ()))
            elif node in numerical:
                checks.add(node)
            elif node in known and node not in trivial:
                frontier.add(node)
        if not (internal & visited) or not frontier:
            continue
        if not visited <= known.keys():
            continue
        row = _build_candidate(
            known,
            root,
            frontier,
            checks,
            coordinates,
            record.get("seed"),
            line,
            dependencies,
            trivial,
            internal,
            shorten_frontiers=shorten_frontiers,
            structural_names=structural_names,
        )
        if row is not None:
            yield row
        if shrink_dag_frontiers:
            shrunk_frontier, shrunk_checks = _shrink_dag_frontier(
                frontier,
                checks,
                dependencies,
                problem_facts,
                internal,
                numerical,
                trivial,
                known,
            )
            if (
                shrunk_frontier != frontier
                and len(shrunk_frontier) <= max_dag_shrink_premises
            ):
                alt = _build_candidate(
                    known,
                    root,
                    shrunk_frontier,
                    shrunk_checks,
                    coordinates,
                    record.get("seed"),
                    line,
                    dependencies,
                    trivial,
                    internal,
                    shorten_frontiers=shorten_frontiers,
                    structural_names=structural_names,
                )
                if alt is not None and (
                    row is None or alt["rule_text"] != row["rule_text"]
                ):
                    yield alt
    if include_local_compositions or local_fragments_only:
        roots = dependencies if local_fragments_only else algebra_roots
        if fragment_ancestor_steps is not None:
            ancestors = set()
            pending = list(fragment_ancestor_steps)
            while pending:
                step = pending.pop()
                if step in ancestors:
                    continue
                ancestors.add(step)
                pending.extend(dependencies.get(step, ()))
            roots = (root for root in roots if root in ancestors)
        if goal_directed:
            roots = (root for root in roots if normalize_fact(known[root]) in goals)
        candidates = _local_compositions(
            known,
            dependencies,
            internal,
            numerical,
            trivial,
            (root for root in roots if root not in internal),
            steps=composition_steps,
        )
        for _, _, root, frontier, checks in sorted(
            candidates, key=lambda item: item[:2]
        ):
            row = _candidate(
                known,
                root,
                frontier,
                checks,
                coordinates,
                record.get("seed"),
                line,
                structural_names=structural_names,
            )
            if row is not None:
                row["source_fragment"] = "local_composition"
                yield row
                if not local_fragments_only:
                    break
