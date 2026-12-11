"""Validate derivations and replay edits against the surviving rule bank."""

from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from functools import lru_cache
from typing import NamedTuple

from ..algebra.search import prove
from ..rules import canonical, is_point, parse_predicate
from .algebra import check_linear_conclusion, equal_orientation_support
from .antecedent_coverage import entails_guards
from .guards import (
    angle_defined_by_slope_classes,
    angle_domain,
    angle_guard_slopes,
    distinct_pairs,
    entailed_ncoll_and_npara,
    entailed_ncoll_triples,
    slope_guard_entailed,
    with_entailed_distance_guards,
    with_native_distance_guards,
)
from .matching import (
    build_match_options,
    entailed_guards,
    extract_literals,
    find_match,
    guard_key,
)
from .model import Rule, is_point_rule

_LINEAR_AR = {
    "AR with Dist",
    "AR with Distlog",
    "AR with Slope",
    "AR Simplified",
    "Trivial",
}
_GUARD_KINDS = frozenset(
    {
        "diff",
        "ncoll",
        "npara",
        "nperp",
        "ncyclic",
        "angle_defined",
        "sameclock",
        "sameside",
        "nsameside",
    }
)
_DEFERRED_MATCH_GUARDS = frozenset({"npara", "nperp", "angle_defined"})
_ALGEBRAIC_DEFERRED_GUARDS = frozenset(
    {"npara", "nperp", "angle_defined", "ncoll", "ncyclic", "diff"}
)
_NEGATED_GUARD_PREDICATE = {
    "ncoll": "coll",
    "npara": "para",
    "nperp": "perp",
    "ncyclic": "cyclic",
    "diff": "eqpoint",
}
_NON_ALGEBRAIC_PREDS = frozenset(
    {"sameclock", "sameside", "nsameside", "acute", "obtuse"}
)


def _encodable_premises(premises: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        fact
        for fact in premises
        if parse_predicate(fact)[0] not in _NON_ALGEBRAIC_PREDS
    )


def _local_guard_premises(
    premises: tuple[str, ...], guard: str, max_premises: int = 8
) -> tuple[str, ...]:
    """Select up to ``max_premises`` encodable premises sharing points with ``guard``."""
    guard_pts = set(parse_predicate(guard)[1])
    encodable = _encodable_premises(premises)
    shared_two = []
    shared_one = []
    for fact in encodable:
        overlap = len(set(parse_predicate(fact)[1]) & guard_pts)
        if overlap >= 2:
            shared_two.append(fact)
        elif overlap == 1:
            shared_one.append(fact)
    return tuple((shared_two + shared_one)[:max_premises])


def _prove_guard_with_premises(
    premises: tuple[str, ...],
    guards: tuple[str, ...],
    neg_stmt: str,
    pair: tuple[str, str],
    seconds: float,
) -> bool:
    text = f"{', '.join((*premises, neg_stmt))} => eqpoint {pair[0]} {pair[1]}"
    try:
        # ~90% of Singular guard time is spent on failing calls; succeeding calls average 5.9ms.
        # Use 15ms cap for fast passes and keep 25ms cap for deep retry passes (seconds >= 0.20).
        guard_cap = 0.025 if seconds >= 0.20 else 0.015
        status, _, _ = prove(
            text, guards, lambda: (), seconds=min(seconds, guard_cap), timings={}
        )
        return status in {"certified", "inconsistent_premises"}
    except ValueError:
        return False


def _algebraic_guard_entailed(
    target: Rule,
    guard: str,
    coordinates,
    cache: dict[tuple, bool],
    budget: list[int],
    seconds: float,
    *,
    extra_premises: tuple[str, ...] = (),
) -> bool:
    """Certify that ``guard`` is algebraically entailed by ``target`` premises/guards."""
    kind, args = parse_predicate(guard)
    neg_kind = _NEGATED_GUARD_PREDICATE.get(kind)
    if neg_kind is None:
        return False
    key = guard_key(guard)
    if key in cache:
        return cache[key]
    if budget[0] <= 0 or not coordinates or seconds <= 0:
        return False
    all_premises = (
        (*target.premises, *extra_premises) if extra_premises else target.premises
    )
    encodable_premises = _encodable_premises(all_premises)
    distinct = sorted(distinct_pairs(target))
    neg_stmt = f"{neg_kind} {' '.join(args)}"
    if len(encodable_premises) > 8:
        local = _local_guard_premises(encodable_premises, guard, max_premises=8)
        local_pts = {pt for fact in local for pt in parse_predicate(fact)[1]}
        local_pair = next(
            ((a, b) for a, b in distinct if a in local_pts and b in local_pts),
            None,
        )
        if local_pair is not None and budget[0] > 0:
            budget[0] -= 1
            if _prove_guard_with_premises(
                local, target.guards, neg_stmt, local_pair, min(seconds, 0.04)
            ):
                cache[key] = True
                return True
    premise_pts = {pt for fact in encodable_premises for pt in parse_predicate(fact)[1]}
    pair = next(
        ((a, b) for a, b in distinct if a in premise_pts and b in premise_pts),
        None,
    )
    if pair is None or budget[0] <= 0:
        cache[key] = False
        return False
    budget[0] -= 1
    ok = _prove_guard_with_premises(
        encodable_premises, target.guards, neg_stmt, pair, seconds
    )
    cache[key] = ok
    return ok


class DerivationCertificate(NamedTuple):
    sources: tuple[str, ...]
    steps: tuple[tuple[list[str], list[list[str]], str], ...]


class RuleEdit(NamedTuple):
    original: Rule
    replacement: Rule | None
    certificate: DerivationCertificate


def apply_derivation_edits(
    rules: list[Rule], edits: Iterable[RuleEdit]
) -> tuple[list[Rule], list[RuleEdit]]:
    """Commit edits in order, rechecking each certificate on the surviving bank."""
    live = {rule.name: rule for rule in rules}
    if len(live) != len(rules):
        raise ValueError("derivation edits require unique rule names")
    accepted = []
    for edit in edits:
        verified = apply_derivation_edit(live, edit)
        if verified is not None:
            accepted.append(verified)
    return list(live.values()), accepted


def apply_derivation_edit(
    live: dict[str, Rule],
    edit: RuleEdit,
    *,
    allow_linear_ar: bool = False,
    match_budget: int | None = 2048,
) -> RuleEdit | None:
    original, replacement, certificate = edit
    if live.get(original.name) != original:
        return None
    obligation = (
        original
        if replacement is None
        else shortening_obligation(original, replacement)
    )
    if obligation is None or not live.keys() >= set(certificate.sources):
        return None
    sources = {name: live[name] for name in certificate.sources}
    verified = check_derivation(
        obligation,
        sources,
        certificate.steps,
        allow_linear_ar=allow_linear_ar,
        match_budget=match_budget,
    )
    if verified is None:
        return None
    if replacement is None:
        del live[original.name]
    else:
        live[original.name] = replacement
    return edit._replace(certificate=verified)


def shortening_obligation(original: Rule, shortened: Rule) -> Rule | None:
    """Prove omitted conditions before reusing the already certified original rule."""
    if not is_valid_shortening(original, shortened):
        return None
    premises = set(shortened.premises)
    guards = set(shortened.guards)
    missing = tuple(fact for fact in original.premises if fact not in premises) + tuple(
        fact for fact in original.guards if fact not in guards
    )
    missing_points = {
        arg for fact in missing for arg in parse_predicate(fact)[1] if is_point(arg)
    }
    bound = {arg for fact in premises for arg in parse_predicate(fact)[1]}
    return shortened._replace(conclusions=missing) if missing_points <= bound else None


def is_valid_shortening(original, shortened):
    if original.name != shortened.name or original.conclusions != shortened.conclusions:
        return False
    premises = set(shortened.premises)
    guards = set(shortened.guards)
    if not premises.issubset(original.premises) or not guards.issubset(original.guards):
        return False
    if len(premises) + len(guards) >= len(set(original.premises)) + len(
        set(original.guards)
    ):
        return False
    bound = {
        arg
        for literal in premises
        for arg in parse_predicate(literal)[1]
        if is_point(arg)
    }
    required = {
        arg
        for literal in (*shortened.conclusions, *shortened.guards)
        for arg in parse_predicate(literal)[1]
        if is_point(arg)
    }
    return bool(premises) and required <= bound


def _noncollinearity_witness(conclusion: str, facts):
    kind, points = parse_predicate(conclusion)
    triangle = set(points)
    if kind != "ncoll" or len(points) != 3 or len(triangle) != 3:
        return None
    for fact in facts:
        predicate, args = parse_predicate(fact)
        if predicate in {"perp", "npara"} and len(args) == 4 and set(args) == triangle:
            a, b, c, d = args
            if a != b and c != d:
                return fact
        if (
            predicate == "cyclic"
            and len(args) == 4
            and len(set(args)) == 4
            and triangle <= set(args)
        ):
            return fact
        if (
            predicate == "circle"
            and len(args) == 4
            and len(set(args[1:])) == 3
            and triangle == set(args[1:])
        ):
            return fact
        if (
            predicate in {"simtri", "simtrir", "contri", "contrir"}
            and len(args) == 6
            and (
                (len(set(args[:3])) == 3 and triangle == set(args[:3]))
                or (len(set(args[3:])) == 3 and triangle == set(args[3:]))
            )
        ):
            return fact
    return None


def _line_closure_ncoll_witness(conclusion: str, facts) -> tuple[str, ...] | None:
    kind, points = parse_predicate(conclusion)
    if kind != "ncoll" or len(points) != 3 or len(set(points)) != 3:
        return None
    if frozenset(points) not in entailed_ncoll_triples(
        facts, facts, include_ncoll_guards=True
    ):
        return None
    support = tuple(
        fact
        for fact in facts
        if parse_predicate(fact)[0]
        in {
            "coll",
            "cong",
            "para",
            "eqangle",
            "midp",
            "ncoll",
            "perp",
            "npara",
            "cyclic",
            "circle",
            "simtri",
            "simtrir",
            "contri",
            "contrir",
            "diff",
        }
    )
    return support or tuple(facts)


def _orientation_key(points):
    if len(points) != 6 or len(set(points[:3])) != 3 or len(set(points[3:])) != 3:
        return None

    def triangle(args):
        a, b, c = args
        return tuple(sorted(args)), (int(a > b) + int(a > c) + int(b > c)) % 2

    left, left_parity = triangle(points[:3])
    right, right_parity = triangle(points[3:])
    return tuple(sorted((left, right))), left_parity ^ right_parity


def _exact_numerical_witness(conclusion, facts):
    kind, points = parse_predicate(conclusion)
    if kind == "ncoll":
        return _noncollinearity_witness(conclusion, facts)
    if kind != "sameclock":
        return None
    key = _orientation_key(points)
    if key is None:
        return None
    for fact in facts:
        predicate, args = parse_predicate(fact)
        if predicate == "sameclock" and _orientation_key(args) == key:
            return fact
        if (
            predicate in {"simtri", "contri"}
            and len(args) == 6
            and _orientation_key(args) == key
        ):
            return fact
        if (
            predicate in {"simtrir", "contrir"}
            and len(args) == 6
            and _orientation_key((*args[:3], args[3], args[5], args[4])) == key
        ):
            return fact
    (left, right), parity = key
    if left == right and parity == 0:
        return _noncollinearity_witness(" ".join(("ncoll", *left)), facts) or next(
            (
                fact
                for fact in facts
                if canonical(fact) == canonical(" ".join(("ncoll", *left)))
            ),
            None,
        )
    return None


def _orientation_chain(conclusion, facts):
    """Recover a relative orientation from checked noncollinear triangles."""
    kind, points = parse_predicate(conclusion)
    target = _orientation_key(points) if kind == "sameclock" else None
    if target is None:
        return None
    (start, finish), parity = target
    facts = tuple(facts)
    proper = {
        tuple(sorted(args)): fact
        for fact in facts
        for predicate, args in (parse_predicate(fact),)
        if predicate == "ncoll" and len(set(args)) == 3
    }
    graph = defaultdict(list)

    def connect(left_args, right_args, fact):
        key = _orientation_key((*left_args, *right_args))
        if key is None:
            return
        (left, right), turn = key
        domain = proper.get(left) or proper.get(right)
        if domain is not None:
            witness = (fact, domain)
            graph[left].append((right, turn, witness))
            graph[right].append((left, turn, witness))

    for fact in facts:
        predicate, args = parse_predicate(fact)
        if predicate == "midp" and len(set(args)) == 3:
            m, a, b = args
            for point in sorted(set(points).union(*proper) - {m, a, b}):
                # Both oriented half-triangle areas equal half of the
                # full oriented area, so their signs agree.
                for sub in ((a, m, point), (m, b, point)):
                    connect((a, b, point), sub, fact)
            continue
        if predicate == "para" and len(set(args)) == 4:
            # Moving the apex along a line parallel to the base preserves
            # the signed area. A noncollinear side certifies the common sign.
            a, b, c, e = args
            connect((a, b, c), (a, b, e), fact)
            connect((c, e, a), (c, e, b), fact)
            continue
        if predicate not in {"sameclock", "simtri", "simtrir", "contri", "contrir"}:
            continue
        key = _orientation_key(args)
        if key is None:
            continue
        (left, right), turn = key
        if left not in proper or right not in proper:
            continue
        turn ^= predicate in {"simtrir", "contrir"}
        witness = (fact, proper[left], proper[right])
        graph[left].append((right, turn, witness))
        graph[right].append((left, turn, witness))
    if start not in graph or finish not in graph:
        return None
    seen = {(start, 0)}
    pending = [(start, 0, ())]
    for triangle, turn, used in pending:
        for other, edge, witness in graph[triangle]:
            state = other, turn ^ edge
            if state == (finish, parity):
                return tuple(dict.fromkeys((*used, *witness)))
            if state not in seen:
                seen.add(state)
                pending.append((*state, (*used, *witness)))
    return None


def _orientation_area_witness(conclusion, facts):
    kind, points = parse_predicate(conclusion)
    if kind != "sameclock" or _orientation_key(points) is None:
        return None
    left, right = points[:3], points[3:]
    triangles = {frozenset(left), frozenset(right)}
    facts = tuple(facts)
    domain = next(
        (
            fact
            for fact in facts
            if (parsed := parse_predicate(fact))[0] == "ncoll"
            and frozenset(parsed[1]) in triangles
        ),
        None,
    )
    if domain is None:
        return None
    support = equal_orientation_support(left, right, facts)
    if support is None:
        return None
    return tuple(dict.fromkeys((*support, domain)))


def _verify_transfer(
    conclusion: str, candidate_premises: tuple[str, ...], known: dict[str, str]
) -> tuple[str, ...] | None:
    """Verify exact point-equality Transfer over any predicate using known eqpoints."""
    eq_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for fact in known.values():
        kind, args = parse_predicate(fact)
        if kind == "eqpoint" and len(args) == 2 and args[0] != args[1]:
            u, v = args
            if all(map(is_point, (u, v))):
                eq_adj[u].append((v, fact))
                eq_adj[v].append((u, fact))
    if not eq_adj:
        return None

    c_kind, c_args = parse_predicate(conclusion)
    parent: dict[str, str] = {}

    def find_root(pt: str) -> str:
        while parent.get(pt, pt) != pt:
            parent[pt] = parent.get(parent[pt], parent[pt])
            pt = parent[pt]
        return pt

    for u, edges in eq_adj.items():
        ru = find_root(u)
        for v, _ in edges:
            rv = find_root(v)
            if ru != rv:
                parent[rv] = ru
                ru = find_root(u)

    def normalize_with_eqpoints(kind: str, args: tuple[str, ...]) -> str:
        mapped = tuple(find_root(arg) if is_point(arg) else arg for arg in args)
        return canonical(" ".join((kind, *mapped)))

    target_norm = normalize_with_eqpoints(c_kind, c_args)

    def path_facts(start: str, goal: str) -> list[str]:
        if start == goal:
            return []
        seen = {start}
        queue = deque([(start, ())])
        while queue:
            cur, used = queue.popleft()
            for nxt, edge_fact in eq_adj[cur]:
                if nxt == goal:
                    return [*used, edge_fact]
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, (*used, edge_fact)))
        return []

    seen_sources = set()
    ordered_sources = []
    for cand in candidate_premises:
        canon_cand = canonical(cand)
        if canon_cand in known and canon_cand not in seen_sources:
            seen_sources.add(canon_cand)
            ordered_sources.append(known[canon_cand])
    for fact in known.values():
        canon_fact = canonical(fact)
        if canon_fact not in seen_sources and parse_predicate(fact)[0] == c_kind:
            seen_sources.add(canon_fact)
            ordered_sources.append(fact)

    for source_fact in ordered_sources:
        d_kind, d_args = parse_predicate(source_fact)
        if d_kind != c_kind or len(d_args) != len(c_args):
            continue
        if normalize_with_eqpoints(d_kind, d_args) != target_norm:
            continue
        by_root: dict[str, list[str]] = defaultdict(list)
        for arg in (*d_args, *c_args):
            if is_point(arg):
                root = find_root(arg)
                if arg not in by_root[root]:
                    by_root[root].append(arg)
        witnesses = [source_fact]
        for pts in by_root.values():
            anchor = pts[0]
            for other in pts[1:]:
                for edge_fact in path_facts(anchor, other):
                    if edge_fact not in witnesses:
                        witnesses.append(edge_fact)
        return tuple(witnesses)
    return None


def _verify_trivial(conclusion: str, known: dict[str, str]) -> tuple[str, ...] | None:
    """Verify exact syntactic tautologies independently of linear-AR coverage."""
    kind, args = parse_predicate(conclusion)
    if kind == "eqpoint" and len(args) == 2 and args[0] == args[1]:
        return ()
    if kind == "coll" and len(args) == 3 and len(set(args)) < 3:
        return ()
    if (
        kind == "cong"
        and len(args) == 4
        and tuple(sorted(args[:2])) == tuple(sorted(args[2:]))
    ):
        return ()
    if kind in {"simtri", "contri"} and len(args) == 6 and args[:3] == args[3:]:
        tri = tuple(args[:3])
        if len(set(tri)) == 3:
            ncoll_stmt = " ".join(("ncoll", *tri))
            witness = _noncollinearity_witness(ncoll_stmt, known.values()) or known.get(
                canonical(ncoll_stmt)
            )
            if witness is not None:
                return (witness,)
    if kind == "sameclock":
        witness = _exact_numerical_witness(conclusion, tuple(known.values()))
        if witness is not None:
            return (witness,)
    return None


def certify_entailed_coverage(target, source, mapping):
    """Replay a coverage candidate, including any inferred conditions."""

    def instantiate(fact):
        kind, points = parse_predicate(fact)
        return " ".join((kind, *(mapping[point] for point in points)))

    mapped = tuple(map(instantiate, source.premises))
    known = {canonical(fact) for fact in target.premises}
    guards = {guard_key(fact) for fact in target.guards}
    missing = tuple(
        fact
        for fact in map(instantiate, source.guards)
        if guard_key(fact) not in guards
    )
    if missing:
        entailed = {guard_key(fact) for fact in entailed_guards(target)}
        if any(guard_key(fact) not in entailed for fact in missing):
            return None
    target_facts = [fact.split() for fact in target.premises]
    steps = [
        (fact.split(), target_facts, "AR Simplified")
        for fact in mapped
        if canonical(fact) not in known
    ]
    source_facts = [fact.split() for fact in mapped]
    steps.extend(
        (head.split(), source_facts, source.name) for head in target.conclusions
    )
    proof = check_derivation(
        target._replace(guards=(*target.guards, *missing)),
        {source.name: source},
        steps,
        allow_linear_ar=True,
    )
    return (proof, missing) if proof is not None else None


def check_derivation(
    target: Rule,
    sources: dict[str, Rule],
    steps: Iterable[tuple[list[str], list[list[str]], str]],
    *,
    allow_linear_ar: bool = False,
    match_budget: int | None = 2048,
    non_injective_sources: frozenset[str] = frozenset(),
    linear_cache: dict | None = None,
    coordinates=None,
    algebraic_seconds: float = 0.0,
    algebraic_budget: int = 6,
    alg_budget: list[int] | None = None,
    alg_guard_cache: dict[tuple, bool] | None = None,
    alg_ar_cache: dict[tuple, bool] | None = None,
) -> DerivationCertificate | None:
    """Return the checked proof of all target conclusions, if available.

    The numerical search can propose steps. The checker only accepts target
    hypotheses and instances of supplied rules whose guards are available.
    """
    guard_state = None
    if alg_budget is None:
        alg_budget = [algebraic_budget]
    if alg_guard_cache is None:
        alg_guard_cache = {}
    if alg_ar_cache is None:
        alg_ar_cache = {}
    known = {canonical(fact): fact for fact in target.premises}
    if allow_linear_ar:
        for fact in target.guards:
            known.setdefault(canonical(fact), fact)
    goals = {canonical(fact) for fact in target.conclusions}
    witnesses = {}
    alg_synth_facts: set[str] = set()
    saw_rejected_sameclock = False
    for tokens, dependencies, reason in steps:
        conclusion = " ".join(tokens)
        fact = canonical(conclusion)
        effective_reason = reason
        algebraic = allow_linear_ar and reason in _LINEAR_AR
        numerical = (
            allow_linear_ar
            and reason == "Numerical Check"
            and tokens[0] in {"ncoll", "sameclock"}
        )
        transfer = allow_linear_ar and reason == "Transfer"
        if (
            fact in known
            or reason == target.name
            or (
                reason not in sources
                and not algebraic
                and not numerical
                and not transfer
            )
        ):
            continue
        premises = tuple(" ".join(tokens) for tokens in dependencies)
        exact_transfer_witness = (
            _verify_transfer(conclusion, premises, known) if transfer else None
        )
        exact_trivial_witness = (
            _verify_trivial(conclusion, known)
            if allow_linear_ar and reason == "Trivial"
            else None
        )
        if exact_transfer_witness is not None:
            premises = exact_transfer_witness
            dependencies = [fact.split() for fact in exact_transfer_witness]
            reason = "Transfer"
            effective_reason = reason
            instance = Rule("", premises, (conclusion,), target.guards)
            verified = True
        elif exact_trivial_witness is not None:
            premises = exact_trivial_witness
            dependencies = [fact.split() for fact in exact_trivial_witness]
            reason = "Trivial"
            effective_reason = reason
            instance = Rule("", premises, (conclusion,), target.guards)
            verified = True
        else:
            synthesized_from_known = False
            if reason in {"r34", "r35"} and any(
                canonical(premise) not in known
                and parse_predicate(premise)[0] == "sameclock"
                for premise in premises
            ):
                aa_prems = tuple(
                    premise
                    for premise in premises
                    if parse_predicate(premise)[0] != "sameclock"
                )
                aa_key = "native_aa_simtri" if reason == "r34" else "native_aa_simtrir"
                if aa_key in sources and all(
                    canonical(premise) in known for premise in aa_prems
                ):
                    premises = aa_prems
                    dependencies = [premise.split() for premise in aa_prems]
                    effective_reason = aa_key
            if transfer or any(canonical(premise) not in known for premise in premises):
                if any(
                    canonical(premise) not in known
                    and parse_predicate(premise)[0] == "sameclock"
                    for premise in premises
                ):
                    saw_rejected_sameclock = True
                if not (algebraic or transfer) or len(known) > 128:
                    continue
                premises = tuple(known.values())
                dependencies = [premise.split() for premise in premises]
                reason = "AR Simplified"
                effective_reason = reason
                algebraic = True
                synthesized_from_known = True
            instance = Rule("", premises, (conclusion,), target.guards)
            if numerical:
                available = premises or tuple(known.values())
                witness = _exact_numerical_witness(conclusion, available)
                evidence = (
                    (witness,)
                    if witness is not None
                    else (
                        _orientation_chain(conclusion, available)
                        or _orientation_area_witness(conclusion, available)
                        or _line_closure_ncoll_witness(conclusion, available)
                    )
                )
                if evidence is None and premises and len(known) <= 128:
                    all_known = tuple(known.values())
                    witness = _exact_numerical_witness(conclusion, all_known)
                    evidence = (
                        (witness,)
                        if witness is not None
                        else (
                            _orientation_chain(conclusion, all_known)
                            or _orientation_area_witness(conclusion, all_known)
                            or _line_closure_ncoll_witness(conclusion, all_known)
                        )
                    )
                verified = evidence is not None
                if verified:
                    premises = evidence
                    dependencies = [fact.split() for fact in evidence]
                elif (
                    coordinates
                    and algebraic_seconds > 0
                    and _algebraic_guard_entailed(
                        target,
                        conclusion,
                        coordinates,
                        alg_guard_cache,
                        alg_budget,
                        algebraic_seconds,
                    )
                ):
                    verified = True
                    premises = target.premises
                    dependencies = [p.split() for p in premises]
                if not verified and tokens[0] == "sameclock":
                    saw_rejected_sameclock = True
            elif algebraic:
                if linear_cache is not None:
                    cache_key = (premises, target.guards, conclusion)
                    verified = linear_cache.get(cache_key)
                    if verified is None:
                        verified = check_linear_conclusion(instance)
                        linear_cache[cache_key] = verified
                else:
                    verified = check_linear_conclusion(instance)
                if verified and synthesized_from_known and saw_rejected_sameclock:
                    alg_synth_facts.add(fact)
                if not verified and len(known) <= 128:
                    all_known = tuple(known.values())
                    full_inst = Rule("", all_known, (conclusion,), target.guards)
                    if linear_cache is not None:
                        cache_key = (all_known, target.guards, conclusion)
                        full_ok = linear_cache.get(cache_key)
                        if full_ok is None:
                            full_ok = check_linear_conclusion(full_inst)
                            linear_cache[cache_key] = full_ok
                    else:
                        full_ok = check_linear_conclusion(full_inst)
                    if full_ok:
                        premises = all_known
                        dependencies = [p.split() for p in premises]
                        reason = "AR Simplified"
                        effective_reason = reason
                        verified = True
                        if saw_rejected_sameclock:
                            alg_synth_facts.add(fact)
                has_source_witness = any(
                    step[2] in sources for step, _ in witnesses.values()
                )
                if (
                    not verified
                    and (
                        not synthesized_from_known
                        or (has_source_witness and not saw_rejected_sameclock)
                    )
                    and coordinates
                    and algebraic_seconds > 0
                ):
                    step_prems = _encodable_premises(premises)
                    alg_key = (conclusion, step_prems)
                    alg_ok = alg_ar_cache.get(alg_key)
                    if alg_ok is None and step_prems and alg_budget[0] > 0:
                        alg_budget[0] -= 1
                        try:
                            alg_ok = (
                                certify_algebraic_rule_status(
                                    Rule("", step_prems, (conclusion,), target.guards),
                                    coordinates,
                                    seconds=algebraic_seconds,
                                    skip_runtime_check=True,
                                )
                                == "certified"
                            )
                        except ValueError:
                            alg_ok = False
                        alg_ar_cache[alg_key] = alg_ok
                    if alg_ok:
                        premises = step_prems
                        dependencies = [p.split() for p in premises]
                        verified = True
                        if synthesized_from_known:
                            alg_synth_facts.add(fact)
            else:
                source = sources[effective_reason]
                if not is_point_rule(source):
                    continue

                if not source.guards:
                    options = build_match_options(
                        extract_literals(instance._replace(guards=()))
                    )
                    verified = any(
                        find_match(
                            extract_literals(source._replace(conclusions=(head,))),
                            options,
                            remaining=match_budget,
                            charge_skipped=False,
                            injective=effective_reason not in non_injective_sources,
                        )
                        for head in source.conclusions
                    )
                else:
                    if guard_state is None or guard_state[0] != len(known):
                        known_premises = tuple(
                            fact
                            for fact in known.values()
                            if parse_predicate(fact)[0] not in _GUARD_KINDS
                        )
                        known_guards = tuple(
                            dict.fromkeys(
                                (
                                    *target.guards,
                                    *(
                                        fact
                                        for fact in known.values()
                                        if parse_predicate(fact)[0] in _GUARD_KINDS
                                    ),
                                )
                            )
                        )
                        dist_rule = with_entailed_distance_guards(
                            Rule("", known_premises, (), known_guards)
                        )
                        existing_keys = {guard_key(g) for g in dist_rule.guards}
                        extra_ncoll, extra_npara = entailed_ncoll_and_npara(
                            known_premises,
                            dist_rule.guards,
                            include_ncoll_guards=True,
                        )
                        extra_guards = []
                        for tri in sorted(tuple(sorted(t)) for t in extra_ncoll):
                            stmt = "ncoll " + " ".join(tri)
                            key = guard_key(stmt)
                            if key not in existing_keys:
                                existing_keys.add(key)
                                extra_guards.append(stmt)
                        for s1, s2 in sorted(extra_npara):
                            stmt = "npara " + " ".join((*s1, *s2))
                            key = guard_key(stmt)
                            if key not in existing_keys:
                                existing_keys.add(key)
                                extra_guards.append(stmt)
                        match_guards = (*dist_rule.guards, *extra_guards)
                        match_guard_keys = {guard_key(g) for g in match_guards}
                        dom = angle_domain(Rule("", known_premises, (), match_guards))
                        guard_state = (
                            len(known),
                            known_premises,
                            match_guards,
                            match_guard_keys,
                            dom,
                        )
                    _, known_premises, match_guards, match_guard_keys, dom = guard_state
                    options = build_match_options(
                        extract_literals(instance._replace(guards=match_guards))
                    )
                    verified = any(
                        find_match(
                            extract_literals(source._replace(conclusions=(head,))),
                            options,
                            remaining=match_budget,
                            charge_skipped=False,
                            injective=effective_reason not in non_injective_sources,
                        )
                        for head in source.conclusions
                    )
                    if not verified:
                        deferred_kinds = (
                            _ALGEBRAIC_DEFERRED_GUARDS
                            if coordinates and algebraic_seconds > 0
                            else _DEFERRED_MATCH_GUARDS
                        )
                        kept_guards = []
                        deferred_guards = []
                        for guard in source.guards:
                            gkind, gargs = parse_predicate(guard)
                            if gkind in deferred_kinds:
                                deferred_guards.append((gkind, gargs))
                            else:
                                kept_guards.append(guard)
                        if deferred_guards:

                            def _accept_deferred(mapping):
                                for gkind, gargs in deferred_guards:
                                    if not all(p in mapping for p in gargs):
                                        return False
                                    mapped = tuple(mapping[p] for p in gargs)
                                    mapped_stmt = " ".join((gkind, *mapped))
                                    if guard_key(mapped_stmt) in match_guard_keys:
                                        continue
                                    if gkind in {"npara", "nperp"}:
                                        if slope_guard_entailed(
                                            known_premises,
                                            match_guards,
                                            gkind,
                                            mapped,
                                        ):
                                            continue
                                    elif gkind == "angle_defined":
                                        if (
                                            len(mapped) == 8
                                            and set(angle_guard_slopes(mapped)) <= dom
                                            and angle_defined_by_slope_classes(
                                                known_premises,
                                                match_guards,
                                                mapped,
                                            )
                                        ):
                                            continue
                                        if (
                                            len(mapped) == 8
                                            and coordinates
                                            and algebraic_seconds > 0
                                        ):
                                            pairs = (
                                                (mapped[0], mapped[1]),
                                                (mapped[2], mapped[3]),
                                                (mapped[4], mapped[5]),
                                                (mapped[6], mapped[7]),
                                            )
                                            if all(
                                                guard_key(f"diff {a} {b}")
                                                in match_guard_keys
                                                or _algebraic_guard_entailed(
                                                    target,
                                                    f"diff {a} {b}",
                                                    coordinates,
                                                    alg_guard_cache,
                                                    alg_budget,
                                                    algebraic_seconds,
                                                )
                                                for a, b in pairs
                                            ):
                                                continue
                                        return False
                                    if (
                                        coordinates
                                        and algebraic_seconds > 0
                                        and _algebraic_guard_entailed(
                                            target,
                                            mapped_stmt,
                                            coordinates,
                                            alg_guard_cache,
                                            alg_budget,
                                            algebraic_seconds,
                                        )
                                    ):
                                        continue
                                    return False
                                return True

                            reduced_source = source._replace(guards=tuple(kept_guards))
                            verified = any(
                                find_match(
                                    extract_literals(
                                        reduced_source._replace(conclusions=(head,))
                                    ),
                                    options,
                                    remaining=match_budget,
                                    accept=_accept_deferred,
                                    charge_skipped=False,
                                    injective=effective_reason
                                    not in non_injective_sources,
                                )
                                for head in source.conclusions
                            )
        if verified:
            known[fact] = conclusion
            witnesses[fact] = (
                (tokens, dependencies, effective_reason),
                tuple(map(canonical, premises)),
            )
    if not goals <= known.keys():
        return None

    used = set()
    visited = set()
    pending = list(goals)
    while pending:
        fact = pending.pop()
        if fact in visited or fact not in witnesses:
            continue
        visited.add(fact)
        step, dependencies = witnesses[fact]
        if step[2] in sources:
            used.add(step[2])
        pending.extend(dependencies)
    if not used and (visited & alg_synth_facts):
        return None
    proof = tuple(step for fact, (step, _) in witnesses.items() if fact in visited)
    return DerivationCertificate(tuple(sorted(used)), proof)


NON_INJECTIVE_BUILTIN_RULES = frozenset(
    {
        "r34",
        "r35",
        "native_aa_simtri",
        "native_aa_simtrir",
        "r52",
        "r53",
        "r60",
        "r61",
        "r62",
        "r63",
        "r101",
        "r102",
        "r103",
        "r104",
    }
)

_UNCERTIFIABLE_BUILTIN_RULES = (
    "r105",
    "r106",
    "r107",
    "r108",
    "r109",
    "r112",
    "r113",
)

_LINEAR_AR_REASONS = frozenset(
    {
        "AR with Dist",
        "AR with Distlog",
        "AR with Slope",
        "AR Simplified",
        "Trivial",
    }
)

_TRACE_REACHABLE_CHECKS = frozenset(
    {"ncoll", "sameclock", "diff", "npara", "nperp", "sameside"}
)


@lru_cache(maxsize=1)
def builtin_theory():
    """Load the solver's enabled built-in rules plus native DDAR theorem forms."""
    from ...configs import default_rules_path, load_solver_config
    from ...formulations.rule import Rule as BuiltinRule

    config = load_solver_config()
    parsed = [
        Rule(
            rule.descrption.split()[0],
            tuple(" ".join(premise) for premise in rule.premises),
            tuple(" ".join(head) for head in rule.conclusions),
            (),
        )
        for rule in BuiltinRule.parse_txt_file(default_rules_path())
    ]
    counts = Counter(rule.name for rule in parsed)
    enabled = {
        rule.name: rule
        for rule in parsed
        if counts[rule.name] == 1 and config.get(rule.name, False)
    }
    # Native DDAR reuses some rule IDs and exports a three-point ncoll in
    # the converse of the inscribed angle theorem. Give the independently
    # checked forms distinct IDs so replay never trusts the native ID alone.
    enabled.update(
        {
            "native_aa_simtri": Rule(
                "native_aa_simtri",
                (
                    "eqangle p1 p0 p1 p2 p4 p3 p4 p5",
                    "eqangle p2 p0 p2 p1 p5 p3 p5 p4",
                ),
                ("simtri p0 p1 p2 p3 p4 p5",),
                ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
            ),
            "native_aa_simtrir": Rule(
                "native_aa_simtrir",
                (
                    "eqangle p1 p0 p1 p2 p4 p5 p4 p3",
                    "eqangle p2 p0 p2 p1 p5 p4 p5 p3",
                ),
                ("simtrir p0 p1 p2 p3 p4 p5",),
                ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
            ),
            "native_isosceles_angles": Rule(
                "native_isosceles_angles",
                ("cong p0 p1 p0 p2",),
                ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
                ("ncoll p0 p1 p2",),
            ),
            "native_isosceles_lengths": Rule(
                "native_isosceles_lengths",
                ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
                ("cong p0 p1 p0 p2",),
                ("ncoll p0 p1 p2",),
            ),
            "native_sss_contri": Rule(
                "native_sss_contri",
                (
                    "cong p0 p1 p3 p4",
                    "cong p0 p2 p3 p5",
                    "cong p1 p2 p4 p5",
                    "sameclock p0 p1 p2 p3 p4 p5",
                ),
                ("contri p0 p1 p2 p3 p4 p5",),
                (),
            ),
            "native_sss_contrir": Rule(
                "native_sss_contrir",
                (
                    "cong p0 p1 p3 p4",
                    "cong p0 p2 p3 p5",
                    "cong p1 p2 p4 p5",
                    "sameclock p0 p1 p2 p3 p5 p4",
                ),
                ("contrir p0 p1 p2 p3 p4 p5",),
                (),
            ),
            "native_sas_contri": Rule(
                "native_sas_contri",
                (
                    "cong p0 p1 p3 p4",
                    "cong p1 p2 p4 p5",
                    "eqangle p0 p1 p1 p2 p3 p4 p4 p5",
                    "sameclock p0 p1 p2 p3 p4 p5",
                ),
                ("contri p0 p1 p2 p3 p4 p5",),
                (),
            ),
            "native_sas_contrir": Rule(
                "native_sas_contrir",
                (
                    "cong p0 p1 p3 p4",
                    "cong p1 p2 p4 p5",
                    "eqangle p0 p1 p1 p2 p4 p5 p3 p4",
                    "sameclock p0 p1 p2 p3 p5 p4",
                ),
                ("contrir p0 p1 p2 p3 p4 p5",),
                (),
            ),
            "native_cyclic_converse": Rule(
                "native_cyclic_converse",
                ("eqangle p2 p0 p2 p1 p3 p0 p3 p1", "ncoll p0 p1 p2"),
                ("cyclic p0 p1 p2 p3",),
                ("diff p2 p3",),
            ),
            "r103": Rule(
                "r103",
                ("contri p0 p1 p2 p3 p4 p5",),
                (
                    "cong p0 p1 p3 p4",
                    "cong p0 p2 p3 p5",
                    "cong p1 p2 p4 p5",
                    "eqangle p0 p1 p1 p2 p3 p4 p4 p5",
                    "eqangle p1 p2 p2 p0 p4 p5 p5 p3",
                    "eqangle p2 p0 p0 p1 p5 p3 p3 p4",
                ),
                (),
            ),
            "r104": Rule(
                "r104",
                ("contrir p0 p1 p2 p3 p4 p5",),
                (
                    "cong p0 p1 p3 p4",
                    "cong p0 p2 p3 p5",
                    "cong p1 p2 p4 p5",
                    "eqangle p0 p1 p1 p2 p4 p5 p3 p4",
                    "eqangle p1 p2 p2 p0 p5 p3 p4 p5",
                    "eqangle p2 p0 p0 p1 p3 p4 p5 p3",
                ),
                (),
            ),
            "r72": Rule(
                "r72",
                ("cong p0 p1 p0 p2", "cong p0 p1 p0 p3"),
                ("circle p0 p1 p2 p3",),
                ("ncoll p1 p2 p3",),
            ),
            "r73": Rule(
                "r73",
                ("circle p0 p1 p2 p3",),
                ("cong p0 p1 p0 p2", "cong p0 p1 p0 p3", "cong p0 p2 p0 p3"),
                (),
            ),
        }
    )
    return config, enabled


def normalize_builtin_trace(steps):
    """Select the proof schema by both the native rule ID and its output."""
    aliases = {
        ("r82", "para"): "AR Simplified",
        ("r56", "cong"): "AR Simplified",
        ("r111", "eqangle"): "native_isosceles_angles",
        ("r110", "cong"): "native_isosceles_lengths",
        ("r110", "contri"): "native_sss_contri",
        ("r111", "contrir"): "native_sss_contrir",
        ("r112", "contri"): "native_sas_contri",
        ("r113", "contrir"): "native_sas_contrir",
        ("r04", "cyclic"): "native_cyclic_converse",
    }
    return [
        (tokens, deps, aliases.get((reason, tokens[0]), reason) if tokens else reason)
        for tokens, deps, reason in steps
    ]


def _run_ddar(ddar, *args, timeout_seconds: float = 1.0):
    try:
        return ddar.run_ddar(*args, timeout_seconds=timeout_seconds)
    except TypeError as exc:
        if "timeout_seconds" not in str(exc):
            raise
        return ddar.run_ddar(*args)


def builtin_shortening(target: Rule, points, *, seconds: float = 1.3):
    """Use the built-in proof trace to propose a shorter antecedent."""
    from ...api import DDAR
    from .certificate import certify_algebraic_shortening, slice_proof_premises

    config, _ = builtin_theory()

    def tokens(facts):
        return [(kind, list(args)) for kind, args in map(parse_predicate, facts)]

    solved, trace = _run_ddar(
        DDAR,
        target.name,
        points,
        tokens(target.premises),
        tokens(target.conclusions),
        5,
        dict(
            config,
            targeted_ar=False,
            simplify_ar=False,
            export_goal_proofs_only=True,
        ),
        timeout_seconds=0.03,
    )
    if solved:
        proposal = slice_proof_premises(target, trace)
        if proposal is not None:
            return certify_algebraic_shortening(
                target, proposal, points, seconds=seconds
            )
    return None


def analyze_builtin_rule(
    target: Rule, points, *, levels: int = 5, timeout_seconds: float = 0.03
):
    """Classify a rule against built-in DDAR and extract a slice proposal when uncertified."""
    from ...api import DDAR
    from .certificate import slice_proof_premises

    config, sources = builtin_theory()
    search_config = dict(
        config,
        targeted_ar=False,
        simplify_ar=False,
        export_goal_proofs_only=True,
    )
    search_config.update(dict.fromkeys(_UNCERTIFIABLE_BUILTIN_RULES, False))

    def tokens(facts):
        return [(kind, list(args)) for kind, args in map(parse_predicate, facts)]

    premises, goals = tokens(target.premises), tokens(target.conclusions)

    def search(options, depth):
        solved, trace = _run_ddar(
            DDAR,
            target.name,
            points,
            premises,
            goals,
            depth,
            options,
            timeout_seconds=timeout_seconds,
        )
        if not solved:
            return None, None, False
        proof = certify_native_derivation(target, {}, sources, trace)
        used_orientation = any(
            fact and fact[0] == "sameclock" and reason == "Numerical Check"
            for fact, _, reason in trace
        )
        return proof, trace, used_orientation

    proof, trace, used_orientation = search(search_config, levels)
    if proof is not None:
        return "proved", proof
    if used_orientation:
        restricted = dict(search_config)
        restricted.update(
            dict.fromkeys(
                (
                    "r34",
                    "r35",
                    "r60",
                    "r61",
                    "r62",
                    "r63",
                    "r110",
                    "r111",
                ),
                False,
            )
        )
        alt_proof, alt_trace, _ = search(restricted, levels)
        if alt_proof is not None:
            return "proved", alt_proof
        if trace is None and alt_trace is not None:
            trace = alt_trace
    if trace is None:
        return "unsolved", None
    return "solved_proposal", slice_proof_premises(target, trace)


def find_builtin_derivation(
    target: Rule, points, *, levels: int = 5, timeout_seconds: float = 0.03
):
    """Find a proof in the built-in theory and reject unchecked numerical steps."""
    status, payload = analyze_builtin_rule(
        target, points, levels=levels, timeout_seconds=timeout_seconds
    )
    return payload if status == "proved" else None


def _missing_trace_guards(
    target: Rule, sources: dict[str, Rule], single_trace, *, linear_cache=None
):
    """Collect guards entailed along a single trace without circularity."""
    enriched_base = with_native_distance_guards(target)
    extra = list(entailed_guards(enriched_base))
    seen = {guard_key(guard) for guard in (*enriched_base.guards, *extra)}
    proved_facts = list(enriched_base.premises)
    proved_keys = {canonical(fact) for fact in proved_facts}
    proved_keys.update(canonical(guard) for guard in (*enriched_base.guards, *extra))
    guards_dirty = False

    def _probe_rule():
        return enriched_base._replace(
            premises=tuple(proved_facts),
            guards=tuple(dict.fromkeys((*enriched_base.guards, *extra))),
        )

    def _refresh_entailed_guards():
        nonlocal guards_dirty
        if not guards_dirty:
            return
        guards_dirty = False
        for derived_guard in entailed_guards(_probe_rule()):
            gkey = guard_key(derived_guard)
            if gkey not in seen:
                seen.add(gkey)
                extra.append(derived_guard)
                proved_keys.add(canonical(derived_guard))

    def _record_proved(fact):
        nonlocal guards_dirty
        key = canonical(fact)
        if key in proved_keys:
            return
        proved_keys.add(key)
        proved_facts.append(fact)
        guards_dirty = True

    for tokens, deps, reason in single_trace:
        if not tokens or reason == "Premise":
            continue
        if reason == "Numerical Check":
            _refresh_entailed_guards()
            candidate = " ".join(tokens)
            key = guard_key(candidate)
            if key not in seen and entails_guards(
                _probe_rule(), target._replace(guards=(candidate,))
            ):
                seen.add(key)
                extra.append(candidate)
                proved_keys.add(canonical(candidate))
            continue
        fact = " ".join(tokens)
        if canonical(fact) in proved_keys:
            continue
        if reason in _LINEAR_AR_REASONS or reason == "Transfer":
            dep_facts = tuple(" ".join(dep) for dep in deps)
            if reason == "Transfer" or any(
                canonical(dep) not in proved_keys for dep in dep_facts
            ):
                if len(proved_facts) > 128:
                    continue
                dep_facts = tuple(proved_facts)
            probe_guards = _probe_rule().guards
            if linear_cache is not None:
                cache_key = (dep_facts, probe_guards, fact)
                linear_ok = linear_cache.get(cache_key)
                if linear_ok is None:
                    linear_ok = check_linear_conclusion(
                        Rule("", dep_facts, (fact,), probe_guards)
                    )
                    linear_cache[cache_key] = linear_ok
            else:
                linear_ok = check_linear_conclusion(
                    Rule("", dep_facts, (fact,), probe_guards)
                )
            if linear_ok:
                _record_proved(fact)
            continue
        source = sources.get(reason)
        if (
            source is None
            or len(deps) != len(source.premises)
            or any(canonical(" ".join(dep)) not in proved_keys for dep in deps)
        ):
            continue
        known_facts = (*(" ".join(dep) for dep in deps), fact)
        options = build_match_options(extract_literals(Rule("", known_facts, (), ())))
        stmt_kind = tokens[0]
        injective = reason not in NON_INJECTIVE_BUILTIN_RULES
        if not source.guards:
            for head in source.conclusions:
                if parse_predicate(head)[0] != stmt_kind:
                    continue
                probe = Rule(source.name, (*source.premises, head), (), ())
                body = tuple(
                    (field, shape, literal)
                    for field, shape, literal in extract_literals(probe)
                    if field != 2
                )
                if find_match(
                    body,
                    options,
                    remaining=64,
                    charge_skipped=False,
                    injective=injective,
                ):
                    _record_proved(fact)
                    break
            continue
        _refresh_entailed_guards()
        guard_points = {
            arg
            for guard in source.guards
            for arg in parse_predicate(guard)[1]
            if is_point(arg)
        }
        probe_rule = _probe_rule()
        for head in source.conclusions:
            if parse_predicate(head)[0] != stmt_kind:
                continue
            probe = Rule(source.name, (*source.premises, head), (), ())
            body = tuple(
                (field, shape, literal)
                for field, shape, literal in extract_literals(probe)
                if field != 2
            )
            matched_guards = []

            def accept_entailed(
                binding,
                source_guards=source.guards,
                needed_points=guard_points,
                current_probe=probe_rule,
                out=matched_guards,
            ):
                if not needed_points <= binding.keys():
                    return False
                instantiated = tuple(
                    " ".join(
                        (
                            kind,
                            *(binding[arg] if is_point(arg) else arg for arg in args),
                        )
                    )
                    for kind, args in map(parse_predicate, source_guards)
                )
                if not entails_guards(
                    current_probe, target._replace(guards=instantiated)
                ):
                    return False
                out[:] = instantiated
                return True

            if find_match(
                body,
                options,
                remaining=64,
                charge_skipped=False,
                injective=injective,
                accept=accept_entailed,
            ):
                for guard in matched_guards:
                    key = guard_key(guard)
                    if key not in seen:
                        seen.add(key)
                        extra.append(guard)
                        proved_keys.add(canonical(guard))
                _record_proved(fact)
                break
    _refresh_entailed_guards()
    return enriched_base._replace(
        guards=tuple(dict.fromkeys((*enriched_base.guards, *extra)))
    )


def _trace_goals_reachable(target: Rule, sources: dict[str, Rule], trace_steps) -> bool:
    """Return True only when all target conclusions are reachable without unknown sources."""
    reachable = {canonical(fact) for fact in (*target.premises, *target.guards)}
    goals = {canonical(fact) for fact in target.conclusions}
    if goals <= reachable:
        return True
    for tokens, deps, reason in trace_steps:
        if not tokens or reason == target.name:
            continue
        fact = canonical(" ".join(tokens))
        if fact in reachable:
            continue
        if reason in _LINEAR_AR_REASONS or reason == "Transfer":
            reachable.add(fact)
        elif reason == "Numerical Check" and tokens[0] in _TRACE_REACHABLE_CHECKS:
            reachable.add(fact)
        elif reason in sources and is_point_rule(sources[reason]):
            if all(canonical(" ".join(dep)) in reachable for dep in deps):
                reachable.add(fact)
    return goals <= reachable


def certify_native_derivation(
    target: Rule,
    bank: dict[str, Rule],
    builtin_rules: dict[str, Rule],
    trace,
    *,
    coordinates=None,
    algebraic_seconds: float = 0.0,
    algebraic_budget: int = 6,
):
    """Validate a native DDAR trace into a replayable DerivationCertificate."""
    steps = tuple(
        (list(stmt), [list(dep) for dep in deps], reason)
        for stmt, deps, reason in trace
    )
    normalized = tuple(normalize_builtin_trace(steps))
    same_trace = normalized == steps
    sources = dict(builtin_rules)
    for _, _, reason in steps:
        if reason != target.name and reason in bank:
            sources[reason] = bank[reason]
    has_distinct_raw_source = (not same_trace) and any(
        raw_reason != norm_reason and raw_reason in sources
        for (_, _, raw_reason), (_, _, norm_reason) in zip(
            steps, normalized, strict=True
        )
    )
    norm_ok = _trace_goals_reachable(target, sources, normalized)
    steps_ok = (
        _trace_goals_reachable(target, sources, steps)
        if has_distinct_raw_source
        else False
    )
    if not norm_ok and not steps_ok:
        return None
    linear_cache = {}
    alg_budget = [algebraic_budget]
    alg_guard_cache: dict[tuple, bool] = {}
    alg_ar_cache: dict[tuple, bool] = {}

    def _check_view(rule_target, trace_steps):
        return check_derivation(
            rule_target,
            sources,
            trace_steps,
            allow_linear_ar=True,
            non_injective_sources=NON_INJECTIVE_BUILTIN_RULES,
            linear_cache=linear_cache,
            coordinates=coordinates,
            algebraic_seconds=algebraic_seconds,
            algebraic_budget=algebraic_budget,
            alg_budget=alg_budget,
            alg_guard_cache=alg_guard_cache,
            alg_ar_cache=alg_ar_cache,
        )

    views = []
    if norm_ok:
        views.append((1, normalized))
    if steps_ok:
        views.append((0, steps))
    for _, trace_view in views:
        proof = _check_view(target, trace_view)
        if proof is not None:
            return proof
    base_guard_keys = {
        guard_key(g) for g in with_entailed_distance_guards(target).guards
    }
    checked_pairs = set()
    for view_id, trace_view in views:
        enriched = _missing_trace_guards(
            target, sources, trace_view, linear_cache=linear_cache
        )
        if {guard_key(g) for g in enriched.guards} <= base_guard_keys:
            continue
        pair_key = (enriched, view_id)
        if pair_key in checked_pairs:
            continue
        checked_pairs.add(pair_key)
        proof = _check_view(enriched, trace_view)
        if proof is not None:
            return proof
    return None


def slice_proof_premises(rule: Rule, steps) -> Rule | None:
    """Propose a shorter antecedent from a proof trace without trusting it."""
    premises = {canonical(fact) for fact in rule.premises}
    dependencies = {
        canonical(" ".join(fact)): parents for fact, parents, _ in steps if fact
    }
    pending = [canonical(fact) for fact in rule.conclusions]
    used = set()
    seen = set()
    while pending:
        fact = pending.pop()
        if fact in seen:
            continue
        seen.add(fact)
        if fact in premises:
            used.add(fact)
        else:
            pending.extend(
                canonical(" ".join(parent))
                for parent in dependencies.get(fact, ())
                if parent
            )
    shortened = rule._replace(
        premises=tuple(fact for fact in rule.premises if canonical(fact) in used),
    )
    old_points = {arg for fact in rule.premises for arg in parse_predicate(fact)[1]}
    new_points = {
        arg for fact in shortened.premises for arg in parse_predicate(fact)[1]
    }
    if old_points != new_points or not is_valid_shortening(rule, shortened):
        return None
    return shortened


def certify_algebraic_shortening_status(
    original, shortened, points, *, seconds=1.0, skip_runtime_check=False
):
    """Reprove all conclusions under a weaker antecedent and report timeouts."""
    if not is_valid_shortening(original, shortened):
        return None, False
    status = certify_algebraic_rule_status(
        shortened, points, seconds=seconds, skip_runtime_check=skip_runtime_check
    )
    if status == "certified":
        return shortened, False
    return None, status == "timeout"


def certify_algebraic_shortening(original, shortened, points, *, seconds=1.0):
    """Reprove all conclusions under a weaker antecedent with the exact algebra kernel."""
    return certify_algebraic_shortening_status(
        original, shortened, points, seconds=seconds
    )[0]


def certify_algebraic_rule_status(
    rule, points, *, seconds=1.0, skip_runtime_check=False
):
    """Certify each guarded equation and return certified, timeout, or rejected."""
    from ..algebra.search import prove
    from ..runtime import check_runtime, check_statements

    if not rule.conclusions:
        return "rejected"
    if not skip_runtime_check:
        row = {
            "points": [{"name": name, "x": x, "y": y} for name, x, y in points],
            "guards": ", ".join(rule.guards),
        }
        if not all(
            check_statements(row, (*rule.premises, *rule.guards, *rule.conclusions))
        ):
            return "rejected"
    premise_text = ", ".join(rule.premises)
    algebraic_guards = tuple(
        guard
        for guard in with_entailed_distance_guards(rule).guards
        if parse_predicate(guard)[0] not in {"sameclock", "sameside"}
    )
    orientation_guards = tuple(
        guard
        for guard in rule.guards
        if parse_predicate(guard)[0] in {"sameclock", "sameside"}
    )
    available_guard_keys = (
        {guard_key(guard) for guard in (*rule.guards, *entailed_guards(rule))}
        if orientation_guards
        else frozenset()
    )
    for conclusion in rule.conclusions:
        text = premise_text + " => " + conclusion
        try:
            status, added, _ = prove(
                text,
                algebraic_guards,
                lambda: orientation_guards,
                seconds=seconds,
                timings={},
            )
        except (ValueError, KeyError, NotImplementedError):
            return "rejected"
        if status in {"backend_timeout", "wall_timeout"}:
            return "timeout"
        if status != "certified" or (
            added
            and not all(guard_key(guard) in available_guard_keys for guard in added)
        ):
            return "rejected"
    if skip_runtime_check:
        return "certified"
    row["rule_text"] = premise_text + " => " + ", ".join(rule.conclusions)
    return "certified" if check_runtime(row)["passed"] else "rejected"


def certify_algebraic_rule(rule, points, *, seconds=1.0):
    """Certify each guarded equation and check that DDAR can emit it."""
    return certify_algebraic_rule_status(rule, points, seconds=seconds) == "certified"


def certify_equivalent_slice(original, proposal, points, *, seconds=0.7):
    """Keep only deletions proved from the proposed retained antecedent."""
    if (
        not is_valid_shortening(original, proposal)
        or original.guards != proposal.guards
    ):
        return None
    dropped = set(original.premises) - set(proposal.premises)
    removable = set()
    for premise in dict.fromkeys(original.premises):
        if premise not in dropped:
            continue
        goal = proposal._replace(conclusions=(premise,))
        if check_linear_conclusion(goal) or certify_algebraic_shortening(
            original._replace(conclusions=(premise,)),
            goal,
            points,
            seconds=seconds,
        ):
            removable.add(premise)
    if not removable:
        return None
    return original._replace(
        premises=tuple(
            premise for premise in original.premises if premise not in removable
        ),
    )
