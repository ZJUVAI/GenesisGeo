"""Rewrite rule premises using the original bound points."""

import re
from collections import Counter
from itertools import combinations

from ..rules import canonical, is_point, parse_predicate, split_rule_text
from .guards import distinct_pairs
from .model import Rule

DISCOVERY_POINT = re.compile(r"p\d+\Z")


def point_names(literals: tuple[str, ...]) -> set[str]:
    return {
        token
        for literal in literals
        for token in parse_predicate(literal)[1]
        if DISCOVERY_POINT.fullmatch(token)
    }


def contract(rule: Rule) -> Rule:
    protected = point_names(rule.conclusions)
    while True:
        points = point_names(rule.premises)
        premise_shapes = {
            fact: (kind, frozenset(args))
            for fact in rule.premises
            for kind, args in (parse_predicate(fact),)
        }
        shapes = set(premise_shapes.values())
        frequencies = Counter(kind for kind, _ in shapes)
        for source in sorted(points - protected):
            affected_premises = {
                fact for fact, (_, args) in premise_shapes.items() if source in args
            }
            # Renaming a literal preserves its predicate and its other points.
            # Even the rarest affected premise has to match a surviving one.
            kind, args = min(
                (premise_shapes[fact] for fact in affected_premises),
                key=lambda shape: frequencies[shape[0]],
            )
            fixed = args - {source}
            targets = [
                target
                for target in sorted(points - {source})
                if (kind, fixed | {target}) in shapes
            ]
            if not targets:
                continue
            affected_guards = {
                s for s in rule.guards if source in parse_predicate(s)[1]
            }
            premises = tuple(s for s in rule.premises if s not in affected_premises)
            guards = tuple(s for s in rule.guards if s not in affected_guards)
            premise_keys = {canonical(s) for s in premises}
            guard_keys = {canonical(s) for s in guards}
            for target in targets:
                if not all(
                    project(s, source, target) in premise_keys
                    for s in affected_premises
                ):
                    continue
                if not all(
                    project(s, source, target) in guard_keys for s in affected_guards
                ):
                    continue
                rule = rule._replace(premises=premises, guards=guards)
                break
            else:
                continue
            break
        else:
            return rule


def project(literal: str, source: str, target: str):
    kind, points = parse_predicate(literal)
    return canonical(" ".join([kind, *(target if p == source else p for p in points)]))


def reduce_incidence_premises(rule: Rule) -> Rule:
    """Remove triples or quadruples certified by two surviving incidences."""
    distinct = set()
    noncollinear = set()
    for guard in rule.guards:
        kind, args = parse_predicate(guard)
        if kind == "diff" and len(set(args)) == 2:
            distinct.add(frozenset(args))
        elif kind == "ncoll" and len(set(args)) == 3:
            noncollinear.add(frozenset(args))
            distinct.update(frozenset(pair) for pair in combinations(args, 2))

    removed = set()
    for kind, arity, anchors in (("coll", 3, distinct), ("cyclic", 4, noncollinear)):
        active = {}
        for literal in rule.premises:
            predicate, args = parse_predicate(literal)
            if predicate == kind and len(set(args)) == arity:
                active[literal] = frozenset(args)
        # Traverse in reverse so earlier equivalent checks survive.
        for target in reversed(tuple(active)):
            points = active[target]
            for (left, a), (right, b) in combinations(active.items(), 2):
                if target in (left, right) or (a & b) not in anchors:
                    continue
                if not points <= a | b:
                    continue
                # The two incidences only ensure distances within each set.
                outside = a ^ b
                if outside <= points and outside not in distinct:
                    continue
                removed.add(target)
                del active[target]
                break
    return rule._replace(premises=tuple(p for p in rule.premises if p not in removed))


def simplify_collinear_parallel_premises(rule_text):
    premises, goal = split_rule_text(rule_text)
    lines = [
        set(args) for kind, args in map(parse_predicate, premises) if kind == "coll"
    ]
    shared = set()
    merged = []
    while lines:
        line = lines.pop()
        for index, other in enumerate(lines):
            overlap = sorted(line & other)
            if len(overlap) >= 2:
                shared.add(tuple(overlap[:2]))
                lines[index] |= line
                lines.extend(merged)
                merged.clear()
                break
        else:
            merged.append(line)

    kept = []
    guards = set()
    for premise in premises:
        kind, args = parse_predicate(premise)
        if kind not in {"para", "eqangle"} or not any(
            set(args) <= line for line in merged
        ):
            kept.append(premise)
            continue
        segments = set(zip(args[::2], args[1::2]))
        if any(a == b for a, b in segments):
            raise ValueError("degenerate premise segment")
        guards.update("diff " + " ".join(sorted(pair)) for pair in segments | shared)
    return {
        "rule_text": ", ".join(kept) + " => " + goal,
        "extra_guards": sorted(guards),
    }


def _bound_points(literals: tuple[str, ...]) -> set[str]:
    return {
        token
        for literal in literals
        for token in parse_predicate(literal)[1]
        if is_point(token)
    }


def _self_cancelling_rewrite(fact: str):
    """Rewrite a self-cancelling eqratio/eqangle into cong, para, coll, or tautology."""
    kind, args = parse_predicate(fact)
    if kind not in {"eqratio", "eqangle"} or len(args) != 8:
        return None
    s1, s2, s3, s4 = args[0:2], args[2:4], args[4:6], args[6:8]
    keys = [frozenset(seg) for seg in (s1, s2, s3, s4)]
    if any(len(key) != 2 for key in keys):
        return None
    k1, k2, k3, k4 = keys
    if k1 == k2:
        cancelled, left, right = s1, s3, s4
    elif k3 == k4:
        cancelled, left, right = s3, s1, s2
    elif k1 == k3:
        cancelled, left, right = s1, s2, s4
    elif k2 == k4:
        cancelled, left, right = s2, s1, s3
    elif kind == "eqangle" and k1 == k4 and k2 == k3:
        u1, v1 = sorted(s1)
        u2, v2 = sorted(s2)
        if (u1, v1) > (u2, v2):
            u1, v1, u2, v2 = u2, v2, u1, v1
        return f"perp {u1} {v1} {u2} {v2}", ()
    else:
        return None

    tautology = frozenset(left) == frozenset(right)
    if kind == "eqratio":
        replacement = (
            None if tautology else f"cong {left[0]} {left[1]} {right[0]} {right[1]}"
        )
        pairs = (cancelled, left) if tautology else (cancelled,)
        return replacement, pairs

    if tautology:
        replacement = None
    else:
        union = sorted(set(left) | set(right))
        if len(union) == 3:
            replacement = "coll " + " ".join(union)
        else:
            replacement = f"para {left[0]} {left[1]} {right[0]} {right[1]}"
    return replacement, (cancelled, left, right)


def _normalize_self_cancelling_premises(rule: Rule) -> Rule:
    """Normalize self-cancelling eqratio/eqangle premises while preserving diff domains."""
    current = rule
    required = _bound_points((*current.conclusions, *current.guards))
    index = 0
    while index < len(current.premises):
        fact = current.premises[index]
        rewrite = _self_cancelling_rewrite(fact)
        if rewrite is None:
            index += 1
            continue
        replacement, pairs = rewrite
        updated = list(current.premises[:index])
        if replacement is not None:
            updated.append(replacement)
        updated.extend(current.premises[index + 1 :])
        candidate_premises = tuple(dict.fromkeys(updated))
        if not candidate_premises:
            index += 1
            continue
        new_bound = _bound_points(candidate_premises)
        if not (required <= new_bound):
            index += 1
            continue
        guard_keys = {canonical(guard) for guard in current.guards}
        added_guards = []
        for u, v in pairs:
            if u in new_bound and v in new_bound and u != v:
                a, b = (u, v) if u < v else (v, u)
                diff_guard = f"diff {a} {b}"
                key = canonical(diff_guard)
                if key not in guard_keys:
                    guard_keys.add(key)
                    added_guards.append(diff_guard)
        current = current._replace(
            premises=candidate_premises,
            guards=current.guards + tuple(added_guards),
        )
        required = _bound_points((*current.conclusions, *current.guards))
        if replacement is not None and len(candidate_premises) == len(updated):
            index += 1
    return current


def _predicate_term_vector(fact: str, target_kind: str):
    kind, args = parse_predicate(fact)
    if kind != target_kind or len(args) != 8:
        return None
    segments = [frozenset(args[idx : idx + 2]) for idx in range(0, 8, 2)]
    if any(len(seg) != 2 for seg in segments):
        return None
    counts = Counter()
    counts[segments[0]] += 1
    counts[segments[1]] -= 1
    counts[segments[2]] -= 1
    counts[segments[3]] += 1
    return {seg: weight for seg, weight in counts.items() if weight != 0}


def _diff_term_pair(left: dict, right: dict, sign: int):
    combined = dict(left)
    for seg, weight in right.items():
        updated = combined.get(seg, 0) + sign * weight
        if updated:
            combined[seg] = updated
        else:
            combined.pop(seg, None)
    return combined


def _guaranteed_distinct_pairs(rule: Rule) -> set[tuple[str, str]]:
    pairs = distinct_pairs(rule)
    for literal in (*rule.premises, *rule.guards):
        kind, args = parse_predicate(literal)
        if kind == "diff" and len(set(args)) == 2:
            pairs.add(tuple(sorted(args)))
        elif kind == "midp" and len(set(args)) == 3:
            pairs.update(tuple(sorted(pair)) for pair in combinations(args, 2))
        elif kind in {"cyclic", "circle"} and len(set(args)) == 4:
            pairs.update(tuple(sorted(pair)) for pair in combinations(args, 2))
    return pairs


def _simplify_shared_eqratio_eqangle_pairs(rule: Rule) -> Rule:
    """Replace shared eqratio/eqangle premise pairs with cong/coll when exact."""
    current = rule
    required = _bound_points((*current.conclusions, *current.guards))
    while True:
        changed = False
        distinct = None
        premises = list(current.premises)
        for target_kind in ("eqratio", "eqangle"):
            vectors = [
                (index, _predicate_term_vector(fact, target_kind))
                for index, fact in enumerate(premises)
            ]
            vectors = [(index, vec) for index, vec in vectors if vec]
            for pos_a in range(len(vectors)):
                idx_a, vec_a = vectors[pos_a]
                for pos_b in range(pos_a + 1, len(vectors)):
                    idx_b, vec_b = vectors[pos_b]
                    replacement = None
                    matched_pair = ()
                    for sign in (-1, 1):
                        diff = _diff_term_pair(vec_a, vec_b, sign)
                        if len(diff) != 2:
                            continue
                        (seg1, c1), (seg2, c2) = diff.items()
                        if c1 == 0 or c1 != -c2 or seg1 == seg2:
                            continue
                        if target_kind == "eqratio":
                            u1, v1 = sorted(seg1)
                            u2, v2 = sorted(seg2)
                            if (u1, v1) > (u2, v2):
                                u1, v1, u2, v2 = u2, v2, u1, v1
                            replacement = f"cong {u1} {v1} {u2} {v2}"
                            matched_pair = (seg1, seg2)
                            break
                        if abs(c1) == 1 and len(seg1 | seg2) == 3:
                            third_pair = tuple(sorted(seg1 ^ seg2))
                            if distinct is None:
                                distinct = _guaranteed_distinct_pairs(current)
                            if third_pair not in distinct:
                                continue
                            replacement = "coll " + " ".join(sorted(seg1 | seg2))
                            matched_pair = (seg1, seg2)
                            break
                    if replacement is None:
                        continue
                    updated = list(premises)
                    updated[idx_b] = replacement
                    candidate_premises = tuple(dict.fromkeys(updated))
                    new_bound = _bound_points(candidate_premises)
                    if not (required <= new_bound):
                        continue
                    args_a = parse_predicate(premises[idx_a])[1]
                    args_b = parse_predicate(premises[idx_b])[1]
                    pairs_a = {
                        frozenset(args_a[idx : idx + 2]) for idx in range(0, 8, 2)
                    }
                    pairs_b = [(args_b[idx], args_b[idx + 1]) for idx in range(0, 8, 2)]
                    excluded = pairs_a | set(matched_pair)
                    guard_keys = {canonical(guard) for guard in current.guards}
                    added_guards = []
                    for u, v in pairs_b:
                        if (
                            frozenset((u, v)) not in excluded
                            and u in new_bound
                            and v in new_bound
                            and u != v
                        ):
                            a, b = (u, v) if u < v else (v, u)
                            diff_guard = f"diff {a} {b}"
                            key = canonical(diff_guard)
                            if key not in guard_keys:
                                guard_keys.add(key)
                                added_guards.append(diff_guard)
                    current = current._replace(
                        premises=candidate_premises,
                        guards=current.guards + tuple(added_guards),
                    )
                    required = _bound_points((*current.conclusions, *current.guards))
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
        if not changed:
            return current


def _canon_seg_pair(kind: str, s_a: tuple[str, ...], s_b: tuple[str, ...]) -> str:
    u1, v1 = sorted(s_a)
    u2, v2 = sorted(s_b)
    if (u1, v1) > (u2, v2):
        u1, v1, u2, v2 = u2, v2, u1, v1
    return f"{kind} {u1} {v1} {u2} {v2}"


def _collapse_perp_and_cong_premises(rule: Rule) -> Rule:
    """Collapse eqangle/eqratio premises when an exact perp/cong partner is present."""
    current = rule
    required = _bound_points((*current.conclusions, *current.guards))
    while True:
        perp_pairs = set()
        cong_pairs = set()
        for fact in current.premises:
            kind, args = parse_predicate(fact)
            if len(args) != 4:
                continue
            k1, k2 = frozenset(args[:2]), frozenset(args[2:])
            if len(k1) != 2 or len(k2) != 2:
                continue
            if kind == "perp":
                perp_pairs.add(frozenset((k1, k2)))
            elif kind == "cong":
                cong_pairs.add(frozenset((k1, k2)))
        if not perp_pairs and not cong_pairs:
            return current

        changed = False
        updated = []
        for fact in current.premises:
            kind, args = parse_predicate(fact)
            replacement = None
            if len(args) == 8 and kind in {"eqangle", "eqratio"}:
                s1, s2, s3, s4 = args[0:2], args[2:4], args[4:6], args[6:8]
                k1, k2, k3, k4 = (frozenset(s) for s in (s1, s2, s3, s4))
                if all(len(k) == 2 for k in (k1, k2, k3, k4)):
                    if kind == "eqangle" and perp_pairs:
                        if frozenset((k1, k2)) in perp_pairs:
                            replacement = _canon_seg_pair("perp", s3, s4)
                        elif frozenset((k3, k4)) in perp_pairs:
                            replacement = _canon_seg_pair("perp", s1, s2)
                    elif kind == "eqratio" and cong_pairs:
                        if frozenset((k1, k2)) in cong_pairs:
                            replacement = _canon_seg_pair("cong", s3, s4)
                        elif frozenset((k3, k4)) in cong_pairs:
                            replacement = _canon_seg_pair("cong", s1, s2)
                        elif frozenset((k1, k3)) in cong_pairs:
                            replacement = _canon_seg_pair("cong", s2, s4)
                        elif frozenset((k2, k4)) in cong_pairs:
                            replacement = _canon_seg_pair("cong", s1, s3)
            if replacement is not None and replacement != fact:
                updated.append(replacement)
                changed = True
            else:
                updated.append(fact)

        if not changed:
            return current
        candidate_premises = tuple(dict.fromkeys(updated))
        if not (required <= _bound_points(candidate_premises)):
            return current
        current = current._replace(premises=candidate_premises)


def pack_premises(rule: Rule, *, simplify_shared_pairs: bool = False) -> Rule:
    """Use existing DDAR predicates for equivalent conjunctions.

    A circle checks the two consecutive radius equalities. Its noncollinearity
    and nonzero radii must already hold independently of those equalities.
    """
    rule = _normalize_self_cancelling_premises(rule)
    rule = _collapse_perp_and_cong_premises(rule)
    if simplify_shared_pairs:
        rule = _simplify_shared_eqratio_eqangle_pairs(rule)
    active = dict.fromkeys(rule.premises)
    by_key = {
        canonical(fact): fact
        for fact in rule.premises
        if parse_predicate(fact)[0] in {"coll", "cong"}
    }
    packed = []
    for fact in rule.premises:
        kind, args = parse_predicate(fact)
        if kind != "coll" or len(set(args)) != 3:
            continue
        collinear = fact
        if collinear not in active:
            continue
        for middle in args:
            a, b = sorted(set(args) - {middle})
            lengths = by_key.get(canonical(f"cong {middle} {a} {middle} {b}"))
            if lengths in active:
                del active[collinear], active[lengths]
                packed.append(f"midp {middle} {a} {b}")
                break

    for guard in rule.guards:
        kind, args = parse_predicate(guard)
        if kind != "ncoll" or len(set(args)) != 3:
            continue
        for center in sorted(point_names(tuple(active)) - set(args)):
            for b in args:
                a, c = sorted(set(args) - {b})
                left = by_key.get(canonical(f"cong {center} {a} {center} {b}"))
                right = by_key.get(canonical(f"cong {center} {b} {center} {c}"))
                if left not in active or right not in active:
                    continue
                remaining = tuple(fact for fact in active if fact not in {left, right})
                distinct = distinct_pairs(rule._replace(premises=remaining))
                if not all(
                    tuple(sorted((center, point))) in distinct for point in args
                ):
                    continue
                del active[left], active[right]
                packed.append(f"circle {center} {a} {b} {c}")
                break
    return rule._replace(premises=tuple(dict.fromkeys((*active, *packed))))
