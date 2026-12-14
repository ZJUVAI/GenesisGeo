"""One-shot exact algebraic guard minimization for certified Tier-1 rules."""

from itertools import combinations

from ..algebra.predicate_encodings import EXPLICIT_NONZERO, domain_guards
from ..algebra.search import prove
from ..algebra.strict_certificate import linear_anchor
from ..rules import parse_predicate
from ..runtime import check_runtime, check_statements
from .guard_merging import head_domains_hold
from .guards import trim_guards, trim_native_distance_guards
from .matching import entailed_guards, guard_key
from .model import is_point_rule


MINIMIZABLE_GUARDS = frozenset({"diff", "ncoll", "npara", "nperp", "ncyclic"})
_ORIENTATION_GUARDS = frozenset({"sameclock", "sameside"})


def guard_cost(guards):
    """Rank guard tuples by count, orientation count, then heavy polynomial guards."""
    ori = 0
    heavy = 0
    for guard in guards:
        kind = parse_predicate(guard)[0]
        if kind in _ORIENTATION_GUARDS:
            ori += 1
        elif kind in {"ncoll", "npara", "nperp", "ncyclic"}:
            heavy += 1
    return (len(guards), ori, heavy)


def _cand_cost(cand):
    return (
        guard_cost(trim_native_distance_guards(cand, distance_chains=True).guards),
        guard_cost(cand.guards),
    )


def select_guard_anchor(
    non_diff,
    diffs,
    best_pair,
    *,
    prefer_diff=False,
):
    """Choose the best required anchor guard aligned with best_pair."""
    if best_pair:
        pair_set = set(best_pair)
        diff_match = next(
            (guard for guard in diffs if set(parse_predicate(guard)[1]) == pair_set),
            None,
        )
        ncoll_match = next(
            (
                guard
                for guard in non_diff
                if guard.startswith("ncoll ")
                and pair_set <= set(parse_predicate(guard)[1])
            ),
            None,
        )
        nperp_match = next(
            (
                guard
                for guard in non_diff
                if guard.startswith("nperp ")
                and set(parse_predicate(guard)[1][:2])
                == set(parse_predicate(guard)[1][2:])
                == pair_set
            ),
            None,
        )
        ordered = (
            (diff_match, ncoll_match, nperp_match)
            if prefer_diff
            else (ncoll_match, diff_match, nperp_match)
        )
        for choice in ordered:
            if choice is not None:
                return choice
    if prefer_diff:
        return (
            (diffs[0] if diffs else None)
            or next((guard for guard in non_diff if guard.startswith("ncoll ")), None)
            or (non_diff[0] if non_diff else None)
        )
    return (
        next((guard for guard in non_diff if guard.startswith("ncoll ")), None)
        or (diffs[0] if diffs else None)
        or (non_diff[0] if non_diff else None)
    )


def _weak_diffs_for(guards, existing_keys):
    diffs = []
    for guard in guards:
        kind, points = parse_predicate(guard)
        if kind in {"ncoll", "ncyclic"}:
            for pair in combinations(sorted(set(points)), 2):
                diff_guard = f"diff {pair[0]} {pair[1]}"
                key = guard_key(diff_guard)
                if key not in existing_keys:
                    existing_keys.add(key)
                    diffs.append(diff_guard)
    return diffs


def _finalize_guard_candidate(rule, kept_set, candidate_source, avail_keys):
    kept_keys = {guard_key(guard) for guard in kept_set}
    if not (kept_keys <= avail_keys):
        return None

    def _select(keys):
        seen_keys = set()
        selected = []
        for guard in candidate_source:
            key = guard_key(guard)
            if key in keys and key not in seen_keys:
                selected.append(guard)
                seen_keys.add(key)
        return rule._replace(guards=tuple(selected))

    candidate = _select(kept_keys)
    if not head_domains_hold(rule, candidate, runtime_domains=True):
        dom_guards = [
            guard
            for conclusion in rule.conclusions
            for guard in domain_guards(conclusion)
        ]
        needed_non_diff = {
            guard_key(guard) for guard in dom_guards if not guard.startswith("diff ")
        }
        if needed_non_diff - kept_keys:
            candidate = _select(kept_keys | needed_non_diff)
        if not head_domains_hold(rule, candidate, runtime_domains=True):
            needed_dom = {guard_key(guard) for guard in dom_guards}
            candidate = _select(kept_keys | needed_dom)
            if not head_domains_hold(rule, candidate, runtime_domains=True):
                return None
    return trim_guards(candidate, False)


def _try_tier(
    rule,
    premises_text,
    runtime_fixed,
    orientation_guards,
    required_guards,
    propose_guards,
    attempt_seconds,
    tried_required,
):
    tried_required.add(frozenset(required_guards))
    kept = set(runtime_fixed) | set(required_guards)
    proposals = tuple(dict.fromkeys((*propose_guards, *orientation_guards)))
    for goal in rule.conclusions:
        status, added, _ = prove(
            f"{premises_text} => {goal}",
            tuple(required_guards),
            lambda props=proposals: props,
            seconds=attempt_seconds,
            timings={},
        )
        if status != "certified":
            return None, status
        kept.update(added)
    return kept, "certified"


def _run_guard_attempts(try_tier, needs_guard, tier_anchor, pool):
    if needs_guard:
        return (
            try_tier([tier_anchor], [g for g in pool if g != tier_anchor])
            if tier_anchor
            else (None, "rejected_model")
        )
    found, tier_status = try_tier([], pool)
    if tier_status == "rejected_model" and tier_anchor:
        found, tier_status = try_tier(
            [tier_anchor], [g for g in pool if g != tier_anchor]
        )
    return found, tier_status


def _clean_covered_diffs(rule, cand, candidate_source, avail_keys, try_tier):
    for candidate_diff in [g for g in cand.guards if parse_predicate(g)[0] == "diff"]:
        if candidate_diff not in cand.guards:
            continue
        diff_pts = set(parse_predicate(candidate_diff)[1])
        covering = next(
            (
                g
                for g in cand.guards
                if g != candidate_diff
                and parse_predicate(g)[0] in {"ncoll", "ncyclic"}
                and diff_pts <= set(parse_predicate(g)[1])
            ),
            None,
        )
        if covering is not None:
            other_props = [
                g
                for g in cand.guards
                if g not in {candidate_diff, covering}
                and parse_predicate(g)[0] in (*MINIMIZABLE_GUARDS, *_ORIENTATION_GUARDS)
            ]
            recheck_kept, _ = try_tier([covering], other_props)
            if recheck_kept is None:
                continue
            cleaned = _finalize_guard_candidate(
                rule, recheck_kept, candidate_source, avail_keys
            )
            if cleaned is not None and _cand_cost(cleaned) < _cand_cost(cand):
                cand = cleaned
    return cand


def _weaken_ncoll_guards(
    rule,
    best_cand,
    non_diff,
    diff_only,
    alg,
    best_pair,
    anchor,
    orig_avail,
    try_tier,
    run_attempts,
):
    if best_cand is None:
        weak_diffs = _weak_diffs_for(non_diff, {guard_key(g) for g in alg})
        all_diffs = [*diff_only, *weak_diffs]
        other_non_diff = [
            g for g in non_diff if parse_predicate(g)[0] not in {"ncoll", "ncyclic"}
        ]
        weak_pool = [*all_diffs, *other_non_diff]
        diff_anchor = select_guard_anchor(
            non_diff, all_diffs, best_pair, prefer_diff=True
        )
        if diff_anchor and diff_anchor != anchor and all_diffs:
            alt_kept, _ = run_attempts(diff_anchor, weak_pool)
            if alt_kept is not None:
                alt_source = list(dict.fromkeys([*rule.guards, *weak_diffs]))
                alt_avail = orig_avail | {guard_key(g) for g in weak_diffs}
                alt_cand = _finalize_guard_candidate(
                    rule, alt_kept, alt_source, alt_avail
                )
                if alt_cand is not None:
                    best_cand = _clean_covered_diffs(
                        rule, alt_cand, alt_source, alt_avail, try_tier
                    )
    if best_cand is None:
        return None
    dom_keys = {
        guard_key(guard)
        for conclusion in rule.conclusions
        for guard in domain_guards(conclusion)
    }
    weakenable = [
        g
        for g in best_cand.guards
        if parse_predicate(g)[0] in {"ncoll", "ncyclic"}
        and guard_key(g) not in dom_keys
    ]
    if not weakenable:
        return best_cand

    def _try_weaken(drop_set, base_cand):
        drop_ordered = [g for g in base_cand.guards if g in drop_set]
        kept_alg = [
            g
            for g in base_cand.guards
            if g not in drop_set and parse_predicate(g)[0] in MINIMIZABLE_GUARDS
        ]
        kept_non_diff = [g for g in kept_alg if not g.startswith("diff ")]
        kept_diffs = [g for g in kept_alg if g.startswith("diff ")]
        sub_weak_diffs = _weak_diffs_for(drop_ordered, {guard_key(g) for g in kept_alg})
        sub_diffs = [*kept_diffs, *sub_weak_diffs]
        sub_pool = [*sub_diffs, *kept_non_diff]
        sub_anchor = select_guard_anchor(
            kept_non_diff, sub_diffs, best_pair, prefer_diff=True
        )
        alt_kept, _ = run_attempts(sub_anchor, sub_pool)
        if alt_kept is None:
            return None
        sub_source = list(dict.fromkeys([*base_cand.guards, *sub_weak_diffs]))
        sub_avail = orig_avail | {guard_key(g) for g in sub_weak_diffs}
        alt_cand = _finalize_guard_candidate(rule, alt_kept, sub_source, sub_avail)
        if alt_cand is not None:
            alt_cand = _clean_covered_diffs(
                rule, alt_cand, sub_source, sub_avail, try_tier
            )
        if alt_cand is not None and _cand_cost(alt_cand) < _cand_cost(base_cand):
            return alt_cand
        return None

    alt = _try_weaken(set(weakenable), best_cand)
    if alt is not None:
        return alt
    if 1 < len(weakenable) <= 3:
        for guard in weakenable:
            alt = _try_weaken({guard}, best_cand)
            if alt is not None:
                best_cand = alt
    return best_cand


def _runtime_verify_rule(rule, coordinates):
    row = {
        "points": [{"name": name, "x": x, "y": y} for name, x, y in coordinates],
        "guards": ", ".join(rule.guards),
        "rule_text": ", ".join(rule.premises) + " => " + ", ".join(rule.conclusions),
    }
    return (
        all(check_statements(row, (*rule.premises, *rule.guards, *rule.conclusions)))
        and check_runtime(row)["passed"]
    )


def reprove_minimal_guards(
    rule,
    coordinates,
    *,
    attempt_seconds=0.075,
    adaptive_budget=False,
    weaken_ncoll=False,
    drop_redundant_orientation=False,
):
    """Find a smaller or weaker certified guard subset using optional-factor Singular search."""
    if not is_point_rule(rule):
        return None
    if adaptive_budget:
        n_in = len(rule.premises)
        attempt_seconds = 0.12 if n_in <= 10 else (0.08 if n_in <= 16 else 0.06)
    alg = [
        guard
        for guard in rule.guards
        if parse_predicate(guard)[0] in MINIMIZABLE_GUARDS
    ]
    keep_fixed = [
        guard
        for guard in rule.guards
        if parse_predicate(guard)[0] not in MINIMIZABLE_GUARDS
    ]
    orientation_guards = [
        guard
        for guard in keep_fixed
        if parse_predicate(guard)[0] in _ORIENTATION_GUARDS
    ]
    runtime_fixed = (
        [
            guard
            for guard in keep_fixed
            if parse_predicate(guard)[0] not in _ORIENTATION_GUARDS
        ]
        if drop_redundant_orientation
        else keep_fixed
    )
    if not alg and not (drop_redundant_orientation and orientation_guards):
        return None
    non_diff = [guard for guard in alg if not guard.startswith("diff ")]
    diff_only = [guard for guard in alg if guard.startswith("diff ")]
    best_pair = linear_anchor((*rule.premises, *alg))
    premises_text = ", ".join(rule.premises)
    tried_required = set()

    def try_tier(required_guards, propose_guards):
        return _try_tier(
            rule,
            premises_text,
            runtime_fixed,
            orientation_guards,
            required_guards,
            propose_guards,
            attempt_seconds,
            tried_required,
        )

    def run_attempts(tier_anchor, pool):
        return _run_guard_attempts(try_tier, needs_guard, tier_anchor, pool)

    needs_guard = not any(
        parse_predicate(p)[0] in EXPLICIT_NONZERO for p in rule.premises
    ) and any(domain_guards(g) for g in rule.conclusions)
    has_weakenable = weaken_ncoll and any(
        parse_predicate(g)[0] in {"ncoll", "ncyclic"} for g in non_diff
    )
    has_ori_opt = bool(drop_redundant_orientation and orientation_guards)
    if needs_guard and not (len(alg) > 1 or has_weakenable or has_ori_opt):
        return None

    orig_avail = {guard_key(guard) for guard in (*rule.guards, *entailed_guards(rule))}
    anchor = select_guard_anchor(non_diff, diff_only, best_pair, prefer_diff=False)

    best_cand = None
    if needs_guard and len(alg) <= 1 and not has_ori_opt:
        if not has_weakenable:
            return None
        best_cand = rule
    else:
        kept, status = run_attempts(anchor, alg)
        if (
            kept is None
            and status != "backend_timeout"
            and diff_only
            and non_diff
            and len(diff_only) > 1
            and frozenset(non_diff) not in tried_required
        ):
            kept, status = try_tier(non_diff, diff_only)
        if kept is not None:
            best_cand = _finalize_guard_candidate(rule, kept, rule.guards, orig_avail)
            if best_cand is not None:
                best_cand = _clean_covered_diffs(
                    rule, best_cand, rule.guards, orig_avail, try_tier
                )

    if weaken_ncoll:
        best_cand = _weaken_ncoll_guards(
            rule,
            best_cand,
            non_diff,
            diff_only,
            alg,
            best_pair,
            anchor,
            orig_avail,
            try_tier,
            run_attempts,
        )
    if best_cand is None:
        return None
    improved = (
        _cand_cost(best_cand) < _cand_cost(rule)
        if (weaken_ncoll or drop_redundant_orientation)
        else len(best_cand.guards) < len(rule.guards)
    )
    if not improved:
        return None
    if coordinates and not _runtime_verify_rule(best_cand, coordinates):
        return None
    return [best_cand]
