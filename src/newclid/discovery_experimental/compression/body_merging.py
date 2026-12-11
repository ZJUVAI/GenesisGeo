"""Merge conclusions across identical or near-neighbor rule bodies."""

import json
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import closing, nullcontext
from functools import lru_cache, partial
from heapq import heappop, heappush
from itertools import chain, combinations, islice
from sqlite3 import connect
from time import monotonic

from ...process_workers import Workers, configure_runtime
from ..algebra.predicate_encodings import domain_guards
from ..rules import canonical, parse_predicate
from ..runtime import check_runtime, check_statements
from .antecedent_coverage import (
    available_guard_keys,
    domain_evidence,
    entails_guards,
    prove_pair,
    rowspace_key,
    unproved_premises,
)
from .certificate import (
    certify_algebraic_rule,
    certify_algebraic_rule_status,
    certify_algebraic_shortening,
    check_derivation,
)
from .coverage import antecedent_predicate_profile, merge_renamed_antecedents
from .matching import (
    PremisePrefixIndex,
    build_match_options,
    extract_literals,
    find_match,
    guard_key,
)
from .model import COMPRESSION_PRELOAD, is_point_rule, rename_rule, write_bank
from .numerical_filter import has_counterexample
from .parallel import fork_chunks, frozen_fork_pool
from ..ray_backend import is_ray_enabled, ray_map_chunks, ray_timed_batches


def guard_key_set(rule):
    return frozenset(map(guard_key, rule.guards))


def retain_guards(rule, keys):
    return rule._replace(
        guards=tuple(guard for guard in rule.guards if guard_key(guard) in keys)
    )


_DIRECTION_GUARDS = frozenset({"ncoll", "npara", "nperp", "sameclock"})


def _directional_guard_proved(rule, guard):
    kind, points = parse_predicate(guard)
    if kind != "sameclock":
        return entails_guards(rule, rule._replace(guards=(guard,)))
    if len(points) != 6:
        return False
    facts = (*rule.premises, *rule.guards)
    triangles = {frozenset(points[:3]), frozenset(points[3:])}
    declared = {
        frozenset(args)
        for predicate, args in map(parse_predicate, facts)
        if predicate == "ncoll"
    }
    if not triangles <= declared:
        return False
    obligation = rule._replace(conclusions=(guard,))
    step = (guard.split(), [fact.split() for fact in facts], "Numerical Check")
    return check_derivation(obligation, {}, (step,), allow_linear_ar=True) is not None


def _shorten_directional_guards(rule):
    active = rule
    removed = []
    if not is_point_rule(rule):
        return rule.name, removed
    for guard in rule.guards:
        if (
            guard.partition(" ")[0] not in _DIRECTION_GUARDS
            or guard not in active.guards
        ):
            continue
        candidate = active._replace(
            guards=tuple(item for item in active.guards if item != guard)
        )
        if _directional_guard_proved(candidate, guard):
            active = candidate
            removed.append(guard)
    return active.name, removed


def shorten_directional_guards(bank, output, workers):
    """Recheck removed direction guards against each successive rule body."""
    started = monotonic()
    output.mkdir()
    removed_guards = changed_rules = 0
    with (
        ProcessPoolExecutor(max_workers=min(workers, 40)) as pool,
        (output / "edits.jsonl").open("x") as audit,
    ):
        for checked, (name, removed) in enumerate(
            pool.map(_shorten_directional_guards, bank.values(), chunksize=16), 1
        ):
            if checked % 4096 == 0:
                rate = checked / (monotonic() - started)
                print(
                    json.dumps(
                        {
                            "checked": checked,
                            "total": len(bank),
                            "rules_per_second": round(rate, 2),
                            "estimated_remaining_seconds": round(
                                (len(bank) - checked) / rate, 2
                            ),
                            "removed_guards": removed_guards,
                        }
                    ),
                    flush=True,
                )
            if not removed:
                continue
            original = bank[name]
            active = original
            for guard in removed:
                proposed = active._replace(
                    guards=tuple(item for item in active.guards if item != guard)
                )
                if not _directional_guard_proved(proposed, guard):
                    raise ValueError(f"Invalid guard deletion for {name}: {guard}")
                active = proposed
            bank[name] = active
            removed_guards += len(original.guards) - len(active.guards)
            changed_rules += 1
            audit.write(json.dumps({"name": name, "removed": removed}) + "\n")
    report = {
        "rules": len(bank),
        "premises": sum(len(rule.premises) for rule in bank.values()),
        "guards": sum(len(rule.guards) for rule in bank.values()),
        "removed_guards": removed_guards,
        "changed_rules": changed_rules,
        "seconds": monotonic() - started,
    }
    write_bank(output, bank, report)
    return report


def _equivalent_guard_edits(group):
    retained = []
    edits = []
    for original, frame in group:
        rule = rename_rule(original, frame)
        for _, representative, inverse in retained:
            if entails_guards(representative, rule) and entails_guards(
                rule, representative
            ):
                mapping = {point: inverse[shared] for point, shared in frame.items()}
                edits.append((original.name, representative.name, mapping))
                break
        else:
            retained.append(
                (original, rule, {shared: point for point, shared in frame.items()})
            )
    alternatives = []
    survivors = []
    for original, _, _ in retained:
        body = extract_literals(original._replace(conclusions=(), guards=()))
        for representative, target, premises in survivors:
            mapping = {}

            def equivalent(
                frame,
                *,
                source_rule=original,
                expected_premises=premises,
                target_rule=representative,
            ):
                aligned = rename_rule(source_rule, frame)
                return (
                    set(map(canonical, aligned.premises)) == expected_premises
                    and entails_guards(target_rule, aligned)
                    and entails_guards(aligned, target_rule)
                )

            if find_match(body, target, witness=mapping, accept=equivalent):
                alternatives.append((original.name, representative.name, mapping))
                break
        else:
            survivors.append(
                (
                    original,
                    build_match_options(body),
                    set(map(canonical, original.premises)),
                )
            )
    return edits, alternatives


def _covered_heads_in_order(group):
    supports = defaultdict(list)
    for rule in group:
        removed = {}
        for head in rule.conclusions:
            choices = supports[canonical(head)]
            for support in choices:
                if support.name != rule.name and entails_guards(rule, support):
                    removed[head] = support.name
                    break
            else:
                choices.append(rule)
        if removed:
            yield rule.name, removed


def _head_cover_order(rule):
    return len(rule.guards), -len(rule.conclusions), rule.name


def _covered_heads(group):
    primary = list(_covered_heads_in_order(sorted(group, key=_head_cover_order)))
    removed = dict(primary)
    survivors = []
    for rule in group:
        if rule.name in removed:
            rule = rule._replace(
                conclusions=tuple(
                    head for head in rule.conclusions if head not in removed[rule.name]
                )
            )
        if rule.conclusions:
            survivors.append(rule)
    return primary + list(
        _covered_heads_in_order(sorted(survivors, key=_head_cover_order, reverse=True))
    )


def _reduce_shared_body_heads(bank, groups, output, workers):
    frames = {
        original.name: frame
        for group in groups.values()
        for original, frame in group
        if original.name in bank
    }

    def aligned(name):
        return rename_rule(bank[name], frames[name])

    survivors = (
        [aligned(rule.name) for rule, _ in group if rule.name in frames]
        for group in groups.values()
    )
    removed_heads = removed_rules = 0
    with (
        ProcessPoolExecutor(max_workers=min(workers, 40)) as pool,
        (output / "covered_heads.jsonl").open("x") as audit,
    ):
        for edits in pool.map(_covered_heads, survivors, chunksize=16):
            for name, removed in edits:
                rule = bank[name]
                target = aligned(name)
                for head, source in removed.items():
                    support = aligned(source)
                    if (
                        canonical(head) not in set(map(canonical, support.conclusions))
                        or set(map(canonical, target.premises))
                        != set(map(canonical, support.premises))
                        or not entails_guards(target, support)
                    ):
                        raise ValueError(f"Invalid head coverage for {name}")
                retained = tuple(
                    head
                    for head, mapped in zip(
                        rule.conclusions, target.conclusions, strict=True
                    )
                    if mapped not in removed
                )
                if retained:
                    bank[name] = rule._replace(conclusions=retained)
                else:
                    del bank[name]
                    removed_rules += 1
                removed_heads += len(removed)
                audit.write(json.dumps({"target": name, "removed": removed}) + "\n")
    return removed_rules, removed_heads


def merge_equivalent_renamed_guards(bank, output, workers):
    """Merge premise-aligned rules after proving guard implication both ways."""
    started = monotonic()
    profiles = defaultdict(list)
    for rule in bank.values():
        if is_point_rule(rule):
            premises_only = rule._replace(guards=())
            profiles[antecedent_predicate_profile(premises_only)].append(premises_only)
    frames = {}
    for profile in profiles.values():
        if len(profile) > 1:
            merge_renamed_antecedents(profile, witnesses=frames)
    del profiles
    groups = {}
    for name, (representative, frame) in frames.items():
        if representative not in groups:
            groups[representative] = [
                (bank[representative], {point: point for point in frame.values()})
            ]
        groups[representative].append((bank[name], frame))
    screened = monotonic() - started
    with ProcessPoolExecutor(max_workers=min(workers, 40)) as pool:
        edits, alternatives = [], []
        for first, remaining in pool.map(
            _equivalent_guard_edits, groups.values(), chunksize=16
        ):
            edits.extend(first)
            alternatives.extend(remaining)
    output.mkdir()
    with (output / "edits.jsonl").open("x") as audit:
        for source, destination, mapping in chain(edits, alternatives):
            original = bank[source]
            representative = bank[destination]
            aligned = rename_rule(original, mapping)
            if (
                set(map(canonical, aligned.premises))
                != set(map(canonical, representative.premises))
                or not entails_guards(aligned, representative)
                or not entails_guards(representative, aligned)
            ):
                raise ValueError(f"Invalid guard equivalence for {source}")
            heads = {canonical(head): head for head in representative.conclusions}
            for head in aligned.conclusions:
                heads.setdefault(canonical(head), head)
            bank[destination] = representative._replace(
                conclusions=tuple(heads.values())
            )
            del bank[source]
            audit.write(
                json.dumps(
                    {"source": source, "destination": destination, "mapping": mapping}
                )
                + "\n"
            )
    covered_rules, covered_heads = _reduce_shared_body_heads(
        bank, groups, output, workers
    )
    report = {
        "output_rules": len(bank),
        "premises": sum(len(rule.premises) for rule in bank.values()),
        "guards": sum(len(rule.guards) for rule in bank.values()),
        "groups": len(groups),
        "removed": len(edits) + len(alternatives) + covered_rules,
        "covered_rules": covered_rules,
        "covered_heads": covered_heads,
        "alternate_mappings": len(alternatives),
        "screening_seconds": screened,
        "seconds": monotonic() - started,
    }
    write_bank(output, bank, report)
    return report


_DDAR_HEAD_DOMAINS = frozenset({"coll", "cong", "eqangle", "eqratio", "para", "perp"})


@lru_cache(maxsize=4096)
def _head_domain(goal):
    kind, args = goal.split(" ", 1)
    required = domain_guards(goal)
    if kind == "eqangle":
        required.append("angle_defined " + args)
    return kind, tuple(required)


def head_domains_hold(original, replacement, *, runtime_domains):
    """Use only head domains that DDAR checks before emitting each head."""
    for goal in replacement.conclusions:
        kind, required = _head_domain(goal)
        if entails_guards(replacement, replacement._replace(guards=required)):
            continue
        if not runtime_domains or kind not in _DDAR_HEAD_DOMAINS:
            return False
        with_domain = replacement._replace(
            guards=tuple(dict.fromkeys((*replacement.guards, *required)))
        )
        if not entails_guards(with_domain, original):
            return False
    return True


def _runtime_domains_entail_original(original, replacement, *, runtime_domains):
    """Return True when replacement guards (plus runtime head domains) entail original."""
    if entails_guards(replacement, original):
        return True
    if not runtime_domains or not replacement.conclusions:
        return False
    for goal in replacement.conclusions:
        kind, required = _head_domain(goal)
        if kind not in _DDAR_HEAD_DOMAINS:
            return False
        with_domain = replacement._replace(
            guards=tuple(dict.fromkeys((*replacement.guards, *required)))
        )
        if not entails_guards(with_domain, original):
            return False
    return True


def runtime_domain_heads_eligible(replacement):
    """Return True when every conclusion relies at most on DDAR runtime domain checks."""
    if not replacement.conclusions:
        return False
    for goal in replacement.conclusions:
        kind, required = _head_domain(goal)
        if kind not in _DDAR_HEAD_DOMAINS and not entails_guards(
            replacement, replacement._replace(guards=required)
        ):
            return False
    return True


def _goal_runtime_candidate(replacement, goal):
    """Return per-goal candidate with DDAR runtime domain guards attached if needed."""
    kind, required = _head_domain(goal)
    if entails_guards(replacement, replacement._replace(guards=required)):
        return replacement._replace(conclusions=(goal,)), True
    if kind not in _DDAR_HEAD_DOMAINS:
        return None, False
    return (
        replacement._replace(
            guards=tuple(dict.fromkeys((*replacement.guards, *required))),
            conclusions=(goal,),
        ),
        False,
    )


def certify_rule_with_runtime_domains(
    original, replacement, coordinates, *, seconds=0.20
):
    """Certify replacement conclusions assuming DDAR runtime domain checks per goal."""
    if head_domains_hold(original, replacement, runtime_domains=True):
        return (
            certify_algebraic_rule_status(replacement, coordinates, seconds=seconds)
            == "certified"
        )
    if not runtime_domain_heads_eligible(replacement):
        return False
    for goal in replacement.conclusions:
        cand, _ = _goal_runtime_candidate(replacement, goal)
        if cand is None or (
            certify_algebraic_rule_status(cand, coordinates, seconds=seconds)
            != "certified"
        ):
            return False
    return True


def _certify_goal_with_runtime_domain(original, replacement, goal, coordinates):
    """Prove one conclusion when replacement relies on its DDAR runtime domain guard."""
    cand, direct_domain = _goal_runtime_candidate(replacement, goal)
    if cand is None:
        return False
    if direct_domain:
        orig_goal = original._replace(conclusions=(goal,))
        if entails_guards(cand, orig_goal):
            return True
        return bool(
            certify_algebraic_shortening(orig_goal, cand, coordinates, seconds=0.08)
        )
    if entails_guards(cand, original):
        return True
    return certify_algebraic_rule_status(cand, coordinates, seconds=0.08) == "certified"


def _certify_shared_guards(job, *, runtime_domains=False):
    original, replacement, coordinates = job
    is_subset = guard_key_set(replacement) <= guard_key_set(original)
    if head_domains_hold(original, replacement, runtime_domains=runtime_domains):
        ok = (
            certify_algebraic_shortening(
                original, replacement, coordinates, seconds=0.08
            )
            if is_subset
            else certify_algebraic_rule(replacement, coordinates, seconds=0.08)
        )
        return "certified" if ok else "unproved"
    if not runtime_domains or not runtime_domain_heads_eligible(replacement):
        return "missing_domain"
    for goal in replacement.conclusions:
        if not _certify_goal_with_runtime_domain(
            original, replacement, goal, coordinates
        ):
            return "unproved"
    return "certified"


def _group_shared_guard_rules(bank, *, align_renamed=False):
    """Group point rules by exact canonical premises, optionally aligning renamings."""
    exact = defaultdict(list)
    for rule in bank.values():
        if is_point_rule(rule):
            exact[frozenset(map(canonical, rule.premises))].append(rule)
    if not align_renamed:
        return [
            [
                (
                    rule,
                    {
                        pt: pt
                        for fact in rule.premises
                        for pt in parse_predicate(fact)[1]
                    },
                )
                for rule in group
            ]
            for group in exact.values()
        ]
    reps = {}
    by_exact_rep = {}
    profiles = defaultdict(list)
    for group in exact.values():
        rep = min(group, key=lambda r: (len(r.premises), len(r.guards), r.name))
        reps[rep.name] = group
        by_exact_rep[rep.name] = rep
        premises_only = rep._replace(guards=())
        profiles[antecedent_predicate_profile(premises_only)].append(premises_only)
    frames = {}
    for profile in profiles.values():
        if len(profile) > 1:
            merge_renamed_antecedents(profile, witnesses=frames)
    merged_groups = defaultdict(list)
    for rep_name, group in reps.items():
        if rep_name in frames:
            target_name, frame = frames[rep_name]
        else:
            target_name = rep_name
            frame = {
                pt: pt
                for fact in by_exact_rep[rep_name].premises
                for pt in parse_predicate(fact)[1]
            }
        for rule in group:
            merged_groups[target_name].append((rule, frame))
    return list(merged_groups.values())


def merge_shared_guards(
    bank,
    coordinates,
    output,
    workers,
    *,
    runtime_domains=False,
    align_renamed=False,
    transfer_guards=False,
):
    """Merge only members with proofs under the guard set selected for the group."""
    started = monotonic()
    grouped = _group_shared_guard_rules(bank, align_renamed=align_renamed)

    frames = {}
    aligned_rules = {}
    contexts = []
    unique_jobs = []
    job_statuses = {}
    job_entries = []
    counts = Counter()
    for group in grouped:
        if len(group) < 2:
            continue
        aligned_group = []
        for original, frame in group:
            frames[original.name] = frame
            aligned = rename_rule(original, frame)
            aligned_rules[original.name] = aligned
            aligned_group.append(aligned)
        guards = {rule.name: guard_key_set(rule) for rule in aligned_group}
        occurrences = Counter(guards.values())
        common_sets = {first & second for first, second in combinations(occurrences, 2)}
        common_sets.update(keys for keys, count in occurrences.items() if count > 1)
        common_sets.add(frozenset.intersection(*occurrences))
        for common in sorted(common_sets, key=lambda keys: tuple(sorted(keys))):
            members = []
            contexts.append((common, members))
            for rule in aligned_group:
                keys = guards[rule.name]
                if common == keys:
                    members.append(rule.name)
                elif common <= keys:
                    replacement = retain_guards(rule, common)
                    direct_domains = head_domains_hold(
                        rule, replacement, runtime_domains=runtime_domains
                    )
                    if not direct_domains and (
                        not runtime_domains
                        or not runtime_domain_heads_eligible(replacement)
                    ):
                        counts["missing_domain"] += 1
                        continue
                    if direct_domains and _runtime_domains_entail_original(
                        rule, replacement, runtime_domains=runtime_domains
                    ):
                        counts["certified_direct"] += 1
                        members.append(rule.name)
                        continue
                    if rule.name not in coordinates:
                        continue
                    key = (rule, replacement)
                    if key not in job_statuses:
                        job_statuses[key] = None
                        unique_jobs.append(key)
                    job_entries.append((key, rule.name, members))
    del grouped

    output.mkdir()
    counts["contexts"] = len(contexts)
    counts["proof_candidates"] = len(unique_jobs)
    if unique_jobs:
        certify = partial(_certify_shared_guards, runtime_domains=runtime_domains)

        def _make_args(job):
            rule, replacement = job
            frame = frames.get(rule.name)
            rule_coords = coordinates[rule.name]
            if frame:
                rule_coords = tuple(
                    (frame[pt], x, y) for pt, x, y in rule_coords if pt in frame
                )
            return (rule, replacement, rule_coords)

        def _iter_shared_guard_results():
            if is_ray_enabled() and workers > 1 and len(unique_jobs) > 1:
                chunk_size = max(
                    4, min(16, len(unique_jobs) // max(workers * 4, 1) or 1)
                )
                batch_iter = (
                    (
                        unique_jobs[i : i + chunk_size],
                        [_make_args(j) for j in unique_jobs[i : i + chunk_size]],
                    )
                    for i in range(0, len(unique_jobs), chunk_size)
                )
                for sub_jobs, sub_results in ray_timed_batches(
                    certify,
                    batch_iter,
                    12,
                    workers=workers,
                    limit=256,
                    ordered=False,
                ):
                    yield from zip(sub_jobs, sub_results, strict=True)
                return
            configure_runtime(*COMPRESSION_PRELOAD)
            with (
                closing(Workers(2048)) as children,
                ThreadPoolExecutor(workers) as pool,
            ):
                pending = iter(unique_jobs)
                active = deque(
                    (job, pool.submit(children.call, certify, _make_args(job), 12))
                    for job in islice(pending, workers * 4)
                )
                while active:
                    job, future = active.popleft()
                    following = next(pending, None)
                    if following is not None:
                        active.append(
                            (
                                following,
                                pool.submit(
                                    children.call, certify, _make_args(following), 12
                                ),
                            )
                        )
                    yield job, future.result()

        for checked, (job, result) in enumerate(_iter_shared_guard_results(), 1):
            status = result["output"] if result["status"] == "ok" else result["status"]
            counts[status] += 1
            job_statuses[job] = status
            if checked % 512 == 0:
                elapsed = monotonic() - started
                print(
                    json.dumps(
                        {
                            "checked": checked,
                            "proof_candidates": len(unique_jobs),
                            "rules_per_second": checked / elapsed,
                            "estimated_remaining": (len(unique_jobs) - checked)
                            * elapsed
                            / checked,
                        }
                    ),
                    flush=True,
                )

    for key, rule_name, members in job_entries:
        if job_statuses[key] == "certified":
            members.append(rule_name)

    already_merged = set()
    with (output / "edits.jsonl").open("x") as audit:
        for keys, members in sorted(
            contexts, key=lambda group: (-len(group[1]), len(group[0]))
        ):
            candidates = [bank[name] for name in members if name not in already_merged]
            if len(candidates) < 2:
                continue
            representative = min(
                candidates,
                key=lambda rule: (len(rule.premises), len(rule.guards), rule.name),
            )
            conclusions = {}
            for rule in candidates:
                for fact in aligned_rules[rule.name].conclusions:
                    conclusions.setdefault(canonical(fact), fact)
            merged_aligned = retain_guards(
                aligned_rules[representative.name], keys
            )._replace(conclusions=tuple(conclusions.values()))
            inv_frame = {
                mapped: orig for orig, mapped in frames[representative.name].items()
            }
            replacement = rename_rule(merged_aligned, inv_frame)
            audit.write(
                json.dumps(
                    {
                        "originals": [rule.pipe() for rule in candidates],
                        "replacement": replacement.pipe(),
                        "runtime_domains": runtime_domains,
                    }
                )
                + "\n"
            )
            for rule in candidates:
                already_merged.add(rule.name)
                if rule.name != representative.name:
                    del bank[rule.name]
                    counts["removed"] += 1
            bank[representative.name] = replacement
    if transfer_guards:
        transfer_contexts = []
        transfer_jobs = []
        transfer_statuses = {}
        transfer_entries = []
        grouped_rem = _group_shared_guard_rules(bank, align_renamed=align_renamed)
        for group in grouped_rem:
            if len(group) < 2:
                continue
            aligned_group = []
            for original, frame in group:
                frames[original.name] = frame
                aligned = rename_rule(original, frame)
                aligned_rules[original.name] = aligned
                aligned_group.append(aligned)
            guards = {rule.name: guard_key_set(rule) for rule in aligned_group}
            occurrences = Counter(guards.values())
            if not (1 < len(occurrences) <= 6):
                continue
            for common in sorted(occurrences, key=lambda keys: tuple(sorted(keys))):
                if not common or any(
                    k[0] in {"sameclock", "sameside", "nsameside"} for k in common
                ):
                    continue
                donor = next(r for r in aligned_group if guards[r.name] == common)
                donor_guards = tuple(donor.guards)
                members = []
                transfer_contexts.append((common, members))
                for rule in aligned_group:
                    if guards[rule.name] == common:
                        members.append(rule.name)
                        continue
                    replacement = rule._replace(guards=donor_guards)
                    direct_domains = head_domains_hold(
                        rule, replacement, runtime_domains=runtime_domains
                    )
                    if not direct_domains and (
                        not runtime_domains
                        or not runtime_domain_heads_eligible(replacement)
                    ):
                        counts["missing_domain"] += 1
                        continue
                    if rule.name not in coordinates:
                        continue
                    key = (rule, replacement)
                    if key not in transfer_statuses:
                        transfer_statuses[key] = None
                        transfer_jobs.append(key)
                    transfer_entries.append((key, rule.name, members))
        counts["transfer_proof_candidates"] = len(transfer_jobs)
        if transfer_jobs:
            certify = partial(_certify_shared_guards, runtime_domains=runtime_domains)

            def _make_transfer_args(job):
                rule, replacement = job
                frame = frames.get(rule.name)
                rule_coords = coordinates[rule.name]
                if frame:
                    rule_coords = tuple(
                        (frame[pt], x, y) for pt, x, y in rule_coords if pt in frame
                    )
                return (rule, replacement, rule_coords)

            def _iter_transfer_results():
                if is_ray_enabled() and workers > 1 and len(transfer_jobs) > 1:
                    chunk_size = max(
                        4, min(16, len(transfer_jobs) // max(workers * 4, 1) or 1)
                    )
                    batch_iter = (
                        (
                            transfer_jobs[i : i + chunk_size],
                            [
                                _make_transfer_args(j)
                                for j in transfer_jobs[i : i + chunk_size]
                            ],
                        )
                        for i in range(0, len(transfer_jobs), chunk_size)
                    )
                    for sub_jobs, sub_results in ray_timed_batches(
                        certify,
                        batch_iter,
                        12,
                        workers=workers,
                        limit=256,
                        ordered=False,
                    ):
                        yield from zip(sub_jobs, sub_results, strict=True)
                    return
                configure_runtime(*COMPRESSION_PRELOAD)
                with (
                    closing(Workers(2048)) as children,
                    ThreadPoolExecutor(workers) as pool,
                ):
                    pending_t = iter(transfer_jobs)
                    active_t = deque(
                        (
                            job,
                            pool.submit(
                                children.call, certify, _make_transfer_args(job), 12
                            ),
                        )
                        for job in islice(pending_t, workers * 4)
                    )
                    while active_t:
                        job, future = active_t.popleft()
                        following = next(pending_t, None)
                        if following is not None:
                            active_t.append(
                                (
                                    following,
                                    pool.submit(
                                        children.call,
                                        certify,
                                        _make_transfer_args(following),
                                        12,
                                    ),
                                )
                            )
                        yield job, future.result()

            for job, res in _iter_transfer_results():
                status = res["output"] if res["status"] == "ok" else res["status"]
                counts[f"transfer_{status}"] += 1
                transfer_statuses[job] = status
            for key, rule_name, members in transfer_entries:
                if transfer_statuses[key] == "certified":
                    members.append(rule_name)
            with (output / "edits.jsonl").open("a") as audit:
                for keys, members in sorted(
                    transfer_contexts, key=lambda group: (-len(group[1]), len(group[0]))
                ):
                    candidates = [
                        bank[name] for name in members if name not in already_merged
                    ]
                    if len(candidates) < 2:
                        continue
                    donors = [
                        rule
                        for rule in candidates
                        if keys <= guard_key_set(aligned_rules[rule.name])
                    ]
                    if not donors:
                        continue
                    representative = min(
                        donors,
                        key=lambda rule: (
                            len(rule.premises),
                            len(rule.guards),
                            rule.name,
                        ),
                    )
                    conclusions = {}
                    for rule in candidates:
                        for fact in aligned_rules[rule.name].conclusions:
                            conclusions.setdefault(canonical(fact), fact)
                    merged_aligned = retain_guards(
                        aligned_rules[representative.name], keys
                    )._replace(conclusions=tuple(conclusions.values()))
                    inv_frame = {
                        mapped: orig
                        for orig, mapped in frames[representative.name].items()
                    }
                    replacement = rename_rule(merged_aligned, inv_frame)
                    audit.write(
                        json.dumps(
                            {
                                "originals": [rule.pipe() for rule in candidates],
                                "replacement": replacement.pipe(),
                                "runtime_domains": runtime_domains,
                                "transfer_guards": True,
                            }
                        )
                        + "\n"
                    )
                    for rule in candidates:
                        already_merged.add(rule.name)
                        if rule.name != representative.name:
                            del bank[rule.name]
                            counts["removed"] += 1
                    bank[representative.name] = replacement
    write_bank(
        output,
        bank,
        {
            "output_rules": len(bank),
            "premises": sum(len(rule.premises) for rule in bank.values()),
            "guards": sum(len(rule.guards) for rule in bank.values()),
            "counts": dict(counts),
            "runtime_domains": runtime_domains,
            "seconds": monotonic() - started,
        },
    )


class _UncertifiedContext(Exception):
    """Keep an unsuccessful or timed-out attempt out of the proof cache."""


@lru_cache(maxsize=1024)
def _certify_context(rule, points):
    if not certify_algebraic_rule(rule, points, seconds=0.05):
        raise _UncertifiedContext


@lru_cache(maxsize=1024)
def _certify_context_runtime_domains(original, context, points):
    if not certify_rule_with_runtime_domains(original, context, points, seconds=0.05):
        raise _UncertifiedContext


@lru_cache(maxsize=65536)
def _runtime_domain_heads_eligible_cached(replacement):
    return runtime_domain_heads_eligible(replacement)


def _context_domains_eligible(original, proposed):
    # Mathematically equivalent to head_domains_hold(..., runtime_domains=True)
    # or runtime_domain_heads_eligible(proposed): if any conclusion has
    # kind not in _DDAR_HEAD_DOMAINS and its required guards aren't entailed,
    # both return False; otherwise runtime_domain_heads_eligible returns True.
    if not proposed.conclusions:
        return True
    return _runtime_domain_heads_eligible_cached(proposed._replace(name="_"))


def _reuse_context(original, proposed, points, *, reprove_prerequisites=False):
    if not entails_guards(proposed, original):
        return None, ()
    missing = unproved_premises(proposed, original)
    evidence = ()
    if missing:
        if not reprove_prerequisites:
            return None, ()
        status, evidence = prove_pair((proposed, original, (missing, ())))
        if status != "certified":
            return None, ()
    row = {
        "points": [{"name": name, "x": x, "y": y} for name, x, y in points],
        "guards": ", ".join(proposed.guards),
        "rule_text": ", ".join(proposed.premises)
        + " => "
        + ", ".join(proposed.conclusions),
    }
    compatible = (
        all(
            check_statements(
                row, (*proposed.premises, *proposed.guards, *proposed.conclusions)
            )
        )
        and check_runtime(row)["passed"]
    )
    return compatible, evidence


def _prove_cross_body(
    job, *, reuse_certified_conclusions=False, reprove_reuse_prerequisites=False
):
    source, representative, common, source_points, representative_points = job
    representative_context = retain_guards(representative, common)
    if common <= guard_key_set(source):
        source_context = retain_guards(source, common)._replace(
            premises=representative.premises
        )
    else:
        if not entails_guards(source, representative_context):
            return "representative_guards_unproved", ()
        source_context = representative_context._replace(
            name=source.name, conclusions=source.conclusions
        )
    for original, proposed in (
        (source, source_context),
        (representative, representative_context),
    ):
        if original != proposed and not _context_domains_eligible(original, proposed):
            return "head_domain_unproved", ()

    if (
        source != source_context
        and source_points
        and has_counterexample(
            source, source_context, source_points, nonlinear_directions=1
        )
    ):
        return "source_head_unproved", ()
    if (
        representative != representative_context
        and representative_points
        and has_counterexample(
            representative,
            representative_context,
            representative_points,
            nonlinear_directions=1,
        )
    ):
        return "representative_head_unproved", ()

    status, evidence = prove_pair(
        (source, representative, (unproved_premises(source, representative), ()))
    )
    if status != "certified":
        return status, ()
    for original, context, points, failure in (
        (source, source_context, source_points, "source_head_unproved"),
        (
            representative,
            representative_context,
            representative_points,
            "representative_head_unproved",
        ),
    ):
        if original != context:
            if reuse_certified_conclusions:
                reused, prerequisites = _reuse_context(
                    original,
                    context,
                    points,
                    reprove_prerequisites=reprove_reuse_prerequisites,
                )
                if reused is False:
                    return failure, ()
                if reused:
                    evidence.extend(prerequisites)
                    evidence.append(
                        (
                            original.name,
                            tuple(context.conclusions),
                            "reused_certified_conclusions",
                            (),
                        )
                    )
                    continue
            try:
                if head_domains_hold(original, context, runtime_domains=True):
                    _certify_context(context, tuple(points))
                else:
                    _certify_context_runtime_domains(original, context, tuple(points))
            except _UncertifiedContext:
                return failure, ()
    return "certified", evidence


def _passes_cross_body_prefilter(
    source,
    representative,
    common,
    rows,
    point_names,
    checked_conclusions,
    counts,
):
    representative_context = retain_guards(representative, common)
    source_context = (
        retain_guards(source, common)._replace(premises=representative.premises)
        if common <= guard_key_set(source)
        else representative_context._replace(
            name=source.name, conclusions=source.conclusions
        )
    )
    if (
        source != source_context
        and not _context_domains_eligible(source, source_context)
    ) or (
        representative != representative_context
        and not _context_domains_eligible(representative, representative_context)
    ):
        counts["head_domain_unproved"] += 1
        return False
    if source != source_context:
        rep_points = point_names[representative.name]
        checked = checked_conclusions[representative.name]
        to_check = tuple(
            fact
            for fact in source.conclusions
            if fact not in checked
            and all(pt in rep_points for pt in parse_predicate(fact)[1])
        )
        if to_check:
            checked.update(
                zip(
                    to_check,
                    check_statements(rows[representative.name], to_check),
                    strict=True,
                )
            )
        if any(fact in checked and not checked[fact] for fact in source.conclusions):
            counts["dual_numerical_rejected"] += 1
            return False
    if point_names[source.name]:
        for fact in unproved_premises(source, representative):
            if domain_evidence(source, fact) is None:
                counts["missing_domain"] += 1
                return False
    return True


_PARALLEL_MIN_WORK = 1024
_PARALLEL_MIN_LOCAL = 256
_CROSS_SCREEN_STATE = None
_LOCAL_SCREEN_STATE = None
_ROWSPACE_STATE = None


def _rowspace_keys_chunk(name_chunk, *, state=None):
    bank = _ROWSPACE_STATE if state is None else state
    return [(name, rowspace_key(bank[name])) for name in name_chunk]


def _set_rowspace_state(state):
    global _ROWSPACE_STATE
    _ROWSPACE_STATE = state
    return True


def _compute_rowspace_keys(bank, names, workers):
    if not names:
        return {}
    local_workers = min(workers, os.cpu_count() or 1, 36)
    if local_workers <= 1 or len(names) < _PARALLEL_MIN_LOCAL:
        return dict(_rowspace_keys_chunk(names, state=bank))
    chunks = fork_chunks(names, local_workers, max_chunk_size=512)
    signatures = {}
    # Local CoW fork pool avoids shipping the entire bank dict across Ray RPCs (~15x faster).
    global _ROWSPACE_STATE
    _ROWSPACE_STATE = bank
    try:
        with frozen_fork_pool(min(local_workers, len(chunks))) as pool:
            for chunk_rows in pool.map(_rowspace_keys_chunk, chunks):
                signatures.update(chunk_rows)
    finally:
        _ROWSPACE_STATE = None
    return signatures


def _set_cross_screen_state(state):
    global _CROSS_SCREEN_STATE
    _CROSS_SCREEN_STATE = state
    return True


def _set_local_screen_state(state):
    global _LOCAL_SCREEN_STATE
    _LOCAL_SCREEN_STATE = state
    return True


def _screen_cross_batches(batches, *, state=None):
    (
        bank,
        coordinates,
        bodies,
        guards,
        shared_lengths,
        rows,
        point_names,
        buckets_list,
        filter_missing,
    ) = _CROSS_SCREEN_STATE if state is None else state
    local_counts = Counter()
    checked_conclusions = defaultdict(dict)
    avail_cache = {}
    emitted = []
    for bucket_id, start, stop in batches:
        is_direction, group = buckets_list[bucket_id]
        checked_literals = defaultdict(dict)
        n = len(group)
        for i in range(start, stop):
            first = group[i]
            first_len = shared_lengths.get(first.name) if is_direction else None
            first_body = bodies[first.name]
            for j in range(i + 1, n):
                second = group[j]
                if first_len and first_len == shared_lengths.get(second.name):
                    continue
                if first_body == bodies[second.name]:
                    continue
                for source, representative in ((first, second), (second, first)):
                    if len(representative.premises) > len(source.premises):
                        continue
                    missing = len(bodies[representative.name] - bodies[source.name])
                    if missing > 3 and filter_missing:
                        continue
                    local_counts["eligible"] += 1
                    checked = checked_literals[source.name]
                    if any(
                        checked.get(fact) is False for fact in representative.premises
                    ):
                        local_counts["numerical_rejected"] += 1
                        continue
                    unchecked = tuple(
                        fact for fact in representative.premises if fact not in checked
                    )
                    if unchecked:
                        checked.update(
                            zip(
                                unchecked,
                                check_statements(rows[source.name], unchecked),
                                strict=True,
                            )
                        )
                    if not all(checked[fact] for fact in representative.premises):
                        local_counts["numerical_rejected"] += 1
                        continue
                    avail = avail_cache.get(source.name)
                    if avail is None:
                        avail = avail_cache[source.name] = available_guard_keys(source)
                    common = avail & guards[representative.name]
                    if not _passes_cross_body_prefilter(
                        source,
                        representative,
                        common,
                        rows,
                        point_names,
                        checked_conclusions,
                        local_counts,
                    ):
                        continue
                    emitted.append(
                        (
                            missing,
                            len(set(source.guards) ^ set(representative.guards)),
                            source.name,
                            representative.name,
                            common,
                        )
                    )
    return emitted, local_counts


def _cross_body_candidates(
    bank, coordinates, counts, *, antecedent_families=None, workers=1
):
    """Yield numerically plausible same-rowspace pairs for Singular certification."""
    buckets = defaultdict(list)
    bodies = {}
    guards = {}
    shared_lengths = {}
    filter_missing = antecedent_families is None
    for name, rule in bank.items():
        if (
            name not in coordinates
            or (antecedent_families is not None and name not in antecedent_families)
            or not is_point_rule(rule)
        ):
            continue
        bodies[name] = frozenset(map(canonical, rule.premises))
        guards[name] = guard_key_set(rule)
        if antecedent_families is not None:
            buckets[antecedent_families[name]].append(rule)
    if antecedent_families is None and bodies:
        signatures = _compute_rowspace_keys(bank, list(bodies), workers)
        for name, (points, lengths, directions) in signatures.items():
            rule = bank[name]
            if lengths:
                shared_lengths[name] = lengths
                buckets["length", points, lengths].append(rule)
            if directions:
                buckets["direction", points, directions].append(rule)

    rows = {
        name: {"points": [{"name": p, "x": x, "y": y} for p, x, y in coordinates[name]]}
        for name in bodies
    }
    point_names = {
        name: {point for point, _, _ in coordinates[name]} for name in bodies
    }
    buckets_list = []
    tasks = []
    total_pairs = 0
    for key, group in buckets.items():
        n = len(group)
        if n < 2:
            continue
        is_direction = (
            filter_missing and isinstance(key, tuple) and key[0] == "direction"
        )
        bucket_id = len(buckets_list)
        buckets_list.append((is_direction, group))
        step = n if n <= 256 else 128
        for start in range(0, n, step):
            stop = min(start + step, n)
            weight = sum(n - 1 - idx for idx in range(start, stop))
            total_pairs += weight
            tasks.append((weight, (bucket_id, start, stop)))
    if not tasks:
        return

    state = (
        bank,
        coordinates,
        bodies,
        guards,
        shared_lengths,
        rows,
        point_names,
        buckets_list,
        filter_missing,
    )
    local_workers = min(workers, os.cpu_count() or 1, 36)
    if local_workers <= 1 or total_pairs < _PARALLEL_MIN_WORK:
        emitted, local_counts = _screen_cross_batches(
            [item for _, item in tasks], state=state
        )
        counts += local_counts
    else:
        num_batches = min(len(tasks), max(local_workers * 4, 1))
        batches = [[] for _ in range(num_batches)]
        heap = [(0, idx) for idx in range(num_batches)]
        for weight, item in sorted(tasks, key=lambda entry: entry[0], reverse=True):
            load, batch_idx = heappop(heap)
            batches[batch_idx].append(item)
            heappush(heap, (load + weight, batch_idx))
        emitted = []
        # Local CoW fork pool avoids pickling hundreds of MB of bank+coords+rows to Ray workers (3.3x faster).
        global _CROSS_SCREEN_STATE
        _CROSS_SCREEN_STATE = state
        try:
            with frozen_fork_pool(min(local_workers, len(batches))) as pool:
                for batch_emitted, local_counts in pool.map(
                    _screen_cross_batches, batches
                ):
                    counts += local_counts
                    emitted.extend(batch_emitted)
        finally:
            _CROSS_SCREEN_STATE = None

    emitted.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    per_source = Counter()
    capped = []
    for item in emitted:
        src = item[2]
        if per_source[src] < 2:
            per_source[src] += 1
            capped.append(item)
    emitted = capped

    for missing, diff_len, source_name, rep_name, common in emitted:
        yield (
            missing,
            diff_len,
            source_name,
            rep_name,
            (
                bank[source_name],
                bank[rep_name],
                common,
                coordinates[source_name],
                coordinates[rep_name],
            ),
        )


def _screen_local_sources(source_names, *, state=None):
    (
        bank,
        bodies,
        body_keys,
        body_masks,
        guards,
        heads,
        signatures,
        rows,
        point_names,
        index,
    ) = _LOCAL_SCREEN_STATE if state is None else state
    local_counts = Counter()
    checked_conclusions = defaultdict(dict)
    emitted = []
    for source in source_names:
        available = bodies[source]
        representatives = index.candidates(source, max_size=len(available))
        points, lengths, directions = signatures[source]
        absent_mask = ~body_masks[source]
        available_keys = body_keys[source]
        probes = {}
        eligible = []
        for name in representatives:
            body = bodies[name]
            other_points, other_lengths, other_directions = signatures[name]
            if (
                source == name
                or len(body) > len(available)
                or not heads[source] <= other_points
                or (body_masks[name] & absent_mask).bit_count() > 4
            ):
                continue
            missing = body_keys[name] - available_keys
            if len(missing) > 4 or (not missing and len(body) == len(available)):
                continue
            if (
                0 < len(missing) <= 3
                and points == other_points
                and (
                    (lengths and lengths == other_lengths)
                    or (directions and directions == other_directions)
                )
            ):
                continue
            local_counts["eligible"] += 1
            eligible.append((name, missing))
            for fact_key in missing:
                if fact_key not in probes:
                    probes[fact_key] = body[fact_key]
        rejected = set()
        if probes:
            probe_keys = tuple(probes)
            results = check_statements(rows[source], tuple(probes.values()))
            rejected = {
                fact_key
                for fact_key, passed in zip(probe_keys, results, strict=True)
                if not passed
            }
        source_rule = bank[source]
        source_avail = None
        for name, missing in eligible:
            if rejected and not missing.isdisjoint(rejected):
                local_counts["numerical_rejected"] += 1
                continue
            if source_avail is None:
                source_avail = available_guard_keys(source_rule)
            representative_rule = bank[name]
            common = source_avail & guards[name]
            if not _passes_cross_body_prefilter(
                source_rule,
                representative_rule,
                common,
                rows,
                point_names,
                checked_conclusions,
                local_counts,
            ):
                continue
            emitted.append(
                (
                    len(missing),
                    len(guards[source] ^ guards[name]),
                    source,
                    name,
                    common,
                )
            )
    return emitted, local_counts


def _local_body_candidates(bank, coordinates, counts, *, workers=1):
    """Find shared bodies with at most four premises to prove."""
    bodies = {}
    body_keys = {}
    body_masks = {}
    guards = {}
    heads = {}
    frequency = Counter()
    for name, rule in bank.items():
        if name not in coordinates or not is_point_rule(rule):
            continue
        facts = {canonical(fact): fact for fact in rule.premises}
        if not facts:
            continue
        bodies[name] = facts
        body_keys[name] = frozenset(facts)
        guards[name] = guard_key_set(rule)
        heads[name] = {p for head in rule.conclusions for p in parse_predicate(head)[1]}
        frequency.update(facts.keys())
    signatures = _compute_rowspace_keys(bank, list(bodies), workers)

    # Each absent bit witnesses at least one missing literal. Collisions can
    # hide missing literals, so surviving pairs still need the exact difference.
    literal_bits = {
        fact: 1 << (index % 256)
        for index, fact in enumerate(sorted(frequency, key=frequency.__getitem__))
    }
    for name, body in bodies.items():
        mask = 0
        for fact in body:
            mask |= literal_bits[fact]
        body_masks[name] = mask
    rows = {
        name: {"points": [{"name": p, "x": x, "y": y} for p, x, y in coordinates[name]]}
        for name in bodies
    }
    point_names = {
        name: {point for point, _, _ in coordinates[name]} for name in bodies
    }
    index = PremisePrefixIndex(body_keys, max_missing=4)
    source_list = list(bodies)
    state = (
        bank,
        bodies,
        body_keys,
        body_masks,
        guards,
        heads,
        signatures,
        rows,
        point_names,
        index,
    )
    local_workers = min(workers, os.cpu_count() or 1, 36)
    if local_workers <= 1 or len(source_list) < _PARALLEL_MIN_LOCAL:
        emitted, local_counts = _screen_local_sources(source_list, state=state)
        counts += local_counts
    else:
        chunks = fork_chunks(source_list, local_workers, max_chunk_size=256)
        emitted = []
        # Local CoW fork pool avoids pickling bank+rows+PremisePrefixIndex to Ray workers (3.5x faster).
        global _LOCAL_SCREEN_STATE
        _LOCAL_SCREEN_STATE = state
        try:
            with frozen_fork_pool(min(local_workers, len(chunks))) as pool:
                for chunk_emitted, local_counts in pool.map(
                    _screen_local_sources, chunks
                ):
                    counts += local_counts
                    emitted.extend(chunk_emitted)
        finally:
            _LOCAL_SCREEN_STATE = None

    for missing_len, guard_diff, source, name, common in emitted:
        yield (
            missing_len,
            guard_diff,
            source,
            name,
            (
                bank[source],
                bank[name],
                common,
                coordinates[source],
                coordinates[name],
            ),
        )


def _subset_body_candidates(bank, coordinates, counts):
    """Look up every strictly contained antecedent in the same point set."""
    groups = defaultdict(dict)
    for name, rule in bank.items():
        if name in coordinates and is_point_rule(rule) and rule.premises:
            points = frozenset(
                point for fact in rule.premises for point in parse_predicate(fact)[1]
            )
            groups[points][name] = frozenset(map(canonical, rule.premises))

    for bodies in groups.values():
        if len(bodies) < 2:
            continue
        occurrences = Counter(fact for body in bodies.values() for fact in body)
        postings = defaultdict(list)
        guards = {name: guard_key_set(bank[name]) for name in bodies}
        for name, body in bodies.items():
            anchor = min(body, key=lambda fact: (occurrences[fact], fact))
            postings[anchor].append(name)
        for source, available in bodies.items():
            for fact in available:
                for representative in postings.get(fact, ()):
                    if not bodies[representative] < available:
                        continue
                    counts["eligible"] += 1
                    yield (
                        0,
                        len(guards[source] ^ guards[representative]),
                        source,
                        representative,
                        (
                            bank[source],
                            bank[representative],
                            guards[source] & guards[representative],
                            coordinates[source],
                            coordinates[representative],
                        ),
                    )


def _run_direct_cross_body_batch(sub_jobs, *, prove_job):
    results = []
    for job in sub_jobs:
        try:
            results.append({"status": "ok", "output": prove_job(job)})
        except Exception as exc:
            results.append({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    return sub_jobs, results


def merge_cross_body(
    bank,
    coordinates,
    output,
    workers,
    *,
    local_index=False,
    antecedent_families=None,
    subset_index=False,
    proof_checkpoint=None,
    candidate_jobs=None,
    reuse_certified_conclusions=False,
    reprove_reuse_prerequisites=False,
    pair_wall_seconds=15,
):
    """Run after symbolic reduction, with the same output semantics as DDAR."""
    started = monotonic()
    counts = Counter()
    if candidate_jobs is not None:
        candidates = candidate_jobs
    elif antecedent_families is not None:
        candidates = _cross_body_candidates(
            bank,
            coordinates,
            counts,
            antecedent_families=antecedent_families,
            workers=workers,
        )
    elif subset_index:
        candidates = _subset_body_candidates(bank, coordinates, counts)
    else:
        find_candidates = (
            _local_body_candidates if local_index else _cross_body_candidates
        )
        candidates = find_candidates(bank, coordinates, counts, workers=workers)
    ordered = sorted(candidates, key=lambda item: item[:4])
    jobs = [job for _, _, _, _, job in ordered]
    output.mkdir()
    if proof_checkpoint is not None and candidate_jobs is not None:
        with (output / "proof-jobs.jsonl").open("x") as schedule:
            for missing, difference, source, representative, _ in ordered:
                schedule.write(
                    json.dumps((missing, difference, source, representative)) + "\n"
                )
    del ordered
    counts["proof_candidates"] = len(jobs)
    contexts = defaultdict(dict)
    configure_runtime(*COMPRESSION_PRELOAD)
    journal_context = (
        closing(connect(proof_checkpoint[0])) if proof_checkpoint else nullcontext()
    )
    use_ray = is_ray_enabled() and workers > 1 and len(jobs) > 1
    with (
        journal_context as journal,
        nullcontext() if use_ray else closing(Workers(2048)) as processes,
        nullcontext() if use_ray else ThreadPoolExecutor(workers) as threads,
    ):
        checked = 0

        def record_result(job, status, evidence):
            source, representative, common, _, _ = job
            counts[status] += 1
            if status == "certified":
                contexts[representative.name, common][source.name] = evidence

        if journal is not None:
            journal.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT)")
            journal.execute(
                "CREATE TABLE IF NOT EXISTS proofs "
                "(idx INTEGER PRIMARY KEY, status TEXT, evidence TEXT)"
            )
            fingerprint = proof_checkpoint[1]
            stored = journal.execute("SELECT fingerprint FROM metadata").fetchall()
            if not stored:
                journal.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
            elif stored != [(fingerprint,)]:
                raise ValueError("Cross-body proof checkpoint fingerprint mismatch")
            for index, status, evidence in journal.execute(
                "SELECT idx, status, evidence FROM proofs ORDER BY idx"
            ):
                if index != checked or index >= len(jobs):
                    raise ValueError(
                        "Cross-body proof checkpoint is not a contiguous prefix"
                    )
                record_result(jobs[index], status, json.loads(evidence))
                checked += 1
            journal.commit()
            if checked:
                print(f"Resuming {checked}/{len(jobs)} cross-body proofs", flush=True)
        reused = checked
        proof_started = monotonic()
        prove_job = partial(
            _prove_cross_body,
            reuse_certified_conclusions=reuse_certified_conclusions,
            reprove_reuse_prerequisites=reprove_reuse_prerequisites,
        )
        if use_ray and len(jobs) - checked > 1:
            remaining_jobs = jobs[checked:]
            chunk_size = max(
                4, min(24, len(remaining_jobs) // max(workers * 6, 1) or 1)
            )
            num_batches = max(1, (len(remaining_jobs) + chunk_size - 1) // chunk_size)
            batch_iter = (
                remaining_jobs[offset::num_batches] for offset in range(num_batches)
            )
            for sub_jobs, sub_results in ray_map_chunks(
                partial(_run_direct_cross_body_batch, prove_job=prove_job),
                batch_iter,
                workers=workers,
                ordered=journal is not None,
            ):
                for job, result in zip(sub_jobs, sub_results, strict=True):
                    status, evidence = (
                        result["output"]
                        if result["status"] == "ok"
                        else (result["status"], ())
                    )
                    record_result(job, status, evidence)
                    if journal is not None:
                        journal.execute(
                            "INSERT INTO proofs VALUES (?, ?, ?)",
                            (checked, status, json.dumps(evidence)),
                        )
                    checked += 1
                    if checked % 128 == 0 and journal is not None:
                        journal.commit()
                    if checked % 512 == 0:
                        elapsed = monotonic() - proof_started
                        rate = (checked - reused) / elapsed
                        print(
                            json.dumps(
                                {
                                    "checked": checked,
                                    "proof_candidates": len(jobs),
                                    "certified": counts["certified"],
                                    "pairs_per_second": rate,
                                    "estimated_remaining": (len(jobs) - checked) / rate,
                                }
                            ),
                            flush=True,
                        )
        else:
            pending = enumerate(islice(jobs, checked, None), start=checked)
            active = {}
            ready = {}
            active_limit = workers * 4
            buffer_limit = workers * 16

            def fill():
                slots = min(
                    active_limit - len(active), buffer_limit - len(active) - len(ready)
                )
                for index, job in islice(pending, slots):
                    active[
                        threads.submit(
                            processes.call, prove_job, job, pair_wall_seconds
                        )
                    ] = index

            fill()
            while active or ready:
                if checked not in ready:
                    completed, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in completed:
                        ready[active.pop(future)] = future
                    fill()
                    continue
                job = jobs[checked]
                result = ready.pop(checked).result()
                status, evidence = (
                    result["output"]
                    if result["status"] == "ok"
                    else (result["status"], ())
                )
                record_result(job, status, evidence)
                if journal is not None:
                    journal.execute(
                        "INSERT INTO proofs VALUES (?, ?, ?)",
                        (checked, status, json.dumps(evidence)),
                    )
                checked += 1
                fill()
                if checked % 128 == 0 and journal is not None:
                    journal.commit()
                if checked % 512 == 0:
                    elapsed = monotonic() - proof_started
                    rate = (checked - reused) / elapsed
                    print(
                        json.dumps(
                            {
                                "checked": checked,
                                "proof_candidates": len(jobs),
                                "certified": counts["certified"],
                                "pairs_per_second": rate,
                                "estimated_remaining": (len(jobs) - checked) / rate,
                            }
                        ),
                        flush=True,
                    )
        if journal is not None:
            journal.commit()

    used = set()
    with (output / "edits.jsonl").open("x") as audit:
        for (name, common), sources in sorted(
            contexts.items(),
            key=lambda item: (-len(item[1]), len(item[0][1]), item[0][0]),
        ):
            if name in used:
                continue
            active = [source for source in sources if source not in used]
            if not active:
                continue
            representative = bank[name]
            heads = {canonical(head): head for head in representative.conclusions}
            members = []
            for source in active:
                rule = bank.pop(source)
                for head in rule.conclusions:
                    heads.setdefault(canonical(head), head)
                members.append({"source": rule.pipe(), "evidence": sources[source]})
            replacement = retain_guards(representative, common)._replace(
                conclusions=tuple(heads.values())
            )
            bank[name] = replacement
            used.add(name)
            used.update(active)
            counts["removed"] += len(active)
            audit.write(
                json.dumps(
                    {
                        "representative": representative.pipe(),
                        "replacement": replacement.pipe(),
                        "sources": members,
                    }
                )
                + "\n"
            )

    write_bank(
        output,
        bank,
        {
            "output_rules": len(bank),
            "premises": sum(len(rule.premises) for rule in bank.values()),
            "guards": sum(len(rule.guards) for rule in bank.values()),
            "counts": dict(counts),
            "local_index": local_index,
            "original_antecedent_families": antecedent_families is not None,
            "strict_subset_index": subset_index,
            "reuse_certified_conclusions": reuse_certified_conclusions,
            "reprove_reuse_prerequisites": reprove_reuse_prerequisites,
            "pair_wall_seconds": pair_wall_seconds,
            "seconds": monotonic() - started,
        },
    )
