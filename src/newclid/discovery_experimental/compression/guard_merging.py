"""Merge identical-body rules via directional, equivalent-renamed, and shared guard weakening."""

import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache, partial
from itertools import chain, combinations, islice
from time import monotonic

from ...process_workers import Workers, configure_runtime
from ..algebra.predicate_encodings import domain_guards
from ..ray_backend import is_ray_enabled, ray_map_chunks, ray_timed_batches
from ..rules import canonical, is_point, parse_predicate
from .certificate import (
    certify_algebraic_rule,
    certify_algebraic_rule_status,
    certify_algebraic_shortening,
    check_derivation,
)
from .coverage import antecedent_predicate_profile, merge_renamed_antecedents
from .domain_entailment import entails_guards
from .matching import build_match_options, extract_literals, find_match, guard_key
from .model import COMPRESSION_PRELOAD, is_point_rule, rename_rule, write_bank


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


def _shorten_directional_guards_batch(rules_batch):
    return [_shorten_directional_guards(rule) for rule in rules_batch]


def shorten_directional_guards(bank, output, workers):
    """Recheck removed direction guards against each successive rule body."""
    started = monotonic()
    output.mkdir()
    removed_guards = changed_rules = 0
    rules_vals = list(bank.values())
    if is_ray_enabled() and workers > 1 and len(rules_vals) > 64:
        chunk_size = max(16, min(256, len(rules_vals) // max(workers * 4, 1) or 1))
        chunks = [
            rules_vals[i : i + chunk_size]
            for i in range(0, len(rules_vals), chunk_size)
        ]

        def _iter_dir_results():
            for batch in ray_map_chunks(
                _shorten_directional_guards_batch,
                chunks,
                workers=workers,
                ordered=False,
            ):
                yield from batch

    else:

        def _iter_dir_results():
            with ProcessPoolExecutor(max_workers=min(workers, 40)) as pool:
                yield from pool.map(
                    _shorten_directional_guards, rules_vals, chunksize=16
                )

    with (output / "edits.jsonl").open("x") as audit:
        for checked, (name, removed) in enumerate(_iter_dir_results(), 1):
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


def _equivalent_guard_edits_batch(groups_batch):
    edits, alternatives = [], []
    for group in groups_batch:
        first, remaining = _equivalent_guard_edits(group)
        edits.extend(first)
        alternatives.extend(remaining)
    return edits, alternatives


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
    group_vals = list(groups.values())
    edits, alternatives = [], []
    if is_ray_enabled() and workers > 1 and len(group_vals) > 32:
        chunk_size = max(8, min(64, len(group_vals) // max(workers * 4, 1) or 1))
        chunks = [
            group_vals[i : i + chunk_size]
            for i in range(0, len(group_vals), chunk_size)
        ]
        for first, remaining in ray_map_chunks(
            _equivalent_guard_edits_batch, chunks, workers=workers, ordered=False
        ):
            edits.extend(first)
            alternatives.extend(remaining)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, 40)) as pool:
            for first, remaining in pool.map(
                _equivalent_guard_edits, group_vals, chunksize=16
            ):
                edits.extend(first)
                alternatives.extend(remaining)
    output.mkdir()
    applied_merges = 0
    with (output / "edits.jsonl").open("x") as audit:
        for source, destination, mapping in chain(edits, alternatives):
            if source not in bank or destination not in bank:
                continue
            original = bank[source]
            representative = bank[destination]
            aligned = rename_rule(original, mapping)
            if (
                set(map(canonical, aligned.premises))
                != set(map(canonical, representative.premises))
                or not entails_guards(aligned, representative)
                or not entails_guards(representative, aligned)
            ):
                continue
            heads = {canonical(head): head for head in representative.conclusions}
            for head in aligned.conclusions:
                heads.setdefault(canonical(head), head)
            bank[destination] = representative._replace(
                conclusions=tuple(heads.values())
            )
            del bank[source]
            applied_merges += 1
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
        "removed": applied_merges + covered_rules,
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
                        if is_point(pt)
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
                if is_point(pt)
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
