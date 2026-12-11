"""Indexed short-derivation search and leave-one-out proof reduction."""

import gc
import json
import signal
import sqlite3
from collections import Counter, defaultdict, deque
from contextlib import closing
from functools import partial
from hashlib import sha256
from heapq import merge
from itertools import count, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from ..rules import canonical, parse_predicate
from .algebra import LINEAR_CONCLUSIONS, check_linear_conclusion
from .certificate import (
    DerivationCertificate,
    RuleEdit,
    apply_derivation_edit,
    check_derivation,
    shortening_obligation,
)
from .guards import with_native_distance_guards
from .matching import (
    SYMMETRIC_PREDICATES,
    build_match_options,
    entailed_premises,
    extract_literals,
    fact_variants,
    find_match,
    guard_key,
    shape_pattern,
)
from .model import Rule, is_point_rule, write_bank
from .parallel import iter_bounded_fork_map


_NATIVE_FALLBACK = object()

_PRED_SYM_CODES = {
    "coll": 1,
    "ncoll": 1,
    "cyclic": 1,
    "ncyclic": 1,
    "diff": 1,
    "eqpoint": 1,
    "cong": 2,
    "perp": 2,
    "para": 2,
    "nperp": 2,
    "npara": 2,
    "eqangle": 3,
    "eqratio": 3,
    "midp": 4,
    "circle": 5,
    "contri": 6,
    "contrir": 6,
    "simtri": 6,
    "simtrir": 6,
    "sameclock": 7,
}


def _pred_sym_code(kind: str, arity: int) -> int:
    code = _PRED_SYM_CODES.get(kind, 0)
    if code == 3 and arity != 8:
        return 0
    if code in (2, 5) and arity != 4:
        return 0
    if code == 4 and arity != 3:
        return 0
    if code in (6, 7) and arity != 6:
        return 0
    return code


def _literal_identity(field, shape, fact):
    if field == 2:
        return (field, shape), guard_key(fact)
    if shape[0] in SYMMETRIC_PREDICATES:
        return (field, shape), canonical(fact)
    return (field, shape), fact


def _distinct_shape_counts(literals):
    """Count distinct facts that remain distinct under injective point renaming."""
    distinct = {
        _literal_identity(field, shape, fact) for field, shape, fact in literals
    }
    return Counter(key for key, _ in distinct)


class ShortDerivationIndex:
    """Try small rule instances, then complete a short guarded proof."""

    def __init__(
        self,
        rules,
        *,
        max_premises=4,
        rounds=1,
        match_budget=2048,
        preferred_sources=(),
    ):
        self.rounds = rounds
        self.match_budget = match_budget
        self.by_shape = {}
        self.shape_bits = {}
        self.by_head = {}
        self.body_counts = {}
        self.point_counts = {}
        self._py_ready = False
        self._clean_live_id = None
        self._tracked_live_id = None
        self._stale_ranks = []
        self._stale_rank_set = set()
        self._native_index = None
        self._shape_to_id = {}
        self._pred_to_id = {}
        self._var_names_by_rank = ()
        preferred = frozenset(preferred_sources)
        ordered = sorted(
            (
                rule
                for rule in rules
                if 1 <= len(rule.premises) <= max_premises and is_point_rule(rule)
            ),
            key=lambda rule: (
                rule.name not in preferred,
                len(rule.premises),
                len(rule.guards),
                rule.name,
            ),
        )
        self._rules_by_rank = tuple(ordered)
        self._rank_by_name = {rule.name: rank for rank, rule in enumerate(ordered)}
        if not self._build_native():
            self._ensure_python_index()

    def set_clean_live(self, live):
        self._clean_live_id = id(live)
        if self._tracked_live_id == self._clean_live_id:
            self._tracked_live_id = None

    def track_live(self, live):
        self._tracked_live_id = id(live)
        if self._clean_live_id == self._tracked_live_id:
            self._clean_live_id = None
        self._stale_rank_set = {
            rank
            for rank, rule in enumerate(self._rules_by_rank)
            if live.get(rule.name) != rule
        }
        self._stale_ranks = sorted(self._stale_rank_set)

    def mark_stale(self, rule_name: str):
        if self._tracked_live_id == self._clean_live_id:
            self._clean_live_id = None
        rank = self._rank_by_name.get(rule_name)
        if rank is not None and rank not in self._stale_rank_set:
            self._stale_rank_set.add(rank)
            self._stale_ranks.append(rank)

    def _excluded_ranks(self, live):
        if live is None:
            return ()
        live_id = id(live)
        if live_id == self._clean_live_id:
            return ()
        if live_id == self._tracked_live_id:
            return self._stale_ranks
        return [
            rank
            for rank, rule in enumerate(self._rules_by_rank)
            if live.get(rule.name) != rule
        ]

    def _ensure_python_index(self):
        if self._py_ready:
            return
        self._py_ready = True
        literals_by_value = {}
        for rank, rule in enumerate(self._rules_by_rank):
            literals = [
                literals_by_value.setdefault(entry, entry)
                for entry in extract_literals(rule)
            ]
            body = tuple(literal for literal in literals if literal[0] != 0)
            self.point_counts[rule.name] = len(
                {point for fact in rule.premises for point in parse_predicate(fact)[1]}
            )
            self.body_counts[rule.name] = tuple(
                (key, n) for key, n in _distinct_shape_counts(body).items() if n > 1
            )
            key = max(((-field, shape) for field, shape, _ in body))
            mask = 0
            for field, shape, _ in body:
                mask |= self.shape_bits.setdefault(
                    (field, shape), 1 << len(self.shape_bits)
                )
            self.by_shape.setdefault(key, {}).setdefault(mask, []).append(
                (rank, rule, body)
            )
            for head in literals:
                if head[0] == 0:
                    groups = self.by_head.setdefault(head[1], {})
                    groups.setdefault(mask, []).append((rank, rule, body, head))

    def _build_native(self):
        if not self._rules_by_rank:
            return False
        from ...api import DDAR

        shape_cache = {}
        fact_cache = {}
        shape_to_id = {}
        is_premise_shape = []
        pred_to_id = {}
        rule_specs = []
        var_names_by_rank = []

        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            for rank, rule in enumerate(self._rules_by_rank):
                var_names = []
                var_to_id = {}
                body_lits = []
                head_lits = []
                conclusions = []
                body_by_sid = defaultdict(set)
                point_count = 0

                for field, items in (
                    (1, rule.premises),
                    (2, rule.guards),
                    (0, rule.conclusions),
                ):
                    for fact in items:
                        fkey = (field, fact)
                        cached = fact_cache.get(fkey)
                        if cached is None:
                            kind, *args_list = fact.split()
                            arity = len(args_list)
                            if arity > 8:
                                return False
                            args = tuple(args_list)
                            seen = {}
                            pattern = tuple(
                                seen.setdefault(arg, len(seen)) for arg in args
                            )
                            shape_key = (kind, field, pattern)
                            shape = shape_cache.get(shape_key)
                            if shape is None:
                                shape = (kind, shape_pattern(kind, field, pattern))
                                shape_cache[shape_key] = shape
                            sid = shape_to_id.get((field, shape))
                            if sid is None:
                                sid = len(shape_to_id)
                                if sid >= 512:
                                    return False
                                shape_to_id[(field, shape)] = sid
                                is_premise_shape.append(1 if field == 1 else 0)
                            if field == 0:
                                pid = pred_to_id.get(kind)
                                if pid is None:
                                    pid = len(pred_to_id)
                                    if pid >= 256:
                                        return False
                                    pred_to_id[kind] = pid
                                conc_meta = (pid, _pred_sym_code(kind, arity))
                                lit_id = None
                            else:
                                conc_meta = None
                                lit_id = _literal_identity(field, shape, fact)
                            cached = (args, sid, shape, conc_meta, lit_id)
                            if len(fact_cache) < 250000:
                                fact_cache[fkey] = cached
                        else:
                            args, sid, shape, conc_meta, lit_id = cached

                        arg_ids = []
                        for arg in args:
                            vid = var_to_id.get(arg)
                            if vid is None:
                                vid = len(var_names)
                                if vid >= 64:
                                    return False
                                var_to_id[arg] = vid
                                var_names.append(arg)
                            arg_ids.append(vid)
                        if field == 1:
                            point_count = len(var_names)
                        if field == 0:
                            head_lits.append((sid, arg_ids))
                            pid, sym_code = conc_meta
                            conclusions.append((pid, sym_code, arg_ids))
                        else:
                            body_lits.append((sid, arg_ids))
                            body_by_sid[sid].add(lit_id)

                body_counts = [
                    (sid, min(255, len(lits)))
                    for sid, lits in body_by_sid.items()
                    if len(lits) > 1
                ]

                var_names_by_rank.append(tuple(var_names))
                rule_specs.append(
                    (
                        rank,
                        point_count,
                        len(var_names),
                        body_counts,
                        body_lits,
                        head_lits,
                        conclusions,
                    )
                )

            native = DDAR.ShortRuleIndex(len(shape_to_id), is_premise_shape)
            for spec in rule_specs:
                native.add_rule(*spec)
            del rule_specs
            native.finalize()
        finally:
            if gc_enabled:
                gc.enable()
        self._native_index = native
        self._shape_to_id = shape_to_id
        self._pred_to_id = pred_to_id
        self._var_names_by_rank = tuple(var_names_by_rank)
        return True

    def _build_native_options(self, supported, *, extra_head=None, known_facts=()):
        from ...api import DDAR

        literals = [*supported, extra_head] if extra_head is not None else supported
        pts = sorted(
            {arg for _, _, fact in literals for arg in parse_predicate(fact)[1]}
            | {arg for fact in known_facts for arg in parse_predicate(fact)[1]}
        )
        if len(pts) > 64:
            return None
        pt_to_id = {pt: i for i, pt in enumerate(pts)}
        opts = DDAR.ShortTargetOptions(len(self._shape_to_id), len(pts))
        grouped = defaultdict(set)
        arities = {}
        for field, shape, fact in literals:
            sid = self._shape_to_id.get((field, shape))
            if sid is None:
                continue
            variants = fact_variants(fact, field)
            arities[sid] = (
                len(variants[0]) if variants else len(parse_predicate(fact)[1])
            )
            bucket = grouped[sid]
            for variant in variants:
                bucket.add(tuple(pt_to_id[p] for p in variant))
        counts = _distinct_shape_counts(supported)
        sid_counts = {
            self._shape_to_id[key]: cnt
            for key, cnt in counts.items()
            if key in self._shape_to_id
        }
        for sid, variant_set in grouped.items():
            opts.set_shape_variants(
                sid,
                arities[sid],
                [list(v) for v in variant_set],
                min(255, sid_counts.get(sid, 0)),
            )
        if known_facts:
            known_keys = []
            for fact in known_facts:
                kind, args = parse_predicate(fact)
                pid = self._pred_to_id.get(kind)
                if pid is not None and len(args) <= 8:
                    known_keys.append(
                        DDAR.pack_short_fact_key(
                            pid,
                            _pred_sym_code(kind, len(args)),
                            [pt_to_id[a] for a in args],
                        )
                    )
            opts.set_known_keys(known_keys)
        return opts, pt_to_id, pts

    def _supported_mask(self, options):
        mask = 0
        for key in options:
            mask |= self.shape_bits.get(key, 0)
        return mask

    @staticmethod
    def _instantiate(fact, mapping):
        kind, args = parse_predicate(fact)
        return " ".join((kind, *(mapping[arg] for arg in args)))

    def _finish(
        self,
        target,
        live,
        supported,
        sources,
        trace,
        limit,
        *,
        direct=False,
        native_ctx=None,
    ):
        if not trace and not direct:
            return None
        [head] = extract_literals(target._replace(premises=(), guards=()))
        if self._native_index is not None and "_instantiate" not in self.__dict__:
            head_sid = self._shape_to_id.get((0, head[1]))
            if head_sid is None:
                return None
            if native_ctx is not None:
                opts, pt_to_id, pts = native_ctx
                head_args = parse_predicate(head[2])[1]
                if all(p in pt_to_id for p in head_args):
                    variant_rows = [
                        [pt_to_id[p] for p in variant]
                        for variant in fact_variants(head[2], 0)
                    ]
                    arity = len(variant_rows[0]) if variant_rows else len(head_args)
                    opts.set_shape_variants(head_sid, arity, variant_rows, 0)
                else:
                    native_ctx = None
            if native_ctx is None:
                built = self._build_native_options(supported, extra_head=head)
                if built is None:
                    self._ensure_python_index()
                    return self._finish_py(
                        target, live, supported, sources, trace, limit, direct=direct
                    )
                opts, _, pts = built
            target_rank = self._rank_by_name.get(target.name, 0xFFFFFFFF)
            excluded = self._excluded_ranks(live)
            start_pos = 0
            remaining = limit if limit is not None else 10**9
            while remaining > 0:
                matches, next_pos, tested = self._native_index.find_head_matches(
                    opts,
                    head_sid,
                    target_rank,
                    excluded,
                    start_pos,
                    remaining,
                    self.match_budget,
                    8,
                )
                for rank, var_to_pt in matches:
                    rule = self._rules_by_rank[rank]
                    var_names = self._var_names_by_rank[rank]
                    mapping = {
                        var_names[i]: pts[pt_idx]
                        for i, pt_idx in enumerate(var_to_pt)
                        if pt_idx < len(pts)
                    }
                    dependencies = [
                        self._instantiate(premise, mapping).split()
                        for premise in rule.premises
                    ]
                    step = (target.conclusions[0].split(), dependencies, rule.name)
                    proof = check_derivation(
                        target,
                        {**sources, rule.name: rule},
                        [*trace, step],
                        allow_linear_ar=True,
                        match_budget=self.match_budget,
                    )
                    if proof is not None:
                        return proof
                if tested >= remaining or next_pos == start_pos or not matches:
                    break
                remaining -= tested
                start_pos = next_pos
            return None
        return self._finish_py(
            target, live, supported, sources, trace, limit, direct=direct
        )

    def _finish_py(
        self,
        target,
        live,
        supported,
        sources,
        trace,
        limit,
        *,
        direct=False,
    ):
        self._ensure_python_index()
        [head] = extract_literals(target._replace(premises=(), guards=()))
        options = build_match_options([*supported, head])
        counts = _distinct_shape_counts(supported)
        tested = 0
        point_count = len(
            {point for fact in target.premises for point in parse_predicate(fact)[1]}
        )
        present = self._supported_mask(options)
        groups = self.by_head.get(head[1], {})
        compatible = (
            group
            for required, group in groups.items()
            if required & present == required
        )
        for _, rule, body, conclusion in merge(*compatible, key=lambda entry: entry[0]):
            if rule.name == target.name or live.get(rule.name) != rule:
                continue
            if self.point_counts[rule.name] > point_count:
                continue
            if any(counts[key] < n for key, n in self.body_counts[rule.name]):
                continue
            literals = (conclusion, *body)
            # Share the target point domains across candidates and reserve the
            # proof budget for candidates that can meet these necessary constraints.
            domains = options.binding_domains(literals)
            if domains is None:
                continue
            mapping = {}
            tested += 1
            if find_match(
                literals,
                options,
                remaining=self.match_budget,
                charge_skipped=False,
                witness=mapping,
                known_domains=domains,
            ):
                dependencies = [
                    self._instantiate(premise, mapping).split()
                    for premise in rule.premises
                ]
                step = (target.conclusions[0].split(), dependencies, rule.name)
                proof = check_derivation(
                    target,
                    {**sources, rule.name: rule},
                    [*trace, step],
                    allow_linear_ar=True,
                    match_budget=self.match_budget,
                )
                if proof is not None:
                    return proof
            if limit is not None and tested >= limit:
                break
        return None

    def shorten_premise(
        self, rule, live, *, premise_attempts=6, candidate_limit=128, fact_limit=12
    ):
        """Prove one omitted premise by instantiating another bank rule."""
        if not is_point_rule(rule):
            return None
        priorities = {"eqratio": 0, "eqangle": 1}
        ordered = sorted(
            dict.fromkeys(rule.premises),
            key=lambda fact: priorities.get(parse_predicate(fact)[0], 2),
        )
        for premise in ordered[:premise_attempts]:
            shorter = rule._replace(
                premises=tuple(fact for fact in rule.premises if fact != premise)
            )
            obligation = shortening_obligation(rule, shorter)
            if obligation is None or len(obligation.conclusions) != 1:
                continue
            proof = self.find_direct(obligation, live, candidate_limit=candidate_limit)
            if proof is None and (self.rounds is None or self.rounds > 1):
                proof = self.find(
                    obligation,
                    live,
                    candidate_limit=candidate_limit,
                    fact_limit=fact_limit,
                )
            if proof is not None:
                return RuleEdit(rule, shorter, proof)
        return None

    def find_direct(self, target, live, *, candidate_limit=128):
        """Find a source that proves a conclusion from the target's own premises."""
        if len(target.conclusions) != 1 or not is_point_rule(target):
            return None
        supported = extract_literals(
            with_native_distance_guards(target._replace(conclusions=()))
        )
        return self._finish(
            target, live, supported, {}, [], candidate_limit, direct=True
        )

    def find(self, target, live, *, candidate_limit=128, fact_limit=12):
        if len(target.conclusions) != 1 or not is_point_rule(target):
            return None
        proof = self._find(
            target,
            live,
            candidate_limit,
            fact_limit,
            seed=False,
        )
        if proof is not None:
            return proof
        goal = target.conclusions[0]
        if parse_predicate(goal)[0] in LINEAR_CONCLUSIONS:
            step = (
                goal.split(),
                [fact.split() for fact in target.premises],
                "AR Simplified",
            )
            proof = check_derivation(target, {}, (step,), allow_linear_ar=True)
            if proof is not None:
                return proof
        return self._find(
            target,
            live,
            candidate_limit,
            fact_limit,
            seed=True,
        )

    def find_all_heads(self, target, live, **limits):
        """Return a single certificate for every conclusion of a rule."""
        if not is_point_rule(target) or not target.conclusions:
            return None
        steps = []
        sources = {}
        proven = set(map(canonical, (*target.premises, *target.guards)))
        derived = []

        for head in dict.fromkeys(target.conclusions):
            if canonical(head) in proven:
                continue
            obligation = target._replace(conclusions=(head,))
            proof = None
            if derived:
                seeded = obligation._replace(premises=(*target.premises, *derived))
                proof = self.find(seeded, live, **limits)
            if proof is None:
                proof = self.find(obligation, live, **limits)
            if proof is None:
                return None
            steps.extend(proof.steps)
            sources.update((name, live[name]) for name in proof.sources)
            for tokens, _, _ in proof.steps:
                fact = " ".join(tokens)
                key = canonical(fact)
                if key not in proven:
                    proven.add(key)
                    derived.append(fact)
        return check_derivation(
            target,
            sources,
            steps,
            allow_linear_ar=True,
            match_budget=self.match_budget,
        )

    def _find(self, target, live, candidate_limit, fact_limit, *, seed):
        known = {canonical(fact): fact for fact in target.premises}
        point_count = len(
            {point for fact in target.premises for point in parse_predicate(fact)[1]}
        )
        supported = extract_literals(
            with_native_distance_guards(target._replace(conclusions=()))
        )
        sources = {}
        trace = []
        goal = target.conclusions[0]
        goal_points = set(parse_predicate(goal)[1])
        extras = sorted(
            entailed_premises(target.premises, target.guards) if seed else (),
            key=lambda fact: -len(goal_points.intersection(parse_predicate(fact)[1])),
        )
        for fact in extras if fact_limit is None else extras[:fact_limit]:
            if not check_linear_conclusion(target._replace(conclusions=(fact,))):
                continue
            known[canonical(fact)] = fact
            supported.extend(extract_literals(Rule("", (fact,), (), ())))
            trace.append(
                (fact.split(), [p.split() for p in target.premises], "AR Simplified")
            )
            if canonical(fact) == canonical(goal):
                return check_derivation(
                    target,
                    sources,
                    trace,
                    allow_linear_ar=True,
                    match_budget=self.match_budget,
                )
            if fact_limit is not None and len(trace) >= max(1, fact_limit // 2):
                break
        if seed and not trace:
            return None
        if self._native_index is not None and "_instantiate" not in self.__dict__:
            native_result = self._find_native(
                target,
                live,
                candidate_limit,
                fact_limit,
                known,
                supported,
                sources,
                trace,
            )
            if native_result is not _NATIVE_FALLBACK:
                return native_result
        self._ensure_python_index()
        # A new fact can unlock premise shapes absent from the previous lookup.
        options = build_match_options(supported)
        changed_at = {}
        failed_at = {}
        revision = 0
        for _ in count() if self.rounds is None else range(self.rounds):
            previous_count = len(trace)
            counts = _distinct_shape_counts(supported)
            selected = []
            options_changed = False
            present = self._supported_mask(options)
            queues = deque()
            for field, shape in options:
                groups = self.by_shape.get((-field, shape), {})
                compatible = [
                    group
                    for required, group in groups.items()
                    if required & present == required
                ]
                if compatible:
                    queues.append(merge(*compatible))
            # Share the round budget across shapes after removing candidates
            # whose distinct premise counts cannot be met by the current facts.
            while queues and (
                candidate_limit is None or len(selected) < candidate_limit
            ):
                queue = queues.popleft()
                for _, rule, body in queue:
                    if rule.name == target.name or live.get(rule.name) != rule:
                        continue
                    if self.point_counts[rule.name] > point_count:
                        continue
                    if any(counts[key] < n for key, n in self.body_counts[rule.name]):
                        continue
                    domains = options.binding_domains(body)
                    if domains is None:
                        continue
                    selected.append((rule, body, domains))
                    queues.append(queue)
                    break
            for rule, body, domains in selected:
                failed_revision = failed_at.get(rule.name)
                if failed_revision is not None and all(
                    changed_at.get((field, shape), 0) <= failed_revision
                    for field, shape, _ in body
                ):
                    continue
                mapping = {}

                def adds_fact(binding, conclusions=rule.conclusions):
                    return any(
                        canonical(self._instantiate(conclusion, binding)) not in known
                        for conclusion in conclusions
                    )

                if not find_match(
                    body,
                    options,
                    remaining=self.match_budget,
                    charge_skipped=False,
                    witness=mapping,
                    accept=adds_fact,
                    known_domains=None if options_changed else domains,
                ):
                    # More known facts can only make adds_fact more selective.
                    # Retry a failure once one of its premise domains changes.
                    failed_at[rule.name] = revision
                else:
                    dependencies = [
                        self._instantiate(premise, mapping).split()
                        for premise in rule.premises
                    ]
                    for conclusion in rule.conclusions:
                        fact = self._instantiate(conclusion, mapping)
                        key = canonical(fact)
                        if key in known:
                            continue
                        known[key] = fact
                        [literal] = extract_literals(Rule("", (fact,), (), ()))
                        supported.append(literal)
                        if options.add_literal(literal):
                            options_changed = True
                            revision += 1
                            changed_at[literal[:2]] = revision
                        sources[rule.name] = rule
                        trace.append((fact.split(), dependencies, rule.name))
                        obligation = target._replace(premises=tuple(known.values()))
                        final_step = [
                            (
                                target.conclusions[0].split(),
                                [fact.split() for fact in known.values()],
                                "AR Simplified",
                            )
                        ]
                        if key == canonical(
                            target.conclusions[0]
                        ) or check_linear_conclusion(obligation):
                            proof = check_derivation(
                                target,
                                sources,
                                [*trace, *final_step],
                                allow_linear_ar=True,
                                match_budget=self.match_budget,
                            )
                            if proof is not None:
                                return proof
                        if fact_limit is not None and len(trace) >= fact_limit:
                            return self._finish(
                                target,
                                live,
                                supported,
                                sources,
                                trace,
                                candidate_limit,
                            )
            proof = self._finish(
                target,
                live,
                supported,
                sources,
                trace,
                candidate_limit,
            )
            if proof is not None or len(trace) == previous_count:
                return proof
        return None

    def _find_native(
        self,
        target,
        live,
        candidate_limit,
        fact_limit,
        known,
        supported,
        sources,
        trace,
    ):
        from ...api import DDAR

        built = self._build_native_options(supported, known_facts=known.values())
        if built is None:
            return _NATIVE_FALLBACK
        opts, pt_to_id, pts = built
        target_rank = self._rank_by_name.get(target.name, 0xFFFFFFFF)
        excluded = self._excluded_ranks(live)
        distinct_seen = {
            _literal_identity(field, shape, fact) for field, shape, fact in supported
        }
        shape_counts = Counter(key for key, _ in distinct_seen)
        changed_at = {}
        failed_at = {}
        revision = 0
        limit_val = candidate_limit if candidate_limit is not None else 10**9

        for _ in count() if self.rounds is None else range(self.rounds):
            previous_count = len(trace)
            candidates = self._native_index.select_body_candidates(
                opts, target_rank, excluded, limit_val
            )
            start_idx = 0
            options_changed = False
            while start_idx < len(candidates):
                matched_rank, next_idx, var_to_pt, newly_failed = (
                    self._native_index.run_body_candidates(
                        opts,
                        candidates,
                        start_idx,
                        options_changed,
                        failed_at,
                        changed_at,
                        self.match_budget,
                    )
                )
                for failed_idx in newly_failed:
                    failed_at[failed_idx] = revision
                start_idx = next_idx
                if matched_rank < 0:
                    break
                rule = self._rules_by_rank[matched_rank]
                var_names = self._var_names_by_rank[matched_rank]
                mapping = {
                    var_names[i]: pts[pt_idx]
                    for i, pt_idx in enumerate(var_to_pt)
                    if pt_idx < len(pts)
                }
                dependencies = [
                    self._instantiate(premise, mapping).split()
                    for premise in rule.premises
                ]
                for conclusion in rule.conclusions:
                    fact = self._instantiate(conclusion, mapping)
                    key = canonical(fact)
                    if key in known:
                        continue
                    known[key] = fact
                    kind, args = parse_predicate(fact)
                    pid = self._pred_to_id.get(kind)
                    if pid is not None and len(args) <= 8:
                        opts.add_known_key(
                            DDAR.pack_short_fact_key(
                                pid,
                                _pred_sym_code(kind, len(args)),
                                [pt_to_id[a] for a in args],
                            )
                        )
                    [literal] = extract_literals(Rule("", (fact,), (), ()))
                    supported.append(literal)
                    ident = _literal_identity(1, literal[1], fact)
                    if ident not in distinct_seen:
                        distinct_seen.add(ident)
                        shape_counts[ident[0]] += 1
                    sid = self._shape_to_id.get((1, literal[1]))
                    if sid is not None:
                        variants = [
                            [pt_to_id[p] for p in variant]
                            for variant in fact_variants(fact, 1)
                        ]
                        arity = len(variants[0]) if variants else len(args)
                        if opts.add_shape_variants(
                            sid,
                            arity,
                            variants,
                            min(255, shape_counts[(1, literal[1])]),
                        ):
                            options_changed = True
                            revision += 1
                            changed_at[sid] = revision
                    sources[rule.name] = rule
                    trace.append((fact.split(), dependencies, rule.name))
                    obligation = target._replace(premises=tuple(known.values()))
                    final_step = [
                        (
                            target.conclusions[0].split(),
                            [fact.split() for fact in known.values()],
                            "AR Simplified",
                        )
                    ]
                    if key == canonical(
                        target.conclusions[0]
                    ) or check_linear_conclusion(obligation):
                        proof = check_derivation(
                            target,
                            sources,
                            [*trace, *final_step],
                            allow_linear_ar=True,
                            match_budget=self.match_budget,
                        )
                        if proof is not None:
                            return proof
                    if fact_limit is not None and len(trace) >= fact_limit:
                        return self._finish(
                            target,
                            live,
                            supported,
                            sources,
                            trace,
                            candidate_limit,
                            native_ctx=(opts, pt_to_id, pts),
                        )
            proof = self._finish(
                target,
                live,
                supported,
                sources,
                trace,
                candidate_limit,
                native_ctx=(opts, pt_to_id, pts),
            )
            if proof is not None or len(trace) == previous_count:
                return proof
        return None


_short_index = None
_short_all_heads = False
_short_snapshot = None
_short_premise_attempts = 0
_short_limits = {}
_short_target_seconds = None
_short_verify_in_worker = False
_short_match_budget = 2048


def _init_short_search(
    index,
    snapshot,
    premise_attempts,
    limits,
    target_seconds,
    all_heads,
    verify_in_worker=False,
    match_budget=2048,
):
    global \
        _short_index, \
        _short_all_heads, \
        _short_snapshot, \
        _short_premise_attempts, \
        _short_limits, \
        _short_target_seconds, \
        _short_verify_in_worker, \
        _short_match_budget
    _short_index = index
    _short_all_heads = all_heads
    _short_snapshot = snapshot
    _short_premise_attempts = premise_attempts
    _short_limits = limits
    _short_target_seconds = target_seconds
    _short_verify_in_worker = verify_in_worker
    _short_match_budget = match_budget


class _ShortSearchExpired(Exception):
    pass


def _expire_short_search(*_):
    raise _ShortSearchExpired


def search_before_deadline(search, seconds):
    if seconds is None:
        return search(), False
    previous = signal.signal(signal.SIGALRM, _expire_short_search)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        return search(), False
    except _ShortSearchExpired:
        return None, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _short_search(rule):
    if _short_premise_attempts:
        search = partial(
            _short_index.shorten_premise,
            rule,
            _short_snapshot,
            premise_attempts=_short_premise_attempts,
            **_short_limits,
        )
    else:
        find = _short_index.find_all_heads if _short_all_heads else _short_index.find
        search = partial(find, rule, _short_snapshot, **_short_limits)

    def run_search():
        proof = search()
        if proof is None or not _short_verify_in_worker:
            return proof
        if (
            rule.name in proof.sources
            or not set(proof.sources) <= _short_snapshot.keys()
        ):
            return None
        return check_derivation(
            rule,
            {name: _short_snapshot[name] for name in proof.sources},
            proof.steps,
            allow_linear_ar=True,
            match_budget=_short_match_budget,
        )

    return search_before_deadline(run_search, _short_target_seconds)


def _commit_worker_verified(bank, snapshot, rule, proof, *, split_heads, match_budget):
    if rule.name in proof.sources or not set(proof.sources) <= bank.keys():
        return None
    all_snapshot = all(bank[name] == snapshot[name] for name in proof.sources)
    if split_heads:
        original = bank.get(rule.name)
        if (
            original is None
            or len(rule.conclusions) != 1
            or rule.conclusions[0] not in original.conclusions
            or rule != original._replace(conclusions=rule.conclusions)
        ):
            return None
        if not all_snapshot:
            return _remove_proven_head(bank, rule, proof, match_budget=match_budget)
        remaining = tuple(
            head for head in original.conclusions if head not in rule.conclusions
        )
        replacement = original._replace(conclusions=remaining) if remaining else None
        if replacement is None:
            del bank[rule.name]
        else:
            bank[rule.name] = replacement
        return original, replacement, proof
    if bank.get(rule.name) != rule:
        return None
    if not all_snapshot:
        return apply_derivation_edit(
            bank,
            RuleEdit(rule, None, proof),
            allow_linear_ar=True,
            match_budget=match_budget,
        )
    del bank[rule.name]
    return RuleEdit(rule, None, proof)


def _remove_proven_head(bank, target, proof, *, match_budget=2048):
    original = bank.get(target.name)
    if (
        original is None
        or len(target.conclusions) != 1
        or target.conclusions[0] not in original.conclusions
    ):
        return None
    if target != original._replace(conclusions=target.conclusions):
        return None
    if target.name in proof.sources or not set(proof.sources) <= bank.keys():
        return None
    sources = {name: bank[name] for name in proof.sources}
    verified = check_derivation(
        target, sources, proof.steps, allow_linear_ar=True, match_budget=match_budget
    )
    if verified is None:
        return None
    remaining = tuple(
        head for head in original.conclusions if head not in target.conclusions
    )
    replacement = original._replace(conclusions=remaining) if remaining else None
    if replacement is None:
        del bank[target.name]
    else:
        bank[target.name] = replacement
    return original, replacement, verified


def _dependency_order(candidates):
    """Commit a target before removing any source used in its proof."""
    proofs = {
        rule.name: (rule, proof) for rule, proof in candidates if proof is not None
    }
    dependencies = {
        name: tuple(source for source in proof.sources if source in proofs)
        for name, (_, proof) in proofs.items()
    }
    incoming = Counter(
        source for sources in dependencies.values() for source in sources
    )
    ready = deque(name for name in proofs if not incoming[name])
    while ready:
        name = ready.popleft()
        yield proofs.pop(name)
        for source in dependencies[name]:
            incoming[source] -= 1
            if not incoming[source]:
                ready.append(source)
    # The live verifier rejects any unresolved cyclic deletion.
    yield from proofs.values()


def _search_journal(path, previous, settings, targets, search):
    """Record the completed prefix before applying any dependency-ordered edit."""
    with closing(sqlite3.connect(path)) as journal:
        if previous is not None:
            uri = previous.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as saved:
                saved.backup(journal)
            stored = journal.execute("SELECT settings FROM search_config").fetchone()
            if stored is None or json.loads(stored[0]) != settings:
                raise ValueError("Leave-one search checkpoint input or settings differ")
        else:
            with journal:
                journal.execute("CREATE TABLE search_config (settings TEXT NOT NULL)")
                journal.execute(
                    "INSERT INTO search_config VALUES (?)", (json.dumps(settings),)
                )
                journal.execute(
                    "CREATE TABLE outcomes (ordinal INTEGER PRIMARY KEY, proof TEXT, timed_out INTEGER NOT NULL)"
                )

        checked = 0
        for ordinal, payload, timed_out in journal.execute(
            "SELECT ordinal, proof, timed_out FROM outcomes ORDER BY ordinal"
        ):
            if ordinal != checked or ordinal >= len(targets):
                raise ValueError(
                    "Leave-one search checkpoint has an invalid target order"
                )
            checked += 1
            proof = None
            if payload is not None:
                sources, steps = json.loads(payload)
                proof = DerivationCertificate(tuple(sources), tuple(map(tuple, steps)))
            yield proof, bool(timed_out)

        try:
            for ordinal, (proof, timed_out) in enumerate(
                search(targets[checked:]), checked
            ):
                journal.execute(
                    "INSERT INTO outcomes VALUES (?, ?, ?)",
                    (
                        ordinal,
                        json.dumps(proof) if proof is not None else None,
                        timed_out,
                    ),
                )
                if (ordinal + 1) % 128 == 0:
                    journal.commit()
                yield proof, timed_out
        finally:
            journal.commit()


def _search_short_targets(
    pending,
    *,
    index,
    snapshot,
    shorten_premises,
    limits,
    target_seconds,
    whole_multi,
    workers,
    verify_in_worker=False,
    match_budget=2048,
):
    if not pending:
        return
    _init_short_search(
        index,
        snapshot,
        shorten_premises,
        limits,
        target_seconds,
        whole_multi,
        verify_in_worker=verify_in_worker,
        match_budget=match_budget,
    )
    chunksize = 4 if target_seconds else 64
    window = workers * chunksize * 16
    # Avoid retaining the whole input in Executor.map. Re-fork
    # periodically to release memory accumulated by workers.
    lifetime = max(window, 32768)
    try:
        yield from iter_bounded_fork_map(
            _short_search,
            pending,
            workers,
            chunksize=chunksize,
            window=window,
            lifetime=lifetime,
        )
    finally:
        _init_short_search(None, None, 0, {}, None, False)


def _is_target_live(bank, rule, *, split_heads):
    current = bank.get(rule.name)
    if not split_heads or current is None:
        return current == rule
    return rule.conclusions[0] in current.conclusions and rule == current._replace(
        conclusions=rule.conclusions
    )


def _record_accepted_edit(
    audit, counts, index, number, rule, accepted, *, recovered=False
):
    original, replacement, certificate = accepted
    index.mark_stale(original.name)
    counts["accepted"] += 1
    if recovered:
        counts["recovered"] += 1
    counts["rules_removed"] += replacement is None
    audit.write(
        json.dumps(
            {
                "pass": number,
                "original": original.pipe(),
                "target": rule.pipe(),
                "certificate": certificate._asdict(),
                "replacement": None if replacement is None else replacement.pipe(),
            }
        )
        + "\n"
    )


def _record_stale(
    counts, stale_certificates, rule, original_proof, *, shorten_premises
):
    counts["stale_certificate"] += 1
    if not shorten_premises:
        stale_certificates.append(
            {
                "target": rule.pipe(),
                "certificate": original_proof._asdict(),
            }
        )


def _commit_proof(
    bank,
    snapshot,
    rule,
    proof,
    *,
    shorten_premises,
    verify_in_worker,
    split_heads,
    match_budget,
):
    if shorten_premises:
        return apply_derivation_edit(
            bank, proof, allow_linear_ar=True, match_budget=match_budget
        )
    if verify_in_worker:
        return _commit_worker_verified(
            bank,
            snapshot,
            rule,
            proof,
            split_heads=split_heads,
            match_budget=match_budget,
        )
    if split_heads:
        return _remove_proven_head(bank, rule, proof, match_budget=match_budget)
    return apply_derivation_edit(
        bank,
        RuleEdit(rule, None, proof),
        allow_linear_ar=True,
        match_budget=match_budget,
    )


def _run_retry_wave(
    retry_queue,
    *,
    bank,
    index,
    audit,
    counts,
    stale_certificates,
    number,
    workers,
    split_heads,
    whole_multi,
    ordered_commit,
    verify_in_worker,
    limits,
    match_budget,
    target_seconds,
):
    def retry_sequential(items):
        find = index.find_all_heads if whole_multi else index.find
        for rule, original_proof in items:
            if not _is_target_live(bank, rule, split_heads=split_heads):
                _record_stale(
                    counts,
                    stale_certificates,
                    rule,
                    original_proof,
                    shorten_premises=False,
                )
                continue
            counts["retried"] += 1
            proof, expired = search_before_deadline(
                partial(find, rule, bank, **limits),
                target_seconds,
            )
            if expired:
                counts["retry_timed_out"] += 1
            accepted = None
            if proof is not None:
                accepted = _commit_proof(
                    bank,
                    bank,
                    rule,
                    proof,
                    shorten_premises=False,
                    verify_in_worker=False,
                    split_heads=split_heads,
                    match_budget=match_budget,
                )
            if accepted is None:
                _record_stale(
                    counts,
                    stale_certificates,
                    rule,
                    original_proof,
                    shorten_premises=False,
                )
                continue
            _record_accepted_edit(
                audit, counts, index, number, rule, accepted, recovered=True
            )

    if len(retry_queue) <= 8:
        retry_sequential(retry_queue)
        return

    live_retries = []
    for rule, original_proof in retry_queue:
        if _is_target_live(bank, rule, split_heads=split_heads):
            live_retries.append((rule, original_proof))
        else:
            _record_stale(
                counts, stale_certificates, rule, original_proof, shorten_premises=False
            )
    if not live_retries:
        return
    counts["retried"] += len(live_retries)
    retry_snapshot = dict(bank)
    index.track_live(retry_snapshot)
    search_results = list(
        _search_short_targets(
            [rule for rule, _ in live_retries],
            index=index,
            snapshot=retry_snapshot,
            shorten_premises=0,
            limits=limits,
            target_seconds=target_seconds,
            whole_multi=whole_multi,
            workers=workers,
            verify_in_worker=verify_in_worker,
            match_budget=match_budget,
        )
    )
    index.track_live(bank)
    retry_timed_out = sum(1 for _, expired in search_results if expired)
    if retry_timed_out:
        counts["retry_timed_out"] += retry_timed_out
    paired = list(zip(live_retries, search_results, strict=True))
    if ordered_commit:
        orig_by_name = {rule.name: (rule, orig) for rule, orig in live_retries}
        found = [
            (rule, retry_proof)
            for (rule, _), (retry_proof, _) in paired
            if retry_proof is not None
        ]
        committed = set()
        for rule, retry_proof in _dependency_order(found):
            accepted = _commit_proof(
                bank,
                retry_snapshot,
                rule,
                retry_proof,
                shorten_premises=False,
                verify_in_worker=verify_in_worker,
                split_heads=split_heads,
                match_budget=match_budget,
            )
            if accepted is not None:
                committed.add(rule.name)
                _record_accepted_edit(
                    audit, counts, index, number, rule, accepted, recovered=True
                )
        for name, (rule, original_proof) in orig_by_name.items():
            if name not in committed:
                _record_stale(
                    counts,
                    stale_certificates,
                    rule,
                    original_proof,
                    shorten_premises=False,
                )
        return

    for (rule, original_proof), (retry_proof, _) in paired:
        accepted = None
        if retry_proof is not None:
            accepted = _commit_proof(
                bank,
                retry_snapshot,
                rule,
                retry_proof,
                shorten_premises=False,
                verify_in_worker=verify_in_worker,
                split_heads=split_heads,
                match_budget=match_budget,
            )
        if accepted is None:
            _record_stale(
                counts, stale_certificates, rule, original_proof, shorten_premises=False
            )
            continue
        _record_accepted_edit(
            audit, counts, index, number, rule, accepted, recovered=True
        )


def _run_short_pass(
    *,
    number,
    bank,
    output,
    workers,
    budget,
    max_premises,
    split_heads,
    whole_multi,
    shorten_premises,
    rounds,
    retry_stale,
    dependency_order,
    limits,
    match_budget,
    target_seconds,
    reuse_search,
    target_offset,
    target_predicates,
    target_premise_range,
    single_head_only,
    selector,
    journal_search,
    journals,
    audit,
):
    started = monotonic()
    snapshot = dict(bank)
    index = ShortDerivationIndex(
        snapshot.values(),
        max_premises=max_premises,
        rounds=rounds,
        match_budget=match_budget,
    )
    index.set_clean_live(snapshot)
    if split_heads:
        eligible = (
            rule._replace(conclusions=(head,))
            for rule in snapshot.values()
            if len(rule.conclusions) > 1
            for head in dict.fromkeys(rule.conclusions)
        )
    elif whole_multi:
        eligible = (r for r in snapshot.values() if len(r.conclusions) > 1)
    else:
        eligible = iter(snapshot.values())
    if single_head_only:
        eligible = (rule for rule in eligible if len(rule.conclusions) == 1)
    if target_predicates:
        eligible = (
            rule
            for rule in eligible
            if any(
                parse_predicate(head)[0] in target_predicates
                for head in rule.conclusions
            )
        )
    if target_premise_range is not None:
        lower, upper = target_premise_range
        eligible = (rule for rule in eligible if lower <= len(rule.premises) <= upper)
    stop = None if budget is None else target_offset + budget
    targets = list(islice(eligible, target_offset, stop))
    counts = Counter()
    ordered_commit = dependency_order and not split_heads
    verify_in_worker = not shorten_premises and reuse_search is None
    proofs_found = 0
    stale_certificates = []
    retry_queue = []

    def completed():
        nonlocal proofs_found
        search_started = None
        reused = 0

        def search(pending):
            nonlocal search_started, reused
            search_started = monotonic()
            reused = len(targets) - len(pending)
            yield from _search_short_targets(
                pending,
                index=index,
                snapshot=snapshot,
                shorten_premises=shorten_premises,
                limits=limits,
                target_seconds=target_seconds,
                whole_multi=whole_multi,
                workers=workers,
                verify_in_worker=verify_in_worker,
                match_budget=match_budget,
            )

        if journal_search:
            checkpoint = output / f"search-pass-{number}.sqlite3"
            journals.append(checkpoint)
            fingerprint = sha256()
            for rule in snapshot.values():
                fingerprint.update((rule.pipe() + "\n").encode())
            settings = {
                "bank_sha256": fingerprint.hexdigest(),
                "targets": len(targets),
                "max_premises": max_premises,
                "rounds": rounds,
                "whole_multi": whole_multi,
                "match_budget": match_budget,
                "target_seconds": target_seconds,
                **limits,
                **selector,
            }
            if target_offset:
                settings["target_offset"] = target_offset
            results = _search_journal(
                checkpoint,
                reuse_search if number == 1 else None,
                settings,
                targets,
                search,
            )
        else:
            results = search(targets)
        for checked, (rule, (proof, expired)) in enumerate(
            zip(targets, results, strict=True), 1
        ):
            if expired:
                counts["timed_out"] += 1
            proofs_found += proof is not None
            if target_seconds and search_started is not None and checked % 2048 == 0:
                seconds = monotonic() - search_started
                rate = (checked - reused) / seconds
                print(
                    json.dumps(
                        {
                            "pass": number,
                            "checked": checked,
                            "total": len(targets),
                            "seconds": seconds,
                            "reused": reused,
                            "per_second": rate,
                            "estimated_remaining": (len(targets) - checked) / rate,
                            "timed_out": counts["timed_out"],
                        }
                    ),
                    flush=True,
                )
            yield rule, proof

    candidates = completed()
    # Dependency ordering is keyed by rule name. Split targets
    # share that name, so commit each head in snapshot order.
    if ordered_commit:
        candidates = _dependency_order(candidates)
    index.track_live(bank)
    verified = 0
    commit_started = None
    for rule, proof in candidates:
        if proof is None:
            continue
        if ordered_commit and verified % 2048 == 0:
            if commit_started is None:
                commit_started = monotonic()
            seconds = monotonic() - commit_started
            rate = verified / seconds if verified else None
            print(
                json.dumps(
                    {
                        "phase": "verify_certificates",
                        "pass": number,
                        "checked": verified,
                        "total": proofs_found,
                        "accepted": counts["accepted"],
                        "seconds": seconds,
                        "per_second": rate,
                        "estimated_remaining": (
                            (proofs_found - verified) / rate
                            if rate is not None
                            else None
                        ),
                    }
                ),
                flush=True,
            )
        verified += 1
        original_proof = proof
        accepted = _commit_proof(
            bank,
            snapshot,
            rule,
            proof,
            shorten_premises=shorten_premises,
            verify_in_worker=verify_in_worker,
            split_heads=split_heads,
            match_budget=match_budget,
        )
        if accepted is None and retry_stale and not shorten_premises:
            if _is_target_live(bank, rule, split_heads=split_heads):
                if workers > 1:
                    retry_queue.append((rule, original_proof))
                    continue
                counts["retried"] += 1
                find = index.find_all_heads if whole_multi else index.find
                proof, expired = search_before_deadline(
                    partial(find, rule, bank, **limits),
                    target_seconds,
                )
                if expired:
                    counts["retry_timed_out"] += 1
                if proof is not None:
                    accepted = _commit_proof(
                        bank,
                        bank,
                        rule,
                        proof,
                        shorten_premises=False,
                        verify_in_worker=False,
                        split_heads=split_heads,
                        match_budget=match_budget,
                    )
                    counts["recovered"] += accepted is not None
        if accepted is None:
            _record_stale(
                counts,
                stale_certificates,
                rule,
                original_proof,
                shorten_premises=shorten_premises,
            )
            continue
        _record_accepted_edit(audit, counts, index, number, rule, accepted)
    if retry_queue:
        _run_retry_wave(
            retry_queue,
            bank=bank,
            index=index,
            audit=audit,
            counts=counts,
            stale_certificates=stale_certificates,
            number=number,
            workers=workers,
            split_heads=split_heads,
            whole_multi=whole_multi,
            ordered_commit=ordered_commit,
            verify_in_worker=verify_in_worker,
            limits=limits,
            match_budget=match_budget,
            target_seconds=target_seconds,
        )
    phase = {
        "pass": number,
        "checked": len(targets),
        "rules": len(bank),
        "seconds": monotonic() - started,
        "counts": dict(counts),
    }
    audit.flush()
    print(json.dumps(phase), flush=True)
    if stale_certificates:
        phase["stale_certificates"] = stale_certificates
    return phase, counts["accepted"]


def run_short(
    bank,
    output,
    workers,
    budget,
    passes,
    max_premises=4,
    *,
    split_heads=False,
    whole_multi=False,
    shorten_premises=0,
    rounds=1,
    retry_stale=False,
    dependency_order=False,
    candidate_limit=128,
    fact_limit=12,
    match_budget=2048,
    target_seconds=None,
    reuse_search=None,
    target_offset=0,
    target_predicates=(),
    target_premise_range=None,
    single_head_only=False,
):
    """Search snapshots in parallel and commit against the live dependency graph."""
    journal_search = dependency_order and not split_heads and not shorten_premises
    if reuse_search is not None and not journal_search:
        raise ValueError(
            "Search checkpoint reuse requires dependency-ordered whole rules"
        )
    if target_offset < 0 or (target_offset and passes != 1):
        raise ValueError(
            "Target offsets require a single pass and a nonnegative offset"
        )
    output.mkdir(parents=True, exist_ok=False)
    limits = {"candidate_limit": candidate_limit, "fact_limit": fact_limit}
    selector = {}
    if target_predicates:
        selector["target_predicates"] = sorted(set(target_predicates))
    if target_premise_range is not None:
        selector["target_premise_range"] = list(target_premise_range)
    if single_head_only:
        selector["single_head_only"] = True
    report = {
        "mode": "reduce-short",
        "input_rules": len(bank),
        "budget": budget,
        "target_offset": target_offset,
        "source_premises": max_premises,
        "split_heads": split_heads,
        "whole_multi": whole_multi,
        "shorten_premises": shorten_premises,
        "search_rounds": rounds,
        "retry_stale": retry_stale,
        "dependency_order": dependency_order,
        **limits,
        "match_budget": match_budget,
        "target_seconds": target_seconds,
        **selector,
        "passes": [],
    }
    journals = []
    with (output / "edits.jsonl").open("x") as audit:
        for number in range(1, passes + 1):
            phase, accepted = _run_short_pass(
                number=number,
                bank=bank,
                output=output,
                workers=workers,
                budget=budget,
                max_premises=max_premises,
                split_heads=split_heads,
                whole_multi=whole_multi,
                shorten_premises=shorten_premises,
                rounds=rounds,
                retry_stale=retry_stale,
                dependency_order=dependency_order,
                limits=limits,
                match_budget=match_budget,
                target_seconds=target_seconds,
                reuse_search=reuse_search,
                target_offset=target_offset,
                target_predicates=target_predicates,
                target_premise_range=target_premise_range,
                single_head_only=single_head_only,
                selector=selector,
                journal_search=journal_search,
                journals=journals,
                audit=audit,
            )
            report["passes"].append(phase)
            if not accepted:
                break
            if number < passes:
                with TemporaryDirectory(prefix=".pass-", dir=output) as scratch:
                    staged = Path(scratch) / "bank"
                    staged.mkdir()
                    write_bank(
                        staged,
                        bank,
                        {
                            **report,
                            "output_rules": len(bank),
                            "premises": sum(
                                len(rule.premises) for rule in bank.values()
                            ),
                            "guards": sum(len(rule.guards) for rule in bank.values()),
                            "remaining_passes": passes - number,
                        },
                    )
                    staged.rename(output / f"pass-{number}")

    report["output_rules"] = len(bank)
    report["premises"] = sum(len(rule.premises) for rule in bank.values())
    report["guards"] = sum(len(rule.guards) for rule in bank.values())
    write_bank(output, bank, report)
    for checkpoint in journals:
        checkpoint.unlink()
