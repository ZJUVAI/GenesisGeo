"""Picklable worker entrypoint for symbolic DDAR evaluation."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import newclid
from newclid.api import CSolver, GeometricSolverBuilder
from newclid.formulations.rule import Rule

DEFAULT_RULES_PATH = (
    Path(newclid.__file__).resolve().parent / "default_configs" / "rules.txt"
)


def solve(job):
    (
        name,
        statement,
        seed,
        variant,
        additions,
        solve_seconds,
        wall_seconds,
        build_attempts,
        guarded,
        builtin_first,
        early_dedup,
        anchored_first,
        shortlist_first,
        fact_anchored_first,
        bound_checks_first,
    ) = job
    started = time.monotonic()

    def expired(signum, frame):
        raise TimeoutError("process wall limit")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(wall_seconds)
    try:
        solver = (
            GeometricSolverBuilder(seed=seed)
            .load_rules_from_file(DEFAULT_RULES_PATH)
            .load_problem_from_txt(statement)
            .build(max_attempts=build_attempts)
        )
        if guarded:
            custom_rules, rule_names = [], frozenset()
            aux_rules, aux_top_k, aux_branch_seconds = [], 8, 1.5
            if variant == "candidate":
                from newclid.evaluation.symbolic_rule_bank import (
                    AUX_BRANCH_SECONDS,
                    AUX_RULES,
                    AUX_TOP_K,
                    COMPILE_PID,
                    RULE_BANK,
                    RULE_NAMES,
                )

                if RULE_BANK is None or COMPILE_PID == os.getpid():
                    raise RuntimeError("Symbolic rule bank was not preloaded")
                custom_rules, rule_names = RULE_BANK, RULE_NAMES
                aux_rules = AUX_RULES
                aux_top_k = AUX_TOP_K
                aux_branch_seconds = AUX_BRANCH_SECONDS
            native_solver = CSolver(solver=solver, seed=seed)
            if builtin_first and custom_rules:
                native_solver.config["custom_try_builtin_first"] = True
            if fact_anchored_first and custom_rules:
                native_solver.config["custom_try_fact_anchored"] = True
            if shortlist_first and custom_rules:
                native_solver.config["custom_try_shortlist"] = True
            if anchored_first and custom_rules:
                native_solver.config["custom_try_anchored"] = True
            if early_dedup and custom_rules:
                native_solver.config["custom_deduplicate_grounded_early"] = True
            if bound_checks_first and custom_rules:
                native_solver.config["custom_bound_checks_first"] = True
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(solve_seconds)
            # Export derived facts when Tier-2 aux rules are enabled so Tier-2 can
            # match on Tier-1-derived configurations (midp/perp/circle/cyclic/para/cong).
            solved = native_solver.run(
                custom_rules=custom_rules,
                goal_proofs_only=not (variant == "candidate" and bool(aux_rules)),
            )
            tier2_aux_rule = ""
            if not solved and variant == "candidate" and aux_rules:
                from newclid.discovery_experimental.aux_rules import (
                    run_tier2_aux_branches,
                )

                # Include basic geometric facts already proved by Tier-1 so Tier-2
                # can trigger on derived configurations (prioritize high-specificity
                # predicates over generic coll so complex diagrams don't truncate).
                basic_priority = {
                    "midp": 0,
                    "perp": 1,
                    "circle": 2,
                    "cyclic": 3,
                    "para": 4,
                    "cong": 5,
                    "coll": 6,
                    "eqratio": 7,
                    "eqangle": 8,
                }
                goal_pt_set = {a for _, g_args in native_solver.goals for a in g_args}
                match_prems = [
                    " ".join((k, *args)) for k, args in native_solver.premises
                ]
                seen_mp = set(match_prems)
                derived_candidates = []
                for stmt in solver.proof.dep_graph.hyper_graph:
                    kind = stmt.predicate.NAME
                    prio = basic_priority.get(kind)
                    if prio is None:
                        continue
                    args_list = [getattr(a, "name", str(a)) for a in stmt.args]
                    fact_str = " ".join((kind, *args_list))
                    if fact_str not in seen_mp:
                        seen_mp.add(fact_str)
                        goal_ov = len(set(args_list) & goal_pt_set)
                        derived_candidates.append(
                            (prio, -goal_ov, fact_str, kind, args_list)
                        )
                derived_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
                # Balanced per-kind quotas so high-volume predicates never starve
                # coll, eqratio, eqangle, or late-alphabet variables on large diagrams.
                per_kind_cap = {
                    "midp": 64,
                    "perp": 128,
                    "circle": 96,
                    "cyclic": 160,
                    "para": 128,
                    "cong": 192,
                    "coll": 96,
                    "eqratio": 64,
                    "eqangle": 160,
                }
                kind_used: dict[str, int] = {}
                selected_derived = []
                for prio, _, f, kind, args_list in derived_candidates:
                    cap = per_kind_cap.get(kind, 96)
                    if kind_used.get(kind, 0) >= cap:
                        continue
                    kind_used[kind] = kind_used.get(kind, 0) + 1
                    selected_derived.append((prio, f, kind, args_list))
                    if len(selected_derived) >= 768:
                        break
                match_prems.extend(f for _, f, _, _ in selected_derived)
                # Inject up to 140 high-specificity Tier-1 derived lemmas (excluding coll/eqangle/eqratio)
                # directly into Tier-2 branches so Stage-2A Baseline DDAR inherits them for free.
                derived_for_branch = [
                    (k, a) for prio, _, _, k, a in derived_candidates if prio <= 5
                ][:140]

                t2_solved, tier2_aux_rule = run_tier2_aux_branches(
                    name,
                    native_solver.points,
                    native_solver.premises,
                    native_solver.goals,
                    custom_rules,
                    native_solver.config,
                    aux_rules,
                    match_premises=match_prems,
                    derived_premises=derived_for_branch,
                    top_k=aux_top_k,
                    full_tier1_k=min(aux_top_k, 240),
                    branch_seconds=aux_branch_seconds,
                )
                if t2_solved:
                    solved = True
            signal.alarm(0)
        else:
            extra_rules = Rule.parse_text(additions)
            rule_names = {rule.descrption for rule in extra_rules}
            solver.rules.extend(extra_rules)
            solved = solver.run(timeout=solve_seconds)
        info = solver.run_infos
        status = (
            "solved"
            if solved
            else "unsolved"
            if info.get("runtime", solve_seconds) < solve_seconds
            else "timeout"
        )
        reasons = set()
        pending = list(solver.goals) if solved else []
        visited = set()
        graph = solver.proof.dep_graph.hyper_graph
        while pending:
            statement = pending.pop()
            if statement in visited:
                continue
            visited.add(statement)
            dependency = graph.get(statement)
            if dependency:
                reasons.add(dependency.reason)
                pending.extend(dependency.why)
        proof_rules_out = sorted(reasons & rule_names)
        if guarded and tier2_aux_rule:
            proof_rules_out.append(tier2_aux_rule)
        return {
            "problem": name,
            "seed": seed,
            "variant": variant,
            "status": status,
            "seconds": time.monotonic() - started,
            "error": "",
            "proof_rules": ",".join(proof_rules_out),
        }
    except TimeoutError as exc:
        return {
            "problem": name,
            "seed": seed,
            "variant": variant,
            "status": "wall_timeout",
            "seconds": time.monotonic() - started,
            "error": str(exc),
            "proof_rules": "",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "problem": name,
            "seed": seed,
            "variant": variant,
            "status": "error",
            "seconds": time.monotonic() - started,
            "error": repr(exc),
            "proof_rules": "",
        }
    finally:
        signal.alarm(0)
