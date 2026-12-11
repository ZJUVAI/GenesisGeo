"""DDAR rule representation, configuration, and bank I/O for compression passes."""

import json
from dataclasses import dataclass
from fractions import Fraction
from sys import intern
from typing import NamedTuple

from ..extraction import SUPPORTED
from ..rules import is_point, parse_predicate

_POINT_PREDICATES = SUPPORTED | {"angle_defined", "ncyclic", "neqangle", "sameside"}

COMPRESSION_PRELOAD = (
    "newclid.api",
    "newclid.discovery_experimental.algebra.search",
    "newclid.discovery_experimental.compression.numerical_filter",
    "newclid.discovery_experimental.compression.premise_reduction",
    "newclid.discovery_experimental.compression.body_merging",
)

__all__ = [
    "COMPRESSION_PRELOAD",
    "CompressionConfig",
    "Rule",
    "is_point_rule",
    "read_bank",
    "rename_fact",
    "rename_rule",
    "split",
    "write_bank",
]


@dataclass(frozen=True)
class CompressionConfig:
    """Clean typed configuration for proof compression and Tier-2 aux factoring."""

    # Premise-count cap applied AFTER reprove-length (default 15 keeps <= 15 premises).
    max_premises: int | None = 15

    # Tier-2 aux rule mining (strictly from p >= 15) and factoring (strictly on p >= 8).
    factor_aux_rules_path: str | None = None
    factor_aux_min_premises: int = 8
    factor_aux_top_k: int = 20
    factor_aux_branch_seconds: float = 0.035
    factor_aux_max_rules: int = 0
    mine_aux_rules: bool = False
    mine_aux_raw_proofs: str | None = None
    mine_aux_source_dir: str | None = None
    mine_aux_include_long_min_premises: int | None = 15
    mine_aux_min_support: int = 4
    mine_aux_complex_min_support: int | None = 2
    mine_aux_max_candidates: int = 35000
    mine_aux_max_avg_triggers: float = 0.85
    mine_aux_short_max_avg_triggers: float | None = 0.75
    mine_aux_min_reverse_solved: int = 1
    mine_aux_set_cover_prune: bool = True
    mine_aux_max_rules: int = 5000

    # Algebraic premise shortening (reprove-length).
    reprove_length_premise_attempts: int = 6
    reprove_length_attempt_seconds: float = 0.03
    reprove_length_adaptive_budget: bool = True
    reprove_length_min_premises: int = 4

    # Native DDAR leave-one-out subsumption.
    native_leave_one_max_levels: int = 3
    native_leave_one_target_max_premises: int | None = None
    native_leave_one_exclude_orientation_sources: bool = True

    # Checkpointed intermediate-stage resume (P3 fast iteration).
    resume_checkpoints: bool = False


class Rule(NamedTuple):
    name: str
    premises: tuple[str, ...]
    conclusions: tuple[str, ...]
    guards: tuple[str, ...]

    def pipe(self) -> str:
        fields = [self.name, ", ".join(self.premises), ", ".join(self.conclusions)]
        if self.guards:
            fields.append(", ".join(self.guards))
        return "|".join(fields)


def split(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _valid_literal_args(predicate: str, args: tuple[str, ...]) -> bool:
    if predicate == "rconst":
        if len(args) != 5 or not all(map(is_point, args[:4])):
            return False
        try:
            return Fraction(args[4]) > 0
        except (ValueError, ZeroDivisionError):
            return False
    return all(map(is_point, args))


def is_point_rule(rule: Rule) -> bool:
    """Return True if all point arguments are bound by premises and constants are valid."""
    literals = (*rule.premises, *rule.conclusions, *rule.guards)
    bound = {
        arg
        for fact in rule.premises
        for arg in parse_predicate(fact)[1]
        if is_point(arg)
    }
    required = {
        arg
        for fact in (*rule.conclusions, *rule.guards)
        for arg in parse_predicate(fact)[1]
        if is_point(arg)
    }
    return required <= bound and all(
        predicate in _POINT_PREDICATES and _valid_literal_args(predicate, args)
        for predicate, args in map(parse_predicate, literals)
    )


def rename_fact(fact: str, mapping: dict[str, str]) -> str:
    """Apply a point renaming dictionary to a single predicate fact."""
    kind, points = parse_predicate(fact)
    return " ".join((kind, *(mapping.get(point, point) for point in points)))


def rename_rule(rule: Rule, mapping: dict[str, str]) -> Rule:
    """Apply a point renaming dictionary to all literals of a rule."""
    return rule._replace(
        premises=tuple(intern(rename_fact(fact, mapping)) for fact in rule.premises),
        conclusions=tuple(
            intern(rename_fact(fact, mapping)) for fact in rule.conclusions
        ),
        guards=tuple(intern(rename_fact(fact, mapping)) for fact in rule.guards),
    )


def read_bank(path):
    bank = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            name, premises, conclusions, *guards = line.rstrip("\n").split("|")
            if name in bank or len(guards) > 1:
                raise ValueError(f"Invalid or duplicate rule: {name}")
            bank[name] = Rule(
                name,
                tuple(map(intern, split(premises))),
                tuple(map(intern, split(conclusions))),
                tuple(map(intern, split(next(iter(guards), "")))),
            )
    return bank


def write_bank(output, bank, report):
    temporary = output / "rules_discovered.tmp"
    with temporary.open("x") as stream:
        stream.writelines(rule.pipe() + "\n" for rule in bank.values())
    temporary.replace(output / "rules_discovered.txt")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
