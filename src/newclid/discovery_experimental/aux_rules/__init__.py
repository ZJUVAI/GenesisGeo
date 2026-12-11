"""Tier-2 high-precision auxiliary-point construction rule mining and runtime."""

from .compression import compress_aux_rules
from .factoring import factor_tier1_with_aux_rules, load_rule_coordinates
from .geometry import (
    canonicalize_aux_construct,
    expand_aux_premises,
    solve_aux_coordinates,
)
from .miner import AuxRule, load_aux_rules, mine_aux_rules, save_aux_rules
from .multi_point_miner import (
    compress_multi_point_aux_rules,
    mine_multi_point_aux_rules,
    mine_two_point_aux_rules,
)
from .runtime import (
    generate_aux_candidates,
    match_multi_point_aux_rule,
    run_tier2_aux_branches,
)

__all__ = [
    "AuxRule",
    "canonicalize_aux_construct",
    "compress_aux_rules",
    "compress_multi_point_aux_rules",
    "expand_aux_premises",
    "factor_tier1_with_aux_rules",
    "generate_aux_candidates",
    "load_aux_rules",
    "load_rule_coordinates",
    "match_multi_point_aux_rule",
    "mine_aux_rules",
    "mine_multi_point_aux_rules",
    "mine_two_point_aux_rules",
    "run_tier2_aux_branches",
    "save_aux_rules",
    "solve_aux_coordinates",
]
