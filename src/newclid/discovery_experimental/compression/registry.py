"""Declarative stage registry and selection helpers for rule compression."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class StageSpec:
    """Metadata describing one toggleable compression pass."""

    name: str
    group: str
    phase: str
    description: str


STRUCTURAL_STAGE_SPECS: tuple[StageSpec, ...] = (
    StageSpec(
        "contract_points",
        "struct:syntax",
        "structural",
        "Contract repeated segment endpoints when point aliasing is allowed.",
    ),
    StageSpec(
        "reduce_incidence_premises",
        "struct:syntax",
        "structural",
        "Drop collinear/incidence premises covered by stronger premises.",
    ),
    StageSpec(
        "trim_guards",
        "struct:guards",
        "structural",
        "Remove diff and angle_defined guards already enforced natively.",
    ),
    StageSpec(
        "remove_covered_rules",
        "struct:coverage",
        "structural",
        "Drop rules subsumed without point renaming.",
    ),
    StageSpec(
        "remove_renamed_covered_rules",
        "struct:coverage",
        "structural",
        "Drop single-conclusion rules subsumed up to point renaming.",
    ),
    StageSpec(
        "pack_premises",
        "struct:premise",
        "structural",
        "Rewrite premise tuples using canonical/projected bindings.",
    ),
    StageSpec(
        "reduce_algebraic_premises",
        "struct:premise",
        "structural",
        "Eliminate linearly redundant length/direction/area/square premises.",
    ),
    StageSpec(
        "remove_covered_simplified_rules",
        "struct:post_coverage",
        "structural",
        "Re-check unrenamed subsumption after premise simplification.",
    ),
    StageSpec(
        "merge_conclusions",
        "struct:merge",
        "structural",
        "Merge rules sharing identical premise and guard sets.",
    ),
)

PROOF_STAGE_SPECS: tuple[StageSpec, ...] = (
    StageSpec(
        "equivalent",
        "proof:initial_reduction",
        "proof",
        "Drop linearly redundant premises (equivalent-length pass).",
    ),
    StageSpec(
        "equivalent-linear-bodies",
        "proof:initial_reduction",
        "proof",
        "Merge rules whose guarded antecedents match under linear algebra.",
    ),
    StageSpec(
        "promote-eqpoint",
        "proof:premise_reproving",
        "proof",
        "Promote provable coincident points into canonical eqpoint conclusions.",
    ),
    StageSpec(
        "reprove-length",
        "proof:premise_reproving",
        "proof",
        "Shorten rules with bounded exact algebra before antecedent coverage and merging.",
    ),
    StageSpec(
        "prune-complex-rules",
        "proof:premise_reproving",
        "proof",
        "Drop irreducible rules exceeding the maximum premise complexity bound.",
    ),
    StageSpec(
        "reproof-shared-guards",
        "proof:guard_and_cross_body",
        "proof",
        "Merge identical-premise rules under a weaker shared guard intersection.",
    ),
    StageSpec(
        "reproof-cross-body",
        "proof:guard_and_cross_body",
        "proof",
        "Merge near-neighbor rules sharing projected rowspaces across bodies.",
    ),
    StageSpec(
        "reprove-minimal-guards",
        "proof:final_reduction",
        "proof",
        "Minimize algebraic guards per rule via one-shot exact certification.",
    ),
    StageSpec(
        "reproof-native-leave-one",
        "proof:final_reduction",
        "proof",
        "Post-minimal leave-one-out proof search using fork-shared compiled native DDAR.",
    ),
    StageSpec(
        "reproof-post-native-local-body",
        "proof:final_reduction",
        "proof",
        "Merge rules sharing local premise/guard neighborhoods after native reduction.",
    ),
)

ALL_STAGE_SPECS: tuple[StageSpec, ...] = STRUCTURAL_STAGE_SPECS + PROOF_STAGE_SPECS
STAGE_BY_NAME: dict[str, StageSpec] = {spec.name: spec for spec in ALL_STAGE_SPECS}
STAGES_BY_GROUP: dict[str, tuple[str, ...]] = {}
for _spec in ALL_STAGE_SPECS:
    STAGES_BY_GROUP.setdefault(_spec.group, ())
    STAGES_BY_GROUP[_spec.group] = (*STAGES_BY_GROUP[_spec.group], _spec.name)


def resolve_disabled_stages(tokens: Iterable[str] | None) -> frozenset[str]:
    """Expand stage names and `group:<group>` selectors into validated stage IDs."""
    if not tokens:
        return frozenset()
    if isinstance(tokens, str):
        tokens = (tokens,)
    disabled = set()
    for raw in tokens:
        for item in raw.split(","):
            name = item.strip()
            if not name:
                continue
            if name.startswith("group:"):
                group = name.removeprefix("group:")
                if group not in STAGES_BY_GROUP:
                    known = ", ".join(sorted(STAGES_BY_GROUP))
                    raise ValueError(
                        f"Unknown stage group {group!r}; expected one of: {known}"
                    )
                disabled.update(STAGES_BY_GROUP[group])
            elif name in STAGE_BY_NAME:
                disabled.add(name)
            else:
                raise ValueError(f"Unknown compression stage {name!r}")
    return frozenset(disabled)


def format_stage_table() -> str:
    """Format all toggleable stages grouped by phase and ablation group."""
    lines = ["Compression stages (use with --disable-stage <name|group:<group>>):", ""]
    current_group = None
    for spec in ALL_STAGE_SPECS:
        if spec.group != current_group:
            current_group = spec.group
            lines.append(f"[{spec.phase}] group:{spec.group}")
        lines.append(f"  {spec.name:<40s} {spec.description}")
    return "\n".join(lines)
