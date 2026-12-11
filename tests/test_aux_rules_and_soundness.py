"""Soundness audit & regression tests for rconst, certificate guards, and Tier-2 aux rules."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("sympy")
pytest.importorskip("flint")

from newclid.api import DDAR
from newclid.configs import load_solver_config
from newclid.discovery_experimental.aux_rules import (
    AuxRule,
    compress_aux_rules,
    generate_aux_candidates,
    run_tier2_aux_branches,
    solve_aux_coordinates,
)
from newclid.discovery_experimental.compression.certificate import (
    builtin_theory,
    certify_algebraic_rule_status,
    check_derivation,
)
from newclid.discovery_experimental.compression.matching import (
    build_match_options,
    extract_literals,
    find_match,
)
from newclid.discovery_experimental.compression.model import (
    Rule,
    is_point_rule,
    rename_rule,
)
from newclid.discovery_experimental.rules import canonical, orbit


def test_rconst_symmetry_matching_and_certification():
    # Segment swaps and reciprocal fractions must share identical canonical form
    assert canonical("rconst a b c d 2/1") == canonical("rconst c d a b 1/2")
    assert canonical("rconst a b c d 2/4") == canonical("rconst b a d c 1/2")
    assert len(orbit("rconst a b c d 1/2")) == 8

    # Ratio constant must never be treated as a point or matched across different ratios
    r_half = Rule(
        "r_half", ("midp p0 p1 p2",), ("rconst p1 p0 p1 p2 1/2",), ("diff p1 p2",)
    )
    r_two = Rule(
        "r_two", ("midp q0 q1 q2",), ("rconst q1 q2 q1 q0 2/1",), ("diff q1 q2",)
    )
    r_third = Rule(
        "r_third", ("midp q0 q1 q2",), ("rconst q1 q0 q1 q2 1/3",), ("diff q1 q2",)
    )
    r_bad = Rule(
        "r_bad", ("midp p0 p1 p2",), ("rconst p1 p0 p1 p2 0/1",), ("diff p1 p2",)
    )

    assert is_point_rule(r_half)
    assert not is_point_rule(r_bad)
    assert rename_rule(r_half, {"p0": "a", "p1": "b", "p2": "c"}).conclusions == (
        "rconst b a b c 1/2",
    )
    assert find_match(
        extract_literals(r_half), build_match_options(extract_literals(r_two))
    )
    assert not find_match(
        extract_literals(r_half), build_match_options(extract_literals(r_third))
    )

    pts = [("p0", 1.0, 0.0), ("p1", 0.0, 0.0), ("p2", 2.0, 0.0)]
    assert certify_algebraic_rule_status(r_half, pts, seconds=2.0) == "certified"


def test_certificate_blocks_zero_source_ar_simplified_on_hl_theorem():
    # HL theorem: must NOT be falsely certified with sources=[] via Python squared-distance AR
    hl = Rule(
        "cd83e3ed13e5dd990ae61666",
        ("cong p0 p1 p2 p3", "perp p0 p1 p1 p2", "perp p0 p3 p2 p3"),
        ("cong p0 p3 p1 p2",),
        ("diff p0 p3",),
    )
    pts = [("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 1.0, 2.0), ("p3", 0.0, 2.0)]
    _, builtins = builtin_theory()
    fake_trace = (
        (["sameclock", "p1", "p2", "p3", "p3", "p0", "p1"], [], "Numerical Check"),
        (
            ["eqratio", "p0", "p1", "p1", "p3", "p2", "p3", "p1", "p3"],
            [["cong", "p0", "p1", "p2", "p3"]],
            "AR with Distlog",
        ),
        (
            ["cong", "p0", "p3", "p1", "p2"],
            [["simtri", "p1", "p2", "p3", "p3", "p0", "p1"]],
            "Transfer",
        ),
    )
    cert = check_derivation(
        hl,
        builtins,
        fake_trace,
        allow_linear_ar=True,
        coordinates=pts,
        algebraic_seconds=0.1,
        algebraic_budget=8,
    )
    assert cert is None


def test_aux_geometry_solvers_and_degeneracy_guards():
    coords = {
        "a": (0.0, 0.0),
        "b": (4.0, 0.0),
        "c": (0.0, 3.0),
        "d": (4.0, 3.0),
        "dup": (0.0, 0.0),
    }
    # 1. Midpoint
    mids = solve_aux_coordinates("x0", [("midp", ("x0", "a", "b"))], coords)
    assert len(mids) == 1 and math.hypot(mids[0][0] - 2.0, mids[0][1] - 0.0) < 1e-6

    # 2. Line-line intersection (diagonals of rectangle abcd -> (2, 1.5))
    inter = solve_aux_coordinates(
        "x0", [("coll", ("x0", "a", "d")), ("coll", ("x0", "b", "c"))], coords
    )
    assert len(inter) == 1 and math.hypot(inter[0][0] - 2.0, inter[0][1] - 1.5) < 1e-6

    # 3. Foot of perpendicular (already exists at 'a' -> must be filtered out!)
    foot_existing = solve_aux_coordinates(
        "x0", [("coll", ("x0", "a", "b")), ("perp", ("c", "x0", "a", "b"))], coords
    )
    assert foot_existing == []

    # 4. Zero-length reference segment must be rejected cleanly
    assert solve_aux_coordinates("x0", [("midp", ("x0", "a", "dup"))], coords) == []
    assert (
        solve_aux_coordinates(
            "x0",
            [("coll", ("x0", "a", "dup")), ("perp", ("c", "x0", "a", "b"))],
            coords,
        )
        == []
    )

    # 5. Thales circle: perp(b, x0, c, x0) + coll(x0, a, d)
    # Circle with diameter b=(4,0), c=(0,3) has center (2, 1.5), r=2.5, passing through a=(0,0) and d=(4,3).
    # Intersect with line x = 2 (perp to ab through mid(a,b)) -> (2, 4.0) and (2, -1.0)
    coords_thales = {**coords, "m": (2.0, 0.0)}
    thales_pts = solve_aux_coordinates(
        "x0",
        [("perp", ("b", "x0", "c", "x0")), ("perp", ("x0", "m", "a", "b"))],
        coords_thales,
    )
    assert len(thales_pts) == 2
    assert all(abs(p[0] - 2.0) < 1e-5 for p in thales_pts)
    assert sorted(round(p[1], 4) for p in thales_pts) == [-1.0, 4.0]
    # Degenerate Thales diameter (a == dup) must be rejected
    assert (
        solve_aux_coordinates(
            "x0",
            [("perp", ("a", "x0", "dup", "x0")), ("coll", ("x0", "a", "b"))],
            coords_thales,
        )
        == []
    )


def test_tier2_isolated_branch_solves_and_deduplicates():
    # Two identical midpoint rules must deduplicate to 1 candidate point
    r1 = AuxRule(
        rule_id="aux_mid1",
        premises=("perp p0 p1 p0 p2", "cong p0 p1 p0 p2"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        yield_per_trigger=5.0,
    )
    r2 = AuxRule(
        rule_id="aux_mid2",
        premises=("perp p0 p1 p0 p2", "cong p0 p1 p0 p2"),
        aux_point="x0",
        construct=("midp x0 p2 p1",),
        yield_per_trigger=3.0,
    )
    coords = {"a": (0.0, 0.0), "b": (2.0, 0.0), "c": (0.0, 2.0)}
    cands = generate_aux_candidates(
        [r1, r2], ["perp a b a c", "cong a b a c"], coords, top_k=4
    )
    assert len(cands) == 1
    assert cands[0][1].rule_id == "aux_mid1"

    # Run isolated single-point branch with empty compiled bank
    compiled = DDAR.compile_custom_theorems([])
    cfg = load_solver_config()
    solved, winner = run_tier2_aux_branches(
        "tier2_smoke",
        [("a", 0.0, 0.0), ("b", 2.0, 0.0), ("c", 0.0, 2.0)],
        [("perp", ["a", "b", "a", "c"]), ("cong", ["a", "b", "a", "c"])],
        [("cong", ["a", "b", "a", "c"])],
        compiled,
        cfg,
        [r1],
        max_levels=4,
        top_k=2,
        branch_seconds=0.5,
    )
    assert solved is True
    assert winner == "aux_mid1"

    # 2-step Tier-2 + match_budget + derived_premises smoke test
    solved_b, winner_b = run_tier2_aux_branches(
        "tier2_2step_smoke",
        [("a", 0.0, 0.0), ("b", 2.0, 0.0), ("c", 0.0, 2.0)],
        [("perp", ["a", "b", "a", "c"]), ("cong", ["a", "b", "a", "c"])],
        [("cong", ["a", "b", "a", "c"])],
        compiled,
        cfg,
        [r1, r2],
        derived_premises=[("perp", ["a", "b", "a", "c"])],
        max_levels=4,
        top_k=4,
        match_budget=48,
    )
    assert solved_b is True
    assert winner_b == "aux_mid1"

    # Lossless structural subsumption: 2-premise r1 must subsume 3-premise renamed specialization r3
    r3 = AuxRule(
        rule_id="aux_mid3_spec",
        premises=("perp q0 q1 q0 q2", "cong q0 q1 q0 q2", "coll q1 q2 q3"),
        aux_point="x0",
        construct=("midp x0 q1 q2",),
        yield_per_trigger=4.0,
    )
    comp = compress_aux_rules([r1, r2, r3])
    assert [r.rule_id for r in comp] == ["aux_mid1"]


def test_tier2_lossless_compression_3_fixes_and_inference_parity():
    from newclid.discovery_experimental.aux_rules.geometry import (
        canonicalize_aux_construct,
        expand_aux_premises,
    )

    # 1. Construct canonicalization: coll + cong -> midp
    assert canonicalize_aux_construct("x0", ("coll p1 p2 x0", "cong p1 x0 p2 x0")) == (
        "midp x0 p1 p2",
    )

    # 2. DDAR premise entailment + 100% inference parity (midp -> coll + cong; circle -> cong)
    exp_midp = expand_aux_premises(["midp m a b"])
    assert "coll a b m" in exp_midp or "coll a m b" in exp_midp
    assert any(f.startswith("cong ") for f in exp_midp)

    r_general = AuxRule(
        rule_id="aux_circle_cong",
        premises=("cong p0 p1 p0 p2", "cong p0 p1 p0 p3"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        yield_per_trigger=5.0,
    )
    r_specific_circle = AuxRule(
        rule_id="aux_circle_spec",
        premises=("circle q0 q1 q2 q3",),
        aux_point="x0",
        construct=(
            "coll q1 q2 x0",
            "cong q1 x0 q2 x0",
        ),  # canonicalizes to midp x0 q1 q2!
        yield_per_trigger=4.0,
    )
    comp = compress_aux_rules([r_general, r_specific_circle])
    # circle q0 q1 q2 q3 entails cong q0 q1 q0 q2 & cong q0 q1 q0 q3, so r_general subsumes r_specific_circle!
    assert len(comp) == 1
    assert comp[0].rule_id == "aux_circle_cong"

    # Inference parity: on a diagram with ONLY `circle o a b c`, the retained rule MUST match & produce midpoint(a,b)!
    coords = {"o": (0.0, 0.0), "a": (1.0, 0.0), "b": (0.0, 1.0), "c": (-1.0, 0.0)}
    cands = generate_aux_candidates(comp, ["circle o a b c"], coords, top_k=10)
    assert any(
        abs(pt[0] - 0.5) < 1e-4 and abs(pt[1] - 0.5) < 1e-4 for _, _, pt, _, _ in cands
    )

    # 3. Pass 3 witness-backed geometric subsumption for trig=0.00 rules (0 calibration diagrams!)
    r_iso_mid = AuxRule(
        rule_id="aux_iso_mid",
        premises=("cong p0 p1 p0 p2",),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        support=20,
        yield_per_trigger=5.0,
    )
    r_iso_foot = AuxRule(
        rule_id="aux_iso_foot",
        premises=("cong q0 q1 q0 q2", "perp q0 q1 q0 q3"),
        aux_point="x0",
        construct=("coll q1 q2 x0", "perp q0 x0 q1 q2"),
        support=5,
        avg_triggers=0.0,
        yield_per_trigger=4.0,
    )
    w_coords = {"a": (0.0, 0.0), "b": (2.0, 0.0), "c": (0.0, 2.0), "d": (0.0, -1.0)}
    w_prems = ["cong a b a c", "perp a b a d"]
    comp_w = compress_aux_rules(
        [r_iso_mid, r_iso_foot],
        calib_diagrams=[],
        witness_diags_by_id={"aux_iso_foot": [(w_prems, w_coords)]},
    )
    assert [r.rule_id for r in comp_w] == ["aux_iso_mid"]
