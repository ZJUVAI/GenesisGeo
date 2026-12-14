"""Unit tests for V6 lossless compression: rconst DDAR firing, bridge rewrites, and Tier-2."""

import pytest

from newclid.api import DDAR
from newclid.configs import load_solver_config


def test_ddar_rconst_2_1_fires_with_default_using_log_only():
    pts = [
        ("a", 0.0, 0.0),
        ("b", 2.0, 0.0),
        ("m", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 0.0, 3.0),
    ]
    prems = [("midp", ["m", "a", "b"]), ("cong", ["a", "b", "c", "d"])]
    goals = [("perp", ["c", "d", "m", "b"])]
    cfg = dict(load_solver_config())
    assert cfg.get("using_log") is True
    assert cfg.get("using_exp") is False
    compiled = DDAR.compile_custom_theorems(
        ["test_rc2|rconst p0 p1 p2 p3 2/1|perp p0 p1 p2 p3"]
    )
    solved, trace = DDAR.run_ddar_with_compiled_theorems(
        "test_rconst_default", pts, prems, goals, compiled, 5, cfg, timeout_seconds=2.0
    )
    assert solved
    assert any(reason == "test_rc2" for _, _, reason in trace)


def test_ddar_point_projection_and_rconst_is_point_safety():
    pytest.importorskip("sympy")
    pytest.importorskip("flint")
    from newclid.discovery_experimental.compression.model import Rule, is_point_rule
    from newclid.discovery_experimental.compression.premise_reduction import (
        _ddar_local_projection_candidates,
        _project_premises,
    )

    # B1 via 0-prior DDAR: coll a b q, perp c d b q -> perp c d a b
    pts_b1 = [
        ("a", 0.0, 0.0),
        ("b", 2.0, 0.0),
        ("q", 4.0, 0.0),
        ("c", 2.0, 3.0),
        ("d", 2.0, 5.0),
    ]
    cands_b1 = _ddar_local_projection_candidates(
        "q", ["coll a b q", "perp c d b q"], (), pts_b1, enable_rconst=True
    )
    assert any(np == ("perp c d a b",) or np == ("perp a b c d",) for np, _ in cands_b1)

    # B10a via 0-prior DDAR: midp m u v, cong m u c d -> rconst u v c d 2/1
    pts_rc = [
        ("u", 0.0, 0.0),
        ("v", 2.0, 0.0),
        ("m", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 0.0, 2.0),
    ]
    cands_rc = _ddar_local_projection_candidates(
        "m", ["midp m u v", "cong m u c d"], (), pts_rc, enable_rconst=True
    )
    assert any(
        len(np) == 1 and np[0].startswith("rconst ") and "2/1" in np[0]
        for np, _ in cands_rc
    )

    rule_rc = Rule(
        "r_rc",
        ("rconst p0 p1 p2 p3 2/1", "perp p0 p1 p2 p4"),
        ("perp p2 p3 p2 p4",),
        ("diff p0 p1",),
    )
    assert is_point_rule(rule_rc)
    projected = _project_premises(rule_rc, {"perp p0 p1 p2 p4"})
    assert projected.premises == ("rconst p0 p1 p2 p3 2/1",)


def test_compress_multi_point_aux_rules_k3_perm_and_1pt_sym():
    pytest.importorskip("sympy")
    pytest.importorskip("flint")
    from newclid.discovery_experimental.aux_rules.miner import AuxRule
    from newclid.discovery_experimental.aux_rules.multi_point_miner import (
        compress_multi_point_aux_rules,
    )

    r1 = AuxRule(
        rule_id="r1_mid",
        premises=("cong p0 p1 p0 p2",),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        support=10,
        yield_per_trigger=5.0,
    )
    k_sym = AuxRule(
        rule_id="k_sym",
        premises=("cong p0 p1 p0 p2", "cong p0 p3 p0 p4"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        extra_aux=(("x1", ("midp x1 p3 p4",)),),
        support=5,
        yield_per_trigger=1.0,
    )
    k3_a = AuxRule(
        rule_id="k3_a",
        premises=("perp p0 p1 p2 p3", "cong p0 p1 p2 p3"),
        aux_point="x0",
        construct=("midp x0 p0 p1",),
        extra_aux=(("x1", ("midp x1 p2 p3",)), ("x2", ("midp x2 x0 x1",))),
        support=8,
        yield_per_trigger=3.0,
    )
    k3_b = AuxRule(
        rule_id="k3_b",
        premises=("perp p0 p1 p2 p3", "cong p0 p1 p2 p3", "coll p0 p1 p4"),
        aux_point="x0",
        construct=("midp x0 p2 p3",),
        extra_aux=(("x1", ("midp x1 p0 p1",)), ("x2", ("midp x2 x1 x0",))),
        support=4,
        yield_per_trigger=1.0,
    )
    kept = compress_multi_point_aux_rules([k_sym, k3_a, k3_b], one_point_rules=[r1])
    assert [r.rule_id for r in kept] == ["k3_a"]


def test_2root_line_circle_intersection_not_subsumed_by_1pt_sym():
    pytest.importorskip("sympy")
    pytest.importorskip("flint")
    from newclid.discovery_experimental.aux_rules.miner import AuxRule
    from newclid.discovery_experimental.aux_rules.multi_point_miner import (
        compress_multi_point_aux_rules,
    )

    r1 = AuxRule(
        rule_id="aux_1pt_lc",
        premises=("coll p0 p1 p2", "cong p2 p3 p2 p4"),
        aux_point="x0",
        construct=("coll p0 p2 x0", "cong p2 p4 p2 x0"),
        support=100,
        yield_per_trigger=10.0,
    )
    k2_roots = AuxRule(
        rule_id="aux2_c11817eeb233",
        premises=("coll p0 p1 p2", "cong p2 p3 p2 p4"),
        aux_point="x0",
        construct=("coll p0 p2 x0", "cong p2 p4 p2 x0"),
        extra_aux=(("x1", ("coll p0 p2 x1", "cong p2 p4 p2 x1")),),
        support=50,
        yield_per_trigger=5.0,
    )
    kept = compress_multi_point_aux_rules([k2_roots], one_point_rules=[r1])
    assert [r.rule_id for r in kept] == ["aux2_c11817eeb233"]


def test_ddar_projection_guard_rewrite_and_tier2_self_witness_locus():
    pytest.importorskip("sympy")
    pytest.importorskip("flint")
    from newclid.discovery_experimental.aux_rules.compression import (
        _self_witness_locus_dedup,
    )
    from newclid.discovery_experimental.aux_rules.miner import AuxRule
    from newclid.discovery_experimental.compression.premise_reduction import (
        _ddar_local_projection_candidates,
    )

    # Collinear DDAR projection with ncoll guard rewrite
    pts = [
        ("a", 0.0, 0.0),
        ("b", 2.0, 0.0),
        ("q", 4.0, 0.0),
        ("c", 2.0, 3.0),
        ("d", 2.0, 5.0),
        ("w", 1.0, 2.0),
    ]
    cands = _ddar_local_projection_candidates(
        "q", ["coll a b q", "perp c d b q"], ("ncoll w b q",), pts, enable_rconst=True
    )
    assert any(eg == ("ncoll w a b",) for _, eg in cands)

    # Self-witness locus dedup merges equivalent 1-pt midpoint rules
    r_mid = AuxRule(
        rule_id="r_mid",
        premises=("cong p0 p1 p1 p2", "coll p0 p1 p2"),
        aux_point="x0",
        construct=("midp x0 p0 p1",),
        support=10,
        yield_per_trigger=5.0,
    )
    r_dup = AuxRule(
        rule_id="r_dup",
        premises=("cong p0 p1 p1 p2", "coll p0 p1 p2"),
        aux_point="x0",
        construct=("coll p0 p1 x0", "cong p0 x0 p1 x0"),
        support=5,
        yield_per_trigger=1.0,
    )
    kept_r1, _ = _self_witness_locus_dedup([r_mid, r_dup], [])
    assert [r.rule_id for r in kept_r1] == ["r_mid"]


def test_v9_iterative_spectator_lift_and_sym_kpt_locus_dedup():
    pytest.importorskip("sympy")
    pytest.importorskip("flint")
    from newclid.discovery_experimental.aux_rules.compression import (
        _self_witness_locus_dedup,
        _spectator_parent_lifting,
    )
    from newclid.discovery_experimental.aux_rules.miner import AuxRule

    # 1. Iterative budget-preserving spectator lifting collapses 2-prem clones into 1-prem parent
    c1 = AuxRule(
        rule_id="c1",
        premises=("cong p0 p1 p0 p2", "coll p1 p2 p3"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        support=10,
        avg_triggers=0.6,
        reverse_solved=5,
        reverse_checked=10,
        yield_per_trigger=0.8,
    )
    c2 = AuxRule(
        rule_id="c2",
        premises=("cong p0 p1 p0 p2", "perp p1 p3 p2 p3"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        support=10,
        avg_triggers=0.6,
        reverse_solved=5,
        reverse_checked=10,
        yield_per_trigger=0.8,
    )
    calib = [
        (
            ["cong a b a c", "coll b c d"],
            {"a": (0.0, 2.0), "b": (-1.0, 0.0), "c": (1.0, 0.0), "d": (3.0, 0.0)},
        )
    ]
    lifted_r1, _ = _spectator_parent_lifting([c1, c2], [], calib)
    assert len(lifted_r1) == 1
    assert lifted_r1[0].premises == ("cong p0 p1 p0 p2",)

    # 2. DDAR-closed locus dedup subsumes symmetric 2-pt rule under sym:1-pt, while keeping 2-root line-circle
    r1_mid = AuxRule(
        rule_id="r1_mid",
        premises=("cong p0 p1 p0 p2",),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        support=20,
        yield_per_trigger=5.0,
    )
    k2_sym = AuxRule(
        rule_id="k2_sym",
        premises=("cong p0 p1 p0 p2", "cong p0 p3 p0 p4"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        extra_aux=(("x1", ("midp x1 p3 p4",)),),
        support=5,
        yield_per_trigger=1.0,
    )
    r1_lc = AuxRule(
        rule_id="r1_lc",
        premises=("coll p0 p1 p2", "cong p2 p3 p2 p4"),
        aux_point="x0",
        construct=("coll p0 p2 x0", "cong p2 p4 p2 x0"),
        support=20,
        yield_per_trigger=5.0,
    )
    k2_roots = AuxRule(
        rule_id="aux2_c11817eeb233",
        premises=("coll p0 p1 p2", "cong p2 p3 p2 p4"),
        aux_point="x0",
        construct=("coll p0 p2 x0", "cong p2 p4 p2 x0"),
        extra_aux=(("x1", ("coll p0 p2 x1", "cong p2 p4 p2 x1")),),
        support=10,
        yield_per_trigger=2.0,
    )
    kept_r1, kept_rk = _self_witness_locus_dedup([r1_mid, r1_lc], [k2_sym, k2_roots])
    assert {r.rule_id for r in kept_rk} == {"aux2_c11817eeb233"}


def test_merge_aux_rules_by_premises_roundtrip(tmp_path):
    """Bijectively isomorphic 1-pt premise graphs merge losslessly and round-trip identically."""
    import json
    from newclid.discovery_experimental.aux_rules import (
        AuxRule,
        generate_aux_candidates,
        load_aux_rules,
        save_aux_rules,
    )

    r1 = AuxRule(
        rule_id="r_a",
        premises=("cong p0 p1 p0 p2", "perp p0 p1 p0 p2"),
        aux_point="x0",
        construct=("midp x0 p1 p2",),
        support=50,
        yield_per_trigger=3.0,
    )
    # Bijectively isomorphic premises (p0 <-> q2, p1 <-> q0, p2 <-> q1) with different construct
    r2 = AuxRule(
        rule_id="r_b",
        premises=("cong q0 q2 q1 q2", "perp q0 q2 q1 q2"),
        aux_point="x0",
        construct=("para q0 q2 q1 x0", "para q1 q2 q0 x0"),
        support=30,
        yield_per_trigger=2.0,
    )
    out = tmp_path / "merged.json"
    save_aux_rules([r1, r2], out, merge_premises=True)
    raw = json.loads(out.read_text())
    assert len(raw) == 1
    assert len(raw[0]["constructs"]) == 2

    loaded = load_aux_rules(out)
    assert len(loaded) == 2
    assert loaded[0].premises == loaded[1].premises

    coords = {"a": (0.0, 0.0), "b": (2.0, 0.0), "c": (0.0, 2.0)}
    prems = ["cong a b a c", "perp a b a c"]
    c_orig = generate_aux_candidates([r1, r2], prems, coords, top_k=8)
    c_merged = generate_aux_candidates(loaded, prems, coords, top_k=8)
    pts_orig = {(round(c[2][0], 3), round(c[2][1], 3)) for c in c_orig}
    pts_merged = {(round(c[2][0], 3), round(c[2][1], 3)) for c in c_merged}
    assert pts_orig == pts_merged == {(1.0, 1.0), (2.0, 2.0)}
