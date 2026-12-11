"""Core native matching regressions with and without shared indexes."""

import re

import pytest

from newclid.api import DDAR
from newclid.configs import load_solver_config


def solve(rules, premises, optimized, points=None):
    points = points or [
        ("a", 0.0, 0.0),
        ("b", -1.0, 0.0),
        ("c", 1.0, 0.0),
        ("d", 0.0, 1.0),
    ]
    config = {f"r{i:02d}": False for i in range(1000)}
    config.update(
        using_ar=False,
        targeted_ar=False,
        using_log=False,
        using_exp=False,
        verbose=False,
        allow_duplicate_points=False,
    )
    config.update(
        {
            name: optimized
            for name in (
                "custom_projection_index",
                "custom_shared_prefix",
                "custom_early_guards",
                "custom_bitset_plan",
                "custom_numeric_memo",
            )
        }
    )
    return DDAR.run_ddar_with_custom_theorems(
        "matching", points, premises, [("cong", ["a", "b", "a", "c"])], rules, 3, config
    )


def test_shared_indexes_preserve_logical_premises_and_guards():
    facts = [("midp", ["a", "b", "c"]), ("perp", ["a", "b", "a", "d"])]
    for naming in ("upper", "long"):
        for guard, expected in [("ncoll a b d", True), ("ncoll a b c", False)]:
            rules = [
                f"r{i}|midp a b c,perp a b a d|cong a b a c|{guard}" for i in range(3)
            ]

            def rename(m):
                return m[0].upper() if naming == "upper" else "point_" + m[0]

            rules = [re.sub(r"\b[abcd]\b", rename, r) for r in rules]
            for known in (False, True):
                results = [
                    solve(rules, facts if known else [], flag) for flag in (False, True)
                ]
                assert results[0] == results[1]
                assert results[0][0] == (known and expected)


def test_shared_prefix_does_not_reuse_another_rules_guard_acceptance():
    facts = [("midp", ["a", "b", "c"]), ("perp", ["a", "b", "a", "d"])]
    rules = [
        "valid|midp a b c,perp a b a d|perp a b a d|ncoll a b d",
        "invalid|midp a b c,perp a b a d|cong a b a c|ncoll a b c",
    ]
    assert not solve(rules, facts, True)[0]


def test_custom_rule_guards_still_reject_aliased_points():
    points = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0)]
    premises = [("perp", list("abac"))]
    goals = [("cong", list("abac"))]
    config = load_solver_config(
        using_ar=False, targeted_ar=False, using_log=False, using_exp=False
    )
    config.update({f"r{i:02d}": False for i in range(1000)})

    def solves(rule, settings):
        return DDAR.run_ddar_with_custom_theorems(
            "aliased_points", points, premises, goals, [rule], 3, settings
        )[0]

    four_variables = "four|perp A B C D|cong A B C D"
    assert solves(four_variables, config)
    assert not solves(four_variables, {**config, "allow_duplicate_points": False})
    distinct_segments = "|diff A C,diff A D,diff B C,diff B D"
    assert not solves(four_variables + distinct_segments, config)


def test_wide_rule_uses_the_non_bitset_fallback():
    body = ",".join(f"midp v{i} v{i + 1} v{i + 2}" for i in range(0, 66, 3))
    rule = f"wide|{body}|cong v0 v1 v0 v2"
    points = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0)]
    assert solve([rule], [], False, points) == solve([rule], [], True, points)


def test_wrong_predicate_width_does_not_index_past_a_relation_row():
    for body in ("coll A B C D", "coll " + " ".join(f"v{i}" for i in range(34))):
        for enabled in (False, True):
            assert not solve(
                [body.replace("coll ", "bad|coll ", 1) + "|cong A B A C"], [], enabled
            )[0]


def test_ratio_index_contains_the_native_tolerance_window():
    points = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0001)]
    premise = ("eqratio", ["a", "b", "a", "b", "a", "c", "a", "b"])
    goal = ("eqangle", ["b", "a", "b", "c", "c", "b", "c", "a"])
    rule = "isosceles|eqratio A B A B A C A B|eqangle B A B C C B C A"
    config = {f"r{i:02d}": False for i in range(1000)}
    config.update(
        using_ar=False,
        targeted_ar=False,
        using_log=False,
        using_exp=False,
        allow_duplicate_points=False,
        verbose=False,
    )
    for cached in (False, True):
        assert DDAR.run_ddar_with_custom_theorems(
            "ratio",
            points,
            [premise],
            [goal],
            [rule],
            3,
            {**config, "use_predicate_cache": cached},
        )[0]


def _twelve_point_diagram():
    # Orthogonal frame (a,b,c) rotated at p0..p3 plus extra distinct points so bf_cost > 8192 for 4 free vars.
    points = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 1.0, 1.0),
        ("e", 3.0, 0.0),
        ("f", 5.0, 0.0),
        ("g", 3.0, 2.0),
        ("h", 5.0, 2.0),
        ("i", 10.0, 1.3),
        ("j", 11.7, 2.9),
        ("k", 13.1, 4.7),
        ("l", 15.3, 0.4),
    ]
    return points


def _minimal_custom_config(**overrides):
    config = {f"r{i:02d}": False for i in range(1000)}
    config.update(
        using_ar=False,
        targeted_ar=False,
        using_log=False,
        using_exp=False,
        allow_duplicate_points=False,
        verbose=False,
    )
    config.update(overrides)
    return config


def test_lazy_eqangle_and_eqratio_match_brute_force_parity():
    points = _twelve_point_diagram()
    cfg_base = _minimal_custom_config()

    # (a) Half-bound eqangle with 4 free variables (12*11*10*9 = 11,880 > 8192).
    angle_half_ok = [
        "half_eqangle|perp A B A C,eqangle A B A C E F G H|perp E F G H",
    ]
    angle_facts = [
        ("perp", ["a", "b", "a", "c"]),
        ("eqangle", ["a", "b", "a", "c", "e", "f", "e", "g"]),
    ]
    r_angle_false = DDAR.run_ddar_with_custom_theorems(
        "half_eqangle_ok",
        points,
        angle_facts,
        [("perp", ["e", "f", "e", "g"])],
        angle_half_ok,
        3,
        {**cfg_base, "use_predicate_cache": False},
    )
    r_angle_true = DDAR.run_ddar_with_custom_theorems(
        "half_eqangle_ok",
        points,
        angle_facts,
        [("perp", ["e", "f", "e", "g"])],
        angle_half_ok,
        3,
        {**cfg_base, "use_predicate_cache": True},
    )
    assert r_angle_false[0] and r_angle_true[0]

    # (b) Half-bound eqratio with 4 free variables (bf_cost = 11,880 > 8192).
    ratio_half_ok = [
        "half_eqratio|cong A B A C,eqratio A B A C E F G H|cong E F G H",
    ]
    ratio_facts = [
        ("cong", ["a", "b", "a", "c"]),
        ("eqratio", ["a", "b", "a", "c", "e", "f", "e", "g"]),
    ]
    r_ratio_false = DDAR.run_ddar_with_custom_theorems(
        "half_eqratio_ok",
        points,
        ratio_facts,
        [("cong", ["e", "f", "e", "g"])],
        ratio_half_ok,
        3,
        {**cfg_base, "use_predicate_cache": False},
    )
    r_ratio_true = DDAR.run_ddar_with_custom_theorems(
        "half_eqratio_ok",
        points,
        ratio_facts,
        [("cong", ["e", "f", "e", "g"])],
        ratio_half_ok,
        3,
        {**cfg_base, "use_predicate_cache": True},
    )
    assert r_ratio_false[0] and r_ratio_true[0]

    # (c) Neither-half-bound only_deferred eqangle rule (4 variables, bf_cost = 11,880 > 8192).
    only_def_parallel = [
        "rect_angle|eqangle P Q Q R R S S P|perp P Q Q R",
    ]
    rect_facts = [("eqangle", ["a", "b", "b", "d", "d", "c", "c", "a"])]
    res_od_false = DDAR.run_ddar_with_custom_theorems(
        "only_def",
        points,
        rect_facts,
        [("perp", ["a", "b", "b", "d"])],
        only_def_parallel,
        3,
        {**cfg_base, "use_predicate_cache": False},
    )
    res_od_true = DDAR.run_ddar_with_custom_theorems(
        "only_def",
        points,
        rect_facts,
        [("perp", ["a", "b", "b", "d"])],
        only_def_parallel,
        3,
        {**cfg_base, "use_predicate_cache": True},
    )
    assert res_od_false[0] and res_od_true[0]

    # (d) Parallel-pair eqangle (s1 || s2, s3 || s4, s1 !|| s3 -> val == 0 / M_PI wrap!) with bf_cost > 8192.
    wrap_points = list(points)
    wrap_points[3] = ("d", 0.0, 2.0)  # vertical c->d
    wrap_points[5] = ("f", 5.0, -1e-12)  # nearly horizontal e->f (atan2 wrap)
    wrap_points[7] = ("h", 3.0, 4.0)  # vertical g->h
    par_rule = [
        "par_pair|perp A B C D,eqangle A B E F C D G H|para A B E F",
    ]
    par_facts = [
        ("perp", ["a", "b", "c", "d"]),
        ("eqangle", ["a", "b", "e", "f", "c", "d", "g", "h"]),
    ]
    res_par_false = DDAR.run_ddar_with_custom_theorems(
        "par_wrap",
        wrap_points,
        par_facts,
        [("para", ["a", "b", "e", "f"])],
        par_rule,
        3,
        {**cfg_base, "use_predicate_cache": False},
    )
    res_par_true = DDAR.run_ddar_with_custom_theorems(
        "par_wrap",
        wrap_points,
        par_facts,
        [("para", ["a", "b", "e", "f"])],
        par_rule,
        3,
        {**cfg_base, "use_predicate_cache": True},
    )
    assert res_par_false[0] and res_par_true[0]

    # (e) Tight-tolerance eqratio window with bf_cost > 8192: |ac|=1.0001 vs |ab|=1, |ef|=2, |eg|=2.
    tol_points = list(points)
    tol_points[2] = ("c", 0.0, 1.0001)
    tol_points[3] = ("d", 1.0, 1.0001)
    pts22 = tol_points + [(f"z{m}", 20.0 + m, 1.3 * m + 0.5) for m in range(10)]
    ratio_tol_22 = [
        "ratio_tol|cong E F E G,eqratio E F E G P Q P R|cong P Q P R",
    ]
    tol_facts = [
        ("cong", ["e", "f", "e", "g"]),
        ("eqratio", ["e", "f", "e", "g", "a", "b", "a", "c"]),
    ]
    for cached in (False, True):
        assert DDAR.run_ddar_with_custom_theorems(
            "ratio_tol_22",
            pts22,
            tol_facts,
            [("cong", ["a", "b", "a", "c"])],
            ratio_tol_22,
            3,
            {**cfg_base, "use_predicate_cache": cached},
        )[0]


def test_cyclic_and_circle_indexed_matching_and_plan_validation():
    points = [
        ("o", 0.0, 0.0),
        ("a", 1.0, 0.0),
        ("b", 0.0, 1.0),
        ("c", -1.0, 0.0),
        ("d", 0.0, -1.0),
        ("x", 3.0, 2.0),
        ("y", 4.0, 1.0),
    ]
    rules = [
        "cyc_circle|circle O A B C,cyclic A B C D,eqratio O A O D A B C D|cong O A O D",
    ]
    bank = DDAR.compile_custom_theorems(rules)
    facts = [
        ("circle", ["o", "a", "b", "c"]),
        ("cyclic", ["a", "b", "c", "d"]),
        ("eqratio", ["o", "a", "o", "d", "a", "b", "c", "d"]),
    ]
    goals = [("cong", ["o", "a", "o", "d"])]
    results = []
    for cached in (False, True):
        for proj in (False, True):
            for static_plan in (False, True):
                cfg = _minimal_custom_config(
                    use_predicate_cache=cached,
                    custom_projection_index=proj,
                    custom_static_plan=static_plan,
                    custom_validate_plan=True,
                )
                solved, _ = DDAR.run_ddar_with_compiled_theorems(
                    "cyc_circle", points, facts, goals, bank, 3, cfg
                )
                results.append(solved)
    assert all(results)


def test_neither_half_bound_three_free_vars_eqangle_and_eqratio_parity():
    # 23 points so 3 free variables span a neither-half-bound eqangle/eqratio (< 4 * half_table).
    extra = [(f"z{k}", 10.0 + k * 1.7, 0.3 + k * k * 0.41) for k in range(15)]
    pts_angle = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 1.0, 1.0),
        ("e", 2.0, 2.0),
        ("f", -1.0, 0.0),
        ("g", 0.0, 2.0),
        ("h", 5.0, 2.0),
    ] + extra

    angle_rules = [
        "nh_ang|perp A B A C,perp C D A C,eqangle A X B Y C Z D A|para X B Y Z",
    ]
    angle_facts = [
        ("perp", ["a", "b", "a", "c"]),
        ("perp", ["c", "d", "a", "c"]),
        ("eqangle", ["a", "e", "b", "f", "c", "g", "d", "a"]),
    ]
    res_angle_bf = DDAR.run_ddar_with_custom_theorems(
        "nh_ang",
        pts_angle,
        angle_facts,
        [("para", ["e", "b", "f", "g"])],
        angle_rules,
        3,
        _minimal_custom_config(use_predicate_cache=False),
    )
    res_angle_cached = DDAR.run_ddar_with_custom_theorems(
        "nh_ang",
        pts_angle,
        angle_facts,
        [("para", ["e", "b", "f", "g"])],
        angle_rules,
        3,
        _minimal_custom_config(use_predicate_cache=True),
    )
    assert res_angle_bf[0] and res_angle_bf == res_angle_cached

    pts_ratio = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 1.0, 1.0),
        ("e", 3.0, 0.0),
        ("f", 4.0, 0.0),
        ("g", 1.0, 2.0),
        ("h", 5.0, 2.0),
    ] + extra
    ratio_rules = [
        "nh_rat|perp A B A C,perp C D A C,eqratio A X B Y C Z D A|cong X Y A B",
    ]
    ratio_facts = [
        ("perp", ["a", "b", "a", "c"]),
        ("perp", ["c", "d", "a", "c"]),
        ("eqratio", ["a", "e", "b", "f", "c", "g", "d", "a"]),
    ]
    res_ratio_bf = DDAR.run_ddar_with_custom_theorems(
        "nh_rat",
        pts_ratio,
        ratio_facts,
        [("cong", ["e", "f", "a", "b"])],
        ratio_rules,
        3,
        _minimal_custom_config(use_predicate_cache=False),
    )
    res_ratio_cached = DDAR.run_ddar_with_custom_theorems(
        "nh_rat",
        pts_ratio,
        ratio_facts,
        [("cong", ["e", "f", "a", "b"])],
        ratio_rules,
        3,
        _minimal_custom_config(use_predicate_cache=True),
    )
    assert res_ratio_bf[0] and res_ratio_bf == res_ratio_cached


def test_canonical_early_dedup_collapses_symmetric_cyclic_theorems(capfd):
    import math

    angles = [0.0, 0.5, 1.1, 2.0, 3.3, 4.7]
    points = [(f"p{i}", math.cos(t), math.sin(t)) for i, t in enumerate(angles)]
    rules = [
        "cyc_a|cyclic p0 p1 p2 p3,cyclic p2 p3 p4 p5|cyclic p0 p1 p4 p5",
        "cyc_b|cyclic p3 p2 p1 p0,cyclic p5 p4 p3 p2|cyclic p5 p4 p1 p0",
    ]
    facts = [
        ("cyclic", ["p0", "p1", "p2", "p3"]),
        ("cyclic", ["p2", "p3", "p4", "p5"]),
    ]
    goals = [("cyclic", ["p0", "p1", "p4", "p5"])]

    solved_no_dedup, _ = DDAR.run_ddar_with_custom_theorems(
        "cyc_no_dedup",
        points,
        facts,
        goals,
        rules,
        3,
        _minimal_custom_config(
            custom_deduplicate_grounded_early=False,
            profile_custom_match=True,
        ),
    )
    err_no_dedup = capfd.readouterr().err
    m_no = re.search(r"\btheorems\s+(\d+)", err_no_dedup)
    assert m_no is not None
    count_no_dedup = int(m_no.group(1))

    solved_dedup, _ = DDAR.run_ddar_with_custom_theorems(
        "cyc_dedup",
        points,
        facts,
        goals,
        rules,
        3,
        _minimal_custom_config(
            custom_deduplicate_grounded_early=True,
            profile_custom_match=True,
        ),
    )
    err_dedup = capfd.readouterr().err
    m_yes = re.search(r"\btheorems\s+(\d+)", err_dedup)
    assert m_yes is not None
    count_dedup = int(m_yes.group(1))

    assert solved_no_dedup and solved_dedup
    assert count_dedup < count_no_dedup // 4


def test_compact_application_api_get_possible_goals_and_check_goals():
    points = [
        ("a", 0.0, 1.0),
        ("b", -1.0, 0.0),
        ("c", 1.0, 0.0),
        ("m", 0.0, 0.0),
    ]
    premises = [("midp", ["m", "b", "c"]), ("perp", ["a", "m", "b", "c"])]
    cfg = load_solver_config()
    possible = DDAR.get_possible_goals("compact_app", points, premises, cfg)
    assert len(possible) > 0

    solved_idx, pending_apps = DDAR.check_goals(
        "compact_app",
        points,
        premises,
        [("cong", ["a", "b", "a", "c"]), ("midp", ["m", "b", "c"])],
        5,
        cfg,
        need_applications=True,
    )
    assert 0 in solved_idx and 1 in solved_idx
    assert isinstance(pending_apps, list)
    for app in pending_apps:
        assert app.premises and app.conclusions
        assert all(idx < len(app.premises) for idx in app.proved_premises)


def test_isolated_segment_eqratio_and_eqangle_parity():
    extra = [(f"z{k}", 10.0 + k * 1.9, 0.7 + k * k * 0.37) for k in range(7)]

    ratio_points = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 2.0, 0.0),
        ("e", 4.0, 0.0),
        ("x", 2.0, 1.0),
        ("y", 1.5, 1.5),
    ] + extra
    ratio_rules = [
        "iso_rat|cong A B A C,eqratio X Y B C A D A E|para X Y B C",
    ]
    ratio_facts = [
        ("cong", ["a", "b", "a", "c"]),
        ("eqratio", ["x", "y", "b", "c", "a", "d", "a", "e"]),
    ]
    res_rat_bf = DDAR.run_ddar_with_custom_theorems(
        "iso_rat",
        ratio_points,
        ratio_facts,
        [("para", ["x", "y", "b", "c"])],
        ratio_rules,
        3,
        _minimal_custom_config(use_predicate_cache=False),
    )
    res_rat_cached = DDAR.run_ddar_with_custom_theorems(
        "iso_rat",
        ratio_points,
        ratio_facts,
        [("para", ["x", "y", "b", "c"])],
        ratio_rules,
        3,
        _minimal_custom_config(use_predicate_cache=True),
    )
    assert res_rat_bf[0] and res_rat_bf == res_rat_cached

    # target slope crosses 0 / pi wraparound: theta(bc)=3pi/4, theta(ad)=pi/4, theta(ae)=0 => theta(xy)=0.
    angle_points = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 2.0, 2.0),
        ("e", 3.0, 0.0),
        ("x", 4.0, 1.0),
        ("y", 7.0, 1.0),
    ] + extra
    angle_rules = [
        "iso_ang|cong A B A C,eqangle X Y B C A D A E|para X Y A E",
    ]
    angle_facts = [
        ("cong", ["a", "b", "a", "c"]),
        ("eqangle", ["x", "y", "b", "c", "a", "d", "a", "e"]),
    ]
    res_ang_bf = DDAR.run_ddar_with_custom_theorems(
        "iso_ang",
        angle_points,
        angle_facts,
        [("para", ["x", "y", "a", "e"])],
        angle_rules,
        3,
        _minimal_custom_config(use_predicate_cache=False),
    )
    res_ang_cached = DDAR.run_ddar_with_custom_theorems(
        "iso_ang",
        angle_points,
        angle_facts,
        [("para", ["x", "y", "a", "e"])],
        angle_rules,
        3,
        _minimal_custom_config(use_predicate_cache=True),
    )
    assert res_ang_bf[0] and res_ang_bf == res_ang_cached


def test_neither_half_bound_shared_vertex_eqangle_and_eqratio_parity():
    points = [
        ("a", 0.0, 0.0),
        ("b", 2.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 5.0, 0.0),
        ("e", 5.0, 1.0),
        ("f", 7.0, 0.0),
    ] + [(f"z{k}", 15.0 + k * 2.1, 1.3 + k * k * 0.43) for k in range(6)]
    rules = [
        "sas_sim|eqangle P A P B Q R R S,eqratio P A P B Q R R S|simtri P A B R Q S|ncoll P A B,ncoll R Q S",
    ]
    facts = [
        ("eqangle", ["a", "b", "a", "c", "f", "d", "d", "e"]),
        ("eqratio", ["a", "b", "a", "c", "f", "d", "d", "e"]),
    ]
    goals = [("simtri", ["a", "b", "c", "d", "f", "e"])]
    res_bf = DDAR.run_ddar_with_custom_theorems(
        "sas_sim",
        points,
        facts,
        goals,
        rules,
        3,
        _minimal_custom_config(use_predicate_cache=False),
    )
    res_cached = DDAR.run_ddar_with_custom_theorems(
        "sas_sim",
        points,
        facts,
        goals,
        rules,
        3,
        _minimal_custom_config(use_predicate_cache=True),
    )
    assert res_bf[0] and res_bf == res_cached


def test_compiled_early_guards_plan_and_empty_index_fast_skip_parity():
    points = [
        ("a", 0.0, 0.0),
        ("b", 0.7, 0.0),
        ("c", 2.0, 0.0),
        ("e", 0.5, 1.0),
        ("f", 2.5, 1.0),
    ]
    # Include rules with early guards (diff, ncoll, npara, angle_defined) and an absent indexed predicate (circle, midp).
    rules = [
        "coll_para|coll A B C,para A E C F|para A B E F|diff A C,ncoll A B E,npara A B A E",
        "ang_guard|coll A B C,cong A E B F|para A E B F|diff A B,angle_defined A B C E A E B F",
        "absent_midp|midp A B C,coll A B C|para A E B F|diff A E",
        "absent_circle|circle A B C E,cong A B A C|para B C E F|diff B C",
    ]
    facts = [
        ("coll", ["a", "b", "c"]),
        ("para", ["a", "e", "c", "f"]),
        ("cong", ["a", "e", "b", "f"]),
    ]
    goals = [("para", ["a", "b", "e", "f"])]

    compiled = DDAR.compile_custom_theorems(rules)
    cfg_validate = _minimal_custom_config(
        use_predicate_cache=True,
        custom_validate_plan=True,
    )
    res_bf = DDAR.run_ddar_with_custom_theorems(
        "fast_skip_bf",
        points,
        facts,
        goals,
        rules,
        3,
        _minimal_custom_config(use_predicate_cache=False),
    )
    res_compiled = DDAR.run_ddar_with_compiled_theorems(
        "fast_skip_compiled",
        points,
        facts,
        goals,
        compiled,
        3,
        cfg_validate,
    )
    assert res_compiled[0]
    assert res_compiled == res_bf


def test_contri_contrir_indexed_parity_and_empty_fast_skip():
    # Keep point count at 9 so use_predicate_cache=False (6-var brute force) completes in ~20ms.
    points = [
        ("a0", 0.0, 0.0),
        ("a1", 3.0, 0.0),
        ("a2", 0.0, 4.0),
        # Disjoint same-orientation 3-4-5 right triangle
        ("b0", 10.0, 0.0),
        ("b1", 13.0, 0.0),
        ("b2", 10.0, 4.0),
        # Shared-edge opposite-orientation 3-4-5 triangle (shares a0, a1)
        ("c2", 0.0, -4.0),
        # Shared-vertex (a0) same-orientation 3-4-5 triangle (rotated 90 deg)
        ("d1", 0.0, 3.0),
        ("d2", -4.0, 0.0),
    ]
    facts = [
        ("cong", ["a0", "a1", "b0", "b1"]),
        ("contri", ["a0", "a1", "a2", "b0", "b1", "b2"]),
        ("contri", ["a0", "a1", "a2", "a0", "d1", "d2"]),
        ("contrir", ["a0", "a1", "a2", "a0", "a1", "c2"]),
    ]
    goals = [
        ("cong", ["a0", "a2", "b0", "b2"]),
        ("cong", ["a1", "a2", "d1", "d2"]),
        ("cong", ["a1", "a2", "a1", "c2"]),
    ]
    rules = [
        "r_contri|cong p0 p1 p3 p4, contri p0 p1 p2 p3 p4 p5|cong p0 p2 p3 p5|diff p0 p1, diff p0 p2, diff p1 p2, ncoll p0 p1 p2, ncoll p3 p4 p5",
        "r_contri_shared|contri p0 p1 p2 p0 p3 p4|cong p1 p2 p3 p4|ncoll p0 p1 p2, ncoll p0 p3 p4",
        "r_contrir_edge|contrir p0 p1 p2 p0 p1 p3|cong p1 p2 p1 p3|ncoll p0 p1 p2, ncoll p0 p1 p3",
    ]
    res_cached = DDAR.run_ddar_with_custom_theorems(
        "contri_cached",
        points,
        facts,
        goals,
        rules,
        1,
        _minimal_custom_config(use_predicate_cache=True),
    )
    res_bf = DDAR.run_ddar_with_custom_theorems(
        "contri_bf",
        points,
        facts,
        goals,
        rules,
        1,
        _minimal_custom_config(use_predicate_cache=False),
    )

    def _sorted_trace(res):
        return res[0], sorted(
            (tuple(tokens), tuple(map(tuple, deps)), reason)
            for tokens, deps, reason in res[1]
        )

    assert res_cached[0]
    assert _sorted_trace(res_cached) == _sorted_trace(res_bf)

    # Disjoint opposite-orientation reflection + isosceles self-reflection + scaled non-congruent distractor
    ref_points = [
        ("a0", 0.0, 0.0),
        ("a1", 3.0, 0.0),
        ("a2", 0.0, 4.0),
        ("r0", 10.0, 0.0),
        ("r1", 13.0, 0.0),
        ("r2", 10.0, -4.0),
        # Isosceles self-congruent under opposite orientation (m0 m1 m2 ≅r m0 m2 m1)
        ("m0", 40.0, 5.0),
        ("m1", 39.0, 0.0),
        ("m2", 41.0, 0.0),
    ]
    ref_rules = [
        "r_contrir|contrir p0 p1 p2 p3 p4 p5|cong p1 p2 p4 p5|ncoll p0 p1 p2, ncoll p3 p4 p5",
        "r_contrir_iso|contrir p0 p1 p2 p0 p2 p1|cong p0 p1 p0 p2|ncoll p0 p1 p2",
    ]
    ref_facts = [
        ("contrir", ["a0", "a1", "a2", "r0", "r1", "r2"]),
        ("contrir", ["m0", "m1", "m2", "m0", "m2", "m1"]),
    ]
    ref_goals = [
        ("cong", ["a1", "a2", "r1", "r2"]),
        ("cong", ["m0", "m1", "m0", "m2"]),
    ]
    res_ref_cached = DDAR.run_ddar_with_custom_theorems(
        "contrir_cached",
        ref_points,
        ref_facts,
        ref_goals,
        ref_rules,
        1,
        _minimal_custom_config(use_predicate_cache=True),
    )
    res_ref_bf = DDAR.run_ddar_with_custom_theorems(
        "contrir_bf",
        ref_points,
        ref_facts,
        ref_goals,
        ref_rules,
        1,
        _minimal_custom_config(use_predicate_cache=False),
    )
    assert res_ref_cached[0]
    assert _sorted_trace(res_ref_cached) == _sorted_trace(res_ref_bf)

    # Similar (2x) non-congruent right triangle (6-8-10) must not match contri
    sim_points = [
        ("a0", 0.0, 0.0),
        ("a1", 3.0, 0.0),
        ("a2", 0.0, 4.0),
        ("s0", 20.0, 0.0),
        ("s1", 26.0, 0.0),
        ("s2", 20.0, 8.0),
    ]
    res_sim_only = DDAR.run_ddar_with_custom_theorems(
        "contri_excludes_sim",
        sim_points,
        [("cong", ["a0", "a1", "s0", "s1"])],
        [("cong", ["a0", "a2", "s0", "s2"])],
        rules,
        1,
        _minimal_custom_config(use_predicate_cache=True),
    )
    assert not res_sim_only[0]

    # Empty-index fast skip when no congruent triangles exist in the diagram
    no_con_points = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 2.0),
        ("p3", 5.0, 0.0),
        ("p4", 8.0, 0.0),
        ("p5", 5.0, 4.0),
    ]
    res_empty_cached = DDAR.run_ddar_with_custom_theorems(
        "contri_empty_cached",
        no_con_points,
        [],
        [("cong", ["p0", "p1", "p3", "p4"])],
        rules + ref_rules,
        1,
        _minimal_custom_config(use_predicate_cache=True),
    )
    res_empty_bf = DDAR.run_ddar_with_custom_theorems(
        "contri_empty_bf",
        no_con_points,
        [],
        [("cong", ["p0", "p1", "p3", "p4"])],
        rules + ref_rules,
        1,
        _minimal_custom_config(use_predicate_cache=False),
    )
    assert not res_empty_cached[0]
    assert res_empty_cached == res_empty_bf


def test_custom_skip_problem_name_excludes_self_rule():
    points = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 2.0, 0.0),
        ("d", 0.0, 1.0),
    ]
    facts = [("cong", ["a", "b", "a", "d"])]
    compiled = DDAR.compile_custom_theorems(
        [
            "self_rule|cong p0 p1 p0 p2|perp p0 p1 p0 p2|diff p0 p1, diff p0 p2, diff p1 p2",
            "other_rule|cong p0 p1 p0 p2|eqangle p0 p1 p1 p2 p1 p2 p0 p2|diff p0 p1, diff p0 p2, diff p1 p2",
        ]
    )
    res_skip = DDAR.run_ddar_with_compiled_theorems(
        "self_rule",
        points,
        facts,
        [("perp", ["a", "b", "a", "d"])],
        compiled,
        1,
        _minimal_custom_config(
            use_predicate_cache=True,
            custom_skip_problem_name=True,
        ),
    )
    assert not res_skip[0]

    res_other = DDAR.run_ddar_with_compiled_theorems(
        "self_rule",
        points,
        facts,
        [("eqangle", ["a", "b", "b", "d", "b", "d", "a", "d"])],
        compiled,
        1,
        _minimal_custom_config(
            use_predicate_cache=True,
            custom_skip_problem_name=True,
        ),
    )
    assert res_other[0]
    assert any(reason == "other_rule" for _, _, reason in res_other[1])

    res_keep = DDAR.run_ddar_with_compiled_theorems(
        "self_rule",
        points,
        facts,
        [("perp", ["a", "b", "a", "d"])],
        compiled,
        1,
        _minimal_custom_config(
            use_predicate_cache=True,
            custom_skip_problem_name=False,
        ),
    )
    assert res_keep[0]
    assert any(reason == "self_rule" for _, _, reason in res_keep[1])


def test_static_plan_validation_mixed_indexed_and_unindexed_predicates():
    # Diagram has a right triangle, midpoint, circle/cyclic, and similar/congruent triangles
    # so all 11 indexed predicates + eqangle/eqratio can participate in mixed rules.
    points = [
        ("o", 0.0, 0.0),
        ("a", 5.0, 0.0),
        ("b", 0.0, 5.0),
        ("c", -5.0, 0.0),
        ("d", 0.0, -5.0),
        ("e", 20.0, 0.0),
        ("f", 25.0, 0.0),
        ("g", 20.0, 5.0),
        ("m", 2.5, 2.5),
    ]
    facts = [
        ("coll", ["a", "o", "c"]),
        ("midp", ["m", "a", "b"]),
        ("perp", ["a", "o", "b", "o"]),
        ("cong", ["a", "b", "b", "c"]),
        ("para", ["a", "b", "c", "d"]),
        ("cyclic", ["a", "b", "c", "d"]),
        ("circle", ["o", "a", "b", "c"]),
        ("simtri", ["o", "a", "b", "e", "f", "g"]),
        ("contri", ["o", "a", "b", "e", "f", "g"]),
        ("eqangle", ["o", "a", "a", "b", "e", "f", "f", "g"]),
        ("eqratio", ["o", "a", "a", "b", "e", "f", "f", "g"]),
    ]
    rules = [
        (
            "mixed_rule|coll A O C,midp M A B,perp A O B O,cong A B B C,para A B C D,"
            "cyclic A B C D,circle O A B C,simtri O A B E F G,contri O A B E F G,"
            "eqangle O A A B E F F G,eqratio O A A B E F F G|"
            "cong O A O D|diff M E,ncoll O A B"
        ),
        (
            "missing_index_order|circle A B C D,coll A O C,eqangle O A A B E F F G|"
            "cong A B E F"
        ),
    ]
    compiled = DDAR.compile_custom_theorems(rules)
    goals = [("cong", ["o", "a", "o", "d"])]
    for bound_checks_first in (False, True):
        for cached in (False, True):
            cfg = _minimal_custom_config(
                use_predicate_cache=cached,
                custom_bound_checks_first=bound_checks_first,
                custom_validate_plan=True,
                custom_static_plan=True,
            )
            solved, _ = DDAR.run_ddar_with_compiled_theorems(
                "validate_mixed", points, facts, goals, compiled, 1, cfg
            )
            assert solved


def test_required_index_bitmask_fast_skip_parity():
    # Collinear-only 4-point diagram with asymmetric spacings: no circle/cyclic/midp/triangles.
    points = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 3.1, 0.0),
        ("d", 7.3, 0.0),
    ]
    facts = [("coll", ["a", "b", "c"])]
    rules = [
        # Must be skipped cleanly when circle / contri indices are empty
        "skip_circle|circle P0 P1 P2 P3,coll P0 P1 P2|coll P0 P1 P3|diff P0 P3",
        "skip_contri|contri P0 P1 P2 P3 P4 P5|coll P0 P1 P3|ncoll P0 P1 P2,ncoll P3 P4 P5",
        # Repeated args on circle / identical ordered triple on contri must preserve brute-force parity
        "degen_circle|circle P0 P0 P1 P2,coll P0 P1 P2|coll P0 P1 P3",
        "valid_coll|coll P0 P1 P2,coll P1 P2 P3|coll P0 P1 P3|diff P0 P3",
    ]
    compiled = DDAR.compile_custom_theorems(rules)
    goals = [("coll", ["a", "b", "d"])]
    for active_facts, expected in (
        ([], False),
        (facts + [("coll", ["b", "c", "d"])], True),
    ):
        res_bf = DDAR.run_ddar_with_custom_theorems(
            "bitmask_bf",
            points,
            active_facts,
            goals,
            rules,
            1,
            _minimal_custom_config(use_predicate_cache=False),
        )
        res_cached = DDAR.run_ddar_with_compiled_theorems(
            "bitmask_cached",
            points,
            active_facts,
            goals,
            compiled,
            1,
            _minimal_custom_config(use_predicate_cache=True),
        )
        assert res_bf[0] is expected
        assert res_cached == res_bf


def test_early_sameclock_sameside_nperp_guards_plan_validation_parity():
    points = [
        ("a", 0.0, 0.0),
        ("b", 4.0, 0.0),
        ("c", 1.0, 3.0),
        ("d", 10.0, 0.0),
        ("e", 14.0, 0.0),
        ("f", 11.0, 3.0),
        ("g", 11.0, -3.0),
        ("h", 9.0, 3.0),
        ("m", 10.0, 3.0),
    ]
    facts = [
        ("cong", ["a", "b", "d", "e"]),
        ("cong", ["a", "c", "d", "f"]),
        ("cong", ["a", "c", "d", "g"]),
        ("cong", ["a", "c", "d", "h"]),
        ("cong", ["a", "c", "d", "m"]),
    ]
    cases = [
        ("sameclock P0 P1 P2 P3 P4 P5", [("cong", ["b", "c", "e", "f"])], True),
        ("sameclock P0 P1 P2 P3 P4 P5", [("cong", ["b", "c", "e", "g"])], False),
        ("sameside P0 P1 P2 P3 P4 P5", [("cong", ["b", "c", "e", "f"])], True),
        ("nsameside P0 P1 P2 P3 P4 P5", [("cong", ["b", "c", "e", "f"])], False),
        ("nperp P3 P4 P3 P5", [("cong", ["b", "c", "e", "f"])], True),
        ("nperp P3 P4 P3 P5", [("cong", ["b", "c", "e", "m"])], False),
    ]
    for guard, goals, expected in cases:
        rules = [f"guarded|cong P0 P1 P3 P4,cong P0 P2 P3 P5|cong P1 P2 P4 P5|{guard}"]
        compiled = DDAR.compile_custom_theorems(rules)
        for early_guards in (False, True):
            for static_plan in (False, True):
                cfg = _minimal_custom_config(
                    custom_early_guards=early_guards,
                    custom_static_plan=static_plan,
                    custom_validate_plan=True,
                )
                solved, _ = DDAR.run_ddar_with_compiled_theorems(
                    "early_guards_parity", points, facts, goals, compiled, 1, cfg
                )
                assert solved is expected


def test_empty_simple_index_skip_under_allow_duplicate_points_parity():
    collinear_points = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 3.1, 0.0),
        ("d", 7.3, 0.0),
    ]
    rules = [
        "skip_circle|circle P0 P1 P2 P3,coll P0 P1 P2|coll P0 P1 P3|diff P0 P3",
        "skip_midp|midp P0 P1 P2,coll P0 P1 P2|coll P0 P1 P3|diff P0 P3",
        "skip_cyclic|cyclic P0 P1 P2 P3|coll P0 P1 P3|diff P0 P3",
        "valid_coll|coll P0 P1 P2,coll P1 P2 P3|coll P0 P1 P3|diff P0 P3",
    ]
    compiled = DDAR.compile_custom_theorems(rules)
    goals = [("coll", ["a", "b", "d"])]
    for active_facts, expected in (
        ([], False),
        ([("coll", ["a", "b", "c"]), ("coll", ["b", "c", "d"])], True),
    ):
        res_bf = DDAR.run_ddar_with_custom_theorems(
            "dup_simple_bf",
            collinear_points,
            active_facts,
            goals,
            rules,
            1,
            _minimal_custom_config(
                allow_duplicate_points=True, use_predicate_cache=False
            ),
        )
        res_cached = DDAR.run_ddar_with_compiled_theorems(
            "dup_simple_cached",
            collinear_points,
            active_facts,
            goals,
            compiled,
            1,
            _minimal_custom_config(
                allow_duplicate_points=True, use_predicate_cache=True
            ),
        )
        assert res_bf[0] is expected
        assert res_cached == res_bf

    tri_points = [("a", 0.0, 0.0), ("b", 3.0, 0.0), ("c", 0.0, 4.0)]
    tri_facts = [("perp", ["a", "b", "a", "c"])]
    tri_rules = ["self_sim|simtri P0 P1 P2 P3 P4 P5,perp P0 P1 P0 P2|cong P0 P1 P3 P4"]
    tri_compiled = DDAR.compile_custom_theorems(tri_rules)
    tri_goals = [("cong", ["a", "b", "a", "b"])]
    res_tri_bf = DDAR.run_ddar_with_custom_theorems(
        "dup_simtri_bf",
        tri_points,
        tri_facts,
        tri_goals,
        tri_rules,
        1,
        _minimal_custom_config(allow_duplicate_points=True, use_predicate_cache=False),
    )
    res_tri_cached = DDAR.run_ddar_with_compiled_theorems(
        "dup_simtri_cached",
        tri_points,
        tri_facts,
        tri_goals,
        tri_compiled,
        1,
        _minimal_custom_config(allow_duplicate_points=True, use_predicate_cache=True),
    )
    assert res_tri_cached == res_tri_bf


def test_implied_ne_idx_and_trivial_conclusion_filtering_parity(capfd):
    c8_like = (
        "c8_like|cong P0 P2 P0 P5,cong P1 P2 P1 P4,cong P1 P4 P1 P5,cong P3 P6 P3 P7|"
        "cong P2 P7 P5 P7,eqangle P2 P7 P3 P7 P5 P7 P3 P7|"
        "sameclock P0 P1 P2 P0 P1 P5,ncoll P0 P1 P2,ncoll P0 P1 P5"
    )
    ba6_like = (
        "ba6_like|cong P0 P2 P0 P3,cong P0 P2 P0 P4,cong P1 P2 P1 P3,"
        "eqratio P3 P5 P5 P7 p6 P8 P5 p6|"
        "eqratio P4 P5 P5 P7 p6 P8 P5 p6|"
        "sameclock P0 P3 P5 P0 P4 P5,ncoll P0 P3 P5,ncoll P0 P4 P5"
    ).replace("p6", "P6")

    points_distinct = [
        ("o", 1.0, 0.0),
        ("p", -1.0, 0.0),
        ("x", 0.0, 1.0),
        ("u", 0.0, -1.0),
        ("q", 3.0, 1.0),
        ("r", 0.0, 4.0),
        ("s", 3.0, 1.0 + 18.0**0.5),
    ]
    facts_distinct = [
        ("cong", ["o", "x", "o", "u"]),
        ("cong", ["p", "x", "p", "u"]),
        ("cong", ["q", "r", "q", "s"]),
    ]
    compiled_c8 = DDAR.compile_custom_theorems([c8_like, ba6_like])
    capfd.readouterr()
    solved_off, _ = DDAR.run_ddar_with_compiled_theorems(
        "trivial_off",
        points_distinct,
        facts_distinct,
        [("perp", ["o", "p", "x", "u"])],
        compiled_c8,
        1,
        _minimal_custom_config(
            allow_duplicate_points=True,
            custom_implied_nontrivial_checks=False,
            custom_filter_trivial_conclusions=False,
            debug_custom_match=True,
        ),
    )
    out_off = capfd.readouterr().out
    solved_on, _ = DDAR.run_ddar_with_compiled_theorems(
        "trivial_on",
        points_distinct,
        facts_distinct,
        [("perp", ["o", "p", "x", "u"])],
        compiled_c8,
        1,
        _minimal_custom_config(
            allow_duplicate_points=True,
            custom_implied_nontrivial_checks=True,
            custom_filter_trivial_conclusions=True,
            debug_custom_match=True,
        ),
    )
    out_on = capfd.readouterr().out
    assert solved_off is False and solved_on is False
    assert "c8_like x" in out_off
    assert "theorems=0" in out_on

    # Coincident distinct-index points (x and y both at (0, 1)) must still match.
    points_eqpt = [
        ("o", 1.0, 0.0),
        ("p", -1.0, 0.0),
        ("x", 0.0, 1.0),
        ("y", 0.0, 1.0),
        ("u", 0.0, -1.0),
        ("q", 3.0, 1.0),
        ("r", 0.0, 3.0),
    ]
    facts_eqpt = [
        ("cong", ["o", "x", "o", "y"]),
        ("cong", ["p", "x", "p", "u"]),
        ("cong", ["p", "u", "p", "y"]),
        ("cong", ["q", "r", "q", "u"]),
    ]
    solved_eqpt, _ = DDAR.run_ddar_with_compiled_theorems(
        "eqpt_survives",
        points_eqpt,
        facts_eqpt,
        [("cong", ["x", "r", "y", "r"])],
        DDAR.compile_custom_theorems([c8_like]),
        1,
        _minimal_custom_config(allow_duplicate_points=True),
    )
    assert solved_eqpt is True


def test_short_rule_index_parity_with_python_index(monkeypatch):
    pytest.importorskip("sympy")
    from newclid.discovery_experimental.compression.short_reduction import (
        ShortDerivationIndex,
    )
    from newclid.discovery_experimental.compression.model import Rule

    # Multi-step chain + symmetries (sameclock, eqangle, eqratio, simtri) + multiplicity
    rules = [
        Rule(
            "r_sc",
            ("sameclock p0 p1 p2 p3 p4 p5",),
            ("cong p0 p1 p3 p4",),
            (),
        ),
        Rule(
            "r_two_cong",
            ("cong p0 p1 p2 p3", "cong p4 p5 p0 p1"),
            ("perp p0 p1 p2 p3",),
            (),
        ),
        Rule(
            "r_eqa",
            ("perp p0 p1 p2 p3", "eqratio p0 p1 p2 p3 p4 p5 p0 p2"),
            ("eqangle p0 p1 p2 p3 p4 p5 p0 p2",),
            (),
        ),
        Rule(
            "r_sim",
            ("simtri p0 p1 p2 p3 p4 p5", "eqangle p0 p1 p2 p3 p4 p5 p0 p2"),
            ("midp p0 p1 p2",),
            (),
        ),
        Rule(
            "r_excluded",
            ("sameclock p0 p1 p2 p3 p4 p5",),
            ("coll p0 p1 p2",),
            (),
        ),
    ]
    native_idx = ShortDerivationIndex(rules, max_premises=4, rounds=4, match_budget=256)
    assert native_idx._native_index is not None

    monkeypatch.setattr(ShortDerivationIndex, "_build_native", lambda self: False)
    py_idx = ShortDerivationIndex(rules, max_premises=4, rounds=4, match_budget=256)
    assert py_idx._native_index is None
    monkeypatch.undo()

    full_live = {r.name: r for r in rules}
    partial_live = {r.name: r for r in rules if r.name != "r_excluded"}
    tracked_live = dict(partial_live)
    native_idx.set_clean_live(full_live)
    native_idx.track_live(tracked_live)

    target_ok = Rule(
        "target_ok",
        (
            "sameclock b c a e f d",
            "cong g h a b",
            "eqratio a b d e g h a d",
            "simtri a b d e g h",
        ),
        ("midp a b d",),
        (),
    )
    n_proof = native_idx.find(target_ok, full_live, candidate_limit=128, fact_limit=24)
    p_proof = py_idx.find(target_ok, full_live, candidate_limit=128, fact_limit=24)
    assert n_proof is not None and p_proof is not None

    # Excluded via track_live and fallback dict / mark_stale
    excl_target = Rule("t_excl", ("sameclock a b c d e f",), ("coll a b c",), ())
    assert native_idx.find(excl_target, partial_live, candidate_limit=64) is None
    assert native_idx.find(excl_target, tracked_live, candidate_limit=64) is None
    assert py_idx.find(excl_target, partial_live, candidate_limit=64) is None
    native_idx.mark_stale("r_sc")
    assert native_idx.find(target_ok, tracked_live, candidate_limit=64) is None

    # Body count multiplicity must reject 1 copy of cong
    dup_target = Rule("t_dup", ("cong a b c d",), ("perp a b c d",), ())
    assert native_idx.find(dup_target, full_live, candidate_limit=64) is None
    assert py_idx.find(dup_target, full_live, candidate_limit=64) is None

    # Tiny match_budget stops cleanly
    tight_idx = ShortDerivationIndex(rules, max_premises=4, rounds=4, match_budget=1)
    assert tight_idx.find(dup_target, full_live, candidate_limit=64) is None

    # Direct & split-heads (`find_all_heads`)
    multi_head = Rule(
        "t_heads",
        (
            "sameclock a b c d e f",
            "cong g h a b",
            "eqratio a b d e g h a d",
            "simtri a b d e g h",
        ),
        ("cong a b d e", "midp a b d"),
        (),
    )
    assert (
        native_idx.find_all_heads(multi_head, full_live, candidate_limit=64) is not None
    )
    assert py_idx.find_all_heads(multi_head, full_live, candidate_limit=64) is not None


def test_short_rule_index_native_failed_at_retries_on_domain_change():
    pytest.importorskip("sympy")
    from newclid.discovery_experimental.compression.short_reduction import (
        ShortDerivationIndex,
    )
    from newclid.discovery_experimental.compression.model import Rule

    # a_maker matches round 1 but only yields already-known cong b c d e (recorded in failed_at);
    # z_unlock adds cong a y a z so a_maker retries after cong domain changes and succeeds.
    retry_rules = [
        Rule(
            "a_maker",
            ("cong p0 p1 p0 p2", "cong p0 p3 p0 p4"),
            ("cong p1 p2 p3 p4",),
            (),
        ),
        Rule("z_unlock", ("midp p0 p1 p2",), ("cong p0 p1 p0 p2",), ()),
    ]
    idx = ShortDerivationIndex(retry_rules, max_premises=4, rounds=3, match_budget=64)
    assert idx._native_index is not None
    live = {r.name: r for r in retry_rules}
    target = Rule(
        "t_retry",
        ("cong a b a c", "cong a d a e", "cong b c d e", "midp a y z"),
        ("cong b c y z",),
        (),
    )
    proof = idx.find(target, live, candidate_limit=64, fact_limit=12)
    assert proof is not None


def test_ddar_hard_timeout_seconds_exits_promptly():
    import time

    points = _twelve_point_diagram()
    facts = [
        ("coll", ["a", "b", "c"]),
        ("coll", ["d", "e", "f"]),
        ("perp", ["a", "b", "a", "d"]),
        ("eqangle", ["a", "b", "a", "c", "e", "f", "e", "g"]),
        ("eqratio", ["a", "b", "a", "c", "d", "e", "d", "f"]),
        ("cong", ["a", "b", "a", "d"]),
    ]
    heavy_rules = [
        f"heavy_{i}|coll p0 p1 p2, eqangle p0 p1 p3 p4 p5 p6 p7 p8, eqratio p0 p1 p2 p3 p4 p5 p6 p7|perp p0 p1 p2 p3|"
        for i in range(40)
    ]
    heavy_rules.append("easy|coll p0 p1 p2, cong p0 p1 p0 p3|perp p0 p1 p0 p3|")
    compiled = DDAR.compile_custom_theorems(heavy_rules)
    cfg = _minimal_custom_config(use_predicate_cache=True)

    started = time.monotonic()
    solved_to, _ = DDAR.run_ddar_with_compiled_theorems(
        "timeout_test",
        points,
        facts,
        [("cong", ["g", "h", "i", "j"])],
        compiled,
        3,
        cfg,
        timeout_seconds=0.02,
    )
    elapsed = time.monotonic() - started
    assert not solved_to
    assert elapsed < 0.5

    solved_ok, _ = DDAR.run_ddar_with_compiled_theorems(
        "no_timeout_test",
        [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 2.0, 0.0), ("d", 0.0, 1.0)],
        [("coll", ["a", "b", "c"]), ("cong", ["a", "b", "a", "d"])],
        [("perp", ["a", "b", "a", "d"])],
        compiled,
        1,
        cfg,
        timeout_seconds=0.0,
    )
    assert solved_ok


def test_custom_combine_anchored_and_skip_full_bank():
    cfg_combine = _minimal_custom_config(
        use_predicate_cache=True,
        custom_combine_anchored=True,
        custom_skip_full_bank=True,
    )
    pts_perp = [
        ("a", -1.0, 0.0),
        ("b", 0.0, 0.0),
        ("c", 1.0, 0.0),
        ("d", 0.0, 1.0),
        ("e", 2.0, 0.0),
        ("f", 3.0, 0.0),
        ("g", 4.0, 0.0),
        ("h", 5.0, 0.0),
        ("i", 6.0, 0.0),
    ]
    chain_rules = DDAR.compile_custom_theorems(
        [
            "r_step1|midp p0 p1 p2, cong p0 p1 p0 p3|cong p0 p2 p0 p3|",
            (
                "r_step2|cong p0 p2 p0 p3, coll p1 p0 p2, coll p2 p4 p5,"
                " coll p4 p5 p6, coll p5 p6 p7, coll p6 p7 p8|perp p0 p2 p0 p3|"
            ),
        ]
    )
    solved_2step, trace_2step = DDAR.run_ddar_with_compiled_theorems(
        "combine_2step",
        pts_perp,
        [
            ("midp", ["b", "a", "c"]),
            ("cong", ["b", "a", "b", "d"]),
            ("coll", ["a", "b", "c"]),
            ("coll", ["c", "e", "f"]),
            ("coll", ["e", "f", "g"]),
            ("coll", ["f", "g", "h"]),
            ("coll", ["g", "h", "i"]),
        ],
        [("perp", ["b", "c", "b", "d"])],
        chain_rules,
        2,
        cfg_combine,
    )
    assert solved_2step
    assert any(reason == "r_step2" for _, _, reason in trace_2step)

    pts_unanch = [
        ("a", 0.0, 0.0),
        ("b", -2.0, 0.0),
        ("c", 0.0, 2.0),
        ("d", -2.0, 2.0),
        ("e", 0.0, 4.0),
        ("f", -2.0, 4.0),
        ("g", 0.0, 6.0),
        ("h", -2.0, 6.0),
        ("i", 2.0, 0.0),
    ]
    unanch_facts = [
        ("cong", ["a", "b", "c", "d"]),
        ("cong", ["c", "d", "e", "f"]),
        ("cong", ["e", "f", "g", "h"]),
        ("cong", ["g", "h", "i", "a"]),
    ]
    # 9-point non-goal rule has 4*2 < 9 so fact-anchor skips it; r_tail needs r_unanch first.
    unanch = DDAR.compile_custom_theorems(
        [
            (
                "r_unanch|cong p0 p1 p2 p3, cong p2 p3 p4 p5,"
                " cong p4 p5 p6 p7, cong p6 p7 p8 p0|coll p0 p1 p8|"
            ),
            (
                "r_tail|coll p0 p1 p8, cong p0 p1 p2 p3, cong p2 p3 p4 p5,"
                " cong p4 p5 p6 p7, cong p6 p7 p8 p0|midp p0 p1 p8|"
            ),
        ]
    )
    solved_skip, _ = DDAR.run_ddar_with_compiled_theorems(
        "skip_full",
        pts_unanch,
        unanch_facts,
        [("midp", ["a", "b", "i"])],
        unanch,
        2,
        cfg_combine,
    )
    assert not solved_skip

    cfg_full = _minimal_custom_config(use_predicate_cache=True)
    solved_full, _ = DDAR.run_ddar_with_compiled_theorems(
        "with_full",
        pts_unanch,
        unanch_facts,
        [("midp", ["a", "b", "i"])],
        unanch,
        2,
        cfg_full,
    )
    assert solved_full


def test_find_renamed_covered_indices_and_native_parity(monkeypatch):
    pytest.importorskip("sympy")
    import newclid.discovery_experimental.compression.coverage as cov
    from newclid.discovery_experimental.compression.model import Rule

    assert DDAR.find_renamed_covered_indices(0, [], [], 16) == []
    # Include p10 alongside p2 to verify lexicographic point sorting matches Python.
    rules = [
        Rule(
            "src_cong",
            ("cong p0 p1 p10 p2",),
            ("perp p0 p1 p10 p2",),
            ("diff p0 p1",),
        ),
        Rule(
            "cov_cong_extra",
            ("cong p1 p0 p2 p10", "coll p0 p1 p3"),
            ("perp p0 p1 p10 p2",),
            ("diff p0 p1",),
        ),
        Rule(
            "uncov_no_guard",
            ("cong p1 p0 p2 p10", "coll p0 p1 p3"),
            ("perp p0 p1 p10 p2",),
            (),
        ),
        Rule(
            "src_dup_a",
            ("cong p0 p1 p2 p3", "cong p0 p1 p2 p4"),
            ("coll p2 p3 p4",),
            (),
        ),
        Rule(
            "src_dup_b",
            ("cong p0 p1 p2 p3",),
            ("coll p2 p3 p4",),
            (),
        ),
        Rule(
            "cov_dup_match",
            ("cong p5 p6 p7 p8", "cong p5 p6 p7 p9", "midp p10 p5 p6"),
            ("coll p7 p8 p9",),
            (),
        ),
    ]
    native_kept = cov.remove_renamed_covered_rules(rules, candidate_limit=64)
    monkeypatch.setattr(cov, "_remove_renamed_covered_native", lambda *_args: None)
    python_kept = cov.remove_renamed_covered_rules(rules, candidate_limit=64)
    assert native_kept == python_kept
    kept_names = {rule.name for rule in native_kept}
    assert "cov_cong_extra" not in kept_names
    assert "uncov_no_guard" in kept_names
    assert "cov_dup_match" not in kept_names

    monkeypatch.undo()
    # candidate_limit=1 exhausts budget on skipped candidates when charge_skipped=True.
    rules_budget = [
        Rule("s0", ("cong p0 p1 p2 p3", "coll p0 p1 p4"), ("perp p0 p1 p2 p3",), ()),
        Rule("s1", ("cong p0 p1 p2 p3", "midp p4 p0 p1"), ("perp p0 p1 p2 p3",), ()),
        Rule(
            "t_needs_s1",
            ("cong p5 p6 p7 p8", "midp p9 p5 p6", "perp p5 p9 p7 p8"),
            ("perp p5 p6 p7 p8",),
            (),
        ),
    ]
    for limit in (1, 8):
        native_b = cov.remove_renamed_covered_rules(rules_budget, candidate_limit=limit)
        monkeypatch.setattr(cov, "_remove_renamed_covered_native", lambda *_args: None)
        python_b = cov.remove_renamed_covered_rules(rules_budget, candidate_limit=limit)
        monkeypatch.undo()
        assert native_b == python_b

    # Verify fallback when group size >= _NATIVE_COVERAGE_MIN_GROUP (64) does not recurse infinitely.
    large_group = [
        Rule(
            f"lg_{i}",
            ("cong p0 p1 p2 p3",)
            if i == 0
            else ("cong p0 p1 p2 p3", f"coll p0 p1 p{4 + i}"),
            ("perp p0 p1 p2 p3",),
            (),
        )
        for i in range(70)
    ]
    native_large = cov.remove_renamed_covered_rules(large_group, candidate_limit=32)
    monkeypatch.setattr(cov, "_remove_renamed_covered_native", lambda *_args: None)
    python_large = cov.remove_renamed_covered_rules(large_group, candidate_limit=32)
    monkeypatch.undo()
    assert native_large == python_large
    assert len(native_large) == 1
