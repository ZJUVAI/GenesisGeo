"""Core compiled-bank/API compatibility and per-problem state isolation."""

import pytest

from newclid.api import CSolver, DDAR


def run(bank, *, known=True, changed=False, extra_facts=(), **overrides):
    points = [
        ("a", 0.0, 0.0),
        ("b", -1.0, 0.0),
        ("c", 1.0, 0.0),
        ("d", 1.0 if changed else 0.0, 1.0),
    ]
    facts = [("midp", ["a", "b", "c"]), ("ncoll", ["a", "b", "d"])] if known else []
    facts.extend(extra_facts)
    config = {f"r{i:02d}": False for i in range(1000)}
    config.update(
        using_ar=False,
        targeted_ar=False,
        using_log=False,
        using_exp=False,
        immutable_dependency_tokens=True,
        allow_duplicate_points=False,
    )
    config.update(overrides)
    runner = (
        DDAR.run_ddar_with_compiled_theorems
        if isinstance(bank, DDAR.CompiledRuleBank)
        else DDAR.run_ddar_with_custom_theorems
    )
    return runner(
        "bank", points, facts, [("perp", ["a", "b", "a", "d"])], bank, 3, config
    )


def test_text_and_compiled_banks_have_identical_proofs_and_guard_behavior():
    for guard in ("ncoll A B D", "ncoll A B C"):
        rules = [f"checked|midp A B C,ncoll A B D|perp A B A D|{guard}"]
        bank = DDAR.compile_custom_theorems(rules)
        assert len(bank) == 1 and run(bank) == run(rules)
        assert run(bank)[0] == (guard == "ncoll A B D")


def test_shortlist_preserves_proofs_on_success_and_full_bank_fallback():
    impossible = [
        f"oversized-{index}|midp A B C,coll C D E|perp A B A D" for index in range(512)
    ]
    valid = "valid|midp A B C,ncoll A B D|perp A B A D"
    for rules in ([valid, *impossible], [*impossible, valid]):
        bank = DDAR.compile_custom_theorems(rules)
        expected = run(bank)
        assert expected[0]
        assert run(bank, custom_try_shortlist=True) == expected


def test_reusing_bank_does_not_share_numeric_or_logical_state():
    rules = ["checked|midp A B C,ncoll A B D|perp A B A D|ncoll A B D"]
    bank = DDAR.CompiledRuleBank(rules)
    rules.clear()
    assert run(bank)[0]
    assert not run(bank, known=False)[0]
    assert not run(bank, changed=True)[0]
    assert run(bank)[0]
    with pytest.raises(AttributeError):
        bank.rules = []


def test_implied_distance_checks_keep_the_guarded_rule_proof(capfd):
    bank = DDAR.compile_custom_theorems(
        ["valid|midp A B C,coll A B C,ncoll A B D,eqratio A B A C D A D A|perp A B A D"]
    )
    facts = (
        ("coll", ["a", "b", "c"]),
        ("eqratio", ["a", "b", "a", "c", "d", "a", "d", "a"]),
    )
    expected = run(bank, extra_facts=facts, custom_implied_distance_checks=False)
    assert expected[0]
    assert run(bank, extra_facts=facts, debug_custom_match=True) == expected
    assert "Implied distance checks for valid:" in capfd.readouterr().err


def test_builtin_first_retains_baseline_proof_and_full_bank_fallback(capfd):
    bank = DDAR.compile_custom_theorems(
        ["checked|midp A B C,ncoll A B D|perp A B A D|ncoll A B D"]
    )
    expected = run(bank)
    assert expected[0]
    assert run(bank, custom_try_builtin_first=True) == expected
    facts = (("perp", ["a", "b", "a", "d"]),)
    assert run(
        bank, extra_facts=facts, custom_try_builtin_first=True, debug_custom_match=True
    ) == run([], extra_facts=facts)
    assert "[CustomTheoremMatcher]" not in capfd.readouterr().out


def test_emitted_theorems_are_unchanged_when_guard_checks_are_memoized():
    valid = (
        "diff A B,ncoll A B D,npara A B A D,nperp A B A C,"
        "angle_defined A B A B A B A D,neqangle A B A B A B A D"
    )
    for guards, solved in ((valid, True), (valid + ",diff A A", False)):
        bank = DDAR.compile_custom_theorems(
            [f"checked|midp A B C,ncoll A B D|perp A B A D|{guards}"]
        )
        cached = run(bank)
        assert cached[0] == solved
        assert run(bank, custom_dense_numeric_memo=False) == cached
        assert run(bank, custom_numeric_memo=False) == cached


@pytest.mark.parametrize(
    "variables",
    [
        ("p0", "p1", "p2", "p3"),
        ("p0", "p01", "A", "p26"),
        ("p63", "p64", "p0", "p00"),
    ],
)
def test_static_plan_preserves_rule_proofs(variables):
    a, b, c, d = variables
    rules = [
        f"valid|midp {a} {b} {c},ncoll {a} {b} {d}|perp {a} {b} {a} {d}|diff {a} {b}",
        f"blocked|midp {a} {b} {c},ncoll {a} {b} {d}|perp {a} {b} {a} {d}|ncoll {a} {b} {c}",
    ]
    bank = DDAR.compile_custom_theorems(rules)
    expected = run(rules)
    assert expected[0]
    for static_plan in (False, True):
        assert (
            run(bank, custom_static_plan=static_plan, custom_validate_plan=True)
            == expected
        )


def test_bound_checks_first_preserves_a_proof_with_a_deferred_ratio():
    ratio = "eqratio A B A C A B A C"
    bank = DDAR.compile_custom_theorems(
        [f"checked|midp A B C,{ratio},ncoll A B D|perp A B A D|diff A B"]
    )
    facts = (("eqratio", "a b a c a b a c".split()),)
    expected = run(bank, extra_facts=facts)
    assert expected[0]
    for static_plan in (False, True):
        assert (
            run(
                bank,
                extra_facts=facts,
                custom_static_plan=static_plan,
                custom_bound_checks_first=True,
                custom_validate_plan=True,
            )
            == expected
        )


def test_csolver_accepts_both_formats_and_empty_banks():
    problem = "a b c = triangle a b c; d = midpoint d a b ? cong a d b d"
    rules = ["midpoint|midp D A B|cong A D B D"]
    for light in (False, True):
        for bank in (
            rules,
            DDAR.compile_custom_theorems(rules),
            DDAR.compile_custom_theorems([]),
        ):
            assert CSolver(problem, seed=123, light=light, build_max_attempts=10).run(
                custom_rules=bank
            )
    for budget in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="build_max_attempts"):
            CSolver(problem, build_max_attempts=budget)


def test_compiler_rejects_silently_truncated_rules():
    for text in (
        "missing separators",
        "r||cong A B A C",
        "r|midp A B C|cong A B A C|ncoll",
        "r|midp A B C|cong A B A C|ncoll A B D|extra",
        "r|midp A B C,|cong A B A C",
    ):
        with pytest.raises(ValueError):
            DDAR.compile_custom_theorems([text])
    assert len(DDAR.compile_custom_theorems([])) == 0


def test_numeric_distance_guard_rejects_overflow():
    points = [("a", -1e308, 0.0), ("b", 1e308, 0.0), ("c", 0.0, 0.0)]
    checks = [("diff", ["a", "b"]), ("diff", ["b", "c"]), ("diff", ["c", "c"])]
    assert DDAR.check_numerical_statements(points, checks) == [False, True, False]
