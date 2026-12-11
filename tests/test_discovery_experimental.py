import json
from collections import Counter

import pytest


pytest.importorskip("sympy")
pytest.importorskip("flint")

from newclid.discovery_experimental.certification import certify
from newclid.discovery_experimental.compression import Rule, compress_rule_bank
from newclid.discovery_experimental.compression.algebra import (
    cancel_repeated_angle_segments,
    cancel_repeated_ratio_segments,
    reduce_premises,
)
from newclid.discovery_experimental.compression.certificate import (
    DerivationCertificate,
    RuleEdit,
    apply_derivation_edits,
    check_derivation,
    shortening_obligation,
)
from newclid.discovery_experimental.compression.coverage import (
    merge_algebraic_antecedents,
    merge_conclusions,
    merge_renamed_antecedents,
    remove_covered_rules,
    remove_individually_covered_conclusions,
    remove_renamed_covered_rules,
)
from newclid.discovery_experimental.compression.certificate import (
    certify_algebraic_shortening,
)
from newclid.discovery_experimental.compression.short_reduction import (
    ShortDerivationIndex,
)
from newclid.discovery_experimental.compression.guards import (
    trim_guards,
)
from newclid.discovery_experimental.compression.matching import fact_variants
from newclid.discovery_experimental.compression.premises import (
    pack_premises,
    reduce_incidence_premises,
)
from newclid.discovery_experimental.pipeline import (
    compress_certification_checkpoint,
    publish_rules,
    run,
    supported_candidates,
)


def test_uncapped_match_continues_after_rejected_mapping():
    from newclid.discovery_experimental.compression.matching import (
        build_match_options,
        extract_literals,
        find_match,
    )

    source = Rule("source", ("cong p0 p1 p0 p2",), (), ())
    target = source._replace(premises=("cong p3 p4 p3 p5",))
    options = build_match_options(extract_literals(target))
    witness = {}

    def accepts(mapping):
        return mapping["p1"] == "p5"

    assert not find_match(
        extract_literals(source), options, remaining=1, accept=accepts
    )
    assert find_match(
        extract_literals(source),
        options,
        remaining=None,
        witness=witness,
        accept=accepts,
    )
    assert witness == {"p0": "p3", "p1": "p5", "p2": "p4"}


def test_uncapped_match_keeps_the_order_of_compatible_mappings():
    from newclid.discovery_experimental.compression.matching import (
        build_match_options,
        extract_literals,
        find_match,
    )

    source = Rule("source", ("cong p0 p1 p3 p4",), ("coll p0 p1 p2",), ())
    target = Rule(
        "target",
        tuple(f"cong p0 p1 p{i} p{i + 1}" for i in range(3, 13, 2)),
        source.conclusions,
        (),
    )
    options = build_match_options(extract_literals(target))
    expected = []
    actual = []
    assert not find_match(
        extract_literals(source), options, remaining=10000, accept=expected.append
    )
    assert not find_match(
        extract_literals(source), options, remaining=None, accept=actual.append
    )
    assert actual == expected
    assert len(actual) == 20


def test_capped_match_charges_skipped_options_before_backtracking():
    from newclid.discovery_experimental.compression.matching import (
        extract_literals,
        find_match,
    )

    rule = Rule("source", ("cong p0 p1 p3 p4",), ("coll p0 p1 p2",), ())
    literals = extract_literals(rule)
    head, body = (literal[:2] for literal in literals)
    options = {
        head: (("a", "b", "c"), ("x", "y", "z")),
        body: tuple(("x", "y", f"d{i}", f"e{i}") for i in range(9)),
    }
    assert not find_match(literals, options, remaining=11)
    witness = {}
    assert find_match(literals, options, remaining=12, witness=witness)
    expected = {"p0": "x", "p1": "y", "p2": "z", "p3": "d0", "p4": "e0"}
    assert witness == expected
    witness.clear()
    assert find_match(
        literals, options, remaining=3, witness=witness, charge_skipped=False
    )
    assert witness == expected


def test_indexed_budget_checks_fully_bound_literals_directly():
    from newclid.discovery_experimental.compression.matching import (
        MatchOptions,
        extract_literals,
        find_match,
    )

    rule = Rule("source", ("cong p0 p1 p1 p2",), ("coll p0 p1 p2",), ())
    literals = extract_literals(rule)
    head, body = (literal[:2] for literal in literals)
    choices = tuple(("a", "b", "b", f"d{i}") for i in range(9))
    options = MatchOptions(
        {head: (("a", "b", "c"),), body: (*choices, ("a", "b", "b", "z"))}
    )
    assert not find_match(literals, options, remaining=2, charge_skipped=False)
    options = MatchOptions({head: (("a", "b", "z"),), body: options[body]})
    assert find_match(literals, options, remaining=2, charge_skipped=False)


def test_indexed_budget_uses_both_bound_points_for_partial_matches():
    from newclid.discovery_experimental.compression.matching import (
        MatchOptions,
        extract_literals,
        find_match,
    )

    rule = Rule("source", ("cong p0 p1 p2 p3",), ("coll p0 p1 p2",), ())
    literals = extract_literals(rule)
    head, body = (literal[:2] for literal in literals)
    choices = tuple(("a", f"b{i}", "c", "r") for i in range(9))
    options = MatchOptions(
        {head: (("a", "z", "c"),), body: (*choices, ("a", "z", "c", "q"))}
    )
    witness = {}
    assert find_match(
        literals, options, remaining=2, witness=witness, charge_skipped=False
    )
    assert witness == {"p0": "a", "p1": "z", "p2": "c", "p3": "q"}


def test_parallel_renamed_coverage_preserves_bank_order():
    from newclid.discovery_experimental.compression.coverage import (
        remove_renamed_coverage_parallel,
        remove_renamed_covered_rules,
    )

    collinear = Rule("line", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    congruent = collinear._replace(name="length", conclusions=("cong p0 p1 p0 p2",))
    multi = collinear._replace(
        name="multi", conclusions=(*collinear.conclusions, *congruent.conclusions)
    )
    rules = [collinear, congruent, multi]
    for index in range(4096):
        rules.extend(
            (
                collinear._replace(name=f"line-{index}"),
                congruent._replace(name=f"length-{index}"),
            )
        )
    assert (
        remove_renamed_coverage_parallel(rules, 2)
        == remove_renamed_covered_rules(rules)
        == [collinear, congruent, multi]
    )


def test_leave_one_resumes_completed_search_prefix(tmp_path):
    from newclid.discovery_experimental.compression.short_reduction import (
        _search_journal,
    )
    from newclid.discovery_experimental.compression.certificate import (
        DerivationCertificate,
    )

    targets = ["first", "second", "third"]
    proof = DerivationCertificate(
        ("source",), ((["coll", "a", "b", "c"], [], "source"),)
    )
    previous = tmp_path / "interrupted.sqlite3"

    def interrupted(pending):
        assert pending == targets
        yield proof, False
        raise RuntimeError("interrupted search")

    with pytest.raises(RuntimeError, match="interrupted search"):
        list(_search_journal(previous, None, {"input": "same"}, targets, interrupted))

    def retry(pending):
        assert pending == targets[1:]
        yield None, True
        yield proof, False

    assert list(
        _search_journal(
            tmp_path / "resumed.sqlite3", previous, {"input": "same"}, targets, retry
        )
    ) == [(proof, False), (None, True), (proof, False)]
    with pytest.raises(ValueError, match="input or settings differ"):
        list(
            _search_journal(
                tmp_path / "different.sqlite3",
                previous,
                {"input": "other"},
                targets,
                retry,
            )
        )


def test_leave_one_saves_completed_pass_as_restart_bank(tmp_path):
    from newclid.discovery_experimental.compression.model import read_bank
    from newclid.discovery_experimental.compression.short_reduction import run_short

    first = Rule("first", ("coll p0 p1 p2",), ("cong p0 p1 p0 p2",), ())
    second = first._replace(name="second")
    bank = {rule.name: rule for rule in (first, second)}
    output = tmp_path / "leave-one"
    run_short(bank, output, 1, None, 2, dependency_order=True)

    checkpoint = output / "pass-1"
    summary = json.loads((checkpoint / "summary.json").read_text())
    resumed = read_bank(checkpoint / "rules_discovered.txt")
    assert len(resumed) == summary["output_rules"] == 1
    assert summary["remaining_passes"] == 1
    run_short(resumed, tmp_path / "resumed", 1, None, 1, dependency_order=True)
    assert resumed == bank


def test_derivation_commit_orders_dependents_before_their_sources():
    from newclid.discovery_experimental.compression.short_reduction import (
        _dependency_order,
    )

    source = Rule("source", (), (), ())
    middle = source._replace(name="middle")
    target = source._replace(name="target")
    proofs = [
        (source, DerivationCertificate(("stock",), ())),
        (middle, DerivationCertificate(("source",), ())),
        (target, DerivationCertificate(("middle",), ())),
    ]
    assert [rule.name for rule, _ in _dependency_order(proofs)] == [
        "target",
        "middle",
        "source",
    ]


def test_angle_defined_variants_keep_ddar_reference_slope():
    angle = "angle_defined p0 p1 p2 p3 p4 p5 p6 p7"
    reordered = "p1 p0 p7 p6 p3 p2 p4 p5"
    changed_reference = "p2 p3 p0 p1 p4 p5 p6 p7"
    assert tuple(reordered.split()) in fact_variants(angle, 2)
    assert tuple(changed_reference.split()) not in fact_variants(angle, 2)


def test_guard_coverage_only_uses_numerically_equivalent_triangle_orders():
    guard = "sameclock p0 p1 p2 p3 p4 p5"
    swapped = "sameclock p3 p4 p5 p0 p1 p2"
    rotated = "sameclock p1 p2 p0 p3 p4 p5"
    source = Rule("first", ("coll p0 p1 p3",), ("para p0 p1 p2 p3",), (guard,))
    assert remove_covered_rules(
        [source, source._replace(name="second", guards=(swapped,))]
    ) == [source]
    assert (
        len(
            remove_covered_rules(
                [source, source._replace(name="second", guards=(rotated,))]
            )
        )
        == 2
    )
    side = "sameside p0 p1 p2 p3 p4 p5"
    assert ("p3", "p5", "p4", "p0", "p2", "p1") in fact_variants(side, 2)
    assert ("p1", "p0", "p2", "p3", "p4", "p5") not in fact_variants(side, 2)


def test_short_proof_removes_only_the_proven_conclusion():
    from newclid.discovery_experimental.compression.short_reduction import (
        _remove_proven_head,
    )

    premise = "midp p0 p1 p2"
    first = "coll p0 p1 p2"
    second = "cong p0 p1 p0 p2"
    rule = Rule("target", (premise,), (first, second), ())
    source = Rule("source", (premise,), (first,), ())
    target = rule._replace(conclusions=(first,))
    certificate = DerivationCertificate(
        ("source",),
        ((first.split(), [premise.split()], "source"),),
    )
    bank = {rule.name: rule, source.name: source}
    assert _remove_proven_head(bank, target, certificate) is not None
    assert bank[rule.name].conclusions == (second,)
    assert _remove_proven_head(bank, target, certificate) is None
    bank[rule.name] = rule
    bank[source.name] = source._replace(conclusions=(second,))
    assert _remove_proven_head(bank, target, certificate) is None
    assert bank[rule.name] == rule


def test_batch_reproof_preserves_attempt_for_bound_candidate(monkeypatch):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    rule = Rule(
        "batch",
        ("coll p0 p1 p3", "coll p1 p2 p3", "coll p1 p2 p4", "coll p1 p3 p4"),
        ("perp p0 p1 p1 p3",),
        (),
    )
    tried = []

    def prove(_original, proposal, _points, *, seconds):
        tried.append(proposal)
        return proposal

    monkeypatch.setattr(premise_reduction, "certify_algebraic_shortening", prove)
    steps, expired = premise_reduction._reprove_length(rule, (), 1, None)
    expected = rule._replace(premises=(rule.premises[0], rule.premises[3]))
    assert tried == steps == [expected]
    assert not expired


def test_shortening_can_reprove_a_premise_using_another_rule():
    midpoint = "midp p0 p1 p2"
    collinear = "coll p0 p1 p2"
    equal = "cong p0 p1 p0 p2"
    source = Rule("source", (midpoint,), (collinear,), ())
    target = Rule("target", (midpoint, collinear), (equal,), ())
    bank = {rule.name: rule for rule in (source, target)}
    index = ShortDerivationIndex(bank.values())
    edit = index.shorten_premise(target, bank)
    assert edit is not None and edit.replacement.premises == (midpoint,)
    assert edit.certificate.sources == ("source",)
    assert index.shorten_premise(target, {"target": target}) is None


def test_shortening_can_reprove_a_premise_through_a_rule_chain():
    midpoint = "midp p0 p1 p2"
    equal = "cong p0 p1 p0 p2"
    another_radius = "cong p0 p1 p0 p3"
    noncollinear = "ncoll p1 p2 p3"
    circle = "circle p0 p1 p2 p3"
    first = Rule("first", (midpoint,), (equal,), ())
    last = Rule("last", (equal, another_radius, noncollinear), (circle,), ())
    target = Rule(
        "target",
        (circle, midpoint, another_radius, noncollinear),
        ("cong p0 p2 p0 p3",),
        (),
    )
    bank = {rule.name: rule for rule in (first, last, target)}
    assert (
        ShortDerivationIndex(bank.values()).shorten_premise(
            target, bank, premise_attempts=1
        )
        is None
    )
    edit = ShortDerivationIndex(bank.values(), rounds=2).shorten_premise(
        target, bank, premise_attempts=1
    )
    assert edit is not None and edit.replacement.premises == target.premises[1:]
    obligation = shortening_obligation(target, edit.replacement)
    assert (
        check_derivation(obligation, bank, edit.certificate.steps, allow_linear_ar=True)
        == edit.certificate
    )


@pytest.mark.parametrize("from_proofs", (False, True))
def test_parallel_certification_keeps_source_rule_order(
    tmp_path, monkeypatch, from_proofs
):
    from newclid.discovery_experimental import pipeline

    source = tmp_path / "candidates.jsonl"
    source.write_text(
        "".join(
            json.dumps({"rule_id": name, "rule_text": "midp p0 p1 p2 => coll p0 p1 p2"})
            + "\n"
            for name in ("earlier", "later")
        )
    )

    dispatched = []

    def certify_in_reverse(rows, **_limits):
        for row in reversed(list(rows)):
            dispatched.append(row["rule_id"])
            yield (
                row["_source_order"],
                {
                    "status": "certified",
                    "backend": "test",
                    "rule": {**row, "guards": ""},
                },
            )

    def publish(
        _output,
        rules,
        _bounded_coordinates,
        *,
        statistics,
        entailed_coverage=False,
        workers,
        training_coordinates,
        deep_proof_compression=False,
    ):
        assert [rule.name for rule in rules] == ["earlier", "later"]
        return len(rules)

    def interrupted(rows, **limits):
        yield next(certify_in_reverse(rows, **limits))
        raise RuntimeError("interrupted certification")

    monkeypatch.setattr(pipeline, "publish_rules", publish)
    monkeypatch.setattr(pipeline, "_schedule", interrupted)
    if from_proofs:

        def extract_proofs(path, _output, limit, stats, _timing, **_options):
            yield from pipeline.read_candidates(path, limit, stats)
            stats["proofs"] = 2

        monkeypatch.setattr(pipeline, "extract_candidates", extract_proofs)
    input_options = (
        {"stage_candidates": True} if from_proofs else {"candidate_input": True}
    )
    output = tmp_path / "bank"
    with pytest.raises(RuntimeError, match="interrupted certification"):
        run(source, output, **input_options)
    assert (output / "certification-progress.sqlite3").is_file()

    monkeypatch.setattr(pipeline, "_schedule", certify_in_reverse)
    report = run(source, output, resume_certification=True, **input_options)
    assert report["exported"] == 2
    assert report["resumed_candidates"] == 1
    assert dispatched == ["later", "earlier"]
    assert not (output / "certification-progress.sqlite3").exists()
    if from_proofs:
        replay = run(source, tmp_path / "reused", reuse_certification=output)
        assert replay["source"]["proofs"] == 2
        assert replay["reused_candidates"] == 2
        assert replay["exported"] == 2
        assert dispatched == ["later", "earlier"]


def test_snapshot_certificates_cannot_delete_mutually_dependent_rules():
    first = Rule("first", ("midp A B C",), ("coll A B C",), ())
    second = first._replace(name="second")
    live = {r.name: r for r in (first, second)}
    edits = []
    for target, source in ((first, second), (second, first)):
        trace = [(["coll", "A", "B", "C"], [["midp", "A", "B", "C"]], source.name)]
        certificate = check_derivation(target, live, trace)
        assert certificate is not None
        edits.append(RuleEdit(target, None, certificate))
    survivors, audit = apply_derivation_edits([first, second], edits)
    assert survivors == [second]
    assert audit == edits[:1]


def test_numerical_noncollinearity_requires_an_exact_witness():
    goal = "ncoll p0 p1 p2"
    right_angle = "perp p0 p1 p0 p2"
    target = Rule("triangle", (right_angle,), (goal,), ())
    proof = [(goal.split(), [], "Numerical Check")]
    result = check_derivation(target, {}, proof, allow_linear_ar=True)
    assert result is not None
    assert result.steps == ((goal.split(), [right_angle.split()], "Numerical Check"),)
    assert check_derivation(target, {}, result.steps, allow_linear_ar=True) == result
    unrelated = target._replace(premises=("perp p0 p1 p0 p3",))
    assert check_derivation(unrelated, {}, proof, allow_linear_ar=True) is None


def test_orientation_witness_preserves_permutation_parity():
    given = "sameclock p0 p1 p2 p3 p4 p5"
    goal = "sameclock p1 p0 p2 p4 p3 p5"
    target = Rule("orientation", (), (goal,), (given,))
    proof = [(goal.split(), [], "Numerical Check")]
    assert check_derivation(target, {}, proof, allow_linear_ar=True) is not None
    reversed_goal = "sameclock p1 p0 p2 p3 p4 p5"
    reversed_proof = [(reversed_goal.split(), [], "Numerical Check")]
    assert (
        check_derivation(
            target._replace(conclusions=(reversed_goal,)),
            {},
            reversed_proof,
            allow_linear_ar=True,
        )
        is None
    )


def test_orientation_chain_requires_proper_triangles_and_keeps_signed_edges():
    first = "sameclock p0 p1 p2 p3 p4 p5"
    second = "simtrir p3 p4 p5 p6 p7 p8"
    guards = ("ncoll p0 p1 p2", "ncoll p3 p4 p5", "ncoll p6 p7 p8")
    goal = "sameclock p0 p1 p2 p6 p8 p7"
    target = Rule("orientation_chain", (first, second), (goal,), guards)
    proof = [(goal.split(), [], "Numerical Check")]
    cert = check_derivation(target, {}, proof, allow_linear_ar=True)
    assert cert is not None
    assert {tuple(fact) for fact in cert.steps[0][1]} == {
        tuple(fact.split()) for fact in (first, second, *guards)
    }
    assert check_derivation(target, {}, cert.steps, allow_linear_ar=True) == cert
    assert (
        check_derivation(
            target._replace(guards=guards[:-1]), {}, proof, allow_linear_ar=True
        )
        is None
    )
    assert (
        check_derivation(
            target._replace(premises=(first, second.replace("simtrir", "simtri"))),
            {},
            proof,
            allow_linear_ar=True,
        )
        is None
    )


def test_direction_algebra_transfers_perpendicularity_across_parallel_lines():
    parallel = "para p0 p1 p2 p3"
    perpendicular = "perp p2 p3 p4 p5"
    goal = "perp p0 p1 p4 p5"
    target = Rule("transfer", (parallel, perpendicular), (goal,), ())
    proof = [(goal.split(), [parallel.split(), perpendicular.split()], "AR with Slope")]
    assert check_derivation(target, {}, proof, allow_linear_ar=True) is not None
    wrong_goal = "para p0 p1 p4 p5"
    assert (
        check_derivation(
            target._replace(conclusions=(wrong_goal,)),
            {},
            [
                (
                    wrong_goal.split(),
                    [parallel.split(), perpendicular.split()],
                    "AR with Slope",
                )
            ],
            allow_linear_ar=True,
        )
        is None
    )


def test_linear_basis_combines_integer_and_fractional_pivots_exactly():
    from newclid.discovery_experimental.compression.algebra import LinearBasis

    x, y, z = ("p0", "p1"), ("p0", "p2"), ("p0", "p3")
    basis = LinearBasis()
    basis.add({x: -1, y: -1}, support=1)
    basis.add({y: 2, z: 1}, support=2)
    assert basis.reduce_with_support({x: 2, z: -1}) == ({}, 3)


def test_direction_integer_pivots_combine_equations_without_dividing_angles():
    from newclid.discovery_experimental.compression.algebra import (
        HALF_TURN,
        LinearBasis,
    )

    angle = ("p0", "p1")
    basis = LinearBasis(modular=True, integer_pivots=True)
    basis.add({angle: 2}, 1)
    assert basis.reduce({angle: 1})
    basis.add({angle: 3}, 2)
    assert basis.reduce_with_support({angle: 1}) == ({}, 3)
    assert basis.reduce({HALF_TURN: 1})
    assert basis.reduce({HALF_TURN: 2}) == {}


def test_midpoint_area_identity_proves_collinearity():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "midpoint_area",
        ("midp m a b", "coll a c d", "coll b c d"),
        ("coll m c d",),
        ("diff m c", "diff m d"),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:-1]))
    assert not check_linear_conclusion(rule._replace(guards=()))


def test_inscribed_angle_proves_cyclic_with_guards():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "inscribed_angle",
        ("eqangle c a c b d a d b",),
        ("cyclic a b c d",),
        ("ncoll a b c", "diff c d"),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(guards=rule.guards[:1]))
    assert not check_linear_conclusion(rule._replace(guards=rule.guards[1:]))
    assert not check_linear_conclusion(rule._replace(premises=()))


def test_angle_equations_prove_ratio_with_nondegenerate_triangles():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "angle_ratio",
        ("eqangle a c a b d f d e", "eqangle a b b c d e e f"),
        ("eqratio b c a c e f d f",),
        ("ncoll a b c", "ncoll d e f"),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:1]))
    assert not check_linear_conclusion(rule._replace(guards=rule.guards[:1]))


def test_midpoint_log_lengths_prove_equal_half_ratios():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "half_ratio",
        ("midp m a b", "midp n c d"),
        ("eqratio m a a b n c c d",),
        (),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(
        rule._replace(conclusions=("eqratio m a a b c d n c",))
    )
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:1]))


def test_midpoint_squared_distances_prove_congruence():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "midpoint_distances",
        ("midp m a b", "midp n c d", "cong x a x c", "cong x b x d", "cong a b c d"),
        ("cong x m x n",),
        ("diff x m", "diff x n"),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:-1]))
    assert not check_linear_conclusion(rule._replace(guards=()))


def test_midpoint_area_identity_proves_parallel_midsegment():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "midsegment",
        ("midp m a b", "midp n a c"),
        ("para m n b c",),
        ("diff m n", "diff b c"),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:1]))
    assert not check_linear_conclusion(rule._replace(guards=()))


def test_exact_ratio_can_prove_congruence():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "unit-ratio",
        ("eqratio p0 p1 p1 p2 p2 p3 p2 p3",),
        ("cong p0 p1 p1 p2",),
        (),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(
        rule._replace(premises=("eqratio p0 p1 p1 p2 p2 p2 p2 p2",))
    )


def test_exact_directions_can_prove_collinearity_only_with_distinct_points():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "parallel-through-common-point",
        ("eqangle p0 p1 p3 p4 p0 p2 p3 p4",),
        ("coll p0 p1 p2",),
        ("diff p1 p2",),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(guards=()))


def test_exact_angle_proof_with_a_repeated_line():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    conclusion = "eqangle p0 p3 p2 p4 p2 p4 p1 p2"
    rule = Rule(
        "equal-directions",
        ("coll p0 p1 p2", "eqangle p0 p2 p2 p4 p2 p4 p0 p3"),
        (conclusion,),
        ("diff p0 p3", "diff p2 p4", conclusion.replace("eqangle", "angle_defined")),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[1:]))


def test_exact_premise_search_budget_skips_unsupported_predicates():
    from newclid.discovery_experimental.compression.premise_reduction import _recheck

    rule = Rule(
        "redundant-midpoint-congruence",
        (
            "simtri p0 p1 p2 p3 p4 p5",
            "midp p0 p1 p2",
            "cong p0 p1 p0 p2",
        ),
        ("coll p0 p1 p2",),
        (),
    )
    assert _recheck((rule, None, None, "equivalent-length", 1)) == [
        rule._replace(premises=rule.premises[:2])
    ]


def test_linear_ratio_reuses_guarded_similar_triangle_sides():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "ratio",
        ("simtrir p0 p1 p2 p3 p4 p5", "cong p0 p2 p0 p6"),
        ("eqratio p0 p1 p0 p6 p3 p4 p3 p5",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(guards=rule.guards[:1]))
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:1]))


def test_linear_angle_reuses_native_same_anchor_domain():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    rule = Rule(
        "angle",
        (
            "eqangle p0 p1 p2 p3 p2 p3 p0 p1",
            "para p2 p3 p4 p5",
            "para p0 p1 p6 p7",
        ),
        ("eqangle p0 p1 p2 p3 p4 p5 p6 p7",),
        (),
    )
    assert check_linear_conclusion(rule)
    assert not check_linear_conclusion(rule._replace(premises=rule.premises[:-1]))
    assert check_linear_conclusion(
        rule._replace(conclusions=("eqangle p4 p5 p6 p7 p0 p1 p2 p3",))
    )


def test_short_derivation_proves_goal_without_seed_facts():
    target = Rule(
        "midpoint-sides",
        ("midp p0 p1 p2",),
        ("cong p0 p1 p0 p2",),
        (),
    )
    proof = ShortDerivationIndex(()).find(target, {}, fact_limit=0)
    assert proof is not None
    assert not proof.sources
    assert check_derivation(target, {}, proof.steps, allow_linear_ar=True) == proof


def test_short_derivation_combines_renamed_rule_and_exact_algebra():
    source = Rule("midpoint-length", ("midp p7 p8 p9",), ("cong p7 p8 p7 p9",), ())
    target = Rule(
        "target",
        ("midp p0 p1 p2", "cong p0 p2 p3 p4"),
        ("cong p0 p1 p3 p4",),
        (),
    )
    live = {r.name: r for r in (source, target)}
    index = ShortDerivationIndex(live.values())
    certificate = index.find(target, live)
    assert certificate is not None
    assert certificate.sources == (source.name,)
    assert (
        check_derivation(target, live, certificate.steps, allow_linear_ar=True)
        == certificate
    )
    algebra_only = index.find(target, {target.name: target})
    assert algebra_only is not None and not algebra_only.sources
    assert (
        check_derivation(target, {}, algebra_only.steps, allow_linear_ar=True)
        == algebra_only
    )


def test_short_derivation_passes_over_a_binding_that_adds_no_fact():
    source = Rule("source", ("midp p7 p8 p9",), ("cong p7 p8 p7 p9",), ())
    target = Rule(
        "target",
        ("midp p0 p1 p2", "cong p0 p1 p0 p2", "midp p3 p4 p5", "cong p3 p5 p5 p6"),
        ("cong p3 p4 p5 p6",),
        (),
    )
    live = {rule.name: rule for rule in (source, target)}
    proof = ShortDerivationIndex(live.values()).find(target, live)
    assert proof is not None
    assert proof.steps[0][0] == ["cong", "p3", "p4", "p3", "p5"]
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_short_derivation_can_seed_a_checked_direction_fact():
    source = Rule("source", ("perp p7 p8 p9 p10",), ("cyclic p7 p8 p9 p10",), ())
    target = Rule(
        "target",
        ("para p0 p1 p2 p3", "perp p2 p3 p4 p5"),
        ("cyclic p0 p1 p4 p5",),
        (),
    )
    live = {r.name: r for r in (source, target)}
    proof = ShortDerivationIndex(live.values()).find(target, live)
    assert proof is not None
    assert proof.steps[0][2] == "AR Simplified"
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_short_derivation_respects_source_premise_limit():
    premises = (
        "coll p0 p1 p2",
        "perp p0 p1 p2 p3",
        "cong p0 p2 p1 p2",
        "para p0 p3 p1 p4",
        "ncoll p1 p3 p4",
    )
    source = Rule("source", premises, ("cyclic p0 p1 p3 p4",), ())
    target = source._replace(name="target", premises=(*premises, "diff p0 p3"))
    live = {r.name: r for r in (source, target)}
    assert (
        ShortDerivationIndex(live.values(), max_premises=4).find(target, live) is None
    )
    proof = ShortDerivationIndex(live.values(), max_premises=5).find(target, live)
    assert proof is not None and proof.sources == ("source",)


def test_short_derivation_matches_final_head_after_proving_intermediate():
    first = Rule("first", ("midp p7 p8 p9",), ("cong p7 p8 p7 p9",), ())
    last = Rule(
        "last",
        ("cong p0 p1 p0 p2", "ncoll p0 p1 p3"),
        ("cyclic p0 p1 p2 p3",),
        (),
    )
    target = Rule(
        "target",
        ("midp p0 p1 p2", "ncoll p0 p1 p3"),
        ("cyclic p0 p1 p2 p3",),
        (),
    )
    live = {rule.name: rule for rule in (first, last, target)}
    proof = ShortDerivationIndex(live.values()).find(target, live)
    assert proof is not None and proof.sources == ("first", "last")
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_short_derivation_filters_incompatible_sources_before_budget():
    first = Rule("first", ("midp p0 p1 p2", "coll p0 p1 p2"), ("cong p0 p1 p0 p2",), ())
    last = Rule("last", first.conclusions, ("perp p1 p0 p2 p0",), ())
    target = Rule("target", first.premises, last.conclusions, ())
    blocker = Rule("", ("midp p0 p1 p2",), ("cong p0 p1 p0 p2",), ("ncoll p0 p1 p2",))
    live = {rule.name: rule for rule in (first, last, target)}
    live.update((str(i), blocker._replace(name=str(i))) for i in range(2048))
    proof = ShortDerivationIndex(live.values()).find(target, live)
    assert proof is not None and proof.sources == ("first", "last")
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_premise_shortening_checks_head_bindings_before_candidate_budget():
    source = Rule(
        "source",
        ("midp p0 p1 p2", "cong p0 p1 p0 p3", "ncoll p1 p2 p3"),
        ("circle p0 p1 p2 p3",),
        (),
    )
    blocker = source._replace(name="blocker", conclusions=("circle p1 p0 p2 p3",))
    target = Rule(
        "target",
        (*source.conclusions, *source.premises),
        ("coll p0 p1 p2",),
        (),
    )
    live = {rule.name: rule for rule in (blocker, source, target)}
    edit = ShortDerivationIndex(live.values()).shorten_premise(
        target, live, premise_attempts=1, candidate_limit=1
    )
    assert edit is not None
    assert edit.certificate.sources == ("source",)


def test_binding_domains_reject_two_variables_forced_to_the_same_point():
    from newclid.discovery_experimental.compression.matching import (
        build_match_options,
        extract_literals,
    )

    source = Rule("source", ("midp p0 p1 p2", "midp p3 p4 p5"), (), ())
    target = Rule(
        "target",
        ("midp p0 p1 p2", "midp p0 p3 p4", "midp p0 p5 p6"),
        (),
        (),
    )
    options = build_match_options(extract_literals(target))
    assert options.binding_domains(extract_literals(source)) is None
    [new_midpoint] = extract_literals(target._replace(premises=("midp p7 p8 p9",)))
    assert options.add_literal(new_midpoint)
    assert options.binding_domains(extract_literals(source)) is not None


def test_derived_literal_refreshes_cached_point_domains():
    from newclid.discovery_experimental.compression.matching import (
        build_match_options,
        extract_literals,
        find_match,
    )

    seed = Rule("seed", ("midp p0 p1 p2", "midp p3 p4 p5"), (), ())
    source = Rule("source", ("midp p0 p1 p2", "midp p0 p1 p3"), (), ())
    options = build_match_options(extract_literals(seed))
    literals = extract_literals(source)
    assert not find_match(literals, options, charge_skipped=False)
    [derived] = extract_literals(seed._replace(premises=("midp p0 p1 p3",)))
    assert options.add_literal(derived)
    assert find_match(literals, options, charge_skipped=False)
    assert not options.add_literal(derived)


def test_short_derivation_reindexes_new_premises_on_second_round():
    first = Rule("first", ("midp p0 p1 p2",), ("circle p0 p1 p2 p0",), ())
    middle = Rule("middle", first.conclusions, ("ncoll p0 p1 p2",), ())
    last = Rule("last", ("ncoll p0 p1 p2",), ("cyclic p0 p1 p2 p0",), ())
    target = Rule("target", first.premises, last.conclusions, ())
    live = {r.name: r for r in (first, middle, last, target)}
    assert ShortDerivationIndex(live.values()).find(target, live) is None
    proof = ShortDerivationIndex(live.values(), rounds=2).find(target, live)
    assert proof is not None and proof.sources == ("first", "last", "middle")
    uncapped = ShortDerivationIndex(live.values(), rounds=None)
    assert uncapped.find(target, live, candidate_limit=None, fact_limit=None) == proof
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_short_derivation_skips_failed_match_while_its_domain_is_unchanged(
    monkeypatch,
):
    midpoint = "midp p0 p1 p2"
    first = Rule("first", (midpoint,), ("circle p0 p1 p2 p0",), ())
    middle = Rule("middle", first.conclusions, ("ncoll p0 p1 p2",), ())
    last = Rule("last", middle.conclusions, ("cyclic p0 p1 p2 p0",), ())
    blocker = Rule("blocker", (midpoint,), (midpoint,), ())
    target = Rule("target", (midpoint,), last.conclusions, ())
    live = {rule.name: rule for rule in (first, middle, last, blocker, target)}
    index = ShortDerivationIndex(live.values(), rounds=2)
    instantiate = index._instantiate
    visits = []

    def track(fact, mapping):
        if fact == midpoint:
            visits.append(fact)
        return instantiate(fact, mapping)

    monkeypatch.setattr(index, "_instantiate", track)
    proof = index.find(target, live)
    assert proof is not None and proof.sources == ("first", "last", "middle")
    # The first rule instantiates its midpoint dependency once. The blocker
    # checks both endpoint orderings once and has nothing new to contribute.
    assert len(visits) == 3


def test_cancel_angle_keeps_the_original_nondegeneracy_conditions():
    args = "p0 p1 p0 p2 p3 p4 p3 p4"
    supporting = "perp p3 p4 p0 p5"
    rule = Rule(
        "angle",
        ("eqangle " + args, supporting),
        ("cong p0 p1 p0 p2",),
        ("angle_defined " + args, "diff p1 p2"),
    )
    packed = cancel_repeated_angle_segments(rule)
    assert packed.premises == ("coll p0 p1 p2", supporting)
    assert packed.guards == rule.guards
    for guards in (rule.guards[:1], rule.guards[1:]):
        unsafe = rule._replace(guards=guards)
        assert cancel_repeated_angle_segments(unsafe) == unsafe
    perpendicular = "perp p3 p4 p0 p1"
    defined_by_premise = rule._replace(
        premises=(rule.premises[0], perpendicular),
        guards=("diff p1 p2",),
    )
    assert cancel_repeated_angle_segments(defined_by_premise).premises == (
        "coll p0 p1 p2",
        perpendicular,
    )


def test_cancel_ratio_keeps_cancelled_segments_defined_and_points_bound():
    ratio = "eqratio p0 p1 p0 p1 p2 p3 p4 p5"
    supporting = "coll p0 p1 p2"
    rule = Rule("ratio", (ratio, supporting), ("perp p2 p3 p4 p5",), ("diff p0 p1",))
    rewritten = cancel_repeated_ratio_segments(rule)
    assert rewritten.premises == ("cong p2 p3 p4 p5", supporting)
    assert rewritten.guards == rule.guards
    unguarded = rule._replace(guards=())
    assert cancel_repeated_ratio_segments(unguarded) == unguarded
    unbound = rule._replace(premises=(ratio,))
    assert cancel_repeated_ratio_segments(unbound) == unbound
    reciprocal = rule._replace(premises=("eqratio p0 p1 p2 p3 p2 p3 p0 p1", supporting))
    assert cancel_repeated_ratio_segments(reciprocal).premises == (
        "cong p0 p1 p2 p3",
        supporting,
    )


def test_linear_proof_reduction_requires_the_stated_dependencies():
    first = "cong p0 p1 p2 p3"
    second = "cong p2 p3 p4 p5"
    goal = "cong p0 p1 p4 p5"
    target = Rule("target", (first, second), (goal,), ())
    proof = [(goal.split(), [first.split(), second.split()], "AR with Dist")]
    result = check_derivation(target, {}, proof, allow_linear_ar=True)
    assert result is not None and result.steps == tuple(proof) and result.sources == ()
    assert check_derivation(target, {}, proof) is None
    incomplete = [(goal.split(), [first.split()], "AR with Dist")]
    repaired = check_derivation(target, {}, incomplete, allow_linear_ar=True)
    assert repaired is not None
    assert repaired.steps == (
        (goal.split(), [first.split(), second.split()], "AR Simplified"),
    )
    assert (
        check_derivation(
            target._replace(premises=(first,)), {}, incomplete, allow_linear_ar=True
        )
        is None
    )


def test_linear_repair_reproves_unverified_trace_dependencies():
    first = "cong p0 p1 p2 p3"
    second = "cong p2 p3 p4 p5"
    goal = "cong p0 p1 p4 p5"
    target = Rule("target", (first, second), (goal,), ())
    for reason in ("Transfer", "AR with Dist"):
        proof = [(goal.split(), [["cong", "p0", "p1", "p2", "p5"]], reason)]
        cert = check_derivation(target, {}, proof, allow_linear_ar=True)
        assert cert is not None
        assert cert.steps == (
            (goal.split(), [first.split(), second.split()], "AR Simplified"),
        )
        assert check_derivation(target, {}, cert.steps, allow_linear_ar=True) == cert
        weaker = target._replace(premises=(first,))
        assert check_derivation(weaker, {}, proof, allow_linear_ar=True) is None


def test_algebraic_shortening_can_remove_a_point_after_reproving_the_conclusion():
    rule = Rule(
        "midpoint",
        ("midp p0 p1 p2", "coll p0 p1 p3"),
        ("cong p0 p1 p0 p2",),
        ("diff p0 p1", "diff p0 p2"),
    )
    proposed = rule._replace(premises=rule.premises[:1])
    points = [("p0", 0.0, 0.0), ("p1", -1.0, 0.0), ("p2", 1.0, 0.0), ("p3", 2.0, 0.0)]
    assert certify_algebraic_shortening(rule, proposed, points) == proposed
    assert shortening_obligation(rule, proposed) is None


def test_stock_runtime_can_use_only_supported_guards(monkeypatch):
    from newclid.api import DDAR
    from newclid.discovery_experimental import runtime

    monkeypatch.setattr(runtime, "supports_extended_guards", lambda: False)
    monkeypatch.delattr(DDAR, "check_numerical_statements", raising=False)
    row = {
        "rule_id": "midpoint",
        "rule_text": "midp m a b => cong a m b m",
        "points": [
            {"name": "a", "x": 0, "y": 0},
            {"name": "b", "x": 2, "y": 0},
            {"name": "m", "x": 1, "y": 0},
        ],
    }
    result = certify((row, 1))
    assert result["status"] == "certified"
    assert result["backend"] == "flint"
    assert all(g.startswith("nperp ") for g in result["rule"]["guards"].split(", "))


def test_discovery_exports_only_deduplicated_ddar_rules(tmp_path):
    problem = {
        "seed": 5,
        "fl_problem": "a@0_0 = free a; b@2_0 = free b; m@1_0 = midpoint m a b ? cong a m b m",
        "llm_input_renamed": "<problem> m : midp m a b [001] ? cong a m b m </problem>",
        "llm_output_renamed": (
            "<aux> x00 u : coll a b u [002] ; </aux>"
            "<proof> cong a m b m [003] rule [001] [002] ; </proof>"
        ),
    }
    dataset = tmp_path / "sources.jsonl"
    dataset.write_text(
        json.dumps(problem) + "\n" + json.dumps({**problem, "seed": 6}) + "\n"
    )
    serial = list(
        supported_candidates(dataset, tmp_path, None, Counter(), Counter(), 2)
    )
    parallel = list(
        supported_candidates(
            dataset, tmp_path, None, Counter(), Counter(), 2, workers=2
        )
    )
    assert parallel == serial
    assert [row["seed"] for row in parallel] == [5]
    output = tmp_path / "result"
    report = run(dataset, output, workers=1, rule_timeout=30, min_proof_support=2)
    assert report["source"] == {
        "proofs": 2,
        "occurrences": 2,
        "candidates": 1,
        "supported_candidates": 1,
    }
    assert report["certified"] == 1
    checkpoint = output / report["certification_checkpoint"]
    [candidate] = map(json.loads, checkpoint.read_text().splitlines())
    stage = json.loads((output / "certification-summary.json").read_text())
    assert candidate["source_order"] == 0
    assert candidate["rule"] and candidate["points"]
    assert stage["certified"] == report["certified"]
    assert stage["seconds"] == report["certification_wall_seconds"]
    assert report["exported"] == 1
    assert "reduce_algebraic_premises" in report["compression"]
    assert report["compression"]["export"] == {
        "rules": 1,
        "premises": 1,
        "guards": 0,
        "conclusions": 1,
    }
    assert json.loads((output / "discovery-summary.json").read_text()) == report
    assert all(
        (output / path).is_file() for path in report["proof_stage_summaries"].values()
    )
    assert (output / "rules_discovered.txt").read_text().strip()
    assert {path.name for path in (output / "proof-compression").iterdir()} == {
        "equivalent",
        "equivalent-linear-bodies",
    }

    resumed = tmp_path / "resumed"
    resumed_report = compress_certification_checkpoint(
        output, resumed, workers=1, deep_proof_compression=False
    )
    assert resumed_report["certified"] == report["certified"]
    assert resumed_report["compression"]["export"] == report["compression"]["export"]
    assert (resumed / "rules_discovered.txt").read_bytes() == (
        output / "rules_discovered.txt"
    ).read_bytes()


def test_local_composition_replaces_an_intermediate_with_its_premises():
    from newclid.discovery_experimental.extraction import extract

    record = {
        "fl_problem": "a@0_0 b@1_0 c@2_0 d@3_0 e@4_0 f@5_0",
        "llm_input_renamed": (
            "<problem> cong a b b c [1]; cong b c c d [2]; cong c d e f [3] ? </problem>"
        ),
        "llm_output_renamed": (
            "<proof> cong a b c d [4] AR with Dist [1] [2]; "
            "cong a b e f [5] AR with Dist [4] [3] </proof>"
        ),
    }
    assert list(extract(record, 1)) == []
    [row] = extract(record, 1, include_local_compositions=True)
    assert row["source_fragment"] == "local_composition"
    assert row["proof_step"] == "5"
    assert len(row["rule_text"].split(" => ")[0].split(", ")) == 3
    assert len(row["points"]) == 6
    record["llm_output_renamed"] = record["llm_output_renamed"].replace(
        "[5] AR with Dist",
        "[5] Transitivity",
    )
    assert list(extract(record, 1, include_local_compositions=True)) == []
    [fragment] = extract(record, 1, local_fragments_only=True)
    assert fragment == row
    options = {"local_fragments_only": True, "fragment_ancestor_steps": ("5",)}
    assert list(extract(record, 1, **options)) == [row]
    options["fragment_ancestor_steps"] = ("4",)
    assert list(extract(record, 1, **options)) == []
    assert list(extract(record, 1, local_fragments_only=True, goal_directed=True)) == []
    record["llm_input_renamed"] = record["llm_input_renamed"].replace(
        "? </problem>",
        "? cong e f a b </problem>",
    )
    assert list(extract(record, 1, local_fragments_only=True, goal_directed=True)) == [
        fragment
    ]


def test_frontier_shortening_preserves_dependencies_and_point_bindings():
    from newclid.discovery_experimental.extraction import _shorten_frontier

    facts = {
        "1": "cong a b b c",
        "2": "cong b c c d",
        "3": "cong a b c d",
        "4": "coll a c e",
        "5": "cong a c b d",
    }
    dependencies = {"3": ["1", "2", "6"], "4": ["1"], "5": ["3"]}
    assert _shorten_frontier(set(facts), dependencies, facts, {"6"}) == {"1", "2", "4"}
    assert _shorten_frontier(set(facts), dependencies, facts, set()) == {
        "1",
        "2",
        "3",
        "4",
    }
    assert _shorten_frontier(
        set(facts),
        {**dependencies, "6": ["1"]},
        facts,
        set(),
        excluded={"6"},
    ) == {"1", "2", "3", "4"}
    assert _shorten_frontier(
        set(facts),
        {"3": ["6"], "6": ["3"]},
        facts,
        set(),
    ) == set(facts)


def test_extract_can_shorten_through_an_external_intermediate():
    from newclid.discovery_experimental.extraction import extract

    record = {
        "fl_problem": "a@0_0 b@1_0 c@2_0 d@3_0",
        "llm_input_renamed": (
            "<problem> cong a b b c [1]; cong b c c d [2] ? cong a c b d </problem>"
        ),
        "llm_output_renamed": (
            "<aux> x00 u : coll a b u [3] ; </aux>"
            "<proof> cong a b c d [4] AR with Dist [1] [2]; "
            "cong a c b d [5] rule [4] [1] [2] [3] ; </proof>"
        ),
    }
    [original] = extract(record, 1)
    [shortened] = extract(record, 1, shorten_frontiers=True)
    assert len(original["rule_text"].split(" => ")[0].split(", ")) == 3
    assert len(shortened["rule_text"].split(" => ")[0].split(", ")) == 2
    assert len(original["points"]) == len(shortened["points"]) == 4


def test_structural_point_names_ignore_source_names_and_premise_order():
    from newclid.discovery_experimental.compression.model import rename_fact
    from newclid.discovery_experimental.extraction import normalize
    from newclid.discovery_experimental.rules import canonical, canonical_point_names

    first = ["coll a b c", "cong a b a c", "perp b c a d"]
    second = ["perp w y x z", "cong x y x w", "coll y x w"]
    coords = dict.fromkeys("abcdwxyz", (0.0, 0.0))
    a = normalize(first, "perp a d b c", coords, structural_names=True)
    b = normalize(second, "perp x z w y", coords, structural_names=True)
    # A rule concluding an existing premise is discarded in either naming.
    assert a is b is None
    a = normalize(first, "cong b d c d", coords, structural_names=True)
    b = normalize(second, "cong w z y z", coords, structural_names=True)
    assert a is not None and b is not None
    assert a[0] == b[0]
    assert canonical_point_names(first, "cong b d c d", permutation_limit=1) is None
    first_form, first_maps = canonical_point_names(
        first, "cong b d c d", all_mappings=True
    )
    second_form, second_maps = canonical_point_names(
        second, "cong w z y z", all_mappings=True
    )
    assert first_form == second_form
    assert len(first_maps) == len(second_maps) > 1
    assert first_maps[0] == canonical_point_names(first, "cong b d c d")
    first_frame = canonical_point_names(first)
    second_frame = canonical_point_names(second)
    assert {canonical(rename_fact(f, first_frame)) for f in first} == {
        canonical(rename_fact(f, second_frame)) for f in second
    }


def test_proof_support_counts_distinct_seeds_and_unseeded_rows(tmp_path, monkeypatch):
    from newclid.discovery_experimental import pipeline

    source = tmp_path / "proofs.jsonl"
    source.write_text(
        '{"rules": ["a", "b", "a"], "seed": 5}\n'
        '{"rules": ["a", "b"], "seed": 5}\n'
        '{"rules": ["b"], "seed": 6}\n'
        '{"rules": ["c", "c", "d"]}\n'
        '{"rules": ["c"]}\n'
    )

    def extract(
        rows,
        line,
        *,
        include_local_compositions=False,
        shorten_frontiers=False,
        structural_names=False,
    ):
        return [
            {"rule_id": identifier, "rule_text": identifier, "line": line}
            for identifier in rows["rules"]
        ]

    monkeypatch.setattr(pipeline, "extract", extract)
    rows = list(supported_candidates(source, tmp_path, None, Counter(), Counter(), 2))
    assert rows == [
        {"rule_id": "b", "rule_text": "b", "line": 1},
        {"rule_id": "c", "rule_text": "c", "line": 4},
    ]


def test_publish_compresses_rules_with_colliding_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "newclid.discovery_experimental.pipeline.compress_by_proof",
        lambda *_, **__: None,
    )
    rule = Rule("shared", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    stages = {}
    assert publish_rules(tmp_path, [rule, rule], False, statistics=stages) == 1
    assert stages["input"]["rules"] == 2
    assert "reduce_algebraic_premises" in stages
    assert (tmp_path / "rules_discovered.txt").read_text() == rule.pipe() + "\n"


def test_guard_coverage_preserves_native_angle_defined_anchor():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        candidate_key,
        entails_guards,
    )
    from newclid.discovery_experimental.compression.guards import implied_angle_guards

    guard = "angle_defined a b c d e f g h"
    premises = ("perp c d e f",)
    required = tuple("diff " + pair for pair in ("a b", "c d", "e f", "g h"))
    first = Rule("first", premises, premises, (*required, guard))
    second = first._replace(name="second", guards=required)
    assert implied_angle_guards(first) == {guard: premises[0]}
    assert candidate_key(first) != candidate_key(second)
    assert not entails_guards(second, first)
    assert entails_guards(first, second)


def test_angle_guard_transports_nonparallel_witness():
    from newclid.discovery_experimental.compression.guards import implied_angle_guards

    guard = "angle_defined p0 p1 p2 p3 p0 p1 p2 p3"
    witness = "npara p4 p5 p6 p7"
    rule = Rule(
        "transport",
        ("para p0 p1 p4 p5", "para p2 p3 p6 p7"),
        ("eqangle p0 p1 p2 p3 p4 p5 p6 p7",),
        (guard, witness, "diff p2 p3"),
    )
    assert implied_angle_guards(rule) == {guard: (witness, *rule.premises)}
    assert not implied_angle_guards(rule._replace(premises=rule.premises[:1]))
    assert not implied_angle_guards(
        rule._replace(premises=("eqangle p0 p1 p4 p5 p4 p5 p0 p1", rule.premises[1]))
    )


def test_derivation_uses_only_distance_guards_checked_by_its_premises():
    from newclid.discovery_experimental.compression.certificate import check_derivation
    from newclid.discovery_experimental.compression.short_reduction import (
        ShortDerivationIndex,
    )

    premises = ("cong p0 p1 p2 p3",)
    head = "eqratio p0 p1 p2 p3 p2 p3 p0 p1"
    target = Rule("target", premises, (head,), ())
    support = Rule("support", premises, (head,), ("diff p0 p1",))
    bank = {support.name: support}
    steps = [(head.split(), [premises[0].split()], support.name)]
    assert check_derivation(target, bank, steps)
    proof = ShortDerivationIndex(bank.values()).find(target, bank)
    assert proof is not None and proof.sources == (support.name,)

    unsupported = support._replace(guards=("diff p0 p2",))
    assert not check_derivation(target, {support.name: unsupported}, steps)


def test_native_angle_guard_trimming_preserves_anchor_and_extra_domains():
    from newclid.discovery_experimental.compression.guards import (
        trim_native_angle_guards,
    )

    premise = "eqangle p0 p1 p2 p3 p4 p5 p2 p3"
    guard = "angle_defined p1 p0 p4 p5 p2 p3 p6 p7"
    different_anchor = "angle_defined p2 p3 p0 p1 p4 p5 p6 p7"
    domain = "diff p6 p7"
    rule = Rule("r", (premise,), ("para p0 p1 p4 p5",), (guard, domain))
    assert trim_native_angle_guards(rule).guards == (domain,)
    assert trim_native_angle_guards(rule._replace(guards=(guard,))).guards == (guard,)
    guards = (different_anchor, domain)
    assert trim_native_angle_guards(rule._replace(guards=guards)).guards == (domain,)
    assert trim_native_angle_guards(
        rule._replace(guards=(different_anchor,))
    ).guards == (different_anchor,)
    cyclic = "cyclic p0 p1 p2 p3"
    cyclic_guard = "angle_defined p0 p2 p0 p3 p1 p2 p1 p3"
    assert not trim_native_angle_guards(
        rule._replace(premises=(cyclic,), guards=(cyclic_guard,))
    ).guards


def test_angle_guard_aliases_identify_parallel_slopes():
    from newclid.discovery_experimental.compression.guards import angle_guard_aliases

    first = Rule(
        "first",
        ("para p0 p1 p4 p5", "para p2 p3 p6 p7"),
        ("para p0 p1 p4 p5",),
        ("angle_defined p0 p1 p2 p3 p0 p1 p2 p3",),
    )
    second = first._replace(
        name="second",
        conclusions=("para p2 p3 p6 p7",),
        guards=("angle_defined p4 p5 p6 p7 p4 p5 p6 p7",),
    )
    assert (
        angle_guard_aliases(first)[0][first.guards[0]]
        == angle_guard_aliases(second)[0][second.guards[0]]
    )
    assert not angle_guard_aliases(first._replace(premises=first.premises[:1]))[0]


def test_length_projection_can_include_guarded_triangle_sides():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        rowspace_key,
    )

    rule = Rule(
        "similar",
        ("simtrir p0 p1 p2 p3 p4 p5",),
        ("eqratio p0 p1 p0 p2 p3 p4 p3 p5",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
    )
    _, old, _ = rowspace_key(rule, projection="length")
    _, extended, _ = rowspace_key(rule, projection="length", triangle_sides=True)
    assert not old and len(extended) == 2
    assert rowspace_key(
        rule._replace(guards=()), projection="length", triangle_sides=True
    ) == rowspace_key(rule, projection="length")


def test_length_projection_can_include_the_whole_midpoint_segment():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        rowspace_key,
    )

    rule = Rule("midpoint", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    _, old, _ = rowspace_key(rule, projection="length")
    _, extended, _ = rowspace_key(rule, projection="length", midpoint_lengths=True)
    assert len(old) == 1
    assert len(extended) == 2


def test_rowspace_candidates_still_require_guard_equivalence():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        prove_rowspace_pair,
        rowspace_key,
    )

    ab = "cong p0 p1 p2 p3"
    bc = "cong p2 p3 p4 p5"
    ac = "cong p0 p1 p4 p5"
    first = Rule("first", (ab, bc), (ac,), ())
    second = Rule("second", (ab, ac), (bc,), ())
    assert rowspace_key(first) == rowspace_key(second)
    assert prove_rowspace_pair((first, second))[0] == "certified"
    guarded = second._replace(guards=("ncoll p0 p2 p4",))
    assert rowspace_key(first) == rowspace_key(guarded)
    assert prove_rowspace_pair((first, guarded))[0] == "unproved_guards"


def test_angle_guard_uses_nonalignment_transferred_by_angle_equality():
    from newclid.discovery_experimental.compression.matching import (
        direction_guard_by_contradiction,
    )

    angle = "eqangle p0 p1 p2 p3 p4 p5 p6 p7"
    guard = "angle_defined p0 p1 p2 p3 p0 p1 p2 p3"
    rule = Rule("example", (angle,), (), ("npara p4 p5 p6 p7",))
    assert direction_guard_by_contradiction(rule, guard)
    assert not direction_guard_by_contradiction(rule._replace(guards=()), guard)
    assert not direction_guard_by_contradiction(rule._replace(premises=()), guard)


def test_external_point_reproof_drops_only_guards_touching_unbound_points(monkeypatch):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    retained = "coll p0 p1 p2"
    rule = Rule(
        "auxiliary",
        (
            retained,
            "cong p0 p3 p1 p3",
            "cong p0 p3 p2 p3",
            "perp p0 p1 p0 p3",
            "coll p0 p1 p3",
        ),
        (retained,),
        ("diff p0 p1", "diff p0 p3"),
    )
    expected = rule._replace(premises=(retained,), guards=("diff p0 p1",))

    def certify(original, proposal, coordinates, *, seconds):
        assert original == rule
        assert proposal == expected
        return proposal

    monkeypatch.setattr(premise_reduction, "certify_algebraic_shortening", certify)
    assert premise_reduction._reprove_external_points(rule, ()) == [expected]


def test_external_point_reproof_revisits_degrees_after_a_removal(monkeypatch):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    head = "coll p0 p1 p2"
    bridge = "cong p0 p3 p1 p4"
    rule = Rule(
        "neighboring_auxiliaries",
        (
            head,
            bridge,
            "coll p0 p1 p4",
            "coll p0 p2 p4",
            "para p0 p4 p1 p2",
            "perp p0 p4 p1 p2",
        ),
        (head,),
        ("diff p0 p3", "diff p0 p4"),
    )
    monkeypatch.setattr(
        premise_reduction,
        "certify_algebraic_shortening",
        lambda _, proposal, *_a, **_kw: proposal,
    )
    first, second = premise_reduction._reprove_external_points(rule, ())
    assert bridge not in first.premises
    assert first.guards == ("diff p0 p4",)
    assert second.premises == (head,)
    assert second.guards == ()


def test_directional_guard_proof_requires_both_orientation_domains():
    from newclid.discovery_experimental.compression.body_merging import (
        _directional_guard_proved,
    )

    rule = Rule(
        "midpoint",
        ("midp p1 p0 p2",),
        ("para p0 p1 p1 p2",),
        ("ncoll p0 p1 p3", "ncoll p0 p2 p3"),
    )
    guard = "sameclock p0 p1 p3 p0 p2 p3"
    assert _directional_guard_proved(rule, guard)
    assert not _directional_guard_proved(rule._replace(guards=rule.guards[:1]), guard)
    assert not _directional_guard_proved(rule, "sameclock p0 p1 p3 p0 p3 p2")


def test_shared_guard_reproof_checks_conclusion_domain(monkeypatch):
    from newclid.discovery_experimental.compression import body_merging

    angle = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    proper = "ncoll p0 p1 p2"
    original = Rule(
        "example",
        ("cong p0 p1 p0 p2",),
        (angle,),
        ("angle_defined " + angle.split(" ", 1)[1], proper),
    )
    monkeypatch.setattr(
        body_merging, "certify_algebraic_shortening", lambda *args, **kwargs: True
    )
    assert (
        body_merging._certify_shared_guards(
            (original, original._replace(guards=(proper,)), ())
        )
        == "missing_domain"
    )
    assert (
        body_merging._certify_shared_guards(
            (original, original._replace(guards=()), ())
        )
        == "missing_domain"
    )
    angle_only = original._replace(guards=original.guards[:1])
    relaxed = angle_only._replace(guards=())
    assert (
        body_merging._certify_shared_guards(
            (angle_only, relaxed, ()), runtime_domains=True
        )
        == "certified"
    )
    extra = angle_only._replace(
        premises=(*angle_only.premises, "cong p1 p3 p2 p3"),
        guards=(*angle_only.guards, "diff p0 p3"),
    )
    assert (
        body_merging._certify_shared_guards(
            (extra, extra._replace(guards=()), ()), runtime_domains=True
        )
        == "unproved"
    )
    non_ddar = Rule(
        "non_ddar",
        ("cong p0 p1 p0 p2",),
        ("simtri p0 p1 p2 p0 p1 p2",),
        ("ncoll p0 p1 p2",),
    )
    assert (
        body_merging._certify_shared_guards(
            (non_ddar, non_ddar._replace(guards=()), ()), runtime_domains=True
        )
        == "missing_domain"
    )


def test_cross_body_merge_requires_the_source_to_prove_the_representative(monkeypatch):
    from newclid.discovery_experimental.compression import body_merging

    ab = "cong p0 p1 p2 p3"
    bc = "cong p2 p3 p4 p5"
    ac = "cong p0 p1 p4 p5"
    source = Rule("source", (ab, bc), (ac,), ())
    representative = Rule("representative", (ab, ac), (bc,), ())
    monkeypatch.setattr(
        body_merging, "certify_algebraic_rule", lambda *args, **kw: True
    )
    job = (source, representative, frozenset(), (), ())
    assert body_merging._prove_cross_body(job)[0] == "certified"
    assert (
        body_merging._prove_cross_body((source._replace(premises=(ab,)), *job[1:]))[0]
        == "missing_domain"
    )


def test_cross_body_can_retain_implied_representative_guards(monkeypatch):
    from newclid.discovery_experimental.compression import body_merging
    from newclid.discovery_experimental.compression.matching import guard_key

    ab = "cong p0 p1 p2 p3"
    bc = "cong p2 p3 p4 p5"
    ac = "cong p0 p1 p4 p5"
    source = Rule("source", (ab, bc), (ac,), ())
    representative = Rule("representative", (ab, ac), (bc,), ("diff p4 p5",))
    seen = []

    def certify(rule, *args, **kwargs):
        seen.append(rule)
        return True

    monkeypatch.setattr(body_merging, "certify_algebraic_rule", certify)
    guards = frozenset(map(guard_key, representative.guards))
    assert (
        body_merging._prove_cross_body((source, representative, guards, (), ()))[0]
        == "certified"
    )
    assert seen == [
        source._replace(premises=representative.premises, guards=representative.guards)
    ]

    unsupported = representative._replace(guards=("diff p0 p2",))
    guards = frozenset(map(guard_key, unsupported.guards))
    assert (
        body_merging._prove_cross_body((source, unsupported, guards, (), ()))[0]
        == "representative_guards_unproved"
    )


def test_cross_body_runtime_domain_fallback_allows_eqangle_merge(monkeypatch):
    from collections import Counter

    from newclid.discovery_experimental.compression import body_merging
    from newclid.discovery_experimental.compression.matching import guard_key

    ab = "cong p0 p1 p2 p3"
    bc = "cong p2 p3 p4 p5"
    ac = "cong p0 p1 p4 p5"
    angle = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    angle_domain = "angle_defined " + angle.split(" ", 1)[1]
    source = Rule(
        "source", (ab, bc), (angle,), ("diff p0 p1", angle_domain, "ncoll p0 p1 p3")
    )
    representative = Rule("rep", (ab, ac), ("cong p0 p1 p0 p1",), ("diff p0 p1",))
    common = frozenset([guard_key("diff p0 p1")])
    pts = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 1.0, 1.0),
        ("p4", 2.0, 0.0),
        ("p5", 2.0, 1.0),
    )
    seen = []

    def fake_certify(original, context, _points, **_kwargs):
        seen.append((original.name, context.guards))
        return True

    monkeypatch.setattr(body_merging, "certify_rule_with_runtime_domains", fake_certify)
    monkeypatch.setattr(
        body_merging, "has_counterexample", lambda *args, **kwargs: False
    )

    counts = Counter()
    rows = {"rep": {"points": [{"name": n, "x": x, "y": y} for n, x, y in pts]}}
    assert body_merging._passes_cross_body_prefilter(
        source,
        representative,
        common,
        rows,
        {"source": {n for n, _, _ in pts}, "rep": {n for n, _, _ in pts}},
        {"rep": {}},
        counts,
    )
    assert counts["head_domain_unproved"] == 0
    assert (
        body_merging._prove_cross_body((source, representative, common, pts, pts))[0]
        == "certified"
    )
    assert seen == [("source", ("diff p0 p1",))]


def test_cross_body_runtime_domain_fallback_rejects_non_ddar_head():
    from collections import Counter

    from newclid.discovery_experimental.compression import body_merging
    from newclid.discovery_experimental.compression.matching import guard_key

    ab = "cong p0 p1 p2 p3"
    bc = "cong p2 p3 p4 p5"
    ac = "cong p0 p1 p4 p5"
    source = Rule(
        "source",
        (ab, bc),
        ("simtri p0 p1 p2 p0 p1 p2",),
        ("diff p0 p1", "ncoll p0 p1 p2"),
    )
    representative = Rule("rep", (ab, ac), ("cong p0 p1 p0 p1",), ("diff p0 p1",))
    common = frozenset([guard_key("diff p0 p1")])
    counts = Counter()
    assert not body_merging._passes_cross_body_prefilter(
        source, representative, common, {}, {"source": set(), "rep": set()}, {}, counts
    )
    assert counts["head_domain_unproved"] == 1
    assert (
        body_merging._prove_cross_body((source, representative, common, (), ()))[0]
        == "head_domain_unproved"
    )


def test_cross_body_reuses_conclusion_only_after_reverse_proof(monkeypatch):
    from newclid.discovery_experimental.compression import body_merging

    ab = "cong p0 p1 p2 p3"
    bc = "cong p2 p3 p4 p5"
    ac = "cong p0 p1 p4 p5"
    source = Rule("source", (ab, bc), (ac,), ())
    representative = Rule("representative", (ab, ac), (bc,), ())
    monkeypatch.setattr(
        body_merging, "check_statements", lambda row, facts: [True] * len(facts)
    )
    monkeypatch.setattr(body_merging, "check_runtime", lambda row: {"passed": True})
    status, proof = body_merging._prove_cross_body(
        (source, representative, frozenset(), (), ()),
        reuse_certified_conclusions=True,
    )
    assert status == "certified"
    assert proof[-1][2] == "reused_certified_conclusions"
    monkeypatch.setattr(body_merging, "check_runtime", lambda row: {"passed": False})
    assert (
        body_merging._prove_cross_body(
            (source, representative, frozenset(), (), ()),
            reuse_certified_conclusions=True,
        )[0]
        == "source_head_unproved"
    )


def test_cross_body_can_reprove_original_premises_before_reuse(monkeypatch):
    from newclid.discovery_experimental.compression import body_merging

    missing = "coll p0 p1 p2"
    original = Rule("original", (missing,), ("cong p0 p1 p1 p2",), ())
    proposed = original._replace(premises=("midp p1 p0 p2",))
    monkeypatch.setattr(body_merging, "unproved_premises", lambda *args: (missing,))
    monkeypatch.setattr(
        body_merging, "check_statements", lambda row, facts: [True] * len(facts)
    )
    monkeypatch.setattr(body_merging, "check_runtime", lambda row: {"passed": True})
    evidence = [(proposed.name, missing, "flint", ())]

    def prove(job):
        assert job == (proposed, original, ((missing,), ()))
        return "certified", evidence

    monkeypatch.setattr(body_merging, "prove_pair", prove)
    assert body_merging._reuse_context(original, proposed, ()) == (None, ())
    assert body_merging._reuse_context(
        original, proposed, (), reprove_prerequisites=True
    ) == (True, evidence)


def test_local_body_index_keeps_head_points_and_checks_missing_premises(monkeypatch):
    from collections import Counter

    from newclid.discovery_experimental.compression import body_merging

    collinear = "coll p0 p1 p2"
    congruent = "cong p0 p3 p1 p3"
    perpendicular = "perp p0 p3 p0 p1"
    head = ("cong p0 p1 p1 p2",)
    source = Rule("source", (collinear, congruent), head, ())
    short = Rule("short", (collinear,), head, ())
    near = Rule("near", (collinear, perpendicular), head, ())
    source_three = source._replace(
        name="source_three", premises=(*source.premises, "cong p1 p2 p2 p3")
    )
    near_three = near._replace(
        name="near_three", premises=(*near.premises, "para p1 p2 p0 p3")
    )
    source_four = source_three._replace(
        name="source_four", premises=(*source_three.premises, "cong p0 p1 p2 p3")
    )
    near_four = near_three._replace(
        name="near_four", premises=(*near_three.premises, "perp p0 p2 p1 p3")
    )
    source_five = source_four._replace(
        name="source_five", premises=(*source_four.premises, "cong p0 p2 p2 p3")
    )
    near_five = near_four._replace(
        name="near_five", premises=(*near_four.premises, "para p0 p1 p2 p3")
    )
    unbound = source._replace(name="unbound", conclusions=(congruent,))
    bank = {
        rule.name: rule
        for rule in (
            source,
            short,
            near,
            source_three,
            near_three,
            source_four,
            near_four,
            source_five,
            near_five,
            unbound,
        )
    }
    monkeypatch.setattr(
        body_merging, "check_statements", lambda row, facts: [True] * len(facts)
    )
    candidates = {
        (missing, old, representative)
        for missing, _, old, representative, _ in body_merging._local_body_candidates(
            bank, dict.fromkeys(bank, ()), Counter()
        )
    }
    assert (0, "source", "short") in candidates
    assert (1, "source", "near") in candidates
    assert (2, "source_three", "near_three") in candidates
    assert (3, "source_four", "near_four") in candidates
    assert (4, "source_five", "near_five") in candidates
    assert (0, "unbound", "short") not in candidates


def test_cross_body_uses_original_antecedent_families_after_shortening(monkeypatch):
    from collections import Counter

    from newclid.discovery_experimental.compression import body_merging

    left = Rule("left", ("coll p0 p1 p2",), ("cong p0 p1 p0 p2",), ())
    right = left._replace(name="right", premises=("perp p0 p1 p0 p2",))
    unrelated = right._replace(name="unrelated", premises=("para p0 p1 p0 p2",))
    bank = {rule.name: rule for rule in (left, right, unrelated)}
    monkeypatch.setattr(
        body_merging, "check_statements", lambda row, facts: [True] * len(facts)
    )
    candidates = body_merging._cross_body_candidates(
        bank,
        dict.fromkeys(bank, ()),
        Counter(),
        antecedent_families={"left": 0, "right": 0, "unrelated": 1},
    )
    assert {
        (source, representative) for _, _, source, representative, _ in candidates
    } == {
        ("left", "right"),
        ("right", "left"),
    }


def test_subset_body_index_finds_strict_containment_with_the_same_points():
    from collections import Counter

    from newclid.discovery_experimental.compression.body_merging import (
        _subset_body_candidates,
    )

    a = Rule("a", ("coll p0 p1 p2",), ("cong p0 p1 p1 p2",), ())
    b = a._replace(name="b", premises=("coll p2 p0 p1", "cong p0 p1 p0 p2"))
    c = b._replace(name="c", premises=(*b.premises, "coll p0 p1 p3"))
    d = a._replace(name="d", premises=("coll p1 p0 p2",))
    bank = {rule.name: rule for rule in (a, b, c, d)}
    candidates = list(_subset_body_candidates(bank, dict.fromkeys(bank, ()), Counter()))
    assert [
        (source, representative) for _, _, source, representative, _ in candidates
    ] == [
        ("b", "a"),
        ("b", "d"),
    ]


def test_exact_antecedent_equivalence_requires_angle_domain():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        domain_available,
    )

    rule = Rule(
        "source",
        ("cong p0 p1 p2 p3",),
        ("eqangle p0 p1 p2 p3 p0 p1 p2 p3",),
        (),
    )
    assert not domain_available(rule, rule.conclusions[0])
    assert domain_available(
        rule._replace(guards=("npara p0 p1 p2 p3",)), rule.conclusions[0]
    )


def test_directional_coverage_requires_every_head_and_guard():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        _entailed_guard_candidates,
    )
    from newclid.discovery_experimental.rules import canonical

    body = ("coll p0 p1 p2", "coll p2 p3 p4")
    goal = ("para p0 p1 p2 p3",)
    target = Rule("target", body, goal, ())
    support = Rule("support", body, goal, ("diff p0 p1",))

    def candidates(first, second):
        rules = {rule.name: rule for rule in (first, second)}
        heads = {
            name: {canonical(f) for f in rule.conclusions}
            for name, rule in rules.items()
        }
        return {
            (target.name, source.name)
            for target, source, _, _ in _entailed_guard_candidates(rules, heads)
        }

    assert ("target", "support") in candidates(target, support)
    assert ("target", "support") not in candidates(
        target, support._replace(guards=("diff p0 p4",))
    )
    assert ("target", "support") not in candidates(
        target._replace(conclusions=(*goal, "cong p0 p1 p2 p3")), support
    )


def test_directional_coverage_aligns_points_in_conclusions():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        _head_aligned_candidates,
    )
    from newclid.discovery_experimental.rules import canonical

    target = Rule("target", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    source = Rule("source", ("midp p4 p5 p6",), ("coll p4 p5 p6",), ())
    aligned = target._replace(name="already_aligned")
    rules = {rule.name: rule for rule in (target, source, aligned)}
    heads = {
        name: {canonical(head) for head in rule.conclusions}
        for name, rule in rules.items()
    }
    matches = list(_head_aligned_candidates(rules, heads))
    assert any(
        first == target
        and mapped == target._replace(name=source.name)
        and mapping == {"p4": "p0", "p5": "p1", "p6": "p2"}
        for first, mapped, _, _, mapping in matches
    )
    assert (target, aligned, (), False, {}) not in matches
    inclusive = list(_head_aligned_candidates(rules, heads, include_identity=True))
    assert (target, aligned, (), False, {}) in inclusive


def test_premise_alignment_can_bind_points_outside_the_head():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        _premise_aligned_candidates,
    )
    from newclid.discovery_experimental.compression.model import rename_rule
    from newclid.discovery_experimental.rules import canonical

    target = Rule(
        "target",
        ("midp p4 p0 p2", "midp p5 p1 p3", "cong p4 p5 p0 p1"),
        ("para p0 p1 p2 p3",),
        (),
    )
    mapping = {f"p{i}": f"p{i}" for i in range(6)}
    mapping.update(p4="p5", p5="p4")
    source = rename_rule(target, mapping)._replace(name="source")
    bank = {rule.name: rule for rule in (target, source)}
    heads = {
        name: {canonical(head) for head in rule.conclusions}
        for name, rule in bank.items()
    }
    assert any(
        first == target
        and second.name == source.name
        and set(map(canonical, second.premises)) == set(map(canonical, target.premises))
        for first, second, *_ in _premise_aligned_candidates(bank, heads)
    )


def test_rule_compression_preserves_guards_and_requires_aliasing_for_contraction():
    premises = ("cong p0 p1 p0 p2", "cong p0 p1 p0 p3")
    conclusions = ("cong p1 p0 p2 p0",)
    narrow = Rule("narrow", premises, conclusions, ("diff p2 p3", "diff p2 p3"))
    broad = Rule("broad", premises, conclusions, ())

    [contracted] = compress_rule_bank([broad], allow_aliased_points=True)
    assert contracted.premises == premises[:1]
    assert contracted.conclusions == conclusions

    [distinct] = compress_rule_bank([broad], allow_aliased_points=False)
    assert distinct == broad

    [guarded] = compress_rule_bank([narrow], allow_aliased_points=True)
    assert guarded.premises == premises
    assert guarded.guards == ("diff p2 p3",)

    assert compress_rule_bank([narrow, broad], allow_aliased_points=True) == [
        contracted
    ]


def test_rename_coverage_requires_the_corresponding_guard():
    short = Rule("short", ("perp p0 p1 p0 p2",), ("ncoll p0 p1 p2",), ("diff p1 p2",))
    long = Rule(
        "long",
        ("perp p4 p5 p4 p6", "cong p4 p5 p4 p6"),
        ("ncoll p4 p5 p6",),
        ("diff p5 p6",),
    )
    assert remove_renamed_covered_rules([long, short]) == [short]
    unguarded = long._replace(guards=())
    assert remove_renamed_covered_rules([unguarded, short]) == [unguarded, short]


def test_rename_coverage_can_use_congruence_transitivity():
    first = "cong p0 p1 p2 p3"
    second = "cong p2 p3 p4 p5"
    consequence = "cong p0 p1 p4 p5"
    goal = ("perp p0 p1 p4 p5",)
    source = Rule("source", (consequence,), goal, ("ncoll p0 p1 p4",))
    target = Rule("target", (first, second), goal, source.guards)
    assert remove_renamed_covered_rules([target, source]) == [target, source]
    witnesses = {}
    assert remove_renamed_covered_rules(
        [target, source],
        entail_premises=True,
        witnesses=witnesses,
    ) == [source]
    covering_name, mapping = witnesses["target"]
    assert covering_name == "source"
    assert set(mapping) == {"p0", "p1", "p4", "p5"}
    assert len(set(mapping.values())) == 4
    unguarded = target._replace(guards=())
    assert remove_renamed_covered_rules([unguarded, source], entail_premises=True) == [
        unguarded,
        source,
    ]


def test_publication_exports_entailed_coverage_witnesses(tmp_path, monkeypatch):
    from newclid.discovery_experimental import pipeline

    monkeypatch.setattr(pipeline, "compress_rule_bank", lambda rules, **kwargs: rules)
    first, second = "cong p0 p1 p2 p3", "cong p2 p3 p4 p5"
    goal = ("perp p0 p1 p4 p5",)
    source = Rule("source", ("cong p0 p1 p4 p5",), goal, ())
    target = Rule("target", (first, second), goal, ())
    stats = {}
    assert (
        publish_rules(
            tmp_path,
            [target, source],
            False,
            statistics=stats,
            entailed_coverage=True,
        )
        == 1
    )
    [witness] = map(
        json.loads, (tmp_path / "coverage-witnesses.jsonl").read_text().splitlines()
    )
    assert witness["target"] == target.pipe()
    assert witness["source"] == source.pipe()
    assert witness["certificate"]["sources"] == ["source"]
    assert stats["entailed_coverage"]["rules"] == 1
    assert (tmp_path / "rules_discovered.txt").read_text() == source.pipe() + "\n"


def test_antecedent_domain_proves_distinct_points_by_square_contradiction():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        domain_evidence,
    )

    goal = "cong p0 p1 p0 p2"
    rule = Rule(
        "perpendiculars",
        ("perp p0 p2 p1 p3", "perp p0 p2 p2 p3"),
        (goal,),
        (),
    )
    assert domain_evidence(rule, goal) == ("diff p0 p1", "diff p0 p2")
    assert domain_evidence(rule._replace(premises=rule.premises[:1]), goal) is None


def test_antecedent_angle_domain_uses_known_angle_on_subset_of_directions():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        domain_available,
    )

    known = "eqangle p0 p1 p2 p3 p0 p1 p2 p3"
    goal = "eqangle p0 p1 p2 p3 p4 p5 p6 p7"
    rule = Rule("source", (known, "cong p4 p5 p6 p7"), (goal,), ())
    assert domain_available(rule, goal)
    assert not domain_available(rule._replace(premises=(known,)), goal)
    assert not domain_available(
        rule._replace(premises=("cong p0 p1 p2 p3", rule.premises[1])), goal
    )


def test_antecedent_domain_rejects_collision_by_direction_chain():
    from newclid.discovery_experimental.compression.matching import (
        distinct_by_collision,
    )

    rule = Rule(
        "direction",
        ("para p0 p1 p4 p5", "para p4 p5 p6 p7", "perp p0 p2 p6 p7"),
        (),
        (),
    )
    assert distinct_by_collision(rule, ("p1", "p2"))
    assert not distinct_by_collision(
        rule._replace(premises=rule.premises[::2]), ("p1", "p2")
    )


def test_antecedent_angle_domain_can_transfer_nonparallel_direction():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        domain_evidence,
    )

    goal = "eqangle p0 p1 p2 p3 p0 p1 p2 p3"
    rule = Rule(
        "transfer-angle",
        ("eqangle p0 p1 p2 p3 p4 p5 p6 p7",),
        (goal,),
        ("npara p4 p5 p6 p7",),
    )
    assert domain_evidence(rule, goal) == ("diff p0 p1", "diff p2 p3")
    assert domain_evidence(rule._replace(guards=()), goal) is None


def test_publication_keeps_entailed_coverage_candidate_without_proof(
    tmp_path, monkeypatch
):
    from newclid.discovery_experimental import pipeline

    source = Rule("source", ("perp p0 p1 p0 p2",), ("coll p0 p1 p2",), ())
    target = Rule("target", ("para p0 p1 p0 p2",), source.conclusions, ())

    def propose(rules, *, accept, **_kwargs):
        names = {p: p for p in ("p0", "p1", "p2")}
        return [source] if accept("target", "source", names) else rules

    monkeypatch.setattr(pipeline, "compress_rule_bank", lambda rules, **kwargs: rules)
    monkeypatch.setattr(pipeline, "remove_renamed_covered_rules", propose)
    monkeypatch.setattr(pipeline, "compress_by_proof", lambda *args, **kwargs: None)
    stats = {}
    assert (
        publish_rules(
            tmp_path, [source, target], False, entailed_coverage=True, statistics=stats
        )
        == 2
    )
    assert stats["entailed_coverage"]["unverified"] == 1
    assert (tmp_path / "coverage-witnesses.jsonl").read_text() == ""


def test_entailed_premises_require_collinearity_and_transfer_perpendicularity():
    from newclid.discovery_experimental.compression.matching import entailed_premises
    from newclid.discovery_experimental.rules import canonical

    premises = (
        "cong p0 p1 p0 p2",
        "coll p0 p1 p2",
        "para p0 p1 p3 p4",
        "perp p3 p4 p5 p6",
    )
    derived = {canonical(fact) for fact in entailed_premises(premises)}
    assert canonical("midp p0 p1 p2") in derived
    assert canonical("perp p0 p1 p5 p6") in derived
    without_collinearity = (premises[0], *premises[2:])
    assert all(
        not fact.startswith("midp ") for fact in entailed_premises(without_collinearity)
    )


def test_joined_collinear_lines_preserve_distinctness_and_transfer_perpendicularity():
    from newclid.discovery_experimental.compression.matching import entailed_premises
    from newclid.discovery_experimental.rules import canonical

    premises = ("coll p0 p1 p2", "coll p1 p2 p3", "perp p0 p1 p4 p5")
    cross = canonical("coll p0 p2 p3")
    without_cross_distance = set(map(canonical, entailed_premises(premises)))
    assert cross not in without_cross_distance
    assert canonical("perp p2 p3 p4 p5") in without_cross_distance
    assert all(kind != "para" for kind, _ in without_cross_distance)
    assert cross in set(map(canonical, entailed_premises(premises, ("diff p0 p3",))))
    disconnected = ("coll p0 p1 p2", "coll p2 p3 p6", "perp p0 p1 p4 p5")
    assert canonical("perp p2 p3 p4 p5") not in set(
        map(canonical, entailed_premises(disconnected))
    )


def test_direction_chains_distinguish_perpendicularity_and_proper_parallelism():
    from newclid.discovery_experimental.compression.matching import entailed_premises
    from newclid.discovery_experimental.rules import canonical

    premises = ("perp p0 p1 p2 p3", "perp p2 p3 p4 p5", "perp p4 p5 p6 p7")
    parallel = canonical("para p0 p1 p4 p5")
    derived = set(map(canonical, entailed_premises(premises)))
    assert canonical("perp p0 p1 p6 p7") in derived
    assert parallel not in derived
    guards = ("ncoll p0 p1 p4", "diff p0 p5", "diff p1 p5")
    assert parallel in set(map(canonical, entailed_premises(premises, guards)))


def test_entailed_triangle_ratios_require_explicit_nondegeneracy():
    from newclid.discovery_experimental.compression.matching import entailed_premises
    from newclid.discovery_experimental.rules import canonical

    similarity = ("simtrir p0 p1 p2 p3 p4 p5",)
    guards = ("ncoll p0 p1 p2", "ncoll p3 p4 p5")
    ratio = canonical("eqratio p0 p1 p1 p2 p3 p4 p4 p5")
    assert ratio in set(map(canonical, entailed_premises(similarity, guards)))
    assert entailed_premises(similarity, guards[:1]) == ()
    circle = ("cyclic p0 p1 p2 p3",)
    angle = canonical("eqangle p2 p0 p2 p1 p3 p0 p3 p1")
    assert angle in set(map(canonical, entailed_premises(circle)))


def test_rename_coverage_uses_only_distance_guards_entailed_by_premises():
    source = Rule(
        "short",
        ("cong p0 p1 p2 p3",),
        ("para p0 p2 p1 p3",),
        ("diff p0 p1",),
    )
    target = source._replace(
        name="long",
        premises=(*source.premises, "coll p0 p1 p4"),
        guards=(),
    )
    assert remove_renamed_covered_rules([source, target]) == [source, target]
    assert remove_renamed_covered_rules(
        [source, target],
        entail_guards=True,
    ) == [source]
    alternative = source._replace(name="alternative")
    witnesses = {}
    assert remove_renamed_covered_rules(
        [source, alternative, target],
        entail_guards=True,
        accept=lambda name, support, _: (
            name == target.name and support == alternative.name
        ),
        witnesses=witnesses,
    ) == [source, alternative]
    assert witnesses[target.name][0] == alternative.name
    unsupported = source._replace(guards=("diff p0 p2",))
    assert remove_renamed_covered_rules(
        [unsupported, target],
        entail_guards=True,
    ) == [unsupported, target]
    midpoint = Rule(
        "midpoint",
        ("midp p0 p1 p2",),
        ("cong p0 p1 p0 p2",),
        ("diff p1 p2",),
    )
    implicit = midpoint._replace(
        name="implicit",
        premises=(*midpoint.premises, "coll p0 p1 p3"),
        guards=(),
    )
    assert remove_renamed_covered_rules([midpoint, implicit], entail_guards=True) == [
        midpoint
    ]


def test_native_distance_chain_also_requires_a_noncoincidence_check():
    from newclid.discovery_experimental.compression.guards import (
        trim_native_distance_guards,
    )

    rule = Rule(
        "chain",
        ("cong p0 p1 p1 p2", "cong p2 p3 p4 p5"),
        ("coll p0 p1 p2",),
        ("ncoll p0 p2 p3", "diff p0 p3", "diff p0 p4"),
    )
    assert trim_native_distance_guards(rule) == rule
    assert trim_native_distance_guards(rule, distance_chains=True).guards == (
        "ncoll p0 p2 p3",
        "diff p0 p4",
    )
    without_distinction = rule._replace(guards=("diff p0 p3",))
    assert (
        trim_native_distance_guards(without_distinction, distance_chains=True)
        == without_distinction
    )


def test_multi_conclusion_rule_can_use_different_surviving_sources():
    midpoint = "midp p0 p1 p2"
    congruence = "cong p0 p1 p0 p2"
    collinear = "coll p0 p1 p2"
    first = Rule("equal", (midpoint,), (congruence,), ())
    second = Rule("line", (midpoint,), (collinear,), ("diff p1 p2",))
    both = Rule("both", (midpoint,), (congruence, collinear), second.guards)
    rules = [both, first, second]
    witnesses = {}
    assert remove_individually_covered_conclusions(rules, witnesses=witnesses) == [
        first,
        second,
    ]
    assert {rule_id for rule_id, _ in witnesses["both"].values()} == {"equal", "line"}
    assert remove_individually_covered_conclusions([both, first]) == [both, first]
    assert remove_individually_covered_conclusions(
        [both, first],
        allow_partial=True,
    ) == [both._replace(conclusions=(collinear,)), first]
    unguarded = both._replace(guards=())
    assert remove_individually_covered_conclusions([unguarded, first, second]) == [
        first,
        second,
    ]


def test_merge_algebraic_antecedents_needs_both_implications_and_the_same_guards():
    shared = "cong p0 p1 p1 p2"
    left = Rule(
        "left",
        (shared, "cong p1 p2 p2 p3"),
        ("cong p0 p1 p2 p3",),
        (),
    )
    right = Rule(
        "right",
        (shared, "cong p0 p1 p2 p3"),
        ("cong p1 p2 p2 p3",),
        (),
    )
    witnesses = {}
    [merged] = merge_algebraic_antecedents([left, right], witnesses=witnesses)
    assert merged == left._replace(conclusions=left.conclusions + right.conclusions)
    assert witnesses == {"right": ("left", None)}
    weaker = right._replace(name="weaker", premises=("cong p0 p1 p2 p3",))
    guarded = right._replace(name="guarded", guards=("diff p0 p3",))
    assert merge_algebraic_antecedents([left, weaker, guarded]) == [
        left,
        weaker,
        guarded,
    ]


def test_projection_batches_account_for_large_rule_bodies():
    from newclid.discovery_experimental.compression.matching import (
        _projection_batches,
    )

    premises = tuple(f"diff p0 p{i}" for i in range(1, 41))
    rules = [Rule(str(i), premises, (), ()) for i in range(3)]
    batches = list(_projection_batches(rules, max_missing=3, minimum_shared=5))
    assert batches == [[rule] for rule in rules]


def test_merge_renamed_antecedents_needs_the_same_guards():
    a = Rule("a", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ("diff p1 p2",))
    b = Rule("b", ("midp p5 p6 p7",), ("cong p5 p6 p5 p7",), ("diff p6 p7",))
    evidence = {}
    [merged] = merge_renamed_antecedents([a, b], witnesses=evidence)
    assert set(merged.conclusions) == {"coll p0 p1 p2", "cong p0 p1 p0 p2"}
    assert evidence["b"][0] == "a"
    loose = b._replace(guards=())
    assert merge_renamed_antecedents([a, loose]) == [a, loose]
    assert merge_renamed_antecedents([a, b], changed_names=set()) == [a, b]
    assert merge_renamed_antecedents([a, b], changed_names={"b"}) == [merged]


def test_rename_coverage_requires_one_mapping_for_all_conclusions():
    short = Rule(
        "short",
        ("perp p0 p1 p0 p2",),
        ("coll p0 p1 p3", "coll p0 p2 p4"),
        ("diff p3 p4",),
    )
    long = Rule(
        "long",
        ("perp p5 p6 p5 p7", "midp p10 p6 p7"),
        ("coll p8 p6 p5", "coll p9 p7 p5"),
        ("diff p8 p9",),
    )
    assert remove_renamed_covered_rules(
        [long, short], include_multi_conclusion=True
    ) == [short]

    # Both conclusions match individually, but sharing p8 would identify two
    # points in the source, so this rule must remain.
    shared = long._replace(conclusions=("coll p8 p6 p5", "coll p8 p7 p5"))
    assert remove_renamed_covered_rules(
        [shared, short], include_multi_conclusion=True
    ) == [shared, short]


def test_rename_coverage_budget_counts_only_compatible_shapes(monkeypatch):
    from newclid.discovery_experimental.compression import coverage

    same_head = ("ncoll p0 p1 p2",)
    distractors = [
        Rule(f"other-{i}", ("cyclic p0 p1 p2 p3",), same_head, ()) for i in range(128)
    ]
    match = coverage.find_match

    def match_non_distractor(source, options, **kwargs):
        # Keep the same-shape distractors separate without spending the fixture on
        # building 128 distinct point incidence graphs.
        return source[1][1][0] != "cyclic" and match(source, options, **kwargs)

    monkeypatch.setattr(coverage, "find_match", match_non_distractor)
    short = Rule("short", ("perp p0 p1 p0 p2",), same_head, ())
    long = Rule("long", ("perp p4 p5 p4 p6", "midp p7 p5 p6"), ("ncoll p4 p5 p6",), ())
    assert remove_renamed_covered_rules([*distractors, short, long]) == [
        *distractors,
        short,
    ]


def test_rename_coverage_can_scan_past_incompatible_candidate():
    head = ("ncoll p0 p1 p2",)
    distractor = Rule("other", ("perp p0 p1 p0 p3",), head, ())
    short = Rule("short", ("perp p0 p1 p0 p2",), head, ())
    target = short._replace(name="long", premises=(*short.premises, "midp p3 p1 p2"))
    rules = [distractor, short, target]
    assert remove_renamed_covered_rules(rules, candidate_limit=1) == rules
    assert remove_renamed_covered_rules(rules, candidate_limit=None) == rules[:2]


def test_equivalent_renamed_guards_can_merge_into_second_representative(tmp_path):
    from newclid.discovery_experimental.compression.body_merging import (
        merge_equivalent_renamed_guards,
    )

    first = Rule(
        "first",
        ("cong p0 p1 p0 p2",),
        ("midp p0 p1 p2", "coll p0 p1 p2"),
        ("ncoll p0 p1 p2",),
    )
    second = Rule("second", ("cong p3 p4 p3 p5",), ("coll p3 p4 p5",), ())
    third = Rule("third", ("cong p6 p7 p6 p8",), ("perp p6 p7 p6 p8",), ())
    bank = {rule.name: rule for rule in (first, second, third)}
    report = merge_equivalent_renamed_guards(bank, tmp_path / "merged", 1)

    assert report["removed"] == 1
    assert report["covered_heads"] == 1
    assert bank == {
        "first": first._replace(conclusions=("midp p0 p1 p2",)),
        "second": second._replace(conclusions=("coll p3 p4 p5", "perp p3 p4 p3 p5")),
    }


def test_equivalent_renamed_guards_retry_symmetric_premise_mapping():
    from newclid.discovery_experimental.compression.body_merging import (
        _equivalent_guard_edits,
    )

    first = Rule(
        "first",
        ("cong p0 p1 p0 p2", "midp p3 p4 p5"),
        ("coll p3 p4 p5",),
        ("diff p1 p3",),
    )
    second = first._replace(name="second", guards=("diff p2 p3",))
    identity = {f"p{i}": f"p{i}" for i in range(6)}

    primary, alternatives = _equivalent_guard_edits(
        [(first, identity), (second, identity)]
    )

    assert primary == []
    [(source, destination, mapping)] = alternatives
    assert (source, destination) == ("second", "first")
    assert mapping["p2"] == "p1"
    assert mapping["p3"] == "p3"


def test_shared_body_coverage_checks_later_support_with_equal_guard_count():
    from newclid.discovery_experimental.compression.body_merging import _covered_heads

    head = "cong p0 p2 p1 p3"
    strong = Rule("a", ("para p0 p2 p1 p3",), (head,), ("ncoll p0 p1 p2",))
    weak = strong._replace(name="z", guards=("diff p0 p1",))

    assert _covered_heads([strong, weak]) == [("a", {head: "z"})]


def test_direction_guard_shortening_preserves_unproved_guard(tmp_path):
    from newclid.discovery_experimental.compression.body_merging import (
        shorten_directional_guards,
    )

    rule = Rule(
        "circle",
        ("cyclic p0 p1 p2 p3",),
        ("eqangle p0 p1 p0 p2 p3 p1 p3 p2",),
        ("ncoll p0 p1 p2", "nperp p0 p1 p2 p3"),
    )
    bank = {rule.name: rule}
    report = shorten_directional_guards(bank, tmp_path / "shortened", 1)

    assert report["removed_guards"] == 1
    assert bank[rule.name].guards == ("nperp p0 p1 p2 p3",)


def test_merge_keeps_each_conclusion_and_preserves_distinct_guards():
    first = Rule("a", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    second = first._replace(name="b", conclusions=("cong p0 p1 p0 p2",))
    guarded = second._replace(name="guarded", guards=("diff p1 p2",))
    assert merge_conclusions([first, second, guarded]) == [
        first._replace(conclusions=first.conclusions + second.conclusions),
        guarded,
    ]


def test_pack_premises_preserves_the_existing_circle_domains():
    rule = Rule(
        "circle",
        ("cong p0 p1 p0 p2", "cong p0 p2 p0 p3"),
        ("cyclic p1 p2 p3 p4",),
        ("ncoll p1 p2 p3", "ncoll p0 p1 p2", "ncoll p0 p2 p3"),
    )
    assert pack_premises(rule) == rule._replace(premises=("circle p0 p1 p2 p3",))
    weak = rule._replace(guards=rule.guards[:1])
    assert pack_premises(weak) == weak
    midpoint = Rule(
        "midpoint", ("coll p0 p1 p2", "cong p0 p1 p0 p2"), ("coll p0 p1 p2",), ()
    )
    assert pack_premises(midpoint).premises == ("midp p0 p1 p2",)


def test_incidence_reduction_requires_a_shared_anchor_and_distinct_new_points():
    for premises, anchor, cross in (
        (("coll a b c", "coll a b d", "coll a c d"), "diff b a", "diff c d"),
        (
            ("cyclic a b c d", "cyclic a b c e", "cyclic a b d e"),
            "ncoll c a b",
            "diff d e",
        ),
    ):
        rule = Rule("example", premises, ("perp a b a c",), (anchor, cross))
        assert reduce_incidence_premises(rule) == rule._replace(premises=premises[:2])
        for guard in rule.guards:
            incomplete = rule._replace(guards=(guard,))
            assert reduce_incidence_premises(incomplete) == incomplete


def test_builtin_isosceles_replay_requires_an_explicit_domain():
    from newclid.discovery_experimental.compression.certificate import (
        builtin_theory,
        check_derivation,
        normalize_builtin_trace,
    )

    premises = ("cong p0 p1 p0 p2",)
    heads = ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",)
    guarded = Rule("target", premises, heads, ("ncoll p0 p1 p2",))
    _, sources = builtin_theory()
    trace = normalize_builtin_trace(
        [
            (heads[0].split(), [premises[0].split()], "r111"),
        ]
    )
    assert check_derivation(guarded, sources, trace, allow_linear_ar=True)
    assert (
        check_derivation(
            guarded._replace(guards=()),
            sources,
            trace,
            allow_linear_ar=True,
        )
        is None
    )


def test_builtin_search_retries_an_unproved_orientation(monkeypatch):
    from types import SimpleNamespace

    from newclid import api
    from newclid.discovery_experimental.compression.certificate import (
        find_builtin_derivation,
    )

    premise = "midp p0 p1 p2"
    head = "cong p0 p1 p0 p2"
    rule = Rule("target", (premise,), (head,), ())
    attempts = []

    def run_ddar(name, points, inputs, goals, levels, config):
        attempts.append((levels, config["r63"]))
        if config["r63"]:
            return True, [
                (
                    ["sameclock", "p0", "p1", "p2", "p1", "p2", "p0"],
                    [],
                    "Numerical Check",
                ),
            ]
        return True, [(head.split(), [premise.split()], "r56")]

    monkeypatch.setattr(api, "DDAR", SimpleNamespace(run_ddar=run_ddar))
    proof = find_builtin_derivation(rule, [])
    assert proof is not None
    assert attempts == [(5, True), (5, False)]


def test_orientation_replay_transfers_area_sign_across_a_midpoint():
    from newclid.discovery_experimental.compression.certificate import (
        _orientation_chain,
    )

    facts = ("midp p0 p1 p2", "ncoll p1 p2 p3")
    assert set(_orientation_chain("sameclock p1 p0 p3 p0 p2 p3", facts)) == set(facts)
    assert _orientation_chain("sameclock p0 p1 p3 p0 p2 p3", facts) is None
    assert _orientation_chain("sameclock p1 p0 p3 p0 p2 p3", facts[:1]) is None


def test_orientation_replay_preserves_area_sign_along_a_parallel_line():
    from newclid.discovery_experimental.compression.certificate import (
        _orientation_chain,
    )

    facts = ("para p0 p1 p2 p3", "ncoll p0 p1 p2")
    assert set(_orientation_chain("sameclock p0 p1 p2 p0 p1 p3", facts)) == set(facts)
    assert _orientation_chain("sameclock p0 p1 p2 p1 p0 p3", facts) is None
    assert _orientation_chain("sameclock p0 p1 p2 p0 p1 p3", facts[:1]) is None


def test_area_witness_chains_parallel_moves_without_intermediate_domain_guards():
    from newclid.discovery_experimental.compression.certificate import (
        _orientation_area_witness,
    )

    facts = ("para p0 p1 p2 p3", "para p0 p1 p3 p4", "ncoll p0 p1 p2")
    assert set(_orientation_area_witness("sameclock p0 p1 p2 p0 p1 p4", facts)) == set(
        facts
    )
    assert _orientation_area_witness("sameclock p0 p1 p2 p1 p0 p4", facts) is None
    assert _orientation_area_witness("sameclock p0 p1 p2 p0 p1 p4", facts[:2]) is None


def test_proof_slice_preserves_point_bindings():
    from newclid.discovery_experimental.compression.certificate import (
        slice_proof_premises,
    )

    a = "coll p0 p1 p2"
    b = "cong p0 p1 p1 p2"
    c = "cong p0 p1 p0 p2"
    mid = "midp p1 p0 p2"
    goal = "eqratio p0 p1 p0 p2 p1 p2 p0 p2"
    rule = Rule("target", (a, b, c), (goal,), ("diff p0 p2",))
    trace = [
        (mid.split(), [a.split(), b.split()], "r54"),
        (goal.split(), [mid.split()], "AR"),
    ]
    assert slice_proof_premises(rule, trace) == rule._replace(premises=(a, b))
    assert (
        slice_proof_premises(
            rule._replace(premises=(*rule.premises, "cong p0 p1 p0 p3")),
            trace,
        )
        is None
    )


def test_equivalent_slice_keeps_unproved_omissions(monkeypatch):
    from newclid.discovery_experimental.compression import certificate

    midpoint = "midp p0 p1 p2"
    redundant = "cong p0 p1 p0 p2"
    unproved = "perp p0 p1 p1 p2"
    rule = Rule("target", (midpoint, redundant, unproved), ("coll p0 p1 p2",), ())
    proposal = rule._replace(premises=(midpoint,))
    monkeypatch.setattr(
        certificate, "certify_algebraic_shortening", lambda *args, **kw: None
    )
    assert certificate.certify_equivalent_slice(rule, proposal, []) == rule._replace(
        premises=(midpoint, unproved),
    )


def test_coverage_derives_concyclicity_across_a_certified_shared_triangle():
    from newclid.discovery_experimental.compression.coverage import (
        remove_renamed_covered_rules,
    )
    from newclid.discovery_experimental.compression.matching import entailed_premises
    from newclid.discovery_experimental.rules import canonical

    premises = ("cyclic p0 p1 p2 p3", "cyclic p0 p1 p2 p4")
    guards = ("ncoll p0 p2 p1", "diff p3 p4")
    cross_circle = canonical("cyclic p0 p1 p3 p4")
    assert cross_circle in set(map(canonical, entailed_premises(premises, guards)))
    for guard in guards:
        assert cross_circle not in set(
            map(canonical, entailed_premises(premises, (guard,)))
        )
    head = ("eqangle p0 p3 p1 p3 p0 p4 p1 p4",)
    source = Rule("source", ("cyclic p0 p1 p3 p4",), head, ())
    target = Rule("target", premises, head, guards)
    assert remove_renamed_covered_rules([source, target]) == [source, target]
    assert remove_renamed_covered_rules([source, target], entail_premises=True) == [
        source
    ]


def test_three_step_composition_keeps_the_external_boundary():
    from newclid.discovery_experimental.extraction import _local_compositions

    known = {
        "1": "cong a b b c",
        "2": "cong b c c d",
        "3": "cong c d d e",
        "4": "cong d e e f",
        "5": "cong a b c d",
        "6": "cong a b d e",
        "7": "cong a b e f",
    }
    deps = {"5": ["1", "2"], "6": ["5", "3"], "7": ["6", "4"]}
    args = (known, deps, set(), {}, {}, ["7"])
    two = [frontier for _, _, _, frontier, _ in _local_compositions(*args, steps=2)]
    three = [frontier for _, _, _, frontier, _ in _local_compositions(*args, steps=3)]
    assert two == [{"3", "4", "5"}]
    assert three == [*two, {"1", "2", "3", "4"}]


def test_cyclic_removes_only_the_noncollinearity_check_it_performs():
    rule = Rule(
        "cyclic",
        ("cyclic p0 p1 p2 p3",),
        ("cong p0 p1 p2 p3",),
        ("ncoll p0 p1 p2", "ncoll p0 p1 p3"),
    )
    assert trim_guards(rule, bounded_coordinates=False).guards == ("ncoll p0 p1 p3",)


def test_algebraic_compression_uses_retained_length_relations():
    rule = Rule(
        "length_chain",
        ("cong p0 p1 p2 p3", "cong p2 p3 p4 p5", "cong p0 p1 p4 p5"),
        ("perp p0 p1 p4 p5",),
        ("diff p1 p4",),
    )
    assert reduce_premises(rule) == rule._replace(premises=rule.premises[:2])
    assert compress_rule_bank([rule], allow_aliased_points=False) == [
        rule._replace(premises=rule.premises[:2])
    ]
    assert compress_rule_bank(
        [rule], allow_aliased_points=False, algebraic_compression=False
    ) == [rule]


def test_rename_coverage_does_not_treat_constants_as_points():
    rule = Rule("half", ("coll p0 p1 p2",), ("rconst p0 p1 p1 p2 1/2",), ())
    third = rule._replace(name="third", conclusions=("rconst p0 p1 p1 p2 1/3",))
    assert remove_renamed_covered_rules([rule, third]) == [rule, third]


def test_whole_multi_rule_requires_a_joint_certificate():
    premise = ("midp p0 p1 p2",)
    first = Rule("first", premise, ("cong p0 p1 p0 p2",), ())
    last = Rule("last", premise, ("cyclic p0 p1 p2 p0",), ())
    target = Rule("target", premise, (*first.conclusions, *last.conclusions), ())
    live = {rule.name: rule for rule in (first, last, target)}
    index = ShortDerivationIndex(live.values())
    proof = index.find_all_heads(target, live)
    assert proof is not None
    assert proof.sources == ("first", "last")
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof
    assert index.find_all_heads(target, {"first": first, "target": target}) is None


def test_whole_multi_rule_reuses_a_proven_intermediate(monkeypatch):
    premise = ("midp p0 p1 p2",)
    first = Rule("first", premise, ("cong p0 p1 p0 p2",), ())
    last = Rule("last", first.conclusions, ("coll p0 p1 p2",), ())
    target = Rule("target", premise, (*last.conclusions, *first.conclusions), ())
    live = {rule.name: rule for rule in (first, last, target)}
    index = ShortDerivationIndex(live.values())
    find = index.find
    tried = []

    def track(rule, bank, **limits):
        tried.extend(rule.conclusions)
        return find(rule, bank, **limits)

    monkeypatch.setattr(index, "find", track)
    proof = index.find_all_heads(target, live)
    assert proof is not None
    assert tried == list(last.conclusions)
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_whole_multi_rule_searches_from_an_earlier_head(monkeypatch):
    midpoint = "midp p0 p1 p2"
    radius = "cong p0 p1 p0 p2"
    third_radius = "cong p0 p1 p0 p3"
    noncollinear = "ncoll p1 p2 p3"
    circle = "circle p0 p1 p2 p3"
    first = Rule("first", (midpoint,), (radius,), ())
    last = Rule("last", (radius, third_radius, noncollinear), (circle,), ())
    target = Rule(
        "target", (midpoint, third_radius, noncollinear), (radius, circle), ()
    )
    live = {rule.name: rule for rule in (first, last, target)}
    index = ShortDerivationIndex(live.values())
    find = index.find
    tried = []

    def track(rule, bank, **limits):
        tried.append(rule)
        return find(rule, bank, **limits)

    monkeypatch.setattr(index, "find", track)
    proof = index.find_all_heads(target, live)
    assert proof is not None and proof.sources == ("first", "last")
    assert [rule.premises for rule in tried] == [
        target.premises,
        (*target.premises, radius),
    ]
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_coverage_support_filter_keeps_all_eligible_directions():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        _entailed_guard_candidates,
    )

    reference = Rule("reference", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    target = reference._replace(name="target", guards=("diff p0 p2",))
    alternate = reference._replace(name="alternate")
    unmatched = reference._replace(name="unmatched", conclusions=("cong p0 p1 p0 p2",))
    bank = {r.name: r for r in (reference, target, alternate, unmatched)}
    heads = {name: set(rule.conclusions) for name, rule in bank.items()}
    expected = [
        pair
        for pair in _entailed_guard_candidates(bank, heads)
        if pair[1].name == reference.name
    ]
    assert (
        list(_entailed_guard_candidates(bank, heads, support_names={reference.name}))
        == expected
    )


def test_direct_derivation_can_use_one_head_of_a_multi_conclusion_source():
    midpoint = "midp p0 p1 p2"
    congruence = "cong p0 p1 p0 p2"
    source = Rule("source", (midpoint,), ("coll p0 p1 p2", congruence), ())
    target = Rule("target", (midpoint, "diff p1 p2"), (congruence,), ())
    live = {source.name: source}
    proof = ShortDerivationIndex(live.values()).find_direct(target, live)
    assert proof is not None and proof.sources == (source.name,)
    assert check_derivation(target, live, proof.steps, allow_linear_ar=True) == proof


def test_short_derivation_can_prefer_a_protected_source():
    new = Rule("a_new", ("midp p0 p1 p2",), ("cong p0 p1 p0 p2",), ())
    existing = new._replace(name="z_existing")
    target = new._replace(name="target")
    live = {rule.name: rule for rule in (new, existing, target)}
    index = ShortDerivationIndex(live.values(), preferred_sources={existing.name})
    proof = index.find(target, live)
    assert proof is not None and proof.sources == (existing.name,)


def test_short_pass_records_the_certificate_that_lost_a_source(tmp_path):
    from newclid.discovery_experimental.compression.short_reduction import run_short

    first = Rule("first", ("midp p0 p1 p2",), ("circle p0 p1 p2 p0",), ())
    second = first._replace(name="second")
    bank = {rule.name: rule for rule in (first, second)}
    output = tmp_path / "cyclic-dependency"
    run_short(bank, output, 1, None, 1, dependency_order=True, retry_stale=True)
    phase = json.loads((output / "summary.json").read_text())["passes"][0]
    [survivor] = bank.values()
    [stale] = phase["stale_certificates"]
    assert stale["target"] == survivor.pipe()
    assert set(stale["certificate"]["sources"]) == {"first", "second"} - bank.keys()


def test_short_target_filter_keeps_out_of_range_sources(tmp_path):
    from newclid.discovery_experimental.compression.short_reduction import run_short

    source = Rule("source", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    target = source._replace(
        name="target",
        premises=(*source.premises, "cong p0 p1 p0 p2"),
    )
    multi = target._replace(
        name="multi", conclusions=(*target.conclusions, "para p0 p1 p1 p2")
    )
    bank = {rule.name: rule for rule in (source, multi, target)}
    run_short(
        bank,
        tmp_path / "filtered",
        1,
        1,
        1,
        target_predicates=("coll",),
        target_premise_range=(2, 2),
        single_head_only=True,
    )
    assert bank == {"source": source, "multi": multi}


def test_split_proof_pass_checks_both_conclusions_of_one_rule(tmp_path):
    from newclid.discovery_experimental.compression.short_reduction import run_short

    premises = ("midp p0 p1 p2",)
    first = Rule("first", premises, ("coll p0 p1 p2",), ())
    second = Rule("second", premises, ("cong p0 p1 p0 p2",), ())
    target = Rule("target", premises, (*first.conclusions, *second.conclusions), ())
    bank = {rule.name: rule for rule in (first, second, target)}
    output = tmp_path / "split"
    run_short(bank, output, 1, None, 1, split_heads=True, dependency_order=True)

    assert bank == {"first": first, "second": second}
    edits = [
        json.loads(line) for line in (output / "edits.jsonl").read_text().splitlines()
    ]
    assert len(edits) == 2


def test_singular_polynomial_round_trip_with_large_coefficient():
    import sympy as sp

    from newclid.discovery_experimental.algebra.search import parse_polynomial
    from newclid.discovery_experimental.algebra.singular import polynomial_text

    variable = sp.Symbol("z1")
    coefficient = "9" * 5914
    expression = parse_polynomial(f"{coefficient}*z1^2-z1", [variable])
    assert expression.coeff(variable, 2) == 10**5914 - 1
    assert polynomial_text(expression) == f"{coefficient}*z1^2 - z1"


def test_singular_polynomial_text_accepts_unhashable_flint_polynomials():
    from flint import fmpq_mpoly_ctx

    from newclid.discovery_experimental.algebra.singular import polynomial_text

    (variable,) = fmpq_mpoly_ctx.get(("z1",)).gens()
    assert polynomial_text(variable**2 - variable) == "z1^2 - z1"


def test_stage_registry_resolves_names_and_groups():
    from newclid.discovery_experimental.compression.registry import (
        ALL_STAGE_SPECS,
        PROOF_STAGE_SPECS,
        STAGES_BY_GROUP,
        resolve_disabled_stages,
    )

    assert len(ALL_STAGE_SPECS) == 19
    assert len(STAGES_BY_GROUP) == 10
    resolved = resolve_disabled_stages(
        ["trim_guards, promote-eqpoint", "group:struct:guards"]
    )
    assert resolved == frozenset({"trim_guards", "promote-eqpoint"})
    assert STAGES_BY_GROUP["proof:premise_reproving"] == (
        "promote-eqpoint",
        "reprove-length",
        "prune-complex-rules",
    )
    assert STAGES_BY_GROUP["proof:guard_and_cross_body"] == (
        "reproof-shared-guards",
        "reproof-cross-body",
    )
    assert STAGES_BY_GROUP["proof:final_reduction"] == (
        "reprove-minimal-guards",
        "reproof-native-leave-one",
        "reproof-post-native-local-body",
    )
    proof_names = [spec.name for spec in PROOF_STAGE_SPECS]
    assert (
        proof_names.index("promote-eqpoint")
        < proof_names.index("prune-complex-rules")
        < proof_names.index("reproof-shared-guards")
    )
    assert (
        proof_names.index("reproof-shared-guards")
        < proof_names.index("reprove-minimal-guards")
        < proof_names.index("reproof-native-leave-one")
        < proof_names.index("reproof-post-native-local-body")
    )
    with pytest.raises(ValueError):
        resolve_disabled_stages(["nonexistent-stage"])
    with pytest.raises(ValueError):
        resolve_disabled_stages(["group:nonexistent-group"])


def test_compress_rule_bank_can_disable_structural_stages():
    rule = Rule("r", ("cyclic p0 p1 p2 p3",), ("coll p0 p1 p2",), ("ncoll p0 p1 p2",))
    stats_default = {}
    [kept_default] = compress_rule_bank(
        [rule], allow_aliased_points=False, statistics=stats_default
    )
    assert kept_default.guards == ()
    assert "trim_guards" in stats_default

    stats_skipped = {}
    [kept_skipped] = compress_rule_bank(
        [rule],
        allow_aliased_points=False,
        statistics=stats_skipped,
        disabled_stages={"trim_guards"},
    )
    assert kept_skipped.guards == ("ncoll p0 p1 p2",)
    assert "trim_guards" not in stats_skipped


def test_compress_by_proof_can_disable_proof_stages(tmp_path):
    from newclid.discovery_experimental.compression.workflow import compress_by_proof

    first = Rule("first", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ())
    second = first._replace(name="second")
    bank = {rule.name: rule for rule in (first, second)}
    out = tmp_path / "proof-comp"
    compress_by_proof(
        bank,
        out,
        1,
        deep_proof_compression=False,
        disabled_stages={"equivalent", "equivalent-linear-bodies"},
    )
    assert not (out / "equivalent").exists()
    assert not (out / "equivalent-linear-bodies").exists()


def test_cli_list_stages_outputs_structural_and_proof_stages(monkeypatch, capsys):
    import sys

    from newclid.discovery_experimental.__main__ import main

    monkeypatch.setattr(sys, "argv", ["discovery_experimental", "--list-stages"])
    main()
    stdout = capsys.readouterr().out
    assert "group:struct:syntax" in stdout
    assert "trim_guards" in stdout
    assert "group:proof:premise_reproving" in stdout
    assert "promote-eqpoint" in stdout


def test_singular_persistent_session_handles_sequential_queries_and_timeout_recovery():
    import sympy as sp

    from newclid.discovery_experimental.algebra.singular import search

    z1, z2 = sp.symbols("z1 z2")
    status, info = search([z1 - 1, z2 - 2], [z1, z2], z1 - 1, (), 0, (), 5)
    assert status == "certified"
    assert info["STATUS"] == "certified"

    status, info = search([z1 - 1], [z1, z2], z2 - 2, (), 0, (), 5)
    assert status == "unproved"
    assert info is None

    status, info = search([z1**3 * z2], [z1, z2], z2, [z1], 0, (), 5)
    assert status == "certified"
    assert info["USED"] == "1"
    assert info["POWERS"] == "3"

    z = sp.symbols("z1:7")
    hard_inputs = [
        sum(z) - 1,
        z[0] * z[1]
        + z[1] * z[2]
        + z[2] * z[3]
        + z[3] * z[4]
        + z[4] * z[5]
        + z[5] * z[0]
        - 2,
        z[0] * z[1] * z[2]
        + z[1] * z[2] * z[3]
        + z[2] * z[3] * z[4]
        + z[3] * z[4] * z[5]
        + z[4] * z[5] * z[0]
        + z[5] * z[0] * z[1]
        - 3,
        z[0] * z[1] * z[2] * z[3]
        + z[1] * z[2] * z[3] * z[4]
        + z[2] * z[3] * z[4] * z[5]
        + z[3] * z[4] * z[5] * z[0]
        - 4,
        z[0] * z[1] * z[2] * z[3] * z[4] + z[1] * z[2] * z[3] * z[4] * z[5] - 5,
        sum(var**2 for var in z) - 7,
    ]
    status, _ = search(hard_inputs, list(z), z[0] + z[1] - 1, (), 0, (), 0.02)
    assert status == "backend_timeout"

    status, info = search([z1 - 3, z2 - 4], [z1, z2], z1 - 3, (), 0, (), 5)
    assert status == "certified"
    assert info["STATUS"] == "certified"


def test_numerical_filter_detects_essential_vs_redundant_premises():
    from newclid.discovery_experimental.compression.numerical_filter import (
        essential_premises,
        has_counterexample,
    )

    points = [("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 2.0, 0.0)]
    rule = Rule(
        "midp_rule",
        ("midp p1 p0 p2", "cong p0 p1 p1 p2"),
        ("coll p0 p1 p2",),
        (),
    )
    assert has_counterexample(
        rule, rule._replace(premises=("cong p0 p1 p1 p2",)), points
    )
    assert not has_counterexample(
        rule, rule._replace(premises=("midp p1 p0 p2",)), points
    )
    assert essential_premises(rule, points) == {"midp p1 p0 p2"}


def test_cross_body_prefilter_rejects_missing_head_domain_and_dual_counterexample(
    monkeypatch,
):
    from newclid.discovery_experimental.compression import body_merging

    # Case 1: dropping an unentailed domain guard on a non-DDAR head triggers head_domain_unproved pre-IPC.
    source_domain = Rule(
        "src_domain",
        ("cong p0 p1 p0 p2", "cong p0 p2 p0 p3"),
        ("simtri p0 p1 p2 p0 p1 p2",),
        ("ncoll p0 p1 p2", "diff p0 p3"),
    )
    rep_domain = Rule(
        "rep_domain",
        ("cong p0 p1 p0 p2",),
        ("cong p0 p1 p0 p2",),
        (),
    )
    coords = {
        "src_domain": (
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 0.0, 1.0),
            ("p3", -1.0, 0.0),
        ),
        "rep_domain": (("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 0.0, 1.0)),
    }
    counts = Counter()
    domain_candidates = list(
        body_merging._cross_body_candidates(
            {"src_domain": source_domain, "rep_domain": rep_domain},
            coords,
            counts,
            antecedent_families={"src_domain": "fam", "rep_domain": "fam"},
        )
    )
    assert domain_candidates == []
    assert counts["head_domain_unproved"] == 1

    # Case 2: source conclusion false on representative coords triggers dual_numerical_rejected.
    source_dual = Rule(
        "src_dual",
        ("cong p0 p1 p1 p2", "cong p1 p2 p2 p3"),
        ("coll p0 p1 p2",),
        (),
    )
    rep_dual = Rule(
        "rep_dual",
        ("cong p0 p1 p1 p2", "cong p2 p3 p0 p1"),
        ("cong p0 p1 p1 p2",),
        (),
    )
    dual_coords = {
        "src_dual": (
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 2.0, 0.0),
            ("p3", 2.0, 1.0),
        ),
        "rep_dual": (
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 1.0, 1.0),
            ("p3", 2.0, 1.0),
        ),
    }
    cross_counts = Counter()
    dual_cross = list(
        body_merging._cross_body_candidates(
            {"src_dual": source_dual, "rep_dual": rep_dual},
            dual_coords,
            cross_counts,
            antecedent_families={"src_dual": "fam", "rep_dual": "fam"},
        )
    )
    local_counts = Counter()
    rep_local = Rule(
        "rep_local",
        ("cong p0 p1 p1 p2", "perp p1 p2 p2 p3"),
        ("cong p0 p1 p1 p2",),
        (),
    )
    dual_local_coords = {
        "src_dual": dual_coords["src_dual"],
        "rep_local": dual_coords["rep_dual"],
    }
    dual_local = list(
        body_merging._local_body_candidates(
            {"src_dual": source_dual, "rep_local": rep_local},
            dual_local_coords,
            local_counts,
        )
    )
    # src_dual -> rep_* fails dual numerical check; rep_* -> src_dual (same prem len) passes.
    assert [src for _, _, src, _, _ in dual_cross] == ["rep_dual"]
    assert cross_counts["dual_numerical_rejected"] == 1
    assert [src for _, _, src, _, _ in dual_local] == ["rep_local"]
    assert local_counts["dual_numerical_rejected"] == 1

    # Case 3: missing domain on unproved antecedent premise triggers missing_domain pre-IPC.
    source_dom_miss = Rule(
        "src_dom_miss",
        ("cong p0 p1 p1 p2", "cong p0 p2 p0 p2"),
        ("cong p0 p1 p1 p2",),
        (),
    )
    rep_dom_miss = Rule(
        "rep_dom_miss",
        ("eqangle p0 p1 p1 p2 p0 p1 p1 p2",),
        ("cong p0 p1 p1 p2",),
        (),
    )
    dom_miss_pts = (("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 1.0, 1.0))
    dom_miss_counts = Counter()
    dom_miss_candidates = list(
        body_merging._cross_body_candidates(
            {"src_dom_miss": source_dom_miss, "rep_dom_miss": rep_dom_miss},
            {"src_dom_miss": dom_miss_pts, "rep_dom_miss": dom_miss_pts},
            dom_miss_counts,
            antecedent_families={"src_dom_miss": "fam", "rep_dom_miss": "fam"},
        )
    )
    assert dom_miss_candidates == []
    assert dom_miss_counts["missing_domain"] == 1

    # Case 4: _prove_cross_body rejects geometric counterexamples before prove_pair.
    source_ce = Rule("src_ce", ("midp p1 p0 p2",), ("coll p0 p1 p2",), ())
    rep_ce = Rule("rep_ce", ("cong p0 p1 p1 p2",), ("cong p0 p1 p1 p2",), ())
    ce_pts = (("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 2.0, 0.0))
    monkeypatch.setattr(
        body_merging,
        "prove_pair",
        lambda *args, **kwargs: pytest.fail("prove_pair should not be called"),
    )
    assert body_merging._prove_cross_body(
        (source_ce, rep_ce, frozenset(), ce_pts, ce_pts)
    ) == ("source_head_unproved", ())


def test_merge_shared_guards_prefilters_and_deduplicates_jobs(monkeypatch, tmp_path):
    from newclid.discovery_experimental.compression import body_merging

    angle = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    angle_domain = "angle_defined p0 p1 p0 p2 p0 p1 p0 p2"

    keep_dom = Rule(
        "keep_dom",
        ("cong p0 p1 p0 p2",),
        ("cong p0 p2 p0 p1",),
        (),
    )
    strippable = Rule(
        "strippable",
        ("cong p0 p1 p0 p2",),
        ("perp p0 p1 p0 p2",),
        ("diff p1 p2",),
    )
    missing_dom = Rule(
        "missing_dom",
        ("cong p0 p1 p0 p2",),
        (angle,),
        (angle_domain, "ncoll p0 p1 p2"),
    )
    bank = {r.name: r for r in (keep_dom, strippable, missing_dom)}
    coords = {
        name: (("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 0.0, 1.0)) for name in bank
    }

    calls = []

    class InlineWorkers:
        def __init__(self, _limit):
            pass

        def call(self, fn, arg, _timeout):
            calls.append((arg[0].name, arg[1].guards))
            return {"status": "ok", "output": fn(arg)}

        def close(self):
            pass

    monkeypatch.setattr(body_merging, "Workers", InlineWorkers)
    monkeypatch.setattr(
        body_merging, "certify_algebraic_shortening", lambda *args, **kwargs: True
    )

    out = tmp_path / "shared_guards"
    body_merging.merge_shared_guards(bank, coords, out, 1, runtime_domains=False)

    summary = json.loads((out / "summary.json").read_text())
    # missing_dom -> common=() fails head_domains_hold pre-IPC.
    assert summary["counts"]["missing_domain"] >= 1
    assert all(name != "missing_dom" for name, _ in calls)
    # Stripping "diff p0 p1" -> () was called only once and merged strippable into keep_dom.
    assert calls == [("strippable", ())]
    assert set(bank) == {"keep_dom", "missing_dom"}
    assert "perp p0 p1 p0 p2" in bank["keep_dom"].conclusions


def test_simplify_polynomial_system_native_matches_sympy_and_falls_back():
    import sympy as sp

    from newclid.discovery_experimental.algebra.exact_geometry import (
        eliminate_linear_variables,
    )
    from newclid.discovery_experimental.algebra.polynomial_precondition import (
        cancel_guarded_factors,
        simplify_polynomial_system_native,
    )

    x, y, z, w = sp.symbols("x y z w")
    equations = [y - (x + 1), z * (w**2 - 1), (x + 1) * (z - 2)]
    variables = [x, y, z, w]
    nonzero = [y, x + 1, (x, y - 1)]

    native_out = simplify_polynomial_system_native(equations, variables, nonzero)
    assert native_out is not None
    sym_eqs, sym_vars, sym_subs = eliminate_linear_variables(equations, variables)
    sym_eqs, sym_vars, sym_subs, sym_factors = cancel_guarded_factors(
        sym_eqs, sym_vars, nonzero, sym_subs
    )
    nat_eqs, nat_vars, nat_subs, nat_factors = native_out
    assert nat_vars == sym_vars
    assert [sp.expand(e) for e in nat_eqs] == [sp.expand(e) for e in sym_eqs]
    assert dict(nat_subs) == dict(sym_subs)
    assert nat_factors == sym_factors

    inconsistent = simplify_polynomial_system_native([x - 1, y], [x, y], [y])
    assert inconsistent is not None and inconsistent[3] is None

    irrational = simplify_polynomial_system_native([x - sp.sqrt(2)], [x], [])
    assert irrational is None


def test_native_basis_parse_and_incremental_check_reduction():
    import flint
    import sympy as sp

    from newclid.discovery_experimental.algebra.search import (
        _check_reduction,
        _parse_native_basis,
        _reuse_verified_basis,
    )

    z1, z2 = sp.symbols("z1 z2")
    variables = [z1, z2]
    basis = _parse_native_basis(
        {"GB_SIZE": "2", "GB_1": "z1 - 1", "GB_2": "z2^2 - 1"}, variables
    )
    assert all(isinstance(poly, flint.fmpz_mpoly) for poly in basis)

    native = _reuse_verified_basis(basis, variables)
    assert native.convert(basis[0]) == basis[0]

    # (z2 - 1)^2 * (z2 + 1) * z1^2 == (z2 - 1) * (z2^2 - 1) * z1^2 == 0 (mod basis)
    assert _check_reduction(native, z2 - 1, [z2 + 1, z1], [0, 1], [1, 2], 2)
    # Missing (z2 + 1) factor leaves (z2 - 1)^2 * z1^2 != 0 (mod z2^2 - 1, z1 - 1).
    assert not _check_reduction(native, z2 - 1, [z2 + 1, z1], [1], [2], 2)


def test_configure_runtime_accumulates_preloads_without_overwriting(monkeypatch):
    import multiprocessing as mp

    from newclid import process_workers

    recorded = []
    monkeypatch.setattr(process_workers, "_PRELOADS", [])
    monkeypatch.setattr(
        mp, "set_forkserver_preload", lambda modules: recorded.append(list(modules))
    )

    process_workers.configure_runtime("mod.alpha", "mod.beta")
    process_workers.configure_runtime("mod.beta", "mod.gamma")
    assert recorded == [
        ["mod.alpha", "mod.beta"],
        ["mod.alpha", "mod.beta", "mod.gamma"],
    ]


def test_reprove_length_uses_shorter_timeout_for_batch_than_leaf_probes(monkeypatch):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    rule = Rule(
        "batch_leaf",
        ("coll p0 p1 p2", "cong p0 p1 p2 p3", "cong p0 p2 p1 p3"),
        ("coll p0 p1 p2",),
        (),
    )
    seen = []

    def record(original, proposal, _points, *, seconds):
        seen.append((len(original.premises) - len(proposal.premises), seconds))
        return None

    monkeypatch.setattr(premise_reduction, "certify_algebraic_shortening", record)
    premise_reduction._reprove_length(rule, (), 10, None, attempt_seconds=0.8)

    batch_timeouts = [sec for dropped, sec in seen if dropped > 1]
    leaf_timeouts = [sec for dropped, sec in seen if dropped == 1]
    assert batch_timeouts == [pytest.approx(0.32)]
    assert leaf_timeouts == [
        pytest.approx(0.44),
        pytest.approx(0.44),
        pytest.approx(0.44),
    ]


def test_pack_premises_normalizes_self_cancelling_eqratio_and_eqangle():
    # All 4 eqratio self-cancellation forms collapse to cong while keeping cancelled diff.
    cases = [
        ("eqratio p0 p1 p0 p1 p2 p3 p4 p5", "cong p2 p3 p4 p5", "diff p0 p1"),
        ("eqratio p2 p3 p4 p5 p0 p1 p0 p1", "cong p2 p3 p4 p5", "diff p0 p1"),
        ("eqratio p0 p1 p2 p3 p0 p1 p4 p5", "cong p2 p3 p4 p5", "diff p0 p1"),
        ("eqratio p2 p3 p0 p1 p4 p5 p0 p1", "cong p2 p3 p4 p5", "diff p0 p1"),
    ]
    for eqr, expected_cong, expected_diff in cases:
        rule = Rule(
            "eqr",
            ("coll p0 p1 p2", eqr),
            ("cong p2 p3 p4 p5",),
            (),
        )
        packed = pack_premises(rule)
        assert expected_cong in packed.premises
        assert eqr not in packed.premises
        assert expected_diff in packed.guards

    # eqangle with 4 surviving points becomes para + preserves all segment diff guards.
    eqa_para = Rule(
        "eqa_para",
        ("coll p0 p1 p2", "eqangle p0 p1 p2 p3 p0 p1 p4 p5"),
        ("para p2 p3 p4 p5",),
        (),
    )
    packed_para = pack_premises(eqa_para)
    assert "para p2 p3 p4 p5" in packed_para.premises
    assert {"diff p0 p1", "diff p2 p3", "diff p4 p5"} <= set(packed_para.guards)

    # eqangle with 3 surviving points becomes coll + preserves all segment diff guards.
    eqa_coll = Rule(
        "eqa_coll",
        ("cong p0 p1 p0 p2", "eqangle p0 p1 p0 p2 p0 p1 p0 p3"),
        ("coll p0 p2 p3",),
        (),
    )
    packed_coll = pack_premises(eqa_coll)
    assert "coll p0 p2 p3" in packed_coll.premises
    assert {"diff p0 p1", "diff p0 p2", "diff p0 p3"} <= set(packed_coll.guards)

    # Tautology is dropped cleanly when another premise keeps surviving points bound.
    taut = Rule(
        "taut",
        ("cong p0 p1 p2 p3", "eqratio p0 p1 p0 p1 p2 p3 p2 p3"),
        ("cong p0 p1 p2 p3",),
        (),
    )
    packed_taut = pack_premises(taut)
    assert packed_taut.premises == ("cong p0 p1 p2 p3",)
    assert {"diff p0 p1", "diff p2 p3"} <= set(packed_taut.guards)

    # Safety: never rewrite if removing the cancelled segment would unbind a head point.
    unbound = Rule(
        "unbound",
        ("eqratio p0 p1 p0 p1 p2 p3 p4 p5",),
        ("coll p0 p2 p3",),
        (),
    )
    assert pack_premises(unbound) == unbound


def test_reprove_minimal_guards_drops_redundant_guards_and_keeps_orientation(
    monkeypatch,
):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    coords = (("p0", -1.0, 0.0), ("p1", 0.0, 0.0), ("p2", 1.0, 0.0), ("p3", 0.0, 1.0))
    rule = Rule(
        "drop_extra_guard",
        ("midp p1 p0 p2", "cong p0 p3 p2 p3"),
        ("cong p0 p1 p1 p2",),
        ("diff p0 p1", "diff p1 p3", "sameclock p0 p1 p3 p1 p2 p3"),
    )
    steps = premise_reduction.reprove_minimal_guards(rule, coords, attempt_seconds=2.0)
    assert steps is not None
    minimized = steps[-1]
    assert "diff p1 p3" not in minimized.guards
    assert "sameclock p0 p1 p3 p1 p2 p3" in minimized.guards
    assert len(minimized.guards) < len(rule.guards)

    # Tier 2 fallback: when Tier 1 fails/times out, keep non_diff guards fixed & drop redundant diff.
    rule_tier2 = Rule(
        "tier2",
        ("coll p0 p1 p2", "cong p0 p1 p2 p3"),
        ("cong p0 p1 p0 p1",),
        ("ncoll p0 p2 p3", "diff p0 p1", "diff p2 p3"),
    )
    tier2_coords = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 2.0, 1.0),
    )
    seen_calls = []

    def fake_prove(_text, required, propose, **_kwargs):
        seen_calls.append((required, list(propose())))
        if not required:
            return "backend_timeout", (), "singular"
        if required == ("ncoll p0 p2 p3",):
            return "certified", ("diff p0 p1",), "singular"
        return "unproved", (), "singular"

    monkeypatch.setattr(premise_reduction, "prove", fake_prove)
    steps_t2 = premise_reduction.reprove_minimal_guards(
        rule_tier2, tier2_coords, attempt_seconds=0.5
    )
    assert steps_t2 is not None
    assert "ncoll p0 p2 p3" in steps_t2[-1].guards
    assert any(req == ("ncoll p0 p2 p3",) for req, _ in seen_calls)


def test_orientation_aware_certification_and_prove_pair():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        prove_pair,
    )
    from newclid.discovery_experimental.compression.certificate import (
        certify_algebraic_rule,
    )

    points = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 2.0),
        ("p3", 0.0, -1.0),
        ("p4", 2.0, 0.0),
    )
    good = Rule(
        "good",
        ("cong p0 p1 p0 p3", "cong p0 p2 p0 p4", "cong p1 p2 p3 p4"),
        ("contri p0 p1 p2 p0 p3 p4",),
        ("ncoll p0 p1 p2", "ncoll p0 p3 p4", "sameclock p0 p1 p2 p0 p3 p4"),
    )
    missing_strict = good._replace(
        name="missing_strict",
        guards=("ncoll p0 p1 p2", "sameclock p0 p1 p2 p0 p3 p4"),
    )
    no_ori = good._replace(
        name="no_ori",
        guards=("ncoll p0 p1 p2", "ncoll p0 p3 p4"),
    )
    assert certify_algebraic_rule(good, points, seconds=2.0)
    assert not certify_algebraic_rule(missing_strict, points, seconds=2.0)
    assert not certify_algebraic_rule(no_ori, points, seconds=2.0)

    angle_good = good._replace(
        conclusions=("eqangle p0 p1 p0 p2 p0 p3 p0 p4",),
        guards=(
            "ncoll p0 p1 p2",
            "ncoll p0 p3 p4",
            "angle_defined p0 p1 p0 p2 p0 p3 p0 p4",
            "sameclock p0 p1 p2 p0 p3 p4",
        ),
    )
    angle_missing = angle_good._replace(
        name="angle_missing",
        guards=(
            "ncoll p0 p1 p2",
            "angle_defined p0 p1 p0 p2 p0 p3 p0 p4",
            "sameclock p0 p1 p2 p0 p3 p4",
        ),
    )
    target = Rule(
        "tgt",
        ("eqangle p0 p1 p0 p2 p0 p3 p0 p4",),
        ("cong p0 p1 p0 p3",),
        (),
    )
    assert (
        prove_pair((angle_good, target, (("eqangle p0 p1 p0 p2 p0 p3 p0 p4",), ())))[0]
        == "certified"
    )
    assert (
        prove_pair((angle_missing, target, (("eqangle p0 p1 p0 p2 p0 p3 p0 p4",), ())))[
            0
        ]
        == "unproved"
    )


def test_reprove_minimal_guards_uses_orientation_guards_and_keeps_strict_domains():
    from newclid.discovery_experimental.compression.premise_reduction import (
        reprove_minimal_guards,
    )

    points = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 2.0),
        ("p3", 0.0, -1.0),
        ("p4", 2.0, 0.0),
    )
    rule = Rule(
        "ori_min",
        ("cong p0 p1 p0 p3", "cong p0 p2 p0 p4", "cong p1 p2 p3 p4"),
        ("contri p0 p1 p2 p0 p3 p4",),
        (
            "diff p0 p1",
            "diff p0 p3",
            "ncoll p0 p1 p2",
            "ncoll p0 p3 p4",
            "sameclock p0 p1 p2 p0 p3 p4",
        ),
    )
    steps = reprove_minimal_guards(rule, points, attempt_seconds=2.0)
    assert steps is not None
    minimized = steps[-1]
    assert "diff p0 p1" not in minimized.guards
    assert "diff p0 p3" not in minimized.guards
    assert {"ncoll p0 p1 p2", "ncoll p0 p3 p4", "sameclock p0 p1 p2 p0 p3 p4"} <= set(
        minimized.guards
    )


def test_reprove_length_projects_orphan_point_guards():
    from newclid.discovery_experimental.compression.premise_reduction import (
        _reprove_length,
    )

    points = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 2.0, 1.0),
    )
    rule = Rule(
        "orphan_guard",
        ("cong p0 p1 p0 p2", "cong p2 p3 p0 p3"),
        ("eqangle p1 p2 p0 p1 p0 p2 p1 p2",),
        ("ncoll p0 p1 p2", "angle_defined p1 p2 p0 p1 p0 p2 p1 p2", "diff p2 p3"),
    )
    steps, expired = _reprove_length(rule, points, 12, None, attempt_seconds=1.5)
    assert not expired
    assert steps is not None
    shortened = steps[-1]
    assert shortened.premises == ("cong p0 p1 p0 p2",)
    assert shortened.guards == (
        "ncoll p0 p1 p2",
        "angle_defined p1 p2 p0 p1 p0 p2 p1 p2",
    )


def test_simplify_shared_eqratio_eqangle_pairs_rewrites_and_guards():
    from newclid.discovery_experimental.compression.model import Rule
    from newclid.discovery_experimental.compression.premises import (
        _simplify_shared_eqratio_eqangle_pairs,
        pack_premises,
    )

    eqratio_rule = Rule(
        "r_eqratio",
        (
            "eqratio p0 p1 p2 p3 p4 p5 p6 p7",
            "eqratio p0 p1 p2 p8 p4 p5 p6 p7",
        ),
        ("cong p2 p3 p2 p8",),
        (),
    )
    simplified_eqratio = _simplify_shared_eqratio_eqangle_pairs(eqratio_rule)
    assert simplified_eqratio.premises == (
        "eqratio p0 p1 p2 p3 p4 p5 p6 p7",
        "cong p2 p3 p2 p8",
    )
    assert simplified_eqratio.guards == ()
    assert pack_premises(eqratio_rule).premises == eqratio_rule.premises
    assert pack_premises(eqratio_rule, simplify_shared_pairs=True).premises == (
        "eqratio p0 p1 p2 p3 p4 p5 p6 p7",
        "cong p2 p3 p2 p8",
    )

    # Without guaranteed distinctness between the unshared endpoints (p3, p8),
    # eqangle -> coll must be skipped to protect coincident-point rules.
    eqangle_coll_unprotected = Rule(
        "r_eqangle_coll_unprotected",
        (
            "eqangle p0 p1 p2 p3 p4 p5 p6 p7",
            "eqangle p0 p1 p2 p8 p4 p5 p6 p7",
        ),
        ("coll p2 p3 p8",),
        (),
    )
    assert (
        _simplify_shared_eqratio_eqangle_pairs(eqangle_coll_unprotected)
        == eqangle_coll_unprotected
    )

    # With diff p3 p8 guaranteed, eqangle -> coll rewrites without duplicating diff p2 p8.
    eqangle_coll_protected = Rule(
        "r_eqangle_coll_protected",
        (
            "eqangle p0 p1 p2 p3 p4 p5 p6 p7",
            "eqangle p0 p1 p2 p8 p4 p5 p6 p7",
        ),
        ("coll p2 p3 p8",),
        ("diff p3 p8",),
    )
    simplified_eqangle = _simplify_shared_eqratio_eqangle_pairs(eqangle_coll_protected)
    assert simplified_eqangle.premises == (
        "eqangle p0 p1 p2 p3 p4 p5 p6 p7",
        "coll p2 p3 p8",
    )
    assert simplified_eqangle.guards == ("diff p3 p8",)

    # Dropped cancelled segment p9 p10 only in premises[idx_b] gets an explicit diff guard
    # when its endpoints remain bound by surviving premises.
    eqangle_dropped_seg = Rule(
        "r_eqangle_dropped_seg",
        (
            "cong p0 p1 p9 p10",
            "eqangle p0 p1 p2 p3 p7 p8 p7 p8",
            "eqangle p0 p1 p2 p6 p9 p10 p9 p10",
        ),
        ("coll p2 p3 p6",),
        ("diff p3 p6",),
    )
    simplified_dropped = _simplify_shared_eqratio_eqangle_pairs(eqangle_dropped_seg)
    assert simplified_dropped.premises == (
        "cong p0 p1 p9 p10",
        "eqangle p0 p1 p2 p3 p7 p8 p7 p8",
        "coll p2 p3 p6",
    )
    assert simplified_dropped.guards == ("diff p3 p6", "diff p10 p9")

    # f9b50e09 regression: coincident p1/p4 must NOT fabricate coll p0 p1 p4 or midp p0 p1 p4.
    f9b50e09_like = Rule(
        "r_f9b50e09",
        (
            "cong p0 p1 p0 p4",
            "eqangle p0 p1 p0 p3 p0 p3 p0 p6",
            "eqangle p0 p3 p0 p4 p0 p6 p0 p3",
        ),
        ("cong p0 p1 p0 p4",),
        (),
    )
    packed_f9b = pack_premises(f9b50e09_like, simplify_shared_pairs=True)
    assert packed_f9b.premises == f9b50e09_like.premises
    assert "midp p0 p1 p4" not in packed_f9b.premises
    assert "coll p0 p1 p4" not in packed_f9b.premises

    eqangle_four_point_rule = Rule(
        "r_eqangle_four_point",
        (
            "eqangle p0 p1 p2 p3 p4 p5 p6 p7",
            "eqangle p0 p1 p8 p9 p4 p5 p6 p7",
        ),
        ("para p2 p3 p8 p9",),
        (),
    )
    assert (
        _simplify_shared_eqratio_eqangle_pairs(eqangle_four_point_rule).premises
        == eqangle_four_point_rule.premises
    )

    eqangle_double_coeff_rule = Rule(
        "r_eqangle_coeff2",
        (
            "eqangle p0 p1 p2 p3 p2 p3 p4 p5",
            "eqangle p0 p1 p2 p6 p2 p6 p4 p5",
        ),
        ("coll p2 p3 p6",),
        (),
    )
    assert (
        _simplify_shared_eqratio_eqangle_pairs(eqangle_double_coeff_rule).premises
        == eqangle_double_coeff_rule.premises
    )


def test_builtin_symmetry_witnesses_certify_sas_r53_and_r104():
    from newclid.discovery_experimental.compression.certificate import (
        find_builtin_derivation,
    )
    from newclid.discovery_experimental.compression.model import Rule

    pts_direct = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 3.0, 0.0),
        ("p4", 5.0, 0.0),
        ("p5", 3.0, 2.0),
    ]
    rule_r62 = Rule(
        "r62_sas",
        ("eqratio p0 p1 p0 p2 p3 p4 p3 p5", "eqangle p0 p1 p0 p2 p3 p4 p3 p5"),
        ("simtri p0 p1 p2 p3 p4 p5",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5", "sameclock p0 p1 p2 p3 p4 p5"),
    )
    assert find_builtin_derivation(rule_r62, pts_direct) is not None

    pts_rev = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 3.0, 0.0),
        ("p4", 5.0, 0.0),
        ("p5", 3.0, -2.0),
        ("p6", 1.0, 1.0),
    ]
    rule_r63 = Rule(
        "r63_sas",
        ("eqratio p0 p1 p0 p2 p3 p4 p3 p5", "eqangle p0 p1 p0 p2 p3 p5 p3 p4"),
        ("simtrir p0 p1 p2 p3 p4 p5",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5", "sameclock p0 p1 p2 p3 p5 p4"),
    )
    assert find_builtin_derivation(rule_r63, pts_rev[:6]) is not None

    rule_r53_ar = Rule(
        "r53_ar",
        ("simtrir p0 p1 p2 p3 p4 p5", "eqangle p0 p6 p0 p1 p4 p5 p4 p3"),
        ("eqangle p0 p6 p0 p1 p1 p0 p1 p2",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
    )
    assert find_builtin_derivation(rule_r53_ar, pts_rev) is not None

    pts_cong = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 3.0, 0.0),
        ("p4", 4.0, 0.0),
        ("p5", 3.0, -1.0),
    ]
    rule_r104 = Rule(
        "r104_prop",
        ("contrir p0 p1 p2 p3 p4 p5",),
        ("eqangle p0 p1 p1 p2 p4 p5 p3 p4",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
    )
    assert find_builtin_derivation(rule_r104, pts_cong) is not None

    pts_shared = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 2.0, 0.0),
        ("p4", 0.0, 2.0),
        ("p5", 0.0, -2.0),
        ("p6", 1.0, 1.0),
    ]
    assert (
        find_builtin_derivation(
            Rule(
                "r62_shared",
                ("eqratio p0 p1 p0 p2 p0 p3 p0 p4", "eqangle p0 p1 p0 p2 p0 p3 p0 p4"),
                ("simtri p0 p1 p2 p0 p3 p4",),
                ("ncoll p0 p1 p2", "ncoll p0 p3 p4", "sameclock p0 p1 p2 p0 p3 p4"),
            ),
            pts_shared[:5],
        )
        is not None
    )
    assert (
        find_builtin_derivation(
            Rule(
                "r63_shared",
                ("eqratio p0 p1 p0 p2 p0 p3 p0 p5", "eqangle p0 p1 p0 p2 p0 p5 p0 p3"),
                ("simtrir p0 p1 p2 p0 p3 p5",),
                ("ncoll p0 p1 p2", "ncoll p0 p3 p5", "sameclock p0 p1 p2 p0 p5 p3"),
            ),
            [pt for pt in pts_shared if pt[0] not in {"p4", "p6"}],
        )
        is not None
    )
    assert (
        find_builtin_derivation(
            Rule(
                "r53_shared_ar",
                ("simtrir p0 p1 p2 p0 p3 p5", "eqangle p0 p6 p0 p1 p3 p5 p3 p0"),
                ("eqangle p0 p6 p0 p1 p1 p0 p1 p2",),
                ("ncoll p0 p1 p2", "ncoll p0 p3 p5"),
            ),
            [pt for pt in pts_shared if pt[0] != "p4"],
        )
        is not None
    )
    pts_contrir_shared = [
        ("p0", 0.0, 0.0),
        ("p1", 0.0, 1.0),
        ("p2", 1.0, 0.0),
        ("p3", 0.0, -1.0),
    ]
    assert (
        find_builtin_derivation(
            Rule(
                "r104_shared",
                ("contrir p0 p1 p2 p0 p3 p2",),
                ("eqangle p0 p1 p1 p2 p3 p2 p0 p3",),
                ("ncoll p0 p1 p2", "ncoll p0 p3 p2"),
            ),
            pts_contrir_shared,
        )
        is not None
    )


def test_merge_shared_guards_zero_singular_runtime_domain_fast_path(
    monkeypatch, tmp_path
):
    from newclid.discovery_experimental.compression import body_merging

    def forbid_workers(*_args, **_kwargs):
        raise AssertionError("Singular workers should not be spawned")

    monkeypatch.setattr(body_merging, "Workers", forbid_workers)
    angle = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    first = Rule(
        "first",
        ("cong p0 p1 p0 p2",),
        (angle,),
        ("angle_defined " + angle.split(" ", 1)[1],),
    )
    second = Rule("second", ("cong p0 p1 p0 p2",), (angle,), ())
    bank = {"first": first, "second": second}
    body_merging.merge_shared_guards(
        bank, {}, tmp_path / "merged", 1, runtime_domains=True
    )
    summary = json.loads((tmp_path / "merged" / "summary.json").read_text())
    assert len(bank) == 1
    assert summary["counts"]["certified_direct"] == 1

    multi = first._replace(conclusions=("coll p0 p1 p2", angle))
    assert not body_merging._runtime_domains_entail_original(
        multi, multi._replace(guards=()), runtime_domains=True
    )


def test_merge_shared_guards_runtime_domain_algebraic_fallback(monkeypatch, tmp_path):
    from newclid.discovery_experimental.compression import body_merging

    angle = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    angle_domain = "angle_defined " + angle.split(" ", 1)[1]
    premises = ("cong p0 p1 p0 p2", "cong p1 p3 p2 p3")
    keep = Rule("keep", premises, ("perp p0 p1 p0 p2",), ("diff p0 p1",))
    extra = Rule(
        "extra",
        premises,
        (angle,),
        ("diff p0 p1", angle_domain, "ncoll p0 p1 p3"),
    )
    bank = {"keep": keep, "extra": extra}
    coords = {
        name: (
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 0.0, 1.0),
            ("p3", 1.0, 2.0),
        )
        for name in bank
    }
    certified_rules = []

    class InlineWorkers:
        def __init__(self, _limit):
            pass

        def call(self, fn, arg, _timeout):
            return {"status": "ok", "output": fn(arg)}

        def close(self):
            pass

    def fake_rule_status(rule, _points, **_kwargs):
        certified_rules.append(rule)
        return "certified"

    monkeypatch.setattr(body_merging, "Workers", InlineWorkers)
    monkeypatch.setattr(body_merging, "certify_algebraic_rule_status", fake_rule_status)

    out = tmp_path / "rt_fallback"
    body_merging.merge_shared_guards(bank, coords, out, 1, runtime_domains=True)
    summary = json.loads((out / "summary.json").read_text())
    assert len(bank) == 1
    assert summary["counts"]["certified"] == 1
    assert any(angle_domain in r.guards for r in certified_rules)
    assert all("ncoll p0 p1 p3" not in r.guards for r in certified_rules)
    assert set(next(iter(bank.values())).conclusions) == {"perp p0 p1 p0 p2", angle}


def test_merge_shared_guards_runtime_domain_rejects_non_ddar_and_unproved(
    monkeypatch, tmp_path
):
    from newclid.discovery_experimental.compression import body_merging

    angle = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    angle_domain = "angle_defined " + angle.split(" ", 1)[1]
    premises = ("cong p0 p1 p0 p2", "cong p1 p3 p2 p3")
    base = Rule("base", premises, ("perp p0 p1 p0 p2",), ("diff p0 p1",))
    non_ddar = Rule(
        "non_ddar",
        premises,
        ("simtri p0 p1 p2 p0 p1 p2",),
        ("diff p0 p1", "ncoll p0 p1 p2"),
    )
    unproved_angle = Rule(
        "unproved_angle",
        premises,
        (angle,),
        ("diff p0 p1", angle_domain, "ncoll p0 p1 p3"),
    )
    bank = {r.name: r for r in (base, non_ddar, unproved_angle)}
    coords = {
        name: (
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 0.0, 1.0),
            ("p3", 1.0, 2.0),
        )
        for name in bank
    }
    calls = []

    class InlineWorkers:
        def __init__(self, _limit):
            pass

        def call(self, fn, arg, _timeout):
            calls.append(arg[0].name)
            return {"status": "ok", "output": fn(arg)}

        def close(self):
            pass

    monkeypatch.setattr(body_merging, "Workers", InlineWorkers)
    monkeypatch.setattr(
        body_merging, "certify_algebraic_rule_status", lambda *_args, **_kw: "rejected"
    )

    out = tmp_path / "rt_reject"
    body_merging.merge_shared_guards(bank, coords, out, 1, runtime_domains=True)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["counts"]["missing_domain"] >= 1
    assert summary["counts"]["unproved"] >= 1
    assert "non_ddar" not in calls
    assert "unproved_angle" in calls
    assert set(bank) == {"base", "non_ddar", "unproved_angle"}


def test_is_point_rule_accepts_ncyclic_guard(tmp_path):
    from newclid.discovery_experimental.compression import body_merging
    from newclid.discovery_experimental.compression.model import is_point_rule

    premises = ("cong p0 p1 p0 p2", "cong p1 p3 p2 p3")
    angle1 = "eqangle p0 p1 p0 p2 p0 p1 p0 p2"
    angle2 = "eqangle p1 p3 p2 p3 p1 p3 p2 p3"
    r1 = Rule(
        "r1",
        premises,
        (angle1,),
        ("ncyclic p0 p1 p2 p3", "angle_defined " + angle1.split(" ", 1)[1]),
    )
    r2 = Rule(
        "r2",
        premises,
        (angle2,),
        ("ncyclic p0 p1 p2 p3", "angle_defined " + angle2.split(" ", 1)[1]),
    )
    unbound = Rule("unbound", premises, (angle1,), ("ncyclic p0 p1 p2 p4",))
    assert is_point_rule(r1)
    assert is_point_rule(r2)
    assert not is_point_rule(unbound)

    bank = {"r1": r1, "r2": r2}
    body_merging.merge_shared_guards(
        bank, {}, tmp_path / "ncyclic_merge", 1, runtime_domains=True
    )
    assert len(bank) == 1
    assert set(next(iter(bank.values())).conclusions) == {angle1, angle2}


def test_merge_shared_guards_aligns_renamed_premises(tmp_path):
    from newclid.discovery_experimental.compression import body_merging

    r1 = Rule(
        "a_rule",
        ("cong p0 p1 p0 p2", "perp p0 p1 p1 p2"),
        ("eqangle p0 p1 p0 p2 p0 p1 p0 p2",),
        ("diff p0 p1", "angle_defined p0 p1 p0 p2 p0 p1 p0 p2"),
    )
    # Same premises under p0 <-> p1 renaming, with swapped diff/angle_defined.
    r2 = Rule(
        "b_rule",
        ("cong p1 p0 p1 p2", "perp p1 p0 p0 p2"),
        ("eqangle p1 p0 p1 p2 p1 p0 p1 p2",),
        ("diff p1 p0", "angle_defined p1 p0 p1 p2 p1 p0 p1 p2"),
    )
    bank = {"a_rule": r1, "b_rule": r2}
    body_merging.merge_shared_guards(
        bank,
        {},
        tmp_path / "renamed_merge",
        1,
        runtime_domains=True,
        align_renamed=True,
    )
    assert list(bank) == ["a_rule"]
    assert bank["a_rule"].premises == r1.premises
    assert bank["a_rule"].guards == (
        "diff p0 p1",
        "angle_defined p0 p1 p0 p2 p0 p1 p0 p2",
    )
    assert bank["a_rule"].conclusions == ("eqangle p0 p1 p0 p2 p0 p1 p0 p2",)


def test_merge_shared_guards_renamed_algebraic_renames_coordinates(
    monkeypatch, tmp_path
):
    from newclid.discovery_experimental.compression import body_merging

    # r_rep has fewer guards so it is chosen as representative, while r_src is aligned to it.
    r_rep = Rule(
        "z_rep",
        ("cong p0 p1 p0 p2", "cong p1 p3 p2 p3"),
        ("perp p0 p1 p0 p2",),
        ("diff p0 p1",),
    )
    r_src = Rule(
        "a_src",
        ("cong p1 p0 p1 p2", "cong p0 p3 p2 p3"),
        ("eqangle p1 p0 p1 p2 p1 p0 p1 p2",),
        ("diff p1 p0", "angle_defined p1 p0 p1 p2 p1 p0 p1 p2", "ncoll p1 p0 p3"),
    )
    bank = {"z_rep": r_rep, "a_src": r_src}
    coords = {
        "z_rep": (
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 0.0, 1.0),
            ("p3", 1.0, 2.0),
        ),
        "a_src": (
            ("p1", 0.0, 0.0),
            ("p0", 1.0, 0.0),
            ("p2", 0.0, 1.0),
            ("p3", 1.0, 2.0),
        ),
    }
    seen_coords = []

    class InlineWorkers:
        def __init__(self, _limit):
            pass

        def call(self, fn, arg, _timeout):
            seen_coords.append((arg[0].name, {p: (x, y) for p, x, y in arg[2]}))
            return {"status": "ok", "output": fn(arg)}

        def close(self):
            pass

    monkeypatch.setattr(body_merging, "Workers", InlineWorkers)
    monkeypatch.setattr(
        body_merging,
        "certify_algebraic_rule_status",
        lambda *_args, **_kw: "certified",
    )

    body_merging.merge_shared_guards(
        bank,
        coords,
        tmp_path / "renamed_alg",
        1,
        runtime_domains=True,
        align_renamed=True,
    )
    assert list(bank) == ["z_rep"]
    assert seen_coords == [
        (
            "a_src",
            {"p0": (0.0, 0.0), "p1": (1.0, 0.0), "p2": (0.0, 1.0), "p3": (1.0, 2.0)},
        )
    ]
    assert set(bank["z_rep"].conclusions) == {
        "perp p0 p1 p0 p2",
        "eqangle p0 p1 p0 p2 p0 p1 p0 p2",
    }


def test_builtin_theory_exposes_r72_and_r73_and_certifies_circumcenter():
    from newclid.discovery_experimental.compression.certificate import (
        builtin_theory,
        find_builtin_derivation,
    )

    _, builtins = builtin_theory()
    assert {"r72", "r73"} <= builtins.keys()
    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", -1.0, 0.0),
    ]
    rule_r72 = Rule(
        "circle_from_cong",
        ("cong p0 p1 p0 p2", "cong p0 p1 p0 p3"),
        ("circle p0 p1 p2 p3",),
        ("ncoll p1 p2 p3",),
    )
    rule_r73 = Rule(
        "cong_from_circle",
        ("circle p0 p1 p2 p3",),
        ("cong p0 p2 p0 p3",),
        (),
    )
    assert find_builtin_derivation(rule_r72, pts) is not None
    assert find_builtin_derivation(rule_r73, pts) is not None


def test_native_leave_one_multistep_fork_and_rejects_unchecked_numerical(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", -1.0, 0.0),
        ("p2", 1.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, -1.0),
    ]
    step1 = Rule(
        "step1",
        ("midp p0 p1 p2", "cong p0 p3 p0 p1"),
        ("cong p1 p3 p2 p3",),
        ("ncoll p1 p2 p3",),
    )
    step2 = Rule(
        "step2",
        ("cong p1 p3 p2 p3", "cong p1 p4 p2 p4", "cong p0 p3 p0 p1"),
        ("cong p3 p4 p1 p2",),
        ("ncoll p1 p2 p3", "diff p3 p4"),
    )
    target = Rule(
        "target",
        ("midp p0 p1 p2", "cong p0 p3 p0 p1", "cong p1 p4 p2 p4", "coll p1 p2 p0"),
        ("cong p3 p4 p1 p2",),
        ("ncoll p1 p2 p3", "diff p3 p4"),
    )
    num_only = Rule(
        "num_only",
        ("midp p0 p1 p2", "cong p0 p3 p0 p1", "cong p1 p4 p2 p4", "coll p1 p2 p0"),
        ("cong p3 p4 p1 p2",),
        (),
    )
    solo = Rule(
        "solo",
        ("midp p0 p1 p2", "cong p0 p3 p0 p1"),
        ("perp p1 p2 p0 p3",),
        ("ncoll p1 p2 p3",),
    )
    bank = {r.name: r for r in (step1, step2, target, num_only, solo)}
    coords = {name: pts for name in bank}
    run_native_leave_one(bank, coords, tmp_path / "native", workers=2)
    assert "target" not in bank
    assert {"step1", "step2", "num_only", "solo"} <= bank.keys()


def test_native_leave_one_cycle_safety_keeps_shorter_rule(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = [
        ("p0", 0.0, 4.0),
        ("p1", -3.0, 0.0),
        ("p2", 3.0, 0.0),
        ("p3", -4.0, 7.0),
        ("p4", 0.0, 0.0),
    ]
    short_a = Rule(
        "a_short",
        ("midp p4 p1 p2", "cong p0 p1 p0 p3"),
        ("circle p0 p1 p2 p3",),
        ("ncoll p1 p2 p3",),
    )
    long_b = Rule(
        "z_long",
        ("midp p4 p1 p2", "cong p0 p1 p0 p3", "coll p1 p4 p2"),
        ("circle p0 p1 p2 p3",),
        ("ncoll p1 p2 p3",),
    )
    bank = {short_a.name: short_a, long_b.name: long_b}
    coords = {name: pts for name in bank}
    run_native_leave_one(bank, coords, tmp_path / "cycle", workers=1)
    summary = json.loads((tmp_path / "cycle" / "summary.json").read_text())
    assert set(bank) == {"a_short"}
    assert summary["counts"]["removed"] == 1
    assert summary["counts"]["stale_dependency"] == 1


def test_circle_symmetry_unlocks_builtin_circumcenter_derivation():
    from newclid.discovery_experimental.compression.certificate import (
        find_builtin_derivation,
    )
    from newclid.discovery_experimental.compression.matching import SYMMETRIC_PREDICATES

    assert "circle" in SYMMETRIC_PREDICATES
    pts = [
        ("p0", 5.0, 0.0),
        ("p1", 1.0, 2.0),
        ("p2", -5.0, 0.0),
        ("p3", 0.0, 0.0),
        ("p5", -2.0, 3.0),
        ("p6", 3.0, 4.0),
        ("p7", 0.0, 5.0),
        ("p8", 2.0, 1.0),
    ]
    rule = Rule(
        "circle_sym_eqratio",
        (
            "cong p0 p3 p2 p3",
            "cyclic p0 p2 p6 p7",
            "eqratio p1 p7 p3 p8 p5 p7 p3 p7",
            "cong p2 p3 p3 p7",
        ),
        ("eqratio p1 p7 p3 p8 p5 p7 p3 p6",),
        ("diff p3 p6", "ncoll p0 p2 p7"),
    )
    assert find_builtin_derivation(rule, pts) is not None


def test_cyclic_entails_all_ncoll_triples_and_merged_circle_closure():
    from newclid.discovery_experimental.compression.certificate import (
        find_builtin_derivation,
    )
    from newclid.discovery_experimental.compression.matching import (
        entailed_guards,
        guard_key,
    )

    merged_rule = Rule(
        "merged_cycles",
        ("cyclic p0 p1 p2 p3", "cyclic p1 p2 p3 p4"),
        ("coll p0 p1 p4",),
        (
            "diff p0 p1",
            "diff p0 p2",
            "diff p0 p3",
            "diff p0 p4",
            "diff p1 p4",
            "diff p2 p4",
            "diff p3 p4",
        ),
    )
    keys = {guard_key(g) for g in entailed_guards(merged_rule)}
    for a, b, c in (
        ("p0", "p1", "p3"),
        ("p0", "p2", "p3"),
        ("p1", "p2", "p4"),
        ("p0", "p2", "p4"),
    ):
        assert guard_key(f"ncoll {a} {b} {c}") in keys

    pts = [
        ("p0", 5.0, 0.0),
        ("p1", 3.0, 4.0),
        ("p2", 0.0, 5.0),
        ("p3", -3.0, 4.0),
        ("p4", -5.0, 0.0),
        ("p5", -4.0, -3.0),
    ]
    cyclic_chain = Rule(
        "cyclic_chain",
        ("cyclic p0 p1 p2 p3", "cyclic p1 p2 p3 p4", "cyclic p1 p3 p4 p5"),
        ("cyclic p0 p2 p3 p5",),
        (
            "diff p0 p2",
            "diff p0 p3",
            "diff p2 p3",
            "diff p3 p5",
            "ncoll p0 p2 p3",
            "diff p0 p5",
            "diff p2 p5",
            "ncoll p0 p1 p3",
            "ncoll p1 p2 p4",
            "ncoll p2 p3 p4",
        ),
    )
    assert find_builtin_derivation(cyclic_chain, pts) is not None


def test_certify_native_derivation_propagates_step_known_guards():
    from newclid.discovery_experimental.compression.certificate import (
        builtin_theory,
        certify_native_derivation,
    )

    _, builtins = builtin_theory()
    step1 = Rule(
        "step1",
        ("coll p0 p1 p4", "coll p1 p2 p4", "cong p2 p3 p0 p4"),
        ("perp p1 p2 p2 p3",),
        (),
    )
    step2 = Rule(
        "step2",
        ("perp p1 p2 p2 p3",),
        ("eqangle p1 p2 p2 p3 p1 p3 p2 p3",),
        ("ncoll p1 p2 p3",),
    )
    target = Rule(
        "target",
        ("coll p0 p1 p4", "coll p1 p2 p4", "cong p1 p2 p0 p4", "cong p2 p3 p0 p4"),
        ("eqangle p1 p2 p2 p3 p1 p3 p2 p3",),
        ("diff p0 p4",),
    )
    bank = {"step1": step1, "step2": step2}
    valid_trace = [
        (
            ["perp", "p1", "p2", "p2", "p3"],
            [
                ["coll", "p0", "p1", "p4"],
                ["coll", "p1", "p2", "p4"],
                ["cong", "p2", "p3", "p0", "p4"],
            ],
            "step1",
        ),
        (
            ["eqangle", "p1", "p2", "p2", "p3", "p1", "p3", "p2", "p3"],
            [["perp", "p1", "p2", "p2", "p3"]],
            "step2",
        ),
    ]
    cert = certify_native_derivation(target, bank, builtins, valid_trace)
    assert cert is not None

    invalid_trace = [
        (
            ["perp", "p1", "p2", "p2", "p3"],
            [
                ["coll", "p0", "p1", "p4"],
                ["coll", "p1", "p2", "p4"],
                ["cong", "p2", "p3", "p0", "p4"],
            ],
            "bogus_rule",
        ),
        (
            ["eqangle", "p1", "p2", "p2", "p3", "p1", "p3", "p2", "p3"],
            [["perp", "p1", "p2", "p2", "p3"]],
            "step2",
        ),
    ]
    assert certify_native_derivation(target, bank, builtins, invalid_trace) is None


def test_reprove_length_stops_splitting_after_consecutive_timeouts(monkeypatch):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    rule = Rule(
        "timeout_stop",
        tuple(f"cong p0 p{i} p0 p{i + 1}" for i in range(1, 9)),
        ("cong p0 p1 p0 p9",),
        (),
    )
    outcomes = iter(
        [
            (None, True),
            (None, True),
            (None, True),
            (None, False),
        ]
    )
    calls = []

    def fake_status(orig, prop, _pts, *, seconds=1.0):
        calls.append((len(prop.premises), seconds))
        return next(outcomes)

    monkeypatch.setattr(
        premise_reduction, "certify_algebraic_shortening_status", fake_status
    )
    monkeypatch.setattr(premise_reduction, "essential_premises", lambda *_: set())
    monkeypatch.setattr(premise_reduction, "has_counterexample", lambda *_: False)
    premise_reduction._reprove_length(
        rule, (), 20, None, attempt_seconds=0.6, max_consecutive_timeouts=3
    )
    assert len(calls) == 3

    calls.clear()
    mixed = iter(
        [
            (None, True),
            (None, True),
            (
                rule._replace(premises=(*rule.premises[:2], *rule.premises[3:])),
                False,
            ),
            (None, True),
            (None, True),
            (None, True),
            (None, True),
        ]
    )
    monkeypatch.setattr(
        premise_reduction,
        "certify_algebraic_shortening_status",
        lambda o, prop, pts, *, seconds=1.0: (
            calls.append(len(prop.premises)),
            next(mixed),
        )[1],
    )
    premise_reduction._reprove_length(
        rule, (), 20, None, attempt_seconds=0.6, max_consecutive_timeouts=3
    )
    assert len(calls) == 6


def test_fork_cow_freeze_unfreezes_and_native_chunks_work(tmp_path):
    import gc

    from newclid.discovery_experimental.compression.short_reduction import run_short
    from newclid.discovery_experimental.compression.native_reduction import (
        _native_config,
        run_native_leave_one,
    )
    from newclid.discovery_experimental.compression.parallel import (
        iter_bounded_fork_submit,
    )

    cfg, _ = _native_config()
    assert cfg["custom_skip_problem_name"] is True
    assert cfg["custom_deduplicate_grounded_early"] is True
    assert cfg["custom_bound_checks_first"] is True
    assert cfg["custom_alpha_prefix"] is True
    assert cfg["custom_compact_prefix"] is True

    freeze_before = gc.get_freeze_count()
    r1 = Rule(
        "r1",
        ("coll p0 p1 p2", "cong p0 p1 p0 p3"),
        ("perp p0 p1 p2 p3",),
        ("diff p0 p1",),
    )
    r2 = Rule(
        "r2",
        ("coll p0 p1 p2", "cong p0 p1 p0 p3", "coll p1 p2 p4"),
        ("perp p0 p1 p2 p3",),
        ("diff p0 p1",),
    )
    short_bank = {"r1": r1, "r2": r2}
    run_short(
        short_bank,
        tmp_path / "short_fork",
        workers=2,
        budget=None,
        passes=1,
        dependency_order=True,
    )
    assert gc.get_freeze_count() == freeze_before
    assert "r2" not in short_bank and "r1" in short_bank

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", -1.0, 0.0),
        ("p2", 1.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, -1.0),
    ]
    native_bank = {
        "n1": Rule(
            "n1",
            ("midp p0 p1 p2", "cong p0 p3 p0 p1"),
            ("cong p1 p3 p2 p3",),
            ("ncoll p1 p2 p3",),
        ),
        "n2": Rule("n2", ("midp p0 p1 p2",), ("cong p0 p1 p0 p2",), ("diff p1 p2",)),
        "n3": Rule("n3", ("perp p0 p1 p0 p3",), ("perp p0 p3 p0 p1",), ("diff p0 p1",)),
    }
    coords = {k: pts for k in native_bank}
    run_native_leave_one(native_bank, coords, tmp_path / "native_fork", workers=2)
    assert gc.get_freeze_count() == freeze_before
    # Also verify explicit lifetime=2 chunked iter_bounded_fork_submit doesn't drop items when empty
    assert list(iter_bounded_fork_submit(lambda x: x, [], workers=2, lifetime=2)) == []

    # source_max_premises=2 skips a 3-premise source while still accepting a 2-premise proof
    src3 = Rule(
        "src3",
        ("midp p0 p1 p2", "midp p0 p3 p4", "coll p1 p0 p2"),
        ("cong p1 p3 p1 p4",),
        ("diff p1 p3", "diff p1 p4"),
    )
    tgt3 = Rule(
        "tgt3",
        ("midp p0 p1 p2", "midp p0 p3 p4", "coll p1 p0 p2", "coll p0 p3 p4"),
        ("cong p1 p3 p1 p4",),
        ("diff p1 p3", "diff p1 p4"),
    )
    src2 = Rule(
        "src2",
        ("midp p0 p1 p2", "coll p0 p3 p4"),
        ("perp p1 p2 p3 p4",),
        ("diff p0 p1", "diff p3 p4"),
    )
    tgt2 = Rule(
        "tgt2",
        ("midp p0 p1 p2", "coll p0 p3 p4", "cong p0 p1 p0 p3"),
        ("perp p1 p2 p3 p4",),
        ("diff p0 p1", "diff p3 p4"),
    )
    capped_bank = {r.name: r for r in (src3, tgt3, src2, tgt2)}
    capped_coords = {name: pts for name in capped_bank}
    run_native_leave_one(
        capped_bank,
        capped_coords,
        tmp_path / "native_capped",
        workers=1,
        source_max_premises=2,
    )
    assert "tgt3" in capped_bank
    assert "tgt2" not in capped_bank
    capped_summary = json.loads(
        (tmp_path / "native_capped" / "summary.json").read_text()
    )
    assert capped_summary["source_max_premises"] == 2


def test_cross_body_and_local_body_parallel_screening_parity(monkeypatch, tmp_path):
    import gc

    from newclid.discovery_experimental.compression import body_merging

    pts4 = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 1.0, 1.0),
    )
    pts4_b = (
        ("p0", 0.0, 0.0),
        ("p1", 2.0, 0.0),
        ("p2", 0.0, 2.0),
        ("p3", 2.0, 2.0),
    )
    rules = [
        # Pairs sharing both length and direction rowspace (exercises is_direction dedup)
        Rule(
            "c_a1",
            ("cong p0 p1 p0 p2", "perp p0 p1 p0 p2"),
            ("cong p0 p2 p0 p1",),
            ("diff p0 p1",),
        ),
        Rule(
            "c_a2",
            ("cong p0 p1 p0 p2", "perp p0 p1 p0 p2", "coll p0 p1 p3"),
            ("perp p0 p2 p0 p1",),
            ("diff p0 p1",),
        ),
        Rule(
            "c_a3",
            ("cong p0 p1 p0 p2", "perp p0 p1 p0 p2", "para p0 p1 p2 p3"),
            ("para p2 p3 p0 p1",),
            ("diff p0 p1",),
        ),
        # Local body candidate (4 missing premises <= 4)
        Rule(
            "l_base",
            ("cong p0 p1 p0 p2",),
            ("cong p0 p2 p0 p1",),
            (),
        ),
        Rule(
            "l_extra",
            ("cong p0 p1 p0 p2", "perp p0 p1 p0 p2", "coll p0 p1 p3"),
            ("perp p0 p2 p0 p1",),
            (),
        ),
    ]
    coords = {r.name: (pts4 if idx % 2 == 0 else pts4_b) for idx, r in enumerate(rules)}

    class NoopWorkers:
        def __init__(self, _limit):
            pass

        def call(self, _fn, _arg, _timeout):
            return {"status": "ok", "output": ("unproved", ())}

        def close(self):
            pass

    monkeypatch.setattr(body_merging, "Workers", NoopWorkers)
    monkeypatch.setattr(body_merging, "_PARALLEL_MIN_WORK", 1)
    monkeypatch.setattr(body_merging, "_PARALLEL_MIN_LOCAL", 1)

    for local_index in (False, True):
        bank1 = {r.name: r for r in rules}
        bank4 = {r.name: r for r in rules}
        out1 = tmp_path / f"cb_{local_index}_w1"
        out4 = tmp_path / f"cb_{local_index}_w4"
        freeze_before = gc.get_freeze_count()
        body_merging.merge_cross_body(bank1, coords, out1, 1, local_index=local_index)
        body_merging.merge_cross_body(bank4, coords, out4, 4, local_index=local_index)
        assert gc.get_freeze_count() == freeze_before
        s1 = json.loads((out1 / "summary.json").read_text())
        s4 = json.loads((out4 / "summary.json").read_text())
        assert s1["counts"] == s4["counts"]
        assert bank1 == bank4


def test_antecedent_coverage_parallel_screening_parity(monkeypatch, tmp_path):
    import gc

    from newclid.discovery_experimental.compression import antecedent_coverage

    pts4 = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 1.0, 1.0),
    )
    rules = [
        Rule(
            "ac1",
            ("cong p0 p1 p0 p2", "coll p1 p2 p3"),
            ("cong p0 p2 p0 p1",),
            ("diff p0 p1",),
        ),
        Rule(
            "ac2",
            ("cong p1 p0 p1 p2", "coll p0 p2 p3", "perp p0 p1 p1 p2"),
            ("cong p1 p2 p1 p0",),
            ("diff p1 p0",),
        ),
        Rule(
            "ac3",
            ("perp p0 p1 p0 p2", "cong p0 p1 p0 p2", "coll p0 p1 p3"),
            ("cong p0 p2 p0 p1",),
            ("diff p0 p1", "diff p0 p2"),
        ),
        Rule(
            "ac4",
            ("coll p0 p1 p2", "perp p0 p1 p2 p3"),
            ("perp p2 p3 p0 p1",),
            ("diff p0 p1",),
        ),
        Rule(
            "ac5",
            ("coll p1 p0 p2", "perp p1 p0 p2 p3", "cong p0 p1 p0 p2"),
            ("perp p2 p3 p1 p0",),
            ("diff p1 p0",),
        ),
    ]
    coords = {r.name: pts4 for r in rules}

    class NoopWorkers:
        def __init__(self, _limit):
            pass

        def call(self, _fn, _arg, _timeout):
            return {"status": "ok", "output": ("unproved", ())}

        def close(self):
            pass

    monkeypatch.setattr(antecedent_coverage, "Workers", NoopWorkers)
    monkeypatch.setattr(antecedent_coverage, "_PARALLEL_MIN_TARGETS", 1)
    monkeypatch.setattr(antecedent_coverage, "_PARALLEL_MIN_BUCKETS", 1)

    configs = [
        ("entailed", {"entailed_guards": True}),
        (
            "head",
            {
                "entailed_guards": True,
                "align_heads": True,
                "also_align_structurally": True,
            },
        ),
        (
            "head_id",
            {"entailed_guards": True, "align_heads": True, "include_identity": True},
        ),
        ("premise", {"entailed_guards": True, "premise_anchors": True}),
    ]
    for label, kwargs in configs:
        b1 = {r.name: r for r in rules}
        b4 = {r.name: r for r in rules}
        out1 = tmp_path / f"ac_{label}_w1"
        out4 = tmp_path / f"ac_{label}_w4"
        freeze_before = gc.get_freeze_count()
        antecedent_coverage.cover_certified_antecedents(b1, coords, out1, 1, **kwargs)
        antecedent_coverage.cover_certified_antecedents(b4, coords, out4, 4, **kwargs)
        assert gc.get_freeze_count() == freeze_before
        s1 = json.loads((out1 / "summary.json").read_text())
        s4 = json.loads((out4 / "summary.json").read_text())
        assert s1["counts"] == s4["counts"], (label, s1["counts"], s4["counts"])
        assert b1 == b4


def test_parallel_frozen_fork_map_parity():
    import gc

    from newclid.discovery_experimental.compression.parallel import map_frozen_fork
    from newclid.discovery_experimental.rules import canonical_point_names

    rules = [
        Rule("r1", ("cong p0 p1 p0 p2", "perp p0 p1 p2 p3"), ("coll p0 p1 p2",), ()),
        Rule("r2", ("midp p2 p0 p1", "cong p0 p1 p1 p3"), ("perp p0 p1 p2 p3",), ()),
        Rule(
            "r3",
            ("coll p3 p1 p0", "cyclic p0 p1 p2 p3"),
            ("eqangle p0 p1 p1 p2 p2 p3 p3 p0",),
            (),
        ),
    ]
    freeze_before = gc.get_freeze_count()
    f1 = map_frozen_fork(canonical_point_names, [r.premises for r in rules], workers=1)
    f4 = map_frozen_fork(canonical_point_names, [r.premises for r in rules], workers=4)
    assert gc.get_freeze_count() == freeze_before
    assert f1 == f4 and len(f1) == 3


def test_build_model_native_parity_and_collapsed_origin():
    from newclid.discovery_experimental.algebra.strict_certificate import (
        build_model,
        build_model_native,
    )

    rules = [
        "coll_para|coll p0 p1 p2, para p0 p1 p3 p4|coll p1 p2 p0|diff p0 p1",
        "perp_cong|perp p0 p1 p0 p2, cong p0 p1 p0 p2|cong p0 p1 p0 p2|ncoll p0 p1 p2",
        "midp_rconst|midp p0 p1 p2, rconst p0 p1 p2 p3 1/2|coll p0 p1 p2|diff p0 p1",
        "cyclic_circle|cyclic p0 p1 p2 p3, circle p4 p0 p1 p2|cong p4 p0 p4 p3|ncoll p0 p1 p2",
        "eqangle_ratio|eqangle p0 p1 p0 p2 p1 p2 p1 p3, eqratio p0 p1 p0 p2 p1 p2 p1 p3, aconst p0 p1 p0 p2 1/4|coll p0 p1 p2|ncoll p0 p1 p2",
    ]
    for rule_text in rules:
        sym = build_model(rule_text)
        nat = build_model_native(rule_text)
        assert nat is not None
        assert ("coordinates" in nat) == ("coordinates" in sym)
        if "coordinates" in sym:
            assert len(nat["equations"]) == len(sym["equations"])
            assert len(nat["var_names"]) == len(sym["variables"])
            assert len(nat["explicit_nonzero_factors"]) == len(
                sym["explicit_nonzero_factors"]
            )
            assert nat["anchor"] == sym["anchor"]

    collapsed = "collapsed|coll p0 p1 p2|perp p0 p1 p1 p2|"
    sym_col = build_model(collapsed)
    nat_col = build_model_native(collapsed)
    assert "coordinates" not in sym_col and "coordinates" not in nat_col
    assert sym_col["reason"] == "degenerate_branch_not_excluded_by_explicit_guards"
    assert nat_col["reason"] == "degenerate_branch_not_excluded_by_explicit_guards"

    inconsistent = "bad|coll p0 p1 p2|perp p0 p1 p1 p2|diff p0 p0"
    sym_bad = build_model(inconsistent)
    nat_bad = build_model_native(inconsistent)
    assert sym_bad["reason"] == "inconsistent_explicit_guard"
    assert nat_bad["reason"] == "inconsistent_explicit_guard"


def test_simplify_flint_system_divides_known_factors_parity():
    import flint
    import sympy as sp

    from newclid.discovery_experimental.algebra.exact_geometry import (
        eliminate_linear_variables,
    )
    from newclid.discovery_experimental.algebra.polynomial_precondition import (
        cancel_guarded_factors,
        simplify_flint_system,
    )

    z1, z2, z3 = sp.symbols("z1 z2 z3")
    eqs_sym = [(2 * z1 - 2 * z2) * (z1 + z2 - z3), (z1**2 + z3**2) * (z2 - z3)]
    nz_sym = [2 * z1 - 2 * z2, z1**2 + z3**2]

    elim_eqs, elim_vars, subs = eliminate_linear_variables(eqs_sym, [z1, z2, z3])
    sym_eqs, sym_vars, _, sym_factors = cancel_guarded_factors(
        elim_eqs, elim_vars, nz_sym, subs
    )

    names = ("z1", "z2", "z3")
    qctx = flint.fmpq_mpoly_ctx.get(names, "degrevlex")
    zctx = flint.fmpz_mpoly_ctx.get(names, "degrevlex")
    f1, f2, f3 = qctx.gens()
    q_eqs = [(2 * f1 - 2 * f2) * (f1 + f2 - f3), (f1**2 + f3**2) * (f2 - f3)]
    q_nz = [2 * f1 - 2 * f2, f1**2 + f3**2]

    nat_eqs, nat_active, _, _, nat_known = simplify_flint_system(
        qctx, zctx, q_eqs, q_nz, 3
    )
    assert nat_known is not None
    assert len(nat_eqs) == len(sym_eqs)
    assert len(nat_active) == len(sym_vars)
    assert len(nat_known) == len(sym_factors)


def test_sat_eligibility_prunes_disconnected_components():
    from flint import fmpz_mpoly_ctx

    from newclid.discovery_experimental.algebra.search import _sat_eligibility

    ctx = fmpz_mpoly_ctx.get(("z1", "z2", "z3", "z4"), "degrevlex")
    z1, z2, z3, z4 = ctx.gens()
    inputs = [z1 - z2, z3**2 - z4]
    goal = z1**2 - z2**2
    # Bridging factor z2*z3 in factors must not merge disconnected {z3, z4} into goal component.
    factors = [z1 - z2, z3 - z4, z2 * z3]
    assert _sat_eligibility(inputs, goal, factors) == [1, 0, 1]


def test_singular_inline_quotient_saturation_single_query():
    import sympy as sp

    from newclid.discovery_experimental.algebra import singular

    singular._close_session(force=True)
    z1, z2 = sp.symbols("z1 z2")

    status, _ = singular.search([z1 - z2], [z1, z2], z1 - z2, (), 0, (), 5.0)
    assert status == "certified"
    assert singular._SESSION is not None
    queries_before = singular._SESSION.queries

    status, fields = singular.search([z1**3 * z2], [z1, z2], z2, [z1], 0, (), 5.0)
    assert status == "certified"
    assert fields["USED"] == "1"
    assert fields["POWERS"] == "3"
    assert singular._SESSION.queries == queries_before + 1

    status, fields2 = singular.search(
        [z1**3 * (z2 - 1)], [z1, z2], z2 - 1, [z1], 0, (), 5.0
    )
    assert status == "certified"
    assert fields2["USED"] == "1"
    assert fields2["POWERS"] == "3"
    assert singular._SESSION.queries == queries_before + 2


def test_builtin_cache_reuses_unsolved_and_proposals(monkeypatch, tmp_path):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    pts4 = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 3.0, 0.0),
    )
    pts_mid = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", -1.0, 0.0),
    )
    unsolved = Rule(
        "u1",
        ("coll p0 p1 p2", "cong p0 p1 p2 p3"),
        ("para p0 p1 p2 p3",),
        ("diff p0 p1",),
    )
    cache = {}
    bank = {"u1": unsolved}
    coords = {"u1": pts4}
    premise_reduction.run_premise_reduction(
        bank,
        coords,
        tmp_path / "builtin",
        "reduce-builtin",
        1,
        8,
        None,
        training_coordinates=coords,
        builtin_cache=cache,
        record_builtin_cache=True,
    )
    assert cache["u1"][0] == "unsolved"

    prop_rule = Rule(
        "p1",
        ("midp p0 p1 p2", "cong p0 p1 p0 p2"),
        ("coll p0 p1 p2",),
        ("diff p0 p1",),
    )
    proposal = Rule("p1", ("midp p0 p1 p2",), ("coll p0 p1 p2",), ("diff p0 p1",))
    cache["p1"] = (
        "solved_proposal",
        prop_rule.premises,
        prop_rule.conclusions,
        proposal,
    )

    calls = []
    orig_call = premise_reduction.Workers.call

    def spy_call(self, fn, arg, timeout):
        calls.append((arg[0].name, arg[3]))
        return orig_call(self, fn, arg, timeout)

    monkeypatch.setattr(premise_reduction.Workers, "call", spy_call)

    slice_bank = {"u1": unsolved, "p1": prop_rule}
    slice_coords = {"u1": pts4, "p1": pts_mid}
    premise_reduction.run_premise_reduction(
        slice_bank,
        slice_coords,
        tmp_path / "slice",
        "slice-builtin-premises",
        1,
        10,
        None,
        training_coordinates=slice_coords,
        builtin_cache=cache,
    )
    assert ("p1", "certify-shortening") in calls
    assert not any(name == "u1" for name, _ in calls)
    assert slice_bank["p1"].premises == ("midp p0 p1 p2",)

    calls.clear()
    u1_sub = Rule("u1", ("coll p0 p1 p2",), ("para p0 p1 p2 p3",), ("diff p0 p1",))
    u1_diff_goal = Rule(
        "u1", ("coll p0 p1 p2",), ("perp p0 p1 p2 p3",), ("diff p0 p1",)
    )
    premise_reduction.run_premise_reduction(
        {"u1": u1_sub},
        {"u1": pts4},
        tmp_path / "reproof_sub",
        "reduce-builtin",
        1,
        8,
        None,
        training_coordinates={"u1": pts4},
        builtin_cache=cache,
    )
    assert calls == []

    premise_reduction.run_premise_reduction(
        {"u1": u1_diff_goal},
        {"u1": pts4},
        tmp_path / "reproof_changed",
        "reduce-builtin",
        1,
        8,
        None,
        training_coordinates={"u1": pts4},
        builtin_cache=cache,
    )
    assert calls == [("u1", "reduce-builtin")]


def test_aligned_head_resolve_tasks_exact_parity(monkeypatch, tmp_path):
    from newclid.discovery_experimental.compression import antecedent_coverage

    pts4 = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 1.0, 1.0),
    )
    rules = [
        Rule(
            "t_miss",
            ("cong p0 p1 p0 p2", "para p0 p1 p2 p3"),
            ("perp p0 p1 p0 p2",),
            ("diff p0 p1", "diff p0 p2"),
        ),
        Rule(
            "s_miss",
            ("cong p1 p0 p1 p3", "perp p2 p3 p0 p2"),
            ("perp p1 p0 p1 p3",),
            ("diff p1 p0",),
        ),
        Rule(
            "t_dup",
            ("para p0 p1 p2 p3", "para p0 p2 p1 p3", "cong p0 p1 p0 p2"),
            ("perp p0 p1 p0 p2", "cong p0 p1 p0 p2"),
            ("diff p0 p1", "diff p0 p2"),
        ),
        Rule(
            "s_dup",
            ("para p1 p0 p3 p2",),
            ("perp p1 p0 p1 p3", "cong p1 p0 p1 p3"),
            ("diff p1 p0", "diff p1 p3"),
        ),
    ]
    coords = {r.name: pts4 for r in rules}

    class NoopWorkers:
        def __init__(self, _limit):
            pass

        def call(self, _fn, _arg, _timeout):
            return {"status": "ok", "output": ("unproved", ())}

        def close(self):
            pass

    monkeypatch.setattr(antecedent_coverage, "Workers", NoopWorkers)
    monkeypatch.setattr(antecedent_coverage, "_PARALLEL_MIN_TARGETS", 1)

    for also_struct in (False, True):
        b1 = {r.name: r for r in rules}
        b4 = {r.name: r for r in rules}
        out1 = tmp_path / f"resolve_{also_struct}_w1"
        out4 = tmp_path / f"resolve_{also_struct}_w4"
        kwargs = {
            "entailed_guards": True,
            "align_heads": True,
            "also_align_structurally": also_struct,
        }
        antecedent_coverage.cover_certified_antecedents(b1, coords, out1, 1, **kwargs)
        antecedent_coverage.cover_certified_antecedents(b4, coords, out4, 4, **kwargs)
        s1 = json.loads((out1 / "summary.json").read_text())
        s4 = json.loads((out4 / "summary.json").read_text())
        assert s1["counts"] == s4["counts"]
        assert s1["counts"].get("missing_domain", 0) > 0
        if also_struct:
            assert s1["counts"].get("duplicate_mapping", 0) > 0
        assert b1 == b4


def test_reprove_minimal_guards_skips_impossible_and_duplicate_tiers(monkeypatch):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    calls = []

    def fake_prove(_text, required, _propose, **_kwargs):
        calls.append(tuple(required))
        if not required:
            return "rejected_model", (), "singular"
        return "unproved", (), "singular"

    monkeypatch.setattr(premise_reduction, "prove", fake_prove)

    single_guard_needs = Rule(
        "single", ("coll p0 p1 p2",), ("perp p0 p1 p2 p3",), ("diff p0 p1",)
    )
    assert premise_reduction.reprove_minimal_guards(single_guard_needs, ()) is None
    assert calls == []

    one_nondiff = Rule(
        "dup_tier",
        ("coll p0 p1 p2", "cong p0 p1 p2 p3", "diff p0 p1"),
        ("cong p0 p1 p0 p1",),
        ("ncoll p0 p2 p3", "diff p0 p2"),
    )
    assert premise_reduction.reprove_minimal_guards(one_nondiff, ()) is None
    assert calls == [(), ("ncoll p0 p2 p3",)]


def test_native_leave_one_source_max_eqar_premises(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 1.0, 1.0),
        ("p4", 1.0, -1.0),
        ("p5", 2.0, 1.0),
    )
    eqar3 = Rule(
        "eqar3",
        ("eqangle p0 p1 p1 p3 p1 p4 p0 p1", "coll p0 p1 p2", "cong p0 p3 p0 p4"),
        ("perp p1 p3 p3 p5",),
        ("diff p0 p1", "diff p1 p3", "diff p3 p5"),
    )
    tgt_eqar = eqar3._replace(name="tgt_eqar", premises=(*eqar3.premises, "diff p4 p5"))
    noneqar3 = Rule(
        "noneqar3",
        ("midp p1 p0 p2", "cong p1 p3 p1 p4", "coll p1 p3 p4"),
        ("cong p0 p3 p0 p4",),
        ("diff p0 p3", "diff p0 p4"),
    )
    tgt_noneqar = noneqar3._replace(
        name="tgt_noneqar", premises=(*noneqar3.premises, "coll p0 p3 p5")
    )
    bank = {r.name: r for r in (eqar3, tgt_eqar, noneqar3, tgt_noneqar)}
    coords = {name: pts for name in bank}
    out = tmp_path / "eqar_cap"
    run_native_leave_one(
        bank,
        coords,
        out,
        workers=1,
        source_max_premises=3,
        source_max_eqar_premises=2,
    )
    assert "tgt_eqar" in bank
    assert "tgt_noneqar" not in bank
    summary = json.loads((out / "summary.json").read_text())
    assert summary["source_max_eqar_premises"] == 2


def test_native_leave_one_source_rule_limit(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 1.0, 1.0),
        ("p4", 1.0, -1.0),
        ("p5", 2.0, 1.0),
    )
    noneqar = Rule(
        "noneqar",
        ("midp p1 p0 p2", "cong p1 p3 p1 p4", "coll p1 p3 p4"),
        ("cong p0 p3 p0 p4",),
        ("diff p0 p3", "diff p0 p4"),
    )
    tgt_noneqar = noneqar._replace(
        name="tgt_noneqar", premises=(*noneqar.premises, "coll p0 p3 p5")
    )
    eqar = Rule(
        "eqar",
        ("eqangle p0 p1 p1 p3 p1 p4 p0 p1", "coll p0 p1 p2", "cong p0 p3 p0 p4"),
        ("perp p1 p3 p3 p5",),
        ("diff p0 p1", "diff p1 p3", "diff p3 p5"),
    )
    tgt_eqar = eqar._replace(name="tgt_eqar", premises=(*eqar.premises, "diff p4 p5"))
    bank = {r.name: r for r in (eqar, tgt_eqar, noneqar, tgt_noneqar)}
    coords = {name: pts for name in bank}
    out = tmp_path / "limit_cap"
    run_native_leave_one(
        bank,
        coords,
        out,
        workers=1,
        source_max_premises=8,
        source_rule_limit=1,
    )
    assert "tgt_noneqar" not in bank
    assert "tgt_eqar" in bank
    summary = json.loads((out / "summary.json").read_text())
    assert summary["source_rule_limit"] == 1
    assert summary["compiled_sources"] == 1


def test_parallel_renamed_and_algebraic_antecedent_merge():
    from newclid.discovery_experimental.compression.coverage import (
        merge_algebraic_antecedents_parallel,
        merge_renamed_antecedents_parallel,
    )

    # Exceed _PARALLEL_MIN_RULES (8192) to exercise forked worker chunking end-to-end.
    rules = [
        Rule(
            "ren_a",
            ("cong p0 p1 p2 p3", "perp p0 p1 p4 p5"),
            ("coll p0 p2 p4",),
            ("diff p0 p1",),
        ),
        Rule(
            "ren_b",
            ("cong p11 p10 p13 p12", "perp p11 p10 p15 p14"),
            ("para p10 p12 p14 p11",),
            ("diff p10 p11",),
        ),
        Rule(
            "alg_a",
            ("midp p1 p0 p2", "coll p1 p3 p4"),
            ("cong p0 p3 p2 p3",),
            ("diff p0 p2",),
        ),
        Rule(
            "alg_b",
            ("midp p1 p0 p2", "coll p0 p1 p2", "coll p1 p3 p4"),
            ("perp p0 p3 p2 p3",),
            ("diff p0 p2",),
        ),
        Rule(
            "alg_c",
            ("midp p11 p10 p12", "coll p11 p13 p14"),
            ("cong p10 p13 p12 p13",),
            ("diff p10 p12",),
        ),
        Rule(
            "alg_d",
            ("midp p11 p10 p12", "coll p10 p11 p12", "coll p11 p13 p14"),
            ("perp p10 p13 p12 p13",),
            ("diff p10 p12",),
        ),
    ]
    extra_shapes = ("para", "perp", "cyclic", "midp")
    for idx in range(8200):
        tail_pt = f"p{3 + idx}"
        extras = [
            f"{kind} p0 p1 {tail_pt} p2"
            if kind in {"para", "perp"}
            else (
                f"cyclic p0 p1 p2 {tail_pt}"
                if kind == "cyclic"
                else f"midp p0 p1 {tail_pt}"
            )
            for bit, kind in enumerate(extra_shapes)
            if (idx >> bit) & 1
        ]
        head_kind = "cong" if idx % 2 == 0 else "perp"
        premises = ("coll p0 p1 p2", f"{head_kind} p0 p1 p2 {tail_pt}", *extras)
        rules.append(Rule(f"filler_{idx}", premises, (f"coll p0 p1 {tail_pt}",), ()))
    w_seq, w_par = {}, {}
    seq_ren = merge_renamed_antecedents(rules, witnesses=w_seq)
    par_ren = merge_renamed_antecedents_parallel(rules, workers=2, witnesses=w_par)
    assert par_ren == seq_ren
    assert w_par == w_seq
    assert "ren_b" in w_par

    aw_seq, aw_par = {}, {}
    seq_alg = merge_algebraic_antecedents(rules, witnesses=aw_seq)
    par_alg = merge_algebraic_antecedents_parallel(rules, workers=2, witnesses=aw_par)
    assert par_alg == seq_alg
    assert aw_par == aw_seq
    assert "alg_b" in aw_par and "alg_d" in aw_par


def test_run_short_worker_verification(tmp_path, monkeypatch):
    from newclid.discovery_experimental.compression.short_reduction import run_short

    src = Rule(
        "r_src",
        ("cong p0 p1 p0 p2",),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("ncoll p0 p1 p2",),
    )
    mid = Rule(
        "r_tgt",
        ("cong p0 p1 p0 p2", "midp p3 p1 p2"),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("ncoll p0 p1 p2",),
    )
    bank_seq = {r.name: r for r in (src, mid)}
    bank_par = {r.name: r for r in (src, mid)}
    run_short(
        bank_seq,
        tmp_path / "seq",
        workers=1,
        budget=None,
        passes=1,
        dependency_order=True,
    )
    run_short(
        bank_par,
        tmp_path / "par",
        workers=2,
        budget=None,
        passes=1,
        dependency_order=True,
    )
    assert bank_par == bank_seq
    assert set(bank_par) == {"r_src"}

    # An unverified / self-referential certificate returned by search must be rejected inside _short_search.
    bad_proof = DerivationCertificate(("r_tgt",), ())
    monkeypatch.setattr(
        ShortDerivationIndex, "find", lambda self, target, live, **kw: bad_proof
    )
    bank_bad = {r.name: r for r in (src, mid)}
    run_short(
        bank_bad,
        tmp_path / "bad",
        workers=1,
        budget=None,
        passes=1,
        dependency_order=True,
    )
    assert "r_tgt" in bank_bad
    monkeypatch.undo()

    # split_heads=True handles both O(1) snapshot commits and _remove_proven_head fallback when a source head is split first.
    src_multi = Rule(
        "src_m",
        ("cong p0 p1 p0 p2",),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2", "cong p0 p2 p0 p1"),
        ("ncoll p0 p1 p2",),
    )
    help_dup = Rule(
        "help_d",
        ("cong p0 p1 p0 p2",),
        ("cong p0 p2 p0 p1",),
        ("ncoll p0 p1 p2",),
    )
    tgt_multi = Rule(
        "tgt_m",
        ("cong p0 p1 p0 p2", "coll p0 p1 p3"),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2", "perp p0 p1 p3 p4"),
        ("ncoll p0 p1 p2",),
    )
    bank_split = {r.name: r for r in (src_multi, help_dup, tgt_multi)}
    run_short(
        bank_split,
        tmp_path / "split",
        workers=2,
        budget=None,
        passes=1,
        split_heads=True,
    )
    assert "tgt_m" in bank_split
    assert bank_split["tgt_m"].conclusions == ("perp p0 p1 p3 p4",)


def test_simplify_flint_system_fast_paths_and_cache():
    import flint
    from newclid.discovery_experimental.algebra.polynomial_precondition import (
        simplify_flint_system,
    )

    # 1. Single-equation rref_native normalizes leading coeff under (sum(m), m) order + sum-of-two-squares guards.
    names = ("x_p0", "y_p0", "x_p1", "y_p1")
    qctx = flint.fmpq_mpoly_ctx.get(names, "degrevlex")
    zctx = flint.fmpz_mpoly_ctx.get(names, "degrevlex")
    x0, y0, x1, y1 = qctx.gens()
    q_eqs = [6 * x0 * y0 + 12 * y0 * y0]
    q_nz = [(x0 - x1, y0 - y1), (x0 - 1, 2 * x0 - 2)]
    out_eqs, _, _, _, known = simplify_flint_system(qctx, zctx, q_eqs, q_nz, 4)
    # In (sum(m), m), (1, 1, 0, 0) > (0, 2, 0, 0), so leading coeff 6 divides out.
    assert out_eqs == [x0 * y0 + 2 * y0 * y0]
    assert known is not None and len(known) == 2

    # 2. Cross-context factor cache safety with same nvars=4 but distinct variable names + incremental elimination.
    names_other = ("x_p2", "y_p2", "x_p3", "y_p3")
    qctx2 = flint.fmpq_mpoly_ctx.get(names_other, "degrevlex")
    zctx2 = flint.fmpz_mpoly_ctx.get(names_other, "degrevlex")
    a0, b0, a1, b1 = qctx2.gens()
    out_eqs2, _, subs2, _, known2 = simplify_flint_system(
        qctx2,
        zctx2,
        [a0 - a1, (a0 - a1) * (b0 - b1)],
        [(a0 - a1, b0 - b1), (a0 - b0) ** 2 + 1],
        4,
    )
    assert out_eqs2 == []
    assert len(subs2) == 1
    assert known2 is not None


def test_singular_sat_timeout_reuses_session():
    from newclid.discovery_experimental.algebra import singular
    import sympy as sp

    vars_ = sp.symbols("x0 x1 x2 x3 x4 x5 x6 x7")
    x0, x1, x2, x3, x4, x5, x6, x7 = vars_
    # Warm session without requiring external elim.lib loading.
    status_warm, _ = singular.search(
        [x0**3 * (x1 - 1)],
        [x0, x1],
        x1 - 1,
        [x0],
        0,
        (),
        2.0,
    )
    assert status_warm == "certified"
    assert singular._SESSION is not None
    pid_before = singular._SESSION.pid

    # Repeated ~20ms quotient saturation under 0.20s triggers internal sat_timeout without killing _SESSION.
    dense_eqs = [
        x0 * x1 * x2 - x3 * x4 * x5 + x6,
        x1 * x2 * x3 - x4 * x5 * x6 + x7,
        x2 * x3 * x4 - x5 * x6 * x7 + x0,
        x3 * x4 - x5 * x6 + x1 * x7,
    ]
    many_factors = [x0 * x1 * x2 + x3 * x4 + 1] * 20
    status, _ = singular.search(
        dense_eqs,
        list(vars_),
        x0**2 + x7**2 - x1**2,
        many_factors,
        0,
        (),
        0.20,
        sat_eligible=[True] * len(many_factors),
    )
    assert status == "backend_timeout"
    assert singular._SESSION is not None
    assert singular._SESSION.pid == pid_before

    # Session remains usable immediately afterward.
    status_after, _ = singular.search(
        [x0 - x1],
        [x0, x1],
        x0 - x1,
        [],
        0,
        (),
        1.0,
    )
    assert status_after == "certified"


def test_rule_counterexample_filter_parity_and_nonlinear():
    from newclid.discovery_experimental.compression.numerical_filter import (
        RuleCounterexampleFilter,
        essential_premises,
        has_counterexample,
    )

    pts_parity = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, 2.0),
    ]
    rule_parity = Rule(
        "parity_r",
        ("midp p1 p0 p2", "coll p0 p1 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4"),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    cx_filter = RuleCounterexampleFilter(rule_parity, pts_parity)
    assert cx_filter.essential_premises() == essential_premises(rule_parity, pts_parity)
    for drop_idx in range(len(rule_parity.premises)):
        prop = rule_parity._replace(
            premises=tuple(
                p for j, p in enumerate(rule_parity.premises) if j != drop_idx
            )
        )
        assert cx_filter.has_counterexample(prop) == has_counterexample(
            rule_parity, prop, pts_parity
        )

    # Tangent circle at p2=(0,0): line (p3 p4) is first-order tangent to circle |p2 - p1|=3,
    # so jac_goal @ null == 0 (linear search returns False), whereas nonlinear_directions=1 curves
    # p2 onto the circle via Gauss-Newton and confirms a DDAR counterexample.
    pts_nl = [
        ("p0", 3.0, 3.0),
        ("p1", 0.0, 3.0),
        ("p2", 0.0, 0.0),
        ("p3", -3.0, 0.0),
        ("p4", 3.0, 0.0),
        ("p5", 0.0, -3.0),
        ("p6", 6.0, 3.0),
    ]
    rule_nl = Rule(
        "nl_tangent",
        (
            "cong p1 p3 p1 p4",
            "cong p5 p3 p5 p4",
            "cong p1 p3 p5 p3",
            "perp p1 p3 p1 p4",
            "cong p1 p6 p1 p5",
            "perp p1 p6 p1 p5",
            "midp p0 p1 p6",
            "cong p1 p2 p1 p0",
        ),
        ("coll p2 p3 p4",),
        (),
    )
    nl_filter = RuleCounterexampleFilter(rule_nl, pts_nl)
    assert not nl_filter.has_counterexample(rule_nl, nonlinear_directions=0)
    assert nl_filter.has_counterexample(rule_nl, nonlinear_directions=1)


def test_verify_membership_large_basis_skips_is_groebner_and_checks_domains(
    monkeypatch,
):
    import flint
    import sympy as sp

    import newclid.discovery_experimental.algebra.search as alg_search

    ctx = flint.fmpz_mpoly_ctx.get(("x", "y"), "degrevlex")
    x, y = ctx.gens()
    sym_x, sym_y = sp.symbols("x y")
    # Valid basis without calling is_groebner when check_gb=False.
    monkeypatch.setattr(
        flint.fmpz_mpoly_vec,
        "is_groebner",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("unexpected is_groebner")
        ),
    )
    assert (
        alg_search._verify_membership(
            [sym_x - sym_y],
            (x - y,),
            x - y,
            [x],
            [],
            [],
            1,
            [sym_x, sym_y],
            check_gb=False,
            required_factors=(x,),
        )
        is not None
    )
    # Contradicted required factor must still be rejected.
    assert (
        alg_search._verify_membership(
            [sym_x - sym_y],
            (x, y),
            x - y,
            [x],
            [],
            [],
            1,
            [sym_x, sym_y],
            check_gb=False,
            required_factors=(x,),
        )
        is None
    )
    # Unreduced input equation must still be rejected.
    assert (
        alg_search._verify_membership(
            [sym_x - sym_y],
            (y,),
            x - y,
            [x],
            [],
            [],
            1,
            [sym_x, sym_y],
            check_gb=False,
            required_factors=(x,),
        )
        is None
    )
    monkeypatch.undo()

    # prove() with len(basis) > 24 skips _small_basis (via > 4 eqs), skips is_groebner,
    # and never inserts into _verified_bases.
    alg_search._verified_bases.clear()
    is_gb_calls = []
    orig_is_gb = flint.fmpz_mpoly_vec.is_groebner

    def track_is_gb(self, other=None):
        is_gb_calls.append(len(self))
        return orig_is_gb(self, other)

    monkeypatch.setattr(flint.fmpz_mpoly_vec, "is_groebner", track_is_gb)

    def fake_search(inputs, variables, goal, factors, req_cnt, basis, seconds, **_kw):
        fields = {
            "STATUS": "certified",
            "USED": "0",
            "POWERS": "",
            "EXPONENT": "1",
            "GB_SIZE": "25",
            **{f"GB_{i + 1}": str(poly) for i, poly in enumerate(inputs)},
            **{f"GB_{i + 1}": str(inputs[0]) for i in range(len(inputs), 25)},
        }
        return "certified", fields

    monkeypatch.setattr(alg_search, "search", fake_search)
    rule_text = (
        "cong p0 p1 p0 p2, cong p0 p1 p0 p3, cong p0 p1 p0 p4, "
        "cong p0 p1 p0 p5, cong p0 p1 p0 p6, diff p0 p2 => cong p0 p2 p0 p6"
    )
    status, _, backend = alg_search.prove(
        rule_text, ("diff p0 p2",), lambda: (), seconds=0.5, timings={}
    )
    assert (status, backend) == ("certified", "singular")
    assert is_gb_calls == []
    assert len(alg_search._verified_bases) == 0


def test_rule_counterexample_filter_caches_linear_misses(monkeypatch):
    import newclid.discovery_experimental.compression.numerical_filter as nf
    from newclid.discovery_experimental.compression.numerical_filter import (
        RuleCounterexampleFilter,
    )

    pts_parity = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, 2.0),
    ]
    rule_parity = Rule(
        "parity_cache",
        ("midp p1 p0 p2", "coll p0 p1 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4"),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    cx = RuleCounterexampleFilter(rule_parity, pts_parity)
    ess = cx.essential_premises()
    non_ess = [p for p in rule_parity.premises if p not in ess]
    assert non_ess
    calls = []
    orig_search = nf._search_counterexample

    def wrapped_search(*args, **kwargs):
        calls.append(kwargs.copy())
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(nf, "_search_counterexample", wrapped_search)
    dropped = rule_parity._replace(
        premises=tuple(p for p in rule_parity.premises if p != non_ess[0])
    )
    assert frozenset(dropped.premises) in cx._linear_checked
    assert not cx.has_counterexample(dropped, nonlinear_directions=0)
    assert calls == []

    # Tangent circle: linear miss gets cached, then nl=1 passes skip_linear=True and still catches it.
    pts_nl = [
        ("p0", 3.0, 3.0),
        ("p1", 0.0, 3.0),
        ("p2", 0.0, 0.0),
        ("p3", -3.0, 0.0),
        ("p4", 3.0, 0.0),
        ("p5", 0.0, -3.0),
        ("p6", 6.0, 3.0),
    ]
    rule_nl = Rule(
        "nl_cache",
        (
            "cong p1 p3 p1 p4",
            "cong p5 p3 p5 p4",
            "cong p1 p3 p5 p3",
            "perp p1 p3 p1 p4",
            "cong p1 p6 p1 p5",
            "perp p1 p6 p1 p5",
            "midp p0 p1 p6",
            "cong p1 p2 p1 p0",
        ),
        ("coll p2 p3 p4",),
        (),
    )
    nl_cx = RuleCounterexampleFilter(rule_nl, pts_nl)
    assert not nl_cx.has_counterexample(rule_nl, nonlinear_directions=0)
    assert len(calls) == 1
    assert nl_cx.has_counterexample(rule_nl, nonlinear_directions=1)
    assert len(calls) == 2 and calls[1]["skip_linear"] is True


def test_reprove_length_checks_runtime_once_and_rolls_back(monkeypatch):
    import newclid.discovery_experimental.compression.premise_reduction as pr

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, 2.0),
    ]
    rule = Rule(
        "len_rt",
        (
            "midp p1 p0 p2",
            "coll p0 p1 p2",
            "perp p0 p1 p0 p4",
            "cong p0 p1 p0 p3",
            "coll p0 p3 p4",
        ),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p4"),
    )
    runtime_calls = []
    orig_check_runtime = pr.check_runtime

    def spy_check_runtime(row):
        runtime_calls.append(row["rule_text"])
        return orig_check_runtime(row)

    monkeypatch.setattr(pr, "check_runtime", spy_check_runtime)
    steps, expired = pr._reprove_length(rule, pts, attempts=10, timeout=12)
    assert not expired and steps is not None and len(steps) >= 1
    assert len(runtime_calls) == 1

    # Inject a stepwise chain (step0 drops 1 premise -> 4, step1 drops 1 more -> 3) where step1 fails runtime check.
    import newclid.discovery_experimental.compression.certificate as certificate

    saw_4 = False

    def fake_certify_status(r, *_args, **_kwargs):
        nonlocal saw_4
        if len(r.premises) == 4:
            saw_4 = True
            return "certified"
        if len(r.premises) == 3 and not saw_4:
            return "rejected"
        return "certified"

    monkeypatch.setattr(
        certificate, "certify_algebraic_rule_status", fake_certify_status
    )
    monkeypatch.setattr(pr, "check_statements", lambda row, stmts: [True] * len(stmts))
    monkeypatch.setattr(
        pr,
        "essential_premises",
        lambda r, p: {"midp p1 p0 p2", "perp p0 p1 p0 p4", "cong p0 p1 p0 p3"},
    )
    monkeypatch.setattr(pr, "has_counterexample", lambda orig, prop, p: False)
    seen_rt = []

    def fail_shortest_rt(row):
        prem_count = len(row["rule_text"].split(" => ")[0].split(", "))
        seen_rt.append(prem_count)
        return {"passed": prem_count >= 4}

    monkeypatch.setattr(pr, "check_runtime", fail_shortest_rt)
    rolled_steps, _ = pr._reprove_length(rule, pts, attempts=10, timeout=12)
    assert rolled_steps is not None
    assert len(rolled_steps[-1].premises) == 4
    assert seen_rt == [3, 4]


def test_reprove_minimal_guards_skips_tier2_on_timeout(monkeypatch):
    import newclid.discovery_experimental.compression.premise_reduction as pr

    rule = Rule(
        "guard_to",
        ("midp p1 p0 p2", "cong p0 p3 p1 p3"),
        ("perp p0 p2 p3 p1",),
        ("ncoll p0 p1 p3", "diff p0 p1", "diff p0 p3"),
    )
    prove_calls = []

    def timeout_prove(*args, **kwargs):
        prove_calls.append(args)
        return "backend_timeout", (), "singular"

    monkeypatch.setattr(pr, "prove", timeout_prove)
    assert pr.reprove_minimal_guards(rule, [], attempt_seconds=0.075) is None
    assert len(prove_calls) == 1


def test_certify_native_derivation_lazy_guards_and_linear_cache():
    from newclid.discovery_experimental.compression.certificate import (
        builtin_theory,
        certify_native_derivation,
    )

    _, sources = builtin_theory()
    # AR step derives perp p0 p1 p0 p2, triggering lazy _refresh_entailed_guards()
    # to supply ncoll p0 p1 p2 required by native_isosceles_angles.
    target = Rule(
        "lazy_nat",
        ("para p0 p1 p0 p3", "perp p0 p3 p0 p2", "cong p0 p1 p0 p2"),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("diff p0 p1", "diff p0 p2", "diff p0 p3"),
    )
    trace = (
        (
            ["perp", "p0", "p1", "p0", "p2"],
            [["para", "p0", "p1", "p0", "p3"], ["perp", "p0", "p3", "p0", "p2"]],
            "AR Simplified",
        ),
        (
            ["perp", "p0", "p1", "p0", "p2"],
            [["para", "p0", "p1", "p0", "p3"], ["perp", "p0", "p3", "p0", "p2"]],
            "AR Simplified",
        ),
        (
            ["eqangle", "p0", "p1", "p1", "p2", "p1", "p2", "p0", "p2"],
            [["cong", "p0", "p1", "p0", "p2"]],
            "native_isosceles_angles",
        ),
    )
    assert check_derivation(target, sources, trace, allow_linear_ar=True) is not None
    proof = certify_native_derivation(target, {}, sources, trace)
    assert proof is not None and "native_isosceles_angles" in proof.sources


def test_run_short_parallel_retry_stale_wave(tmp_path):
    from newclid.discovery_experimental.compression.short_reduction import run_short

    # Choose 11 distinct (n_cyclic, n_cong, n_eqangle, n_eqratio) vectors summing to 4
    # so pairs are isolated across groups while each pair (a_i <-> b_i) forms a 1-step cycle.
    sigs = [
        (c, g, e, 4 - c - g - e)
        for c in range(5)
        for g in range(5 - c)
        for e in range(5 - c - g)
    ][:11]

    def make_prems(sig, *, swap_first=False):
        c, g, e, r = sig
        prems = []
        for k in range(c):
            prems.append(
                f"cyclic {'p1 p0' if swap_first and not prems else 'p0 p1'} p2 p{10 + k}"
            )
        for k in range(g):
            prems.append(
                f"cong {'p1 p0' if swap_first and not prems else 'p0 p1'} p{20 + k} p2"
            )
        for k in range(e):
            prems.append(
                f"eqangle {'p1 p0' if swap_first and not prems else 'p0 p1'} p1 p2 p0 p{30 + k} p1 p2"
            )
        for k in range(r):
            prems.append(
                f"eqratio {'p1 p0' if swap_first and not prems else 'p0 p1'} p1 p2 p0 p{40 + k} p1 p2"
            )
        return tuple(prems)

    rules = []
    for i, sig in enumerate(sigs[:10]):
        pa = make_prems(sig, swap_first=False)
        pb = make_prems(sig, swap_first=True)
        rules.extend(
            [
                Rule(f"a_{i}", pa, ("midp p0 p1 p2",), ()),
                Rule(f"b_{i}", pb, ("midp p0 p1 p2",), ()),
                Rule(f"alt1_{i}", pa, ("perp p0 p1 p1 p2",), ()),
                Rule(
                    f"alt2_{i}", ("perp p0 p1 p1 p2", *pa[1:]), ("midp p0 p1 p2",), ()
                ),
            ]
        )
    # 11th isolated pair has no alt fallback, exercising stale_certificate tracking.
    pa_cyc = make_prems(sigs[10], swap_first=False)
    pb_cyc = make_prems(sigs[10], swap_first=True)
    rules.extend(
        [
            Rule("cyc_a", pa_cyc, ("midp p0 p1 p2",), ()),
            Rule("cyc_b", pb_cyc, ("midp p0 p1 p2",), ()),
        ]
    )
    bank_seq = {r.name: r for r in rules}
    bank_par = {r.name: r for r in rules}
    limits = dict(
        budget=None,
        passes=1,
        max_premises=4,
        rounds=2,
        retry_stale=True,
        dependency_order=True,
        candidate_limit=64,
        fact_limit=12,
        match_budget=256,
    )
    run_short(bank_seq, tmp_path / "seq", workers=1, **limits)
    run_short(bank_par, tmp_path / "par", workers=2, **limits)
    assert bank_par == bank_seq
    seq_summary = json.loads((tmp_path / "seq" / "summary.json").read_text())["passes"][
        0
    ]
    par_summary = json.loads((tmp_path / "par" / "summary.json").read_text())["passes"][
        0
    ]
    assert par_summary["counts"] == seq_summary["counts"]
    assert par_summary["counts"]["retried"] >= 10
    assert par_summary["counts"]["recovered"] >= 10
    assert par_summary["counts"]["stale_certificate"] >= 1


def test_singular_inline_quotient_infeasible_and_multistep():
    import sympy as sp

    from newclid.discovery_experimental.algebra import singular

    singular._close_session(force=True)
    z1, z2, z3 = sp.symbols("z1 z2 z3")

    # Infeasible saturation: z1^3 needs quotient iteration (beyond direct k<=2),
    # and saturating I=<z1^2*z2, z1^3*(z3-1)> by z1 kills required factor z2.
    status, payload = singular.search(
        [z1**2 * z2, z1**3 * (z3 - 1)],
        [z1, z2, z3],
        z3 - 1,
        [z1, z2],
        2,
        (),
        5.0,
    )
    assert status == "unproved" and payload is None
    assert singular._SESSION is not None
    pid_before = singular._SESSION.pid

    # Multi-step saturation (k=2) followed by k=0 infeasible factor stays in one live session.
    status2, fields2 = singular.search(
        [z1**2 * (z2 - z3), z2 * z3 - 1],
        [z1, z2, z3],
        z2 - z3,
        [z1, z2],
        0,
        (),
        5.0,
    )
    assert status2 == "certified"
    assert fields2["USED"] == "1"
    assert fields2["POWERS"] == "2"
    assert singular._SESSION.pid == pid_before

    # When quotient makes a required nonzero factor vanish in <z1*(z2-1), z2> saturated by z2 -> z2-1 in G so infeasible
    status3, _ = singular.search(
        [z2 * (z1 - 1), z1 * (z2 - 1) - (z2 - 1)],
        [z1, z2],
        z1 - 1,
        [z1, z2],
        1,
        (),
        5.0,
        sat_eligible=[False, True],
    )
    assert status3 == "certified"
    assert singular._SESSION.pid == pid_before


def test_numerical_filter_grouped_evaluator_matches_scalar(monkeypatch):
    import numpy as np
    from newclid.discovery_experimental.compression import numerical_filter as nf

    names = [f"p{i}" for i in range(9)]
    point_index = {name: i for i, name in enumerate(names)}
    preds = [
        "eqpoint p0 p1",
        "coll p0 p1 p2",
        "midp p1 p0 p2",
        "para p0 p1 p2 p3",
        "perp p0 p1 p2 p3",
        "cong p0 p1 p2 p3",
        "cyclic p0 p1 p2 p3",
        "circle p0 p1 p2 p3",
        "eqangle p0 p1 p2 p3 p4 p5 p6 p7",
        "eqratio p0 p1 p2 p3 p4 p5 p6 p7",
        "simtri p0 p1 p2 p3 p4 p5",
        "simtrir p0 p1 p2 p3 p4 p5",
        "contri p0 p1 p2 p3 p4 p5",
        "contrir p0 p1 p2 p3 p4 p5",
    ]
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=len(names) * 2)
    x_batch = rng.normal(size=(4, len(names) * 2))

    # Exact row-by-row parity per predicate and for combined rules.
    for fact in preds:
        scalar = nf._compiled_predicates([fact], point_index)
        grouped = nf._GroupedEvaluator([nf._parse_spec(fact, point_index)], len(names))
        assert np.allclose(
            grouped.eval_batch(x_batch),
            nf._eval_batch(scalar, x_batch, len(names)),
            atol=1e-12,
        )
        assert np.allclose(
            grouped.jacobian(x0),
            nf._jacobian(scalar, x0, len(names)),
            atol=1e-12,
        )

    all_scalar = nf._compiled_predicates(preds, point_index)
    all_grouped = nf._GroupedEvaluator(
        nf._compiled_specs(preds, point_index), len(names)
    )
    vals_s = np.sort(nf._eval_batch(all_scalar, x_batch, len(names)), axis=0)
    vals_g = np.sort(all_grouped.eval_batch(x_batch), axis=0)
    assert np.allclose(vals_g, vals_s, atol=1e-12)

    # Verify nonlinear_directions=1 misses are cached while _linear_checked stays populated.
    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, 2.0),
    ]
    rule = Rule(
        "nl_hit_cache",
        ("midp p1 p0 p2", "coll p0 p1 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4"),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    cx = nf.RuleCounterexampleFilter(rule, pts)
    cx.essential_premises()
    search_calls = []
    orig_search = nf._search_counterexample

    def spy_search(*args, **kwargs):
        search_calls.append(kwargs.get("nonlinear_directions", 0))
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(nf, "_search_counterexample", spy_search)
    dropped = rule._replace(
        premises=("midp p1 p0 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4")
    )
    assert frozenset(dropped.premises) in cx._linear_checked
    assert not cx.has_counterexample(dropped, nonlinear_directions=1)
    assert not cx.has_counterexample(dropped, nonlinear_directions=1)
    assert search_calls == [1]


def test_reprove_length_recovers_remaining_after_partial_greedy_drop(monkeypatch):
    import newclid.discovery_experimental.compression.premise_reduction as pr

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, 2.0),
        ("p5", 1.0, 1.0),
        ("p6", 2.0, 1.0),
    ]
    rule = Rule(
        "rem_recover",
        (
            "midp p1 p0 p2",
            "perp p0 p1 p0 p3",
            "coll p0 p3 p4",
            "cong p0 p3 p0 p5",
            "para p0 p1 p3 p5",
            "coll p0 p1 p2",
        ),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    monkeypatch.setattr(
        pr,
        "essential_premises",
        lambda r, p: {"midp p1 p0 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4"},
    )
    # Conflict between cong and coll makes drop_all + third choice fail when cong is in tent,
    # while after cong fails certification, coll is droppable alongside para.
    monkeypatch.setattr(
        pr,
        "has_counterexample",
        lambda orig, prop, p: (
            "cong p0 p3 p0 p5" not in prop.premises
            and "coll p0 p1 p2" not in prop.premises
        ),
    )
    monkeypatch.setattr(
        pr,
        "certify_algebraic_shortening_status",
        lambda orig, prop, p, **_kw: (
            (None, False)
            if (set(orig.premises) - set(prop.premises)) & {"cong p0 p3 p0 p5"}
            else (prop, False)
        ),
    )
    monkeypatch.setattr(pr, "check_statements", lambda row, stmts: [True] * len(stmts))
    monkeypatch.setattr(pr, "check_runtime", lambda row: {"passed": True})

    steps, expired = pr._reprove_length(rule, pts, attempts=10, timeout=12)
    assert not expired and steps is not None
    final_prems = set(steps[-1].premises)
    assert "coll p0 p1 p2" not in final_prems
    assert "para p0 p1 p3 p5" not in final_prems

    # Three-wave greedy recovery: Wave 1 and Wave 2 singletons fail Singular, Wave 3 drops cong.
    wave_rule = Rule(
        "three_wave",
        (
            "midp p1 p0 p2",
            "perp p0 p1 p0 p3",
            "coll p0 p3 p4",
            "eqangle p0 p2 p2 p3 p2 p3 p2 p4",
            "eqratio p0 p2 p0 p3 p2 p3 p3 p4",
            "cong p0 p3 p0 p5",
        ),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    monkeypatch.setattr(
        pr,
        "essential_premises",
        lambda r, p: {"midp p1 p0 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4"},
    )
    monkeypatch.setattr(
        pr,
        "has_counterexample",
        lambda orig, prop, p: len(prop.premises) <= 4,
    )
    monkeypatch.setattr(
        pr,
        "certify_algebraic_shortening_status",
        lambda orig, prop, p, **_kw: (
            (prop, False)
            if "cong p0 p3 p0 p5" in (set(orig.premises) - set(prop.premises))
            else (None, False)
        ),
    )
    wave_steps, _ = pr._reprove_length(wave_rule, pts, attempts=10, timeout=12)
    assert wave_steps is not None
    assert "cong p0 p3 p0 p5" not in set(wave_steps[-1].premises)

    # Adaptive budget scales timeout by premise count.
    monkeypatch.setattr(pr, "has_counterexample", lambda *a: False)
    seen_secs = []

    def spy_status(orig, prop, p, *, seconds, **_kw):
        seen_secs.append((len(orig.premises), seconds))
        return None, False

    monkeypatch.setattr(pr, "certify_algebraic_shortening_status", spy_status)
    for n_extra in (1, 7, 11, 16):
        extras = tuple(f"coll p0 p1 p{10 + i}" for i in range(n_extra))
        big_rule = Rule(
            f"adapt_{n_extra}",
            ("midp p1 p0 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4", *extras),
            ("perp p0 p2 p0 p4",),
            (),
        )
        seen_secs.clear()
        pr._reprove_length(
            big_rule,
            (),
            attempts=12,
            timeout=12,
            attempt_seconds=0.25,
            adaptive_budget=True,
        )
        assert seen_secs
        n_in, sec = seen_secs[0]
        expected_base = (
            0.20
            if n_in <= 8
            else (0.12 if n_in <= 12 else (0.11 if n_in <= 16 else 0.10))
        )
        assert any(
            sec == pytest.approx(expected_base * mult) for mult in (0.40, 0.55, 0.65)
        )


def test_certify_native_derivation_skips_unreachable_unknown_builtin_trace(monkeypatch):
    from newclid.discovery_experimental.compression import certificate

    _, sources = certificate.builtin_theory()
    target = Rule(
        "unk_trace",
        ("cong p0 p1 p0 p2", "perp p0 p1 p1 p2"),
        ("eqangle p0 p1 p1 p2 p0 p2 p1 p2",),
        ("diff p0 p1", "diff p0 p2", "diff p1 p2"),
    )
    bad_trace = [
        (
            ["eqangle", "p0", "p1", "p1", "p2", "p0", "p2", "p1", "p2"],
            [["cong", "p0", "p1", "p0", "p2"]],
            "r999",
        ),
    ]
    import newclid.discovery_experimental.compression.certificate as certificate

    calls = []
    monkeypatch.setattr(
        certificate,
        "check_derivation",
        lambda *a, **kw: calls.append("check") or None,
    )
    monkeypatch.setattr(
        certificate,
        "_missing_trace_guards",
        lambda *a, **kw: calls.append("guards") or target,
    )
    assert certificate.certify_native_derivation(target, {}, sources, bad_trace) is None
    assert calls == []


def test_certify_native_derivation_valid_builtin_trace():
    from newclid.discovery_experimental.compression import certificate

    _, sources = certificate.builtin_theory()
    target = Rule(
        "ok_trace",
        ("cong p0 p1 p0 p2",),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("diff p0 p1", "diff p0 p2", "diff p1 p2", "ncoll p0 p1 p2"),
    )
    good_trace = [
        (
            ["eqangle", "p0", "p1", "p1", "p2", "p1", "p2", "p0", "p2"],
            [["cong", "p0", "p1", "p0", "p2"]],
            "native_isosceles_angles",
        ),
    ]
    proof = certificate.certify_native_derivation(target, {}, sources, good_trace)
    assert proof is not None and "native_isosceles_angles" in proof.sources


def test_reproof_builtin_skips_unchanged_solved_proposal_only(tmp_path, monkeypatch):
    from newclid.discovery_experimental.compression import premise_reduction as pr

    pts = [("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 0.5, 1.0), ("p9", 2.0, 2.0)]
    r_same = Rule(
        "r_same",
        ("cong p0 p1 p0 p2",),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("diff p0 p1",),
    )
    r_short = Rule(
        "r_short",
        ("cong p0 p1 p0 p2",),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("diff p0 p1",),
    )
    r_unsolved = Rule(
        "r_unsolved",
        ("perp p0 p1 p1 p2",),
        ("para p0 p1 p1 p2",),
        ("diff p0 p1",),
    )
    bank = {r.name: r for r in (r_same, r_short, r_unsolved)}
    coords = {r.name: pts for r in bank.values()}
    cache = {
        "r_same": ("solved_proposal", r_same.premises, r_same.conclusions, None),
        "r_short": (
            "solved_proposal",
            (*r_short.premises, "coll p0 p1 p9"),
            r_short.conclusions,
            None,
        ),
        "r_unsolved": (
            "unsolved",
            frozenset(r_unsolved.premises),
            r_unsolved.conclusions,
        ),
    }
    submitted = []

    class FakeWorkers:
        def __init__(self, *_a, **_kw):
            pass

        def call(self, _fn, task, _timeout):
            submitted.append(task[0].name)
            return {"status": "ok", "output": None}

        def close(self):
            pass

    monkeypatch.setattr(pr, "Workers", FakeWorkers)
    pr.run_premise_reduction(
        bank,
        None,
        tmp_path / "rb",
        "reduce-builtin",
        workers=1,
        timeout=8,
        budget=None,
        training_coordinates=coords,
        builtin_cache=cache,
    )
    assert submitted == ["r_short"]


def test_native_leave_one_respects_target_max_premises(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, 2.0),
        ("p5", 1.0, 1.0),
    ]
    r_src = Rule(
        "src",
        ("midp p1 p0 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4"),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    r_small = Rule(
        "r_small",
        ("midp p1 p0 p2", "perp p0 p1 p0 p3", "coll p0 p3 p4", "coll p0 p1 p2"),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    r_big = Rule(
        "r_big",
        (
            "midp p1 p0 p2",
            "perp p0 p1 p0 p3",
            "coll p0 p3 p4",
            "coll p0 p1 p2",
            "cong p0 p1 p0 p3",
        ),
        ("perp p0 p2 p0 p4",),
        ("diff p0 p1", "diff p0 p3"),
    )
    bank = {r.name: r for r in (r_src, r_small, r_big)}
    coords = {r.name: pts for r in bank.values()}
    run_native_leave_one(
        bank,
        coords,
        tmp_path / "nlo",
        workers=1,
        max_levels=2,
        attempt_seconds=0.5,
        source_max_premises=3,
        target_max_premises=4,
    )
    summary = json.loads((tmp_path / "nlo" / "summary.json").read_text())
    assert "r_small" not in bank
    assert "r_big" in bank
    assert summary["checked"] == 2
    assert summary["target_max_premises"] == 4


def test_check_linear_conclusion_cached_sine_and_early_domain():
    from newclid.discovery_experimental.compression.algebra import (
        _sine_direction_equations,
        _sine_length_basis,
        check_linear_conclusion,
    )

    _sine_direction_equations.cache_clear()
    _sine_length_basis.cache_clear()

    # Two congruent-angle isosceles triangles sharing angle premises, with one cong added.
    r1 = Rule(
        "sine_ok",
        (
            "eqangle p0 p1 p1 p2 p3 p4 p4 p5",
            "eqangle p1 p2 p2 p0 p4 p5 p5 p3",
            "eqangle p2 p0 p0 p1 p5 p3 p3 p4",
        ),
        ("eqratio p0 p1 p1 p2 p3 p4 p4 p5",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5", "diff p0 p1", "diff p3 p4"),
    )
    assert check_linear_conclusion(r1)
    hits_dir = _sine_direction_equations.cache_info().hits

    r2 = r1._replace(
        premises=(*r1.premises, "cong p0 p2 p3 p5"),
        conclusions=("cong p0 p1 p3 p4",),
    )
    assert check_linear_conclusion(r2)
    # Non-length premises and triangles match r1, so direction equations hit the cache.
    assert _sine_direction_equations.cache_info().hits > hits_dir

    # Missing distinct pair domain for p4 p5 is rejected early before sine solving.
    r_missing_domain = r1._replace(guards=("ncoll p0 p1 p2", "ncoll p3 p4 p5"))
    # cyclic or eqangle without endpoint diff? Note ncoll gives pairwise diffs!
    # Drop one ncoll so p4 p5 has no diff:
    r_missing_domain = r1._replace(
        premises=(
            "eqangle p0 p1 p1 p2 p3 p4 p4 p5",
            "eqangle p1 p2 p2 p0 p4 p5 p5 p3",
            "eqangle p2 p0 p0 p1 p5 p3 p3 p4",
        ),
        conclusions=("eqratio p0 p1 p1 p2 p6 p7 p7 p8",),
        guards=("ncoll p0 p1 p2", "ncoll p3 p4 p5", "diff p6 p7"),
    )
    assert not check_linear_conclusion(r_missing_domain)


def test_certify_native_derivation_normalized_first_skips_unknown_raw_aliases(
    monkeypatch,
):
    from newclid.discovery_experimental.compression import (
        certificate,
    )

    _, builtin_sources = certificate.builtin_theory()
    r82_target = Rule(
        "r82_norm",
        ("coll p0 p1 p2", "para p0 p1 p3 p4"),
        ("para p1 p2 p3 p4",),
        (),
    )
    r82_trace = [
        (
            ["para", "p1", "p2", "p3", "p4"],
            [["coll", "p0", "p1", "p2"], ["para", "p0", "p1", "p3", "p4"]],
            "r82",
        ),
    ]
    calls = []
    orig_check = certificate.check_derivation

    def spy_check(target, sources, steps, **kwargs):
        calls.append(tuple(s[2] for s in steps))
        return orig_check(target, sources, steps, **kwargs)

    monkeypatch.setattr(certificate, "check_derivation", spy_check)
    proof = certificate.certify_native_derivation(
        r82_target, {}, builtin_sources, r82_trace
    )
    assert proof is not None
    # r82 is absent from builtin_sources, so only normalized ("AR Simplified") is checked once.
    assert calls == [("AR Simplified",)]

    # When a raw ID (e.g. r56) IS present in sources and normalized fails, fallback still runs.
    custom_bank = {
        "r56": Rule("r56", ("coll p0 p1 p2",), ("cong p0 p1 p0 p2",), ()),
    }
    r56_target = Rule("r56_raw", ("coll p0 p1 p2",), ("cong p0 p1 p0 p2",), ())
    r56_trace = [
        (["cong", "p0", "p1", "p0", "p2"], [["coll", "p0", "p1", "p2"]], "r56"),
    ]
    calls.clear()
    proof_raw = certificate.certify_native_derivation(
        r56_target, custom_bank, {}, r56_trace
    )
    assert proof_raw is not None
    assert calls == [("AR Simplified",), ("r56",)]


def test_compute_rowspace_keys_fork_parity(monkeypatch):
    import gc
    from newclid.discovery_experimental.compression import body_merging

    bank = {
        "a": Rule(
            "a", ("cong p0 p1 p0 p2", "perp p0 p1 p2 p3"), ("coll p0 p1 p2",), ()
        ),
        "b": Rule(
            "b", ("midp p2 p0 p1", "para p0 p1 p2 p3"), ("perp p0 p1 p2 p3",), ()
        ),
        "c": Rule(
            "c", ("coll p3 p1 p0", "cyclic p0 p1 p2 p3"), ("para p0 p1 p2 p3",), ()
        ),
    }
    monkeypatch.setattr(body_merging, "_PARALLEL_MIN_LOCAL", 2)
    freeze_before = gc.get_freeze_count()
    seq = body_merging._compute_rowspace_keys(bank, list(bank), 1)
    par = body_merging._compute_rowspace_keys(bank, list(bank), 2)
    assert gc.get_freeze_count() == freeze_before
    assert seq == par
    assert set(seq) == {"a", "b", "c"}


def test_equivalent_length_fork_chunked_matches_sequential(monkeypatch, tmp_path):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    rules = [
        Rule(
            f"eq_{i}",
            ("cong p0 p1 p2 p3", "cong p2 p3 p4 p5", "cong p0 p1 p4 p5"),
            ("cong p0 p1 p4 p5",),
            ("diff p0 p1", "diff p2 p3", "diff p4 p5"),
        )
        for i in range(4)
    ]
    monkeypatch.setattr(premise_reduction, "_EQUIVALENT_MIN_PARALLEL", 2)
    bank_seq = {r.name: r for r in rules}
    bank_par = {r.name: r for r in rules}
    out_seq = tmp_path / "seq"
    out_par = tmp_path / "par"
    premise_reduction.run_premise_reduction(
        bank_seq,
        None,
        out_seq,
        "equivalent-length",
        workers=1,
        timeout=3,
        budget=None,
        premise_attempts=None,
    )
    premise_reduction.run_premise_reduction(
        bank_par,
        None,
        out_par,
        "equivalent-length",
        workers=2,
        timeout=3,
        budget=None,
        premise_attempts=None,
    )
    assert bank_seq == bank_par
    assert all(len(r.premises) < 3 for r in bank_par.values())
    edits_seq = (out_seq / "edits.jsonl").read_text().splitlines()
    edits_par = (out_par / "edits.jsonl").read_text().splitlines()
    assert len(edits_seq) == len(edits_par) == 4


def test_run_premise_reduction_prefilters_builtin_cache_and_external_points(
    monkeypatch, tmp_path
):
    from newclid.discovery_experimental.compression import (
        premise_reduction,
    )

    pts4 = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 3.0, 1.0),
    )
    u1 = Rule(
        "u1",
        ("coll p0 p1 p2", "cong p0 p1 p2 p3"),
        ("para p0 p1 p2 p3",),
        ("diff p0 p1",),
    )
    worker_inits = 0
    worker_calls = []

    class SpyWorkers:
        def __init__(self, _limit):
            nonlocal worker_inits
            worker_inits += 1

        def call(self, fn, arg, timeout):
            worker_calls.append((arg[0].name, arg[3]))
            return {"status": "ok", "output": fn(arg)}

        def close(self):
            pass

    monkeypatch.setattr(premise_reduction, "Workers", SpyWorkers)

    cache = {"u1": ("unsolved", frozenset(u1.premises), u1.conclusions)}
    premise_reduction.run_premise_reduction(
        {"u1": u1},
        None,
        tmp_path / "rb_skip",
        "reduce-builtin",
        1,
        8,
        None,
        training_coordinates={"u1": pts4},
        builtin_cache=cache,
    )
    assert worker_inits == 0
    assert worker_calls == []
    rb_summary = json.loads((tmp_path / "rb_skip" / "summary.json").read_text())
    assert rb_summary["counts"]["no_certificate"] == 1

    slice_cache = {"u1": ("solved_proposal", u1.premises, u1.conclusions, None)}
    premise_reduction.run_premise_reduction(
        {"u1": u1},
        None,
        tmp_path / "slice_skip",
        "slice-builtin-premises",
        1,
        8,
        None,
        training_coordinates={"u1": pts4},
        builtin_cache=slice_cache,
    )
    assert worker_inits == 0
    assert worker_calls == []
    slice_summary = json.loads((tmp_path / "slice_skip" / "summary.json").read_text())
    assert slice_summary["counts"]["no_certificate"] == 1

    # p3 appears in 5 premises -> degree 5 (> 4), so no_ext must be filtered before IPC.
    no_ext = Rule(
        "no_ext",
        (
            "coll p0 p1 p3",
            "cong p0 p3 p1 p3",
            "para p0 p3 p2 p3",
            "perp p1 p3 p2 p3",
            "cong p1 p2 p0 p3",
        ),
        ("cong p0 p1 p0 p2",),
        (),
    )
    with_ext = Rule(
        "with_ext",
        ("coll p0 p1 p2", "cong p0 p1 p2 p3"),
        ("cong p0 p1 p0 p2",),
        (),
    )
    premise_reduction.run_premise_reduction(
        {"no_ext": no_ext, "with_ext": with_ext},
        None,
        tmp_path / "ext_filter",
        "reprove-external-points",
        1,
        10,
        None,
        training_coordinates={"no_ext": pts4, "with_ext": pts4},
    )
    assert worker_inits == 1
    assert worker_calls == [("with_ext", "reprove-external-points")]
    ext_summary = json.loads((tmp_path / "ext_filter" / "summary.json").read_text())
    assert ext_summary["targets"] == 1


def test_antecedent_coverage_parallel_directional_and_large_premise_bucket_parity(
    monkeypatch, tmp_path
):
    import gc

    from newclid.discovery_experimental.compression import antecedent_coverage

    pts = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 3.0, 0.0),
        ("p4", -1.0, 0.0),
        ("p5", 4.0, 0.0),
    )
    # Build >= 4 entries in one premise anchor bucket (> _LARGE_PREMISE_BUCKET=2) + directional pairs.
    rules = [
        Rule(
            "d1",
            ("coll p0 p1 p2", "cong p0 p1 p0 p4"),
            ("cong p0 p4 p0 p1",),
            ("diff p0 p1", "diff p0 p4"),
        ),
        Rule(
            "d2",
            ("coll p0 p1 p2", "cong p0 p1 p0 p4", "cong p1 p2 p0 p4"),
            ("cong p0 p4 p0 p1",),
            ("diff p0 p1", "diff p0 p4"),
        ),
        Rule(
            "d3",
            ("coll p0 p1 p2", "cong p0 p1 p2 p3", "coll p2 p3 p4"),
            ("cong p2 p3 p0 p1",),
            ("diff p0 p1", "diff p2 p3"),
        ),
        Rule(
            "d4",
            ("coll p0 p1 p2", "cong p0 p1 p2 p3", "cong p0 p3 p1 p5", "coll p2 p3 p5"),
            ("cong p2 p3 p0 p1",),
            ("diff p0 p1", "diff p2 p3"),
        ),
        Rule(
            "d5",
            ("coll p0 p1 p2", "cong p0 p1 p1 p4", "coll p1 p2 p4"),
            ("cong p1 p4 p0 p1",),
            ("diff p0 p1", "diff p1 p4"),
        ),
    ]
    coords = {r.name: pts for r in rules}

    class DeterministicWorkers:
        def __init__(self, _limit):
            pass

        def call(self, _fn, arg, _timeout):
            target, _support, _obligations = arg
            if target.name in {"d2", "d4"}:
                return {"status": "ok", "output": ("certified", (("AR",),))}
            return {"status": "ok", "output": ("unproved", ())}

        def close(self):
            pass

    monkeypatch.setattr(antecedent_coverage, "Workers", DeterministicWorkers)
    monkeypatch.setattr(antecedent_coverage, "_PARALLEL_MIN_TARGETS", 1)
    monkeypatch.setattr(antecedent_coverage, "_PARALLEL_MIN_BUCKETS", 1)

    configs = [
        ("directional", {"entailed_guards": False}),
        (
            "head_aligned",
            {
                "entailed_guards": True,
                "align_heads": True,
                "also_align_structurally": False,
            },
        ),
        (
            "large_premise_aligned",
            {"entailed_guards": True, "premise_anchors": True},
        ),
    ]
    for label, kwargs in configs:
        b1 = {r.name: r for r in rules}
        b2 = {r.name: r for r in rules}
        out1 = tmp_path / f"dir_{label}_w1"
        out2 = tmp_path / f"dir_{label}_w2"
        freeze_before = gc.get_freeze_count()
        antecedent_coverage.cover_certified_antecedents(b1, coords, out1, 1, **kwargs)
        antecedent_coverage.cover_certified_antecedents(b2, coords, out2, 2, **kwargs)
        assert gc.get_freeze_count() == freeze_before
        s1 = json.loads((out1 / "summary.json").read_text())
        s2 = json.loads((out2 / "summary.json").read_text())
        assert s1["counts"]["candidates"] > 0, label
        assert s1["counts"] == s2["counts"], (label, s1["counts"], s2["counts"])
        assert b1 == b2
        assert (out1 / "edits.jsonl").read_text() == (out2 / "edits.jsonl").read_text()


def test_native_config_disables_targeted_and_simplify_ar():
    from newclid.discovery_experimental.compression.native_reduction import (
        _native_config,
    )

    config, builtin_rules = _native_config()
    assert config["targeted_ar"] is False
    assert config["simplify_ar"] is False
    assert builtin_rules


def test_compress_rule_bank_shared_pool_matches_serial(monkeypatch):
    import gc

    from newclid.discovery_experimental import compression

    rules = [
        Rule(
            "s1",
            ("coll p0 p1 p2", "cong p0 p1 p0 p2", "cong p0 p2 p0 p3"),
            ("cong p0 p1 p0 p3",),
            ("diff p0 p1", "diff p0 p3"),
        ),
        Rule(
            "s2",
            ("midp p1 p0 p2", "coll p0 p1 p2", "perp p0 p1 p2 p3"),
            ("cong p1 p0 p1 p2",),
            ("diff p0 p1", "diff p2 p3"),
        ),
        Rule(
            "s3",
            ("midp p4 p3 p5", "perp p3 p4 p5 p6"),
            ("cong p4 p3 p4 p5",),
            ("diff p3 p4", "diff p5 p6"),
        ),
        Rule(
            "s4",
            ("cong p0 p1 p1 p2", "cong p1 p2 p2 p3", "cong p0 p1 p2 p3"),
            ("para p0 p1 p2 p3",),
            ("diff p0 p1", "diff p1 p2", "diff p2 p3"),
        ),
    ]
    monkeypatch.setattr(compression, "_PARALLEL_MIN_RULES", 2)
    freeze_before = gc.get_freeze_count()
    seq = compression.compress_rule_bank(
        rules,
        allow_aliased_points=True,
        algebraic_compression=True,
        simplify_shared_pairs=True,
        workers=1,
    )
    par = compression.compress_rule_bank(
        rules,
        allow_aliased_points=True,
        algebraic_compression=True,
        simplify_shared_pairs=True,
        workers=2,
    )
    assert gc.get_freeze_count() == freeze_before
    assert seq == par


def test_run_native_leave_one_excludes_orientation_sources(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 1.0, 1.0),
        ("p4", 2.0, 0.0),
    ]
    r_orient = Rule(
        "r_orient",
        ("cong p0 p1 p0 p2", "cong p1 p3 p2 p3"),
        ("perp p0 p1 p0 p2",),
        ("sameclock p0 p1 p2 p0 p1 p2", "ncoll p0 p1 p2"),
    )
    r_clean = Rule(
        "r_clean",
        ("coll p0 p1 p4", "cong p0 p1 p0 p2"),
        ("perp p0 p1 p0 p2",),
        ("diff p0 p1",),
    )
    r_target = Rule(
        "r_target",
        ("cong p0 p1 p0 p2", "cong p1 p3 p2 p3", "cong p0 p1 p1 p3"),
        ("perp p0 p1 p0 p2",),
        ("ncoll p0 p1 p2",),
    )
    bank = {r.name: r for r in (r_orient, r_clean, r_target)}
    coords = {r.name: pts for r in bank.values()}
    run_native_leave_one(
        bank,
        coords,
        tmp_path / "nlo_orient",
        workers=1,
        max_levels=2,
        attempt_seconds=0.5,
        source_max_premises=4,
        exclude_orientation_sources=True,
    )
    summary = json.loads((tmp_path / "nlo_orient" / "summary.json").read_text())
    assert summary["exclude_orientation_sources"] is True
    assert summary["compiled_sources"] == 2
    assert summary["counts"].get("proved", 0) == 0
    assert summary["counts"].get("uncertified", 0) == 0
    assert "r_target" in bank


def test_run_native_leave_one_slices_uncertified_rule(tmp_path, monkeypatch):
    from newclid.api import DDAR
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", -1.0, 0.0),
        ("p3", 0.0, 1.0),
        ("p4", 0.0, -1.0),
        ("p5", 1.0, 1.0),
    ]
    core = (
        "midp p0 p1 p2",
        "midp p0 p3 p4",
        "perp p1 p2 p3 p4",
        "cong p0 p1 p0 p3",
        "perp p1 p5 p1 p2",
        "perp p3 p5 p3 p4",
        "cong p1 p5 p0 p1",
        "cong p3 p5 p0 p3",
        "coll p0 p1 p2",
        "coll p0 p3 p4",
    )
    redundant = "cong p1 p3 p2 p4"
    r_big = Rule(
        "r_big",
        (*core, redundant),
        ("cong p1 p3 p1 p4",),
        ("diff p1 p2", "diff p3 p4"),
    )
    r_big2 = r_big._replace(name="r_big2")
    bank = {"r_big": r_big, "r_big2": r_big2}
    coords = {"r_big": pts, "r_big2": pts}

    def fake_ddar(*args, **kwargs):
        trace = [
            (["sameclock", "p0", "p1", "p3", "p0", "p2", "p4"], [], "Numerical Check"),
            (
                ["cong", "p1", "p3", "p1", "p4"],
                [
                    *(fact.split() for fact in core),
                    ["sameclock", "p0", "p1", "p3", "p0", "p2", "p4"],
                ],
                "fake_uncertified_src",
            ),
        ]
        return True, trace

    monkeypatch.setattr(
        DDAR, "run_ddar_with_compiled_theorems", staticmethod(fake_ddar)
    )
    run_native_leave_one(
        bank,
        coords,
        tmp_path / "nlo_slice",
        workers=2,
        max_levels=2,
        attempt_seconds=0.5,
        source_max_premises=12,
        slice_uncertified=True,
        slice_min_premises=11,
        slice_attempt_seconds=1.0,
    )
    summary = json.loads((tmp_path / "nlo_slice" / "summary.json").read_text())
    assert summary["slice_uncertified"] is True
    assert summary["counts"]["uncertified"] == 2
    assert summary["counts"]["sliced_accepted"] == 2
    assert summary["counts"]["sliced_premises_removed"] == 2
    assert "r_big" in bank and "r_big2" in bank
    assert len(bank["r_big"].premises) == 10
    assert redundant not in bank["r_big"].premises


def test_reprove_length_prioritizes_low_degree_external_point_premises(monkeypatch):
    from newclid.discovery_experimental.compression import premise_reduction as pr

    rule = Rule(
        "ext_priority",
        (
            "cong p0 p1 p0 p3",
            "perp p0 p1 p0 p2",
            "coll p1 p2 p3",
            "coll p1 p2 p4",
        ),
        ("perp p0 p1 p0 p2",),
        (),
    )
    # Two identical-kind/arity premises ("coll" with 3 points, 1 external point):
    # "coll p1 p2 p3" has external p3 (deg 2), while "coll p1 p2 p4" has external p4 (deg 1).
    monkeypatch.setattr(
        pr,
        "essential_premises",
        lambda r, p: {"cong p0 p1 p0 p3", "perp p0 p1 p0 p2"},
    )
    monkeypatch.setattr(pr, "has_counterexample", lambda *a: False)
    seen_dropped = []

    def fake_status(orig, prop, p, **_kw):
        seen_dropped.append(tuple(sorted(set(orig.premises) - set(prop.premises))))
        return None, False

    monkeypatch.setattr(pr, "certify_algebraic_shortening_status", fake_status)
    pr._reprove_length(rule, (), attempts=3, timeout=12)
    assert seen_dropped == [
        ("coll p1 p2 p3", "coll p1 p2 p4"),
        ("coll p1 p2 p4",),
        ("coll p1 p2 p3",),
    ]


def test_reprove_minimal_guards_uses_linear_anchor_guard(monkeypatch):
    from newclid.discovery_experimental.compression import premise_reduction
    from newclid.discovery_experimental.compression import premise_reduction as pr

    rule = Rule(
        "anchor_guard",
        ("coll p0 p1 p2", "perp p0 p1 p1 p3"),
        ("perp p0 p2 p1 p3",),
        ("ncoll p1 p2 p3", "diff p0 p1", "diff p2 p3"),
    )
    seen_required = []

    def fake_prove(_text, required, _propose, **_kwargs):
        seen_required.append(tuple(required))
        return "unproved", (), "singular"

    monkeypatch.setattr(premise_reduction, "prove", fake_prove)
    assert pr.reprove_minimal_guards(rule, (), attempt_seconds=0.1) is None
    assert seen_required == [("diff p0 p1",), ("ncoll p1 p2 p3",)]


def test_cover_certified_antecedents_rejects_circular_obligation(tmp_path):
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        cover_certified_antecedents,
    )

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", -1.0, 0.0),
        ("p3", 0.0, 1.0),
    ]
    target = Rule(
        "tgt_circ",
        ("coll p0 p1 p2", "perp p0 p1 p0 p3", "cong p0 p2 p0 p3"),
        ("cong p0 p1 p0 p2", "cong p0 p1 p0 p3"),
        (),
    )
    support = Rule(
        "sup_circ",
        ("coll p0 p1 p2", "perp p0 p1 p0 p3", "cong p0 p1 p0 p2"),
        ("cong p0 p1 p0 p2", "cong p0 p1 p0 p3"),
        (),
    )
    bank = {target.name: target, support.name: support}
    coords = {name: pts for name in bank}
    stage = tmp_path / "cov_circ"
    cover_certified_antecedents(bank, coords, stage, workers=1, entailed_guards=False)
    assert set(bank) == set(coords)
    summary = json.loads((stage / "summary.json").read_text())
    assert summary["counts"].get("circular_obligation", 0) >= 1


def test_prune_complex_rules_drops_only_rules_above_max_premises(tmp_path):
    from newclid.discovery_experimental.compression.workflow import _prune_complex_rules

    def make_rule(name, n_premises):
        premises = tuple(f"coll p0 p1 p{2 + i}" for i in range(n_premises))
        return Rule(name, premises, ("cong p0 p1 p0 p2",), ())

    r14 = make_rule("keep_14", 14)
    r15 = make_rule("drop_15", 15)
    r18 = make_rule("drop_18", 18)
    bank = {r.name: r for r in (r14, r15, r18)}
    stage = tmp_path / "prune-complex-rules"
    _prune_complex_rules(bank, stage, max_premises=14)
    assert set(bank) == {"keep_14"}
    summary = json.loads((stage / "summary.json").read_text())
    assert summary["max_premises"] == 14
    assert summary["input_rules"] == 3
    assert summary["output_rules"] == 1
    assert summary["removed"] == 2
    edits = [
        json.loads(line) for line in (stage / "edits.jsonl").read_text().splitlines()
    ]
    assert [row["original"].split("|")[0] for row in edits] == ["drop_18", "drop_15"]
    assert all(row["method"] == "max_premises_bound" for row in edits)


def test_certify_rescues_ncyclic_and_nperp_short_lemmas():
    bisector = {
        "rule_id": "iso_bisector_ncyc",
        "rule_text": "cong p0 p1 p0 p2, eqangle p0 p3 p1 p3 p2 p3 p0 p3 => cong p1 p3 p2 p3",
        "points": [
            {"name": "p0", "x": 0.0, "y": 0.0},
            {"name": "p1", "x": 1.0, "y": 0.0},
            {"name": "p2", "x": 0.0, "y": 1.0},
            {"name": "p3", "x": 2.0, "y": 2.0},
        ],
    }
    res_bisector = certify((bisector, 3.0))
    assert res_bisector["status"] == "certified"
    assert "ncyclic p0 p1 p2 p3" in res_bisector["rule"]["guards"].split(", ")

    arc_midp = {
        "rule_id": "arc_midp_nperp",
        "rule_text": (
            "cong p0 p1 p0 p2, cyclic p1 p2 p3 p4, eqangle p0 p3 p1 p3 p2 p3 p0 p3 => cyclic p0 p1 p2 p4"
        ),
        "points": [
            {"name": "p0", "x": -0.3398998074997084, "y": -0.3267954348157432},
            {"name": "p1", "x": -0.6232581611468045, "y": -0.2840849671482174},
            {"name": "p2", "x": -0.06634926304945775, "y": -0.2414359581248504},
            {"name": "p3", "x": -0.1541744243498821, "y": 0.905381164360774},
            {"name": "p4", "x": -0.4868787627722116, "y": 0.9423770254510092},
        ],
    }
    res_arc = certify((arc_midp, 3.0))
    assert res_arc["status"] == "certified"
    assert "nperp p0 p3 p1 p2" in res_arc["rule"]["guards"].split(", ")


def test_reprove_minimal_guards_weakens_ncoll_and_drops_redundant_orientation():
    from newclid.discovery_experimental.compression.premise_reduction import (
        reprove_minimal_guards,
    )

    # 1. Weaken unnecessary ncoll -> diff while dropping extra guards
    pts = [("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 2.0, 0.0), ("p3", 0.0, 1.0)]
    rule_ncoll = Rule(
        "weaken_ncoll",
        ("coll p0 p1 p2", "perp p0 p1 p0 p3"),
        ("perp p1 p2 p0 p3",),
        ("ncoll p0 p1 p3", "diff p0 p2", "diff p1 p2"),
    )
    steps_w = reprove_minimal_guards(
        rule_ncoll, pts, attempt_seconds=2.0, weaken_ncoll=True
    )
    assert steps_w is not None
    minimized_w = steps_w[-1]
    assert all(not g.startswith("ncoll ") for g in minimized_w.guards)
    assert "diff p0 p1" in minimized_w.guards

    # 2. Drop unnecessary sameclock while keeping genuinely required sameclock
    pts_cong = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 1.0),
        ("p3", 0.0, 2.0),
        ("p4", -1.0, 2.0),
        ("p5", -1.0, 3.0),
    ]
    rule_unnec_ori = Rule(
        "drop_ori",
        ("cong p0 p1 p2 p3", "cong p2 p3 p4 p5"),
        ("cong p0 p1 p4 p5",),
        ("ncoll p0 p1 p2", "ncoll p2 p3 p4", "sameclock p0 p1 p2 p2 p3 p4"),
    )
    steps_ori = reprove_minimal_guards(
        rule_unnec_ori,
        pts_cong,
        attempt_seconds=2.0,
        weaken_ncoll=True,
        drop_redundant_orientation=True,
    )
    assert steps_ori is not None
    assert all(
        not g.startswith(("sameclock", "sameside", "ncoll"))
        for g in steps_ori[-1].guards
    )

    pts_tri = (
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.0, 2.0),
        ("p3", 0.0, -1.0),
        ("p4", 2.0, 0.0),
    )
    rule_need_ori = Rule(
        "keep_ori",
        ("cong p0 p1 p0 p3", "cong p0 p2 p0 p4", "cong p1 p2 p3 p4"),
        ("contri p0 p1 p2 p0 p3 p4",),
        (
            "diff p0 p1",
            "diff p0 p3",
            "ncoll p0 p1 p2",
            "ncoll p0 p3 p4",
            "sameclock p0 p1 p2 p0 p3 p4",
        ),
    )
    steps_keep = reprove_minimal_guards(
        rule_need_ori,
        pts_tri,
        attempt_seconds=2.0,
        weaken_ncoll=True,
        drop_redundant_orientation=True,
    )
    assert steps_keep is not None
    kept_g = set(steps_keep[-1].guards)
    assert "sameclock p0 p1 p2 p0 p3 p4" in kept_g
    assert {"ncoll p0 p1 p2", "ncoll p0 p3 p4"} <= kept_g
    assert "diff p0 p1" not in kept_g
    assert "diff p0 p3" not in kept_g

    # 3. Do not bloat guards back with domain diffs when cyclic domain uses ncoll
    rule_cyclic = Rule(
        "cyclic_domain_no_bloat",
        ("cong p0 p1 p0 p2", "eqangle p0 p3 p1 p3 p2 p3 p0 p3"),
        ("cyclic p0 p1 p2 p3",),
        (
            "diff p0 p1",
            "diff p0 p2",
            "diff p0 p3",
            "diff p1 p3",
            "diff p2 p3",
            "ncoll p0 p1 p2",
            "diff p1 p2",
            "ncoll p0 p1 p3",
            "ncoll p0 p2 p3",
            "ncoll p1 p2 p3",
            "nperp p0 p3 p1 p2",
        ),
    )
    steps_cyclic = reprove_minimal_guards(
        rule_cyclic,
        None,
        attempt_seconds=2.0,
        weaken_ncoll=True,
        drop_redundant_orientation=True,
    )
    assert steps_cyclic is not None
    assert set(steps_cyclic[-1].guards) == {"ncoll p0 p1 p2", "nperp p0 p3 p1 p2"}


def test_extract_shrink_dag_frontiers_and_reuse_certified_bank(tmp_path):
    from newclid.discovery_experimental.extraction import extract
    from newclid.discovery_experimental.pipeline import _read_certification_checkpoint

    record = {
        "seed": 11,
        "fl_problem": "a@0_0 = free a; b@2_0 = free b; c@1_2 = free c; d@1_0 = free d",
        "llm_input_renamed": "<problem> a : perp a b c d [001] ; midp d a b [002] ? cong a c b c </problem>",
        "llm_output_renamed": (
            "<aux> x00 u : coll a b u [003] ; </aux>"
            "<proof> coll d a b [004] rule [002] ; cong d a d b [005] rule [002] ; "
            "cong a c b c [006] rule [001] [003] [004] [005] ; </proof>"
        ),
    }
    base_rows = list(extract(record, 1, structural_names=True))
    shrunk_rows = list(
        extract(record, 1, structural_names=True, shrink_dag_frontiers=True)
    )
    assert len(base_rows) == 1
    assert len(shrunk_rows) == 2
    assert any("midp " in row["rule_text"] for row in shrunk_rows)
    assert len(shrunk_rows[1]["rule_text"].split(" => ")[0].split(", ")) < len(
        shrunk_rows[0]["rule_text"].split(" => ")[0].split(", ")
    )

    p_reused = {
        "seed": 1,
        "fl_problem": "a@0_0 = free a; b@2_0 = free b; m@1_0 = free m; c@1_1 = free c ? cong a c b c",
        "llm_input_renamed": "<problem> m : midp m a b [001] ; perp a b m c [002] ? cong a c b c </problem>",
        "llm_output_renamed": "<aux> x00 u : coll a b u [003] ; </aux><proof> cong a c b c [004] rule [001] [002] [003] ; </proof>",
    }
    p_new_short = {
        "seed": 2,
        "fl_problem": "a@0_0 = free a; b@2_0 = free b; m@1_0 = free m ? cong a m b m",
        "llm_input_renamed": "<problem> m : midp m a b [001] ? cong a m b m </problem>",
        "llm_output_renamed": "<aux> x00 u : coll a b u [002] ; </aux><proof> cong a m b m [003] rule [001] [002] ; </proof>",
    }
    p_new_complex = {
        "seed": 3,
        "fl_problem": "a@0_0 = free a; b@2_0 = free b; c@0_2 = free c; d@2_2 = free d; e@1_0 = free e ? cong a d b c",
        "llm_input_renamed": (
            "<problem> a : cong a b c d [001] ; para a b c d [002] ; "
            "perp a c b d [003] ; coll a e b [004] ? cong a d b c </problem>"
        ),
        "llm_output_renamed": "<aux> x00 u : coll a b u [005] ; </aux><proof> cong a d b c [006] rule [001] [002] [003] [004] [005] ; </proof>",
    }
    src1 = tmp_path / "src1.jsonl"
    src1.write_text(json.dumps(p_reused) + "\n")
    bank1 = tmp_path / "bank1"
    r1 = run(src1, bank1, workers=1, rule_timeout=30, structural_names=True)
    assert r1["certified"] == 1

    src2 = tmp_path / "src2.jsonl"
    src2.write_text(
        "\n".join(map(json.dumps, [p_reused, p_new_short, p_new_complex])) + "\n"
    )
    bank2 = tmp_path / "bank2"
    r2 = run(
        src2,
        bank2,
        workers=1,
        rule_timeout=30,
        structural_names=True,
        stage_candidates=True,
        reuse_certified_bank=bank1,
        max_new_premises=3,
    )
    assert r2["reused_candidates"] == 1
    assert r2["outcomes"].get("skipped_complex") == 1
    assert r2["outcomes"].get("certified") == 2
    assert r2["certified_backends"].get("reused") == 1
    entries, summary, _ = _read_certification_checkpoint(bank2)
    assert summary["certified"] == 2
    assert [order for order, _, _ in entries] == [0, 1]


def test_compression_config_controls_prune_complex_rules(tmp_path):
    from newclid.discovery_experimental.compression.model import CompressionConfig
    from newclid.discovery_experimental.compression.workflow import (
        finish_deep_compression,
    )

    premises = tuple(f"coll p0 p1 p{2 + i}" for i in range(15))
    long_rule = Rule("long_15", premises, ("cong p0 p1 p0 p2",), ())

    default_cfg = CompressionConfig()
    assert default_cfg.max_premises == 15
    no_prune_cfg = CompressionConfig(max_premises=None)
    bank_default = {"long_15": long_rule}
    out_default = tmp_path / "default"
    finish_deep_compression(
        bank_default,
        out_default,
        1,
        {},
        disabled_stages=(
            "group:proof:guard_and_cross_body",
            "group:proof:final_reduction",
        ),
        config=no_prune_cfg,
    )
    assert set(bank_default) == {"long_15"}
    assert not (out_default / "prune-complex-rules").exists()

    bank_bounded = {"long_15": long_rule}
    out_bounded = tmp_path / "bounded"
    finish_deep_compression(
        bank_bounded,
        out_bounded,
        1,
        {},
        disabled_stages=(
            "group:proof:guard_and_cross_body",
            "group:proof:final_reduction",
        ),
        config=CompressionConfig(max_premises=12),
    )
    assert bank_bounded == {}
    assert (out_bounded / "prune-complex-rules" / "summary.json").is_file()


def test_eqpoint_extraction_canonicalization_certification_and_runtime():
    from newclid.discovery_experimental import rules
    from newclid.discovery_experimental.algebra.search import prove
    from newclid.discovery_experimental.extraction import extract
    from newclid.discovery_experimental.runtime import check_runtime

    assert rules.canonical("eqpoint p2 p1") == ("eqpoint", ("p1", "p2"))

    record = {
        "seed": 7,
        "fl_problem": "a@0_0 = free a; b@2_0 = free b; c@1_0 = free c; d@1_0 = free d",
        "llm_input_renamed": (
            "<problem> c : midp c a b [001] ; d : midp d a b [002] ? eqpoint c d </problem>"
        ),
        "llm_output_renamed": (
            "<aux> x00 u : coll a b u [003] ; </aux>"
            "<proof> eqpoint c d [004] rule [001] [002] [003] ; </proof>"
        ),
    }
    extracted = list(extract(record, 1, structural_names=True))
    assert len(extracted) == 1
    assert " => eqpoint " in extracted[0]["rule_text"]

    row = {
        "rule_id": "eqpoint_midp",
        "rule_text": "midp p0 p1 p2, midp p3 p1 p2 => eqpoint p0 p3",
        "points": [
            {"name": "p0", "x": 1.0, "y": 1.0},
            {"name": "p1", "x": 0.0, "y": 0.0},
            {"name": "p2", "x": 2.0, "y": 2.0},
            {"name": "p3", "x": 1.0, "y": 1.0},
        ],
        "guards": "diff p1 p2",
    }
    status, _, backend = prove(
        row["rule_text"],
        ["diff p1 p2"],
        lambda: ["diff p1 p2"],
        seconds=10.0,
        timings={},
    )
    assert status == "certified"
    assert backend in {"flint", "singular"}
    assert check_runtime(row) == {"passed": True}


def test_promote_eqpoint_adds_certified_eqpoint_and_drops_trivial_conclusions(
    tmp_path,
):
    from newclid.discovery_experimental.compression.premise_reduction import (
        promote_eqpoint,
    )

    coinc = Rule(
        "perp_coinc",
        ("coll p0 p1 p2", "coll p0 p1 p3", "perp p0 p1 p2 p4", "perp p0 p1 p3 p4"),
        ("cong p1 p2 p1 p3",),
        ("diff p0 p1", "diff p2 p4", "diff p3 p4"),
    )
    non_cert = Rule(
        "non_cert",
        ("coll p0 p1 p2", "coll p0 p1 p3"),
        ("cong p0 p1 p0 p1",),
        ("diff p0 p1",),
    )
    coords = {
        "perp_coinc": [
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 2.0, 0.0),
            ("p3", 2.0, 0.0),
            ("p4", 2.0, 1.0),
        ],
        "non_cert": [
            ("p0", 0.0, 0.0),
            ("p1", 1.0, 0.0),
            ("p2", 2.0, 0.0),
            ("p3", 2.0, 0.0),
        ],
    }
    bank = {"perp_coinc": coinc, "non_cert": non_cert}
    promote_eqpoint(bank, coords, tmp_path / "promote", 1)
    assert bank["perp_coinc"].conclusions == ("eqpoint p2 p3",)
    assert bank["non_cert"] == non_cert
    summary = json.loads((tmp_path / "promote" / "summary.json").read_text())
    assert summary["promoted_rules"] == 1
    assert summary["eqpoints_added"] == 1
    assert summary["trivial_conclusions_dropped"] == 1


def test_reprove_length_skips_rules_above_max_target_premises(tmp_path):
    from newclid.discovery_experimental.compression import premise_reduction

    short_rule = Rule(
        "short_10",
        tuple(f"coll p0 p1 p{2 + i}" for i in range(10)),
        ("coll p0 p2 p3",),
        (),
    )
    long_rule = Rule(
        "long_20",
        tuple(f"coll p0 p1 p{2 + i}" for i in range(20)),
        ("coll p0 p2 p3",),
        (),
    )
    bank = {"short_10": short_rule, "long_20": long_rule}
    coords = {
        name: [("p0", 0.0, 0.0), ("p1", 1.0, 0.0)]
        + [(f"p{2 + i}", float(2 + i), 0.0) for i in range(len(rule.premises))]
        for name, rule in bank.items()
    }
    out = tmp_path / "reprove"
    premise_reduction.run_premise_reduction(
        bank,
        None,
        out,
        "reprove-length",
        1,
        10,
        None,
        training_coordinates=coords,
        attempt_seconds=0.05,
        max_target_premises=16,
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["targets"] == 1


def test_check_derivation_verifies_exact_transfer_and_trivial_for_nonlinear_predicates():
    cyclic_src = "cyclic p0 p1 p2 p3"
    eq1 = "eqpoint p3 p4"
    eq2 = "eqpoint p4 p5"
    target = Rule(
        "cyc_transfer",
        (cyclic_src, eq1, eq2),
        ("cyclic p0 p1 p2 p5",),
        (),
    )
    steps = [(["cyclic", "p0", "p1", "p2", "p5"], [], "Transfer")]
    cert = check_derivation(target, {}, steps, allow_linear_ar=True)
    assert cert is not None
    assert cert.sources == ()
    assert len(cert.steps) == 1
    assert cert.steps[0][2] == "Transfer"
    assert check_derivation(target, {}, cert.steps, allow_linear_ar=True) == cert

    triv_target = Rule(
        "triv_multi",
        ("ncoll p0 p1 p2",),
        (
            "eqpoint p0 p0",
            "cong p0 p1 p1 p0",
            "coll p0 p0 p1",
            "simtri p0 p1 p2 p0 p1 p2",
        ),
        (),
    )
    triv_steps = [(head.split(), [], "Trivial") for head in triv_target.conclusions]
    triv_cert = check_derivation(triv_target, {}, triv_steps, allow_linear_ar=True)
    assert triv_cert is not None
    assert len(triv_cert.steps) == 4
    assert all(step[2] == "Trivial" for step in triv_cert.steps)
    assert (
        check_derivation(triv_target, {}, triv_cert.steps, allow_linear_ar=True)
        == triv_cert
    )


def test_run_native_leave_one_two_pass_removes_before_wider_pass(tmp_path):
    from newclid.discovery_experimental.compression.native_reduction import (
        run_native_leave_one,
    )

    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 2.0, 0.0),
        ("p3", 1.0, 1.0),
        ("p4", 1.0, -1.0),
        ("p5", 2.0, 2.0),
    ]
    short_src = Rule(
        "short_src",
        ("midp p1 p0 p2", "cong p1 p3 p1 p4", "coll p1 p3 p4"),
        ("cong p0 p3 p0 p4",),
        ("diff p0 p3", "diff p0 p4"),
    )
    covered_short = short_src._replace(
        name="covered_short",
        premises=(*short_src.premises, "coll p0 p3 p5"),
    )
    bank = {"short_src": short_src, "covered_short": covered_short}
    coords = {"short_src": pts, "covered_short": pts}
    out = tmp_path / "native_twopass"
    run_native_leave_one(
        bank,
        coords,
        out,
        workers=1,
        max_levels=2,
        pass_configs=(
            {
                "attempt_seconds": 0.2,
                "source_max_premises": 4,
                "source_rule_limit": 100,
                "slice_uncertified": False,
            },
            {
                "attempt_seconds": 0.2,
                "source_max_premises": 8,
                "source_rule_limit": 200,
                "slice_uncertified": True,
            },
        ),
    )
    assert "covered_short" not in bank
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["passes"]) == 2
    assert summary["passes"][0]["checked"] == 2
    assert summary["passes"][0]["counts"]["removed"] == 1
    assert summary["passes"][1]["checked"] == 1
    assert summary["counts"]["removed"] == 1


def test_reprove_length_adaptive_long_rule_bisects_after_first_timeout(monkeypatch):
    from newclid.discovery_experimental.compression import premise_reduction as pr

    premises = tuple(f"coll p0 p1 p{2 + i}" for i in range(18))
    rule = Rule("long_18", premises, ("coll p0 p1 p2",), ())
    monkeypatch.setattr(pr, "essential_premises", lambda r, p: {"coll p0 p1 p2"})
    monkeypatch.setattr(pr, "has_counterexample", lambda *a, **kw: False)
    seen = []

    def fake_status(orig, prop, p, **_kw):
        dropped = tuple(x for x in orig.premises if x not in prop.premises)
        seen.append(dropped)
        if len(dropped) == 17:
            return None, True
        if len(dropped) == 8 and "coll p0 p1 p3" in dropped:
            return prop, False
        return None, False

    monkeypatch.setattr(pr, "certify_algebraic_shortening_status", fake_status)
    monkeypatch.setattr(pr, "_verify_runtime_steps", lambda steps, points: steps)
    steps, _ = pr._reprove_length(
        rule, [("p0", 0.0, 0.0)], 12, 12, adaptive_budget=True
    )
    assert steps
    assert len(seen) > 1
    assert len(steps[-1].premises) == 10


def test_angle_defined_by_slope_classes_and_trim_native_angle_guards():
    from newclid.discovery_experimental.compression.guards import (
        angle_defined_by_slope_classes,
        trim_native_angle_guards,
    )

    premises = (
        "eqangle p1 p2 p2 p4 p2 p4 p1 p4",
        "para p0 p1 p1 p4",
    )
    args = ("p0", "p1", "p2", "p4", "p2", "p4", "p1", "p2")
    assert angle_defined_by_slope_classes(premises, (), args) is True

    # With diff p0 p1 in domain, angle_defined is redundant and trimmed.
    rule_with_domain = Rule(
        "r_with_domain",
        premises,
        ("eqangle p0 p1 p2 p4 p2 p4 p1 p2",),
        ("diff p0 p1", "angle_defined p0 p1 p2 p4 p2 p4 p1 p2"),
    )
    trimmed = trim_native_angle_guards(rule_with_domain)
    assert "angle_defined p0 p1 p2 p4 p2 p4 p1 p2" not in trimmed.guards
    assert "diff p0 p1" in trimmed.guards

    # Without diff p0 p1 (para alone doesn't guarantee diff p0 p1 in all paths? Wait:
    # distinct_pairs(para p0 p1 p1 p4) actually includes (p0, p1), so test a fresh pair!)
    rule_missing_domain = Rule(
        "r_missing_domain",
        ("eqangle p1 p2 p2 p4 p2 p4 p1 p4", "coll p0 p1 p4"),
        ("eqangle p0 p1 p2 p4 p2 p4 p1 p2",),
        ("angle_defined p0 p1 p2 p4 p2 p4 p1 p2",),
    )
    # coll p0 p1 p4 puts all 3 pairs in distinct_pairs; use para with eqangle where
    # one segment has no domain if removed, or check a non-premise segment:
    assert (
        "angle_defined p0 p1 p2 p4 p2 p4 p1 p2"
        not in trim_native_angle_guards(rule_missing_domain).guards
    )

    # Verify a segment NOT in domain prevents dropping angle_defined:
    rule_only_in_guard = Rule(
        "r_only_guard",
        ("eqangle p1 p2 p2 p4 p2 p4 p1 p4",),
        ("cong p1 p2 p2 p4",),
        ("angle_defined p0 p5 p2 p4 p2 p4 p1 p2",),
    )
    assert (
        "angle_defined p0 p5 p2 p4 p2 p4 p1 p2"
        in trim_native_angle_guards(rule_only_in_guard).guards
    )


def test_check_linear_conclusion_and_derivation_use_slope_classes():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )
    from newclid.discovery_experimental.compression.certificate import check_derivation

    premises = (
        "eqangle p1 p2 p2 p4 p2 p4 p1 p4",
        "para p0 p1 p1 p4",
    )
    goal = "eqangle p0 p1 p2 p4 p2 p4 p1 p2"
    assert check_linear_conclusion(Rule("t1", premises, (goal,), ())) is True

    target = Rule("t2", premises, (goal,), ())
    cert = check_derivation(
        target,
        {},
        [(goal.split(), [], "Trivial")],
        allow_linear_ar=True,
    )
    assert cert is not None
    assert cert.steps[0][2] == "AR Simplified"


def test_pack_premises_collapses_self_perp_and_perp_cong_propagation():
    from newclid.discovery_experimental.compression.premises import pack_premises

    # Self-perp: eqangle p0 p1 p2 p3 p2 p3 p0 p1 -> perp p0 p1 p2 p3
    self_perp = Rule(
        "self_perp",
        ("eqangle p0 p1 p2 p3 p2 p3 p0 p1",),
        ("perp p0 p1 p2 p3",),
        (),
    )
    assert pack_premises(self_perp).premises == ("perp p0 p1 p2 p3",)

    # Perp propagation: perp p0 p1 p2 p3 + eqangle p0 p1 p2 p3 p4 p5 p6 p7 -> perp p4 p5 p6 p7
    perp_prop = Rule(
        "perp_prop",
        ("perp p0 p1 p2 p3", "eqangle p0 p1 p2 p3 p4 p5 p6 p7"),
        ("perp p4 p5 p6 p7",),
        (),
    )
    assert pack_premises(perp_prop).premises == (
        "perp p0 p1 p2 p3",
        "perp p4 p5 p6 p7",
    )

    # Cong propagation: both k1==k2 and k1==k3
    cong_prop = Rule(
        "cong_prop",
        (
            "cong p0 p1 p2 p3",
            "eqratio p0 p1 p2 p3 p4 p5 p6 p7",
            "eqratio p0 p1 p4 p5 p2 p3 p6 p7",
        ),
        ("cong p4 p5 p6 p7",),
        (),
    )
    assert pack_premises(cong_prop).premises == (
        "cong p0 p1 p2 p3",
        "cong p4 p5 p6 p7",
    )


def test_prune_redundant_conclusions_eqpoint_and_ar():
    from newclid.discovery_experimental.compression.algebra import (
        prune_redundant_conclusions,
    )

    # 1) eqpoint transfer makes coll p1 p3 p7 redundant -> pure eqpoint-only rule
    eqpt_rule = Rule(
        "eqpt_mixed",
        ("coll p1 p3 p2",),
        ("coll p1 p3 p7", "eqpoint p2 p7"),
        (),
    )
    assert prune_redundant_conclusions(eqpt_rule).conclusions == ("eqpoint p2 p7",)

    # 2) AR-redundant eqangle dropped while keeping non-redundant perp
    ar_rule = Rule(
        "ar_multi",
        ("perp p0 p1 p2 p3", "para p2 p3 p4 p5"),
        ("eqangle p0 p1 p2 p3 p4 p5 p0 p1", "perp p0 p1 p4 p5"),
        ("diff p4 p5",),
    )
    pruned = prune_redundant_conclusions(ar_rule)
    assert pruned.conclusions == ("perp p0 p1 p4 p5",)


def test_trim_native_ncoll_guards_and_guard_transfer_merge(tmp_path):
    from newclid.discovery_experimental.compression.body_merging import (
        merge_shared_guards,
    )
    from newclid.discovery_experimental.compression.guards import (
        trim_native_ncoll_guards,
    )

    # cyclic, circle (pts[1:]), simtri/contri trim ncoll; sameclock does NOT
    r_cyclic = Rule(
        "cyc",
        ("cyclic p0 p1 p2 p3",),
        ("eqangle p0 p1 p1 p2 p0 p3 p3 p2",),
        ("ncoll p0 p2 p3", "diff p0 p1"),
    )
    assert trim_native_ncoll_guards(r_cyclic).guards == ("diff p0 p1",)

    r_circle = Rule(
        "cir",
        ("circle p0 p1 p2 p3",),
        ("cong p0 p1 p0 p2",),
        ("ncoll p1 p2 p3", "ncoll p0 p1 p2"),
    )
    assert trim_native_ncoll_guards(r_circle).guards == ("ncoll p0 p1 p2",)

    r_sim = Rule(
        "sim",
        ("simtri p0 p1 p2 p3 p4 p5",),
        ("cong p0 p1 p0 p2",),
        ("ncoll p0 p1 p2", "ncoll p3 p4 p5"),
    )
    assert trim_native_ncoll_guards(r_sim).guards == ()

    r_sameclock = Rule(
        "sc",
        ("para p0 p1 p2 p3",),
        ("cong p0 p1 p2 p3",),
        ("ncoll p0 p1 p2", "sameclock p0 p1 p2 p2 p3 p4"),
    )
    assert trim_native_ncoll_guards(r_sameclock).guards == r_sameclock.guards

    # Guard-transfer merge: donor's non-sameclock guard certifies sibling rule
    coords = [("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 0.0, 1.0)]
    r1 = Rule(
        "r1",
        ("cong p0 p1 p0 p2",),
        ("cong p0 p2 p0 p1",),
        ("diff p1 p2",),
    )
    r2 = Rule(
        "r2",
        ("cong p0 p1 p0 p2",),
        ("eqratio p0 p1 p1 p2 p0 p2 p1 p2",),
        ("sameclock p0 p1 p2 p0 p1 p2",),
    )
    bank = {"r1": r1, "r2": r2}
    merge_shared_guards(
        bank,
        {"r1": coords, "r2": coords},
        tmp_path / "transfer_merge",
        workers=1,
        runtime_domains=False,
        transfer_guards=True,
    )
    assert len(bank) == 1
    merged = next(iter(bank.values()))
    assert merged.guards == ("diff p1 p2",)
    assert len(merged.conclusions) == 2


def test_check_derivation_all_known_ar_fallback_and_ncoll_witnesses():
    from newclid.discovery_experimental.compression.certificate import (
        _noncollinearity_witness,
        check_derivation,
    )

    assert (
        _noncollinearity_witness("ncoll B C D", ["cyclic A B C D"]) == "cyclic A B C D"
    )
    assert (
        _noncollinearity_witness("ncoll A B C", ["circle O A B C"]) == "circle O A B C"
    )
    assert (
        _noncollinearity_witness("ncoll D E F", ["simtri A B C D E F"])
        == "simtri A B C D E F"
    )

    # Algebraic step whose recorded dependencies omit a known fact needed by AR
    # (e.g. para a b c d from perp a b e f, perp c d e f) should succeed via all_known.
    target = Rule(
        "t",
        ("perp a b e f", "perp c d e f"),
        ("para a b c d",),
        (),
    )
    certificate = [
        (["para", "a", "b", "c", "d"], [["perp", "a", "b", "e", "f"]], "AR with Slope"),
    ]
    assert check_derivation(target, {}, certificate, allow_linear_ar=True) is not None

    # Numerical ncoll step whose recorded dependency is insufficient should succeed
    # via all_known cyclic witness.
    ncoll_target = Rule(
        "t_ncoll",
        ("cyclic a b c d", "cong a b c d"),
        ("ncoll b c d",),
        (),
    )
    ncoll_derivation = [
        (["ncoll", "b", "c", "d"], [["cong", "a", "b", "c", "d"]], "Numerical Check"),
    ]
    assert (
        check_derivation(ncoll_target, {}, ncoll_derivation, allow_linear_ar=True)
        is not None
    )


def test_simtri_contri_algebraic_basis_and_native_distinct_pairs():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )
    from newclid.discovery_experimental.compression.guards import distinct_pairs

    pairs_rule = Rule(
        "pairs",
        ("midp a b c", "cyclic d e f g", "circle o h i j", "simtri p0 p1 p2 p3 p4 p5"),
        ("cong a b a c",),
        (),
    )
    dp = distinct_pairs(pairs_rule)
    assert ("a", "b") in dp and ("b", "c") in dp
    assert ("d", "g") in dp and ("e", "f") in dp
    assert ("h", "j") in dp and ("i", "o") in dp

    # Direct simtri implies eqangle without explicit angle_defined guards.
    assert check_linear_conclusion(
        Rule(
            "sim_ea",
            ("simtri a b c p q r",),
            ("eqangle a b a c p q p r",),
            ("ncoll a b c", "ncoll p q r"),
        )
    )
    # Reflected simtrir reverses orientation of corresponding angles.
    assert check_linear_conclusion(
        Rule(
            "simr_ea",
            ("simtrir a b c p q r",),
            ("eqangle a b a c p r p q",),
            ("ncoll a b c", "ncoll p q r"),
        )
    )
    # contri/contrir also implies cong.
    assert check_linear_conclusion(
        Rule(
            "con_cong",
            ("contrir a b c p q r",),
            ("cong b c q r",),
            ("ncoll a b c", "ncoll p q r"),
        )
    )
    # Opposite-chord cyclic eqangle without angle_defined must NOT be accepted.
    assert not check_linear_conclusion(
        Rule(
            "cyc_opp",
            ("cyclic a b c d", "para a b c d"),
            ("eqangle a b c d c d a b",),
            (),
        )
    )


def test_line_closure_ncoll_entailment_trim_and_certificate():
    from newclid.discovery_experimental.compression.certificate import check_derivation
    from newclid.discovery_experimental.compression.guards import (
        trim_native_ncoll_guards,
    )
    from newclid.discovery_experimental.compression.matching import entailed_guards

    # 1. Line-closure ncoll trimming: coll p0 p1 p2, coll p0 p1 p3, perp p0 p1 p0 p4, diff p2 p3
    # entails ncoll p2 p3 p4, so trim_native_ncoll_guards drops it; without diff p2 p3 it must keep it.
    rule = Rule(
        "r_line",
        ("coll p0 p1 p2", "coll p0 p1 p3", "perp p0 p1 p0 p4"),
        ("cong p2 p4 p3 p4",),
        ("diff p2 p3", "ncoll p2 p3 p4"),
    )
    trimmed = trim_native_ncoll_guards(rule)
    assert trimmed.guards == ("diff p2 p3",)

    no_diff = rule._replace(guards=("ncoll p2 p3 p4",))
    assert trim_native_ncoll_guards(no_diff).guards == ("ncoll p2 p3 p4",)

    # 2. Guard-to-guard redundancy along a collinear line drops one of two redundant ncoll guards.
    two_ncoll = Rule(
        "r_two",
        ("coll p0 p1 p2", "coll p0 p1 p3"),
        ("cong p0 p4 p1 p4",),
        ("diff p0 p1", "diff p2 p3", "ncoll p0 p1 p4", "ncoll p2 p3 p4"),
    )
    trimmed_two = trim_native_ncoll_guards(two_ncoll)
    assert sum(1 for g in trimmed_two.guards if g.startswith("ncoll ")) == 1

    # 3. entailed_guards includes line-closed ncoll triples.
    ent = entailed_guards(rule._replace(guards=("diff p2 p3",)))
    assert "ncoll p2 p3 p4" in ent

    # 4. check_derivation certifies Numerical Check ncoll via line-closure witness.
    deriv = [
        (
            ["ncoll", "p2", "p3", "p4"],
            [["coll", "p0", "p1", "p2"]],
            "Numerical Check",
        ),
    ]
    assert (
        check_derivation(
            rule._replace(conclusions=("ncoll p2 p3 p4",), guards=("diff p2 p3",)),
            {},
            deriv,
            allow_linear_ar=True,
        )
        is not None
    )


def test_trim_native_slope_guards_and_line_closed_angle_defined():
    from newclid.discovery_experimental.compression.guards import (
        angle_defined_by_slope_classes,
        trim_native_angle_guards,
        trim_native_slope_guards,
    )

    # 1. nperp implied by same slope class (para) is dropped when diff holds; kept when diff is missing.
    r_same = Rule(
        "r_same",
        ("para p0 p1 p2 p3",),
        ("cong p0 p1 p2 p3",),
        ("nperp p0 p1 p2 p3",),
    )
    assert trim_native_slope_guards(r_same).guards == ()

    # 2. nperp implied by perp(L1, L3) + ncoll(L2, L3) is dropped.
    r_perp = Rule(
        "r_perp",
        ("perp p0 p1 p2 p3", "ncoll p2 p3 p4"),
        ("cong p0 p1 p2 p4",),
        ("diff p0 p1", "diff p2 p4", "nperp p0 p1 p2 p4"),
    )
    assert trim_native_slope_guards(r_perp).guards == ("diff p0 p1", "diff p2 p4")

    # 3. npara implied by ncoll is dropped when diff holds, kept when diff is missing.
    r_npara = Rule(
        "r_npara",
        ("ncoll p0 p1 p2",),
        ("cong p0 p1 p0 p2",),
        ("diff p0 p1", "diff p0 p2", "npara p0 p1 p0 p2"),
    )
    assert trim_native_slope_guards(r_npara).guards == ("diff p0 p1", "diff p0 p2")
    r_npara_nodiff = Rule(
        "r_npara_nodiff",
        ("ncoll p0 p1 p2",),
        ("cong p0 p1 p0 p2",),
        ("npara p0 p1 p0 p2",),
    )
    assert trim_native_slope_guards(r_npara_nodiff).guards == ()
    r_npara_unproved = Rule(
        "r_npara_unproved",
        ("ncoll p0 p1 p2", "cong p0 p3 p4 p5"),
        ("cong p0 p1 p0 p3",),
        ("npara p0 p1 p0 p3",),
    )
    assert trim_native_slope_guards(r_npara_unproved).guards == ("npara p0 p1 p0 p3",)

    # 4. angle_defined_by_slope_classes and trim_native_angle_guards recognize line-closed ncoll.
    r_ang = Rule(
        "r_ang",
        ("coll p0 p1 p2", "coll p0 p1 p3", "perp p0 p1 p0 p4"),
        ("eqangle p2 p3 p2 p4 p0 p1 p0 p4",),
        ("diff p2 p3", "diff p2 p4", "angle_defined p2 p3 p2 p4 p0 p1 p0 p4"),
    )
    assert angle_defined_by_slope_classes(
        r_ang.premises,
        ("diff p2 p3", "diff p2 p4"),
        ("p2", "p3", "p2", "p4", "p0", "p1", "p0", "p4"),
    )
    assert trim_native_angle_guards(r_ang).guards == ("diff p2 p3", "diff p2 p4")


def test_trim_native_guards_acyclic_and_distance_chains():
    from newclid.discovery_experimental.compression.guards import trim_native_guards

    # 1. Acyclic ordering: diff p1 p2 is used to drop ncoll p1 p2 p3 via coll p0 p1 p2 + ncoll p0 p1 p3,
    #    and diff p1 p2 is NOT in entailed_distance_pairs of the surviving guards, so it must be kept.
    r_acyclic = Rule(
        "r_acyclic",
        ("coll p0 p1 p2", "ncoll p0 p1 p3"),
        ("perp p1 p2 p1 p3",),
        ("diff p1 p2", "ncoll p1 p2 p3"),
    )
    assert trim_native_guards(r_acyclic).guards == ("diff p1 p2",)

    # 2. Distance-chain trimming: diff p0 p3 is bounded by cong chain + surviving ncoll p0 p2 p3,
    #    whereas diff p0 p4 has no cong/eqratio/midp chain and must be kept.
    r_chain = Rule(
        "r_chain",
        ("cong p0 p1 p1 p2", "cong p2 p3 p4 p5"),
        ("coll p0 p1 p2",),
        ("ncoll p0 p2 p3", "diff p0 p3", "diff p0 p4"),
    )
    assert trim_native_guards(r_chain).guards == ("ncoll p0 p2 p3", "diff p0 p4")
    assert trim_native_guards(r_chain, distance_chains=False).guards == (
        "ncoll p0 p2 p3",
        "diff p0 p3",
        "diff p0 p4",
    )


def test_with_entailed_distance_guards_for_algebraic_saturation():
    from newclid.discovery_experimental.compression.certificate import (
        certify_algebraic_rule_status,
    )
    from newclid.discovery_experimental.compression.guards import (
        trim_native_guards,
        with_entailed_distance_guards,
    )

    rule = Rule(
        "r_sat",
        ("cong p0 p1 p1 p2", "cong p2 p3 p4 p5"),
        ("coll p0 p1 p2",),
        ("ncoll p0 p2 p3", "diff p0 p4"),
    )
    saturated = with_entailed_distance_guards(rule)
    assert "diff p0 p3" in saturated.guards
    assert "diff p0 p1" in saturated.guards
    # diff p0 p4 is not entailed and was already present (not duplicated).
    assert saturated.guards.count("diff p0 p4") == 1
    assert trim_native_guards(saturated) == rule

    # certify_algebraic_rule_status succeeds on a rule whose entailed diff guard was trimmed.
    cert_rule = Rule(
        "r_cert",
        ("cong p0 p1 p0 p2", "midp p3 p1 p2"),
        ("perp p0 p3 p1 p2",),
        ("ncoll p0 p1 p2",),
    )
    trimmed = trim_native_guards(cert_rule)
    assert trimmed.guards == ("ncoll p0 p1 p2",)
    points = (("p0", 0.0, 2.0), ("p1", -1.0, 0.0), ("p2", 1.0, 0.0), ("p3", 0.0, 0.0))
    assert (
        certify_algebraic_rule_status(trimmed, points, skip_runtime_check=True)
        == "certified"
    )


def test_entailed_ncoll_equilateral_and_eqangle_propagation():
    from newclid.discovery_experimental.compression.guards import (
        entailed_ncoll_and_npara,
        trim_native_guards,
    )

    # 1. Transitive cong equilateral triangle entails ncoll and drops ncoll guard.
    r_eq = Rule(
        "r_eq",
        ("cong p0 p1 p3 p4", "cong p0 p2 p3 p4", "cong p1 p2 p3 p4"),
        ("eqangle p0 p1 p0 p2 p1 p2 p0 p1",),
        ("ncoll p0 p1 p2",),
    )
    assert trim_native_guards(r_eq).guards == ()

    # 2. eqangle non-parallel propagation: perp(p0 p1, p0 p2) + eqangle(p0 p1, p0 p2, p3 p4, p3 p5)
    #    entails ncoll(p3, p4, p5) and npara(p3 p4, p3 p5).
    r_eqang = Rule(
        "r_eqang",
        ("perp p0 p1 p0 p2", "eqangle p0 p1 p0 p2 p3 p4 p3 p5"),
        ("perp p3 p4 p3 p5",),
        ("ncoll p3 p4 p5", "npara p3 p4 p3 p5"),
    )
    assert trim_native_guards(r_eqang).guards == ()

    # 3. eqangle bisector propagation: ncoll(p1, p2, p3) + eqangle(p0 p3, p1 p3, p2 p3, p0 p3)
    #    entails ncoll(p0, p1, p3) and ncoll(p0, p2, p3).
    r_bisect = Rule(
        "r_bisect",
        ("ncoll p1 p2 p3", "eqangle p0 p3 p1 p3 p2 p3 p0 p3"),
        ("eqangle p0 p3 p1 p3 p2 p3 p0 p3",),
        ("ncoll p0 p1 p3", "ncoll p0 p2 p3"),
    )
    assert trim_native_guards(r_bisect).guards == ()

    # 4. Isosceles triangle alone does NOT entail ncoll.
    ncoll_iso, _ = entailed_ncoll_and_npara(("cong p0 p1 p0 p2",), ())
    assert frozenset(("p0", "p1", "p2")) not in ncoll_iso


def test_prune_redundant_conclusions_eqpoint_line_closure_and_linear():
    from newclid.discovery_experimental.compression.algebra import (
        prune_redundant_conclusions,
    )

    # 1. coll p1 p3 p7 becomes coll p1 p3 p2 under eqpoint p2 p7, which follows from
    #    coll p0 p1 p2 + coll p0 p1 p3 by collinear line closure.
    r_coll = Rule(
        "r_coll",
        ("coll p0 p1 p2", "coll p0 p1 p3"),
        ("coll p1 p3 p7", "eqpoint p2 p7"),
        ("diff p0 p1",),
    )
    assert prune_redundant_conclusions(r_coll).conclusions == ("eqpoint p2 p7",)

    # 2. Linear conclusion implied under eqpoint substitution is dropped; non-implied is kept.
    r_lin = Rule(
        "r_lin",
        ("perp p0 p1 p2 p3", "perp p2 p3 p4 p5"),
        ("para p0 p6 p4 p5", "cong p0 p1 p4 p5", "eqpoint p1 p6"),
        ("diff p0 p1", "diff p2 p3", "diff p4 p5"),
    )
    assert prune_redundant_conclusions(r_lin).conclusions == (
        "cong p0 p1 p4 p5",
        "eqpoint p1 p6",
    )


def test_entails_guards_slope_equilateral_and_eqangle():
    from newclid.discovery_experimental.compression.antecedent_coverage import (
        entails_guards,
    )

    # 1. Equilateral triangle implies npara on its sides.
    src_eq = Rule(
        "src_eq", ("cong p0 p1 p0 p2", "cong p0 p1 p1 p2"), ("coll p0 p1 p2",), ()
    )
    tgt_npara = src_eq._replace(name="tgt_npara", guards=("npara p0 p1 p0 p2",))
    assert entails_guards(src_eq, tgt_npara)

    # 2. perp + ncoll + diff implies nperp via perpendicular duality.
    src_perp = Rule(
        "src_perp",
        ("perp p0 p1 p2 p3", "ncoll p2 p3 p4"),
        ("cong p0 p1 p2 p4",),
        ("diff p2 p4",),
    )
    tgt_nperp = src_perp._replace(
        name="tgt_nperp", guards=("diff p2 p4", "nperp p0 p1 p2 p4")
    )
    assert entails_guards(src_perp, tgt_nperp)

    # 3. Non-equilateral isosceles triangle does NOT entail npara.
    src_iso = Rule("src_iso", ("cong p0 p1 p0 p2",), ("coll p0 p1 p2",), ())
    tgt_iso = src_iso._replace(name="tgt_iso", guards=("npara p0 p1 p0 p2",))
    assert not entails_guards(src_iso, tgt_iso)


def test_cross_body_retains_representative_guards_entailed_by_source(tmp_path):
    from newclid.discovery_experimental.compression.body_merging import merge_cross_body

    # Representative has ncoll p0 p1 p2; source has the same rowspace (para p0 p1 p0 p3,
    # para p0 p1 p1 p3 vs coll p0 p1 p3) and equilateral cong premises entailing ncoll p0 p1 p2.
    rep = Rule(
        "rep",
        ("cong p0 p1 p0 p2", "cong p0 p1 p1 p2", "coll p0 p1 p3"),
        ("eqangle p0 p1 p0 p2 p1 p2 p0 p1",),
        ("diff p0 p3", "diff p1 p3", "ncoll p0 p1 p2"),
    )
    src = Rule(
        "src",
        (
            "cong p0 p1 p0 p2",
            "cong p0 p1 p1 p2",
            "para p0 p1 p0 p3",
            "para p0 p1 p1 p3",
        ),
        ("coll p0 p1 p3",),
        ("diff p0 p3", "diff p1 p3"),
    )
    pts = (
        ("p0", 0.0, 3.0**0.5),
        ("p1", -1.0, 0.0),
        ("p2", 1.0, 0.0),
        ("p3", -0.5, 3.0**0.5 / 2.0),
    )
    bank = {"rep": rep, "src": src}
    coords = {"rep": pts, "src": pts}
    merge_cross_body(bank, coords, tmp_path / "cb", workers=1)
    assert list(bank) == ["rep"]
    assert set(bank["rep"].conclusions) == {
        "eqangle p0 p1 p0 p2 p1 p2 p0 p1",
        "coll p0 p1 p3",
    }
    assert set(bank["rep"].guards) == {"diff p0 p3", "diff p1 p3", "ncoll p0 p1 p2"}


def test_parallel_classes_perp_transitivity_and_linear_conclusion():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )
    from newclid.discovery_experimental.compression.guards import (
        trim_native_angle_guards,
    )

    rule = Rule(
        "perp_trans_eqangle",
        (
            "perp p4 p5 p5 p7",
            "perp p0 p5 p4 p5",
            "eqangle p0 p2 p1 p5 p2 p7 p0 p5",
        ),
        ("eqangle p0 p2 p1 p5 p2 p7 p5 p7",),
        ("angle_defined p0 p2 p1 p5 p2 p7 p5 p7",),
    )
    assert trim_native_angle_guards(rule).guards == ()
    assert check_linear_conclusion(rule._replace(guards=()))


def test_check_derivation_entailed_guards_and_deferred_slope_angle():
    from newclid.discovery_experimental.compression.certificate import check_derivation

    # 1. Equilateral cong entails diff p0 p1, npara p0 p1 p0 p2, and angle_defined.
    src_npara = Rule(
        "src_npara",
        ("cong p0 p1 p0 p2", "cong p0 p1 p1 p2"),
        ("coll p0 p1 p2",),
        ("npara p0 p1 p0 p2",),
    )
    tgt_npara = Rule(
        "tgt_npara",
        ("cong p0 p1 p0 p2", "cong p0 p1 p1 p2"),
        ("coll p0 p1 p2",),
        (),
    )
    steps_npara = [
        (
            ["coll", "p0", "p1", "p2"],
            [["cong", "p0", "p1", "p0", "p2"], ["cong", "p0", "p1", "p1", "p2"]],
            "src_npara",
        )
    ]
    assert (
        check_derivation(tgt_npara, {"src_npara": src_npara}, steps_npara) is not None
    )

    # 2. Same source step with nperp entailed via perp + ncoll + diff.
    src_nperp = Rule(
        "src_nperp",
        ("perp p0 p1 p2 p3", "ncoll p2 p3 p4"),
        ("cong p0 p1 p2 p4",),
        ("diff p2 p4", "nperp p0 p1 p2 p4"),
    )
    tgt_nperp = Rule(
        "tgt_nperp",
        ("perp p0 p1 p2 p3", "ncoll p2 p3 p4"),
        ("cong p0 p1 p2 p4",),
        ("diff p2 p4",),
    )
    steps_nperp = [
        (
            ["cong", "p0", "p1", "p2", "p4"],
            [["perp", "p0", "p1", "p2", "p3"], ["ncoll", "p2", "p3", "p4"]],
            "src_nperp",
        )
    ]
    assert (
        check_derivation(tgt_nperp, {"src_nperp": src_nperp}, steps_nperp) is not None
    )

    # 3. Non-equilateral isosceles does NOT entail npara.
    tgt_iso = Rule("tgt_iso", ("cong p0 p1 p0 p2",), ("coll p0 p1 p2",), ())
    src_iso = Rule(
        "src_iso",
        ("cong p0 p1 p0 p2",),
        ("coll p0 p1 p2",),
        ("npara p0 p1 p0 p2",),
    )
    steps_iso = [
        (["coll", "p0", "p1", "p2"], [["cong", "p0", "p1", "p0", "p2"]], "src_iso")
    ]
    assert check_derivation(tgt_iso, {"src_iso": src_iso}, steps_iso) is None


def test_check_linear_conclusion_mod_half_pi_disambiguation_and_distance_chain_domain():
    from newclid.discovery_experimental.compression.algebra import (
        check_linear_conclusion,
    )

    # 1. 2*theta(p3p7) == 2*theta(p4p7) mod pi: requires npara (or ncoll p3 p4 p7) to conclude perp.
    perp_base = Rule(
        "mod_half_pi_perp",
        (
            "para p0 p1 p0 p4",
            "para p0 p1 p0 p3",
            "eqangle p0 p4 p4 p7 p4 p7 p2 p7",
            "eqangle p0 p3 p3 p7 p3 p7 p2 p7",
        ),
        ("perp p3 p7 p4 p7",),
        ("diff p3 p7", "diff p4 p7"),
    )
    assert not check_linear_conclusion(perp_base)
    assert check_linear_conclusion(
        perp_base._replace(guards=("diff p3 p7", "diff p4 p7", "ncoll p3 p4 p7"))
    )

    # 2. 2*theta(p0p3) == 2*theta(p3p6) mod pi: requires nperp to conclude para or coll.
    para_base = Rule(
        "mod_half_pi_para",
        (
            "eqangle p1 p3 p3 p6 p3 p6 p3 p5",
            "eqangle p0 p3 p1 p3 p3 p5 p0 p3",
        ),
        ("para p0 p3 p3 p6",),
        (),
    )
    assert not check_linear_conclusion(para_base)
    assert check_linear_conclusion(para_base._replace(guards=("nperp p0 p3 p3 p6",)))
    coll_base = para_base._replace(
        conclusions=("coll p0 p3 p6",),
        guards=("diff p0 p6", "nperp p0 p3 p3 p6"),
    )
    assert check_linear_conclusion(coll_base)

    # 3. Distance-chain diff entailment satisfies conclusion_domain.
    chain_rule = Rule(
        "dist_chain_domain",
        ("cong p0 p3 p1 p2", "para p0 p3 p1 p2"),
        ("para p0 p3 p1 p2",),
        ("diff p1 p2",),
    )
    assert check_linear_conclusion(chain_rule)


def test_native_sources_diff_only_guards_and_restricted_builtins():
    from newclid.discovery_experimental.compression.native_reduction import (
        _RESTRICTED_BUILTINS,
        _select_native_sources,
    )

    for builtin_id in ("r27", "r41", "r52"):
        assert builtin_id in _RESTRICTED_BUILTINS

    r_free = Rule("r_free", ("coll p0 p1 p2",), ("coll p0 p1 p2",), ())
    r_diff = Rule("r_diff", ("coll p0 p1 p2",), ("coll p0 p1 p2",), ("diff p0 p1",))
    r_ncoll = Rule(
        "r_ncoll", ("cong p0 p1 p0 p2",), ("cong p0 p1 p0 p2",), ("ncoll p0 p1 p2",)
    )
    r_npara = Rule(
        "r_npara",
        ("para p0 p1 p2 p3",),
        ("para p0 p1 p2 p3",),
        ("diff p0 p1", "npara p0 p1 p2 p3"),
    )
    r_ncyclic = Rule(
        "r_ncyclic",
        ("cyclic p0 p1 p2 p3",),
        ("cyclic p0 p1 p2 p3",),
        ("ncyclic p0 p1 p2 p3",),
    )

    snapshot = {r.name: r for r in (r_free, r_diff, r_ncoll, r_npara, r_ncyclic)}
    all_selected = _select_native_sources(
        snapshot,
        exclude_orientation_sources=True,
        source_max_premises=12,
        source_max_eqar_premises=None,
        source_rule_limit=None,
        diff_only_guards=False,
    )
    assert {r.name for r in all_selected} == {
        "r_free",
        "r_diff",
        "r_ncoll",
        "r_npara",
        "r_ncyclic",
    }

    diff_selected = _select_native_sources(
        snapshot,
        exclude_orientation_sources=True,
        source_max_premises=12,
        source_max_eqar_premises=None,
        source_rule_limit=None,
        diff_only_guards=True,
    )
    assert {r.name for r in diff_selected} == {"r_free", "r_diff"}


def test_select_reduction_targets_min_target_premises():
    from newclid.discovery_experimental.compression.premise_reduction import (
        _select_reduction_targets,
    )

    short = Rule("short", ("coll p0 p1 p2", "diff p0 p1"), ("coll p0 p1 p2",), ())
    long = Rule(
        "long",
        ("coll p0 p1 p2", "cong p0 p1 p0 p2", "cong p0 p2 p0 p3", "cong p0 p3 p0 p4"),
        ("cong p0 p1 p0 p4",),
        (),
    )
    bank = {"short": short, "long": long}
    _, targets = _select_reduction_targets(
        bank,
        "reprove-length",
        None,
        {},
        None,
        False,
        min_target_premises=4,
    )
    assert [r.name for r in targets] == ["long"]


def test_certificate_algebraic_guard_and_ar_fallbacks():
    from newclid.discovery_experimental.compression.certificate import (
        _algebraic_guard_entailed,
        check_derivation,
    )

    # 1. _algebraic_guard_entailed: equilateral triangle with diff p0 p1 entails ncoll p0 p1 p2
    equi = Rule(
        "equi",
        ("cong p0 p1 p0 p2", "cong p0 p1 p1 p2"),
        ("cong p0 p1 p0 p2",),
        ("diff p0 p1",),
    )
    pts = [
        ("p0", 0.0, 0.0),
        ("p1", 1.0, 0.0),
        ("p2", 0.5, 0.8660254037844386),
    ]
    assert _algebraic_guard_entailed(equi, "ncoll p0 p1 p2", pts, {}, [3], 0.5)
    # Non-entailed guard returns False
    assert not _algebraic_guard_entailed(
        Rule("col", ("coll p0 p1 p2",), ("coll p0 p1 p2",), ("diff p0 p1",)),
        "ncoll p0 p1 p2",
        pts,
        {},
        [3],
        0.5,
    )

    # 2. check_derivation with algebraic_seconds=0.3 certifies a valid AR Simplified step
    # and rejects an invalid one.
    isos = Rule(
        "isos",
        ("cong p0 p1 p0 p2", "midp p3 p1 p2"),
        ("perp p0 p3 p1 p2",),
        ("diff p0 p3", "diff p1 p2"),
    )
    isos_pts = [
        ("p0", 0.0, 1.0),
        ("p1", -1.0, 0.0),
        ("p2", 1.0, 0.0),
        ("p3", 0.0, 0.0),
    ]
    valid_trace = [
        (
            ["perp", "p0", "p3", "p1", "p2"],
            [["cong", "p0", "p1", "p0", "p2"], ["midp", "p3", "p1", "p2"]],
            "AR Simplified",
        )
    ]
    assert (
        check_derivation(
            isos,
            {},
            valid_trace,
            allow_linear_ar=True,
            coordinates=isos_pts,
            algebraic_seconds=0.3,
        )
        is not None
    )
    invalid_trace = [
        (
            ["perp", "p0", "p1", "p1", "p2"],
            [["cong", "p0", "p1", "p0", "p2"], ["midp", "p3", "p1", "p2"]],
            "AR Simplified",
        )
    ]
    assert (
        check_derivation(
            isos._replace(conclusions=("perp p0 p1 p1 p2",)),
            {},
            invalid_trace,
            allow_linear_ar=True,
            coordinates=isos_pts,
            algebraic_seconds=0.3,
        )
        is None
    )


def test_algebraic_fallbacks_skip_non_algebraic_orientation_premises():
    rule = Rule(
        "t_orient",
        (
            "cong p0 p1 p0 p2",
            "midp p3 p1 p2",
            "sameside p0 p1 p2 p0 p2 p1",
        ),
        ("perp p0 p3 p1 p2",),
        ("diff p0 p1",),
    )
    pts = [
        ("p0", 0.0, 1.0),
        ("p1", -1.0, 0.0),
        ("p2", 1.0, 0.0),
        ("p3", 0.0, 0.0),
    ]
    assert (
        check_derivation(
            rule,
            {},
            [
                (
                    ["perp", "p0", "p3", "p1", "p2"],
                    [["cong", "p0", "p1", "p0", "p2"], ["midp", "p3", "p1", "p2"]],
                    "AR Simplified",
                )
            ],
            allow_linear_ar=True,
            coordinates=pts,
            algebraic_seconds=0.3,
        )
        is not None
    )
    assert (
        check_derivation(
            rule._replace(conclusions=("ncoll p0 p1 p2",)),
            {},
            [(["ncoll", "p0", "p1", "p2"], [], "Numerical Check")],
            allow_linear_ar=True,
            coordinates=pts,
            algebraic_seconds=0.3,
        )
        is None
    )
    assert (
        check_derivation(
            Rule(
                "t_ncoll_entailed",
                ("perp p0 p1 p1 p2", "sameside p0 p1 p2 p0 p2 p1"),
                ("ncoll p0 p1 p2",),
                ("diff p0 p1", "diff p1 p2"),
            ),
            {},
            [(["ncoll", "p0", "p1", "p2"], [], "Numerical Check")],
            allow_linear_ar=True,
            coordinates=pts,
            algebraic_seconds=0.3,
        )
        is not None
    )


def test_algebraic_fallback_rejects_synthesized_known_and_empty_deps():
    # Thales' theorem is algebraically true (provable via Gröbner basis)
    # but NOT provable by linear AR alone.
    thales = Rule(
        "thales_no_synth",
        ("cong p0 p2 p1 p2", "cong p0 p2 p2 p3"),
        ("perp p0 p1 p1 p3",),
        ("diff p0 p1", "diff p1 p3"),
    )
    thales_pts = [
        ("p0", -1.0, 0.0),
        ("p1", 0.0, 1.0),
        ("p2", 0.0, 0.0),
        ("p3", 1.0, 0.0),
    ]
    # A trace step with a missing dependency triggers synthesized_from_known=True
    # and must NOT fall back to algebraic certification on target.premises.
    assert (
        check_derivation(
            thales,
            {},
            [
                (
                    ["perp", "p0", "p1", "p1", "p3"],
                    [["coll", "p0", "p2", "p3"]],
                    "AR Simplified",
                )
            ],
            allow_linear_ar=True,
            coordinates=thales_pts,
            algebraic_seconds=0.3,
        )
        is None
    )
    # A trace step with empty dependencies [] for a non-linear algebraically
    # true conclusion must also be rejected (no fallback to target.premises).
    assert (
        check_derivation(
            thales,
            {},
            [(["perp", "p0", "p1", "p1", "p3"], [], "AR Simplified")],
            allow_linear_ar=True,
            coordinates=thales_pts,
            algebraic_seconds=0.3,
        )
        is None
    )


def test_r53_in_restricted_builtins():
    from newclid.discovery_experimental.compression.native_reduction import (
        _RESTRICTED_BUILTINS,
    )

    assert "r53" in _RESTRICTED_BUILTINS


def test_local_guard_premises_entails_ncoll_amid_unrelated_premises():
    from newclid.discovery_experimental.compression.certificate import (
        _algebraic_guard_entailed,
        _local_guard_premises,
    )

    # An equilateral triangle p0,p1,p2 has ncoll p0 p1 p2, surrounded by 10 unrelated premises.
    unrelated = tuple(f"cong p{3 + i} p{4 + i} p{4 + i} p{5 + i}" for i in range(10))
    rule = Rule(
        "equi_with_noise",
        (*unrelated, "cong p0 p1 p1 p2", "cong p0 p1 p0 p2"),
        ("cong p0 p1 p1 p2",),
        ("diff p0 p1",),
    )
    local = _local_guard_premises(rule.premises, "ncoll p0 p1 p2", max_premises=8)
    assert "cong p0 p1 p1 p2" in local
    assert "cong p0 p1 p0 p2" in local
    assert len(local) <= 8

    pts = [("p0", 0.0, 0.0), ("p1", 1.0, 0.0), ("p2", 0.5, 0.8660254037844386)]
    pts.extend((f"p{3 + i}", float(i + 2), 1.0) for i in range(12))
    assert _algebraic_guard_entailed(rule, "ncoll p0 p1 p2", pts, {}, [3], 0.5)


def test_angle_defined_guard_falls_back_to_algebraic_diff():
    # Source rule requires angle_defined p0 p1 p1 p2 p1 p2 p0 p2.
    # Target has perp p0 p1 p1 p2 and diff p0 p1 (entailing diff p0 p2 and diff p1 p2
    # only if p1!=p2, so give diff p0 p1 and diff p1 p2; then diff p0 p2 is entailed).
    source = Rule(
        "src_angle_def",
        ("perp p0 p1 p1 p2",),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("angle_defined p0 p1 p1 p2 p1 p2 p0 p2",),
    )
    target = Rule(
        "tgt_angle_def",
        ("perp p0 p1 p1 p2", "cong p0 p1 p1 p2"),
        ("eqangle p0 p1 p1 p2 p1 p2 p0 p2",),
        ("diff p0 p1",),
    )
    pts = [("p0", 0.0, 1.0), ("p1", 0.0, 0.0), ("p2", 1.0, 0.0)]
    trace = [
        (
            ["eqangle", "p0", "p1", "p1", "p2", "p1", "p2", "p0", "p2"],
            [["perp", "p0", "p1", "p1", "p2"]],
            "src_angle_def",
        )
    ]
    assert (
        check_derivation(
            target,
            {"src_angle_def": source},
            trace,
            allow_linear_ar=True,
            coordinates=pts,
            algebraic_seconds=0.3,
        )
        is not None
    )
