import pytest
from newclid.api import DDAR


def config():
    settings = {f"r{i:02d}": False for i in range(1000)}
    settings.update(
        using_ar=False,
        targeted_ar=False,
        using_log=False,
        using_exp=False,
        verbose=False,
        allow_duplicate_points=False,
    )
    return settings


@pytest.mark.parametrize(
    "guard,expected",
    [
        ("diff a c", True),
        ("diff a a", False),
        ("diff a missing", False),
        ("diff a", False),
        ("diff a b c", False),
        ("angle_defined a b c d a b c d", True),
        ("angle_defined a b a b a b a b", False),
        ("angle_defined a b c d", False),
        ("neqangle a b a c a b b c", True),
        ("neqangle a b a c a b a c", False),
        ("ncyclic a b c d", True),
        ("ncyclic a b d", False),
        ("ncyclic a c b c", False),
        ("ncyclic a b c missing", False),
    ],
)
def test_native_guard_dispatch_is_fail_closed(guard, expected):
    points = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0), ("d", 0.0, 2.0)]
    premises = [("perp", list("abcd"))]
    goals = [("cong", list("abcd"))]
    baseline, _ = DDAR.run_ddar("base", points, premises, goals, 3, config())
    assert not baseline
    rule = "guard_test|perp a b c d|cong a b c d|" + guard
    solved, _ = DDAR.run_ddar_with_custom_theorems(
        "guarded", points, premises, goals, [rule], 3, config()
    )
    assert solved == expected


def test_ncyclic_numerical_checks_and_runtime_matcher():
    from itertools import permutations

    pts = [
        ("a", 0.0, 0.0),
        ("b", 1.0, 0.0),
        ("c", 0.0, 1.0),
        ("d", 1.0, 1.0),
        ("e", 2.0, 0.0),
        ("f", 3.0, 0.0),
        ("g", 2.0, 2.0),
    ]
    stmts = [
        ("ncyclic", ["a", "b", "c", "g"]),
        ("ncyclic", ["a", "b", "c", "d"]),
        ("ncyclic", ["a", "b", "e", "f"]),
        ("ncyclic", ["a", "b", "e", "c"]),
        ("ncyclic", ["a", "a", "b", "c"]),
        ("ncyclic", ["a", "b", "c"]),
        ("ncyclic", ["a", "b", "c", "missing"]),
    ]
    assert DDAR.check_numerical_statements(pts, stmts) == [
        True,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert all(
        DDAR.check_numerical_statements(
            pts,
            [("ncyclic", list(perm)) for perm in permutations(["a", "b", "c", "g"])],
        )
    )
    assert not any(
        DDAR.check_numerical_statements(
            pts,
            [("ncyclic", list(perm)) for perm in permutations(["a", "b", "c", "d"])],
        )
    )
    assert all(
        DDAR.check_numerical_statements(
            pts,
            [("ncyclic", list(perm)) for perm in permutations(["a", "b", "e", "c"])],
        )
    )

    rule = (
        "ncyc_bisector|cong p0 p1 p0 p2, eqangle p0 p3 p1 p3 p2 p3 p0 p3|"
        "cong p1 p3 p2 p3|"
        "diff p0 p1, diff p0 p2, diff p0 p3, diff p1 p3, diff p2 p3, ncyclic p0 p1 p2 p3"
    )
    # Use a non-cyclic point p3 on the perpendicular bisector of p1=(1,0), p2=(0,1):
    # p0=(0,0), p3=(2,2) -> p0,p1,p2,p3 are non-concyclic.
    noncyc_pts = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0), ("d", 2.0, 2.0)]
    cyc_pts = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0), ("d", 1.0, 1.0)]
    premises = [
        ("cong", ["a", "b", "a", "c"]),
        ("eqangle", ["a", "d", "b", "d", "c", "d", "a", "d"]),
    ]
    goals = [("cong", ["b", "d", "c", "d"])]
    for allow_dups in (False, True):
        cfg = config()
        cfg["allow_duplicate_points"] = allow_dups
        solved_ok, _ = DDAR.run_ddar_with_custom_theorems(
            "noncyc", noncyc_pts, premises, goals, [rule], 3, cfg
        )
        solved_blocked, _ = DDAR.run_ddar_with_custom_theorems(
            "cyc", cyc_pts, premises, goals, [rule], 3, cfg
        )
        assert solved_ok
        assert not solved_blocked
