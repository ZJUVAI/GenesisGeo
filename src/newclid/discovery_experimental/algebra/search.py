"""Prepare exact models and certify guarded polynomial implications."""

import ast
import math
import re
from collections import Counter, OrderedDict
from functools import cache, lru_cache
from time import perf_counter

import sympy as sp
from flint import fmpq, fmpq_mpoly_ctx, fmpz, fmpz_mpoly, fmpz_mpoly_ctx

from ..rules import split_rule_text
from .exact_geometry import parse_statement, substitute_coordinates
from .native_basis import NativeBasis, NativeBasisLimit, integer_terms, rational_terms
from .orientation_conditions import (
    nonzero_consequences,
    side_nonzero_consequences,
    side_strict_guards,
)
from .predicate_encodings import EXPLICIT_NONZERO, encode
from .singular import search
from .strict_certificate import build_model, build_model_native


def parse_polynomial(text, variables):
    """Parse native CAS output without eval/sympify of executable strings."""
    # CAS certificates can contain exact coefficients above Python's decimal limit.
    text = re.sub(
        r"(?<![\w.])[0-9]{640,}(?![\w.])",
        lambda match: hex(int(fmpz(match[0]))),
        text,
    )
    tree = ast.parse(text.replace("^", "**"), mode="eval")
    allowed = {str(v): v for v in variables}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return sp.Integer(node.value)
        if isinstance(node, ast.Name) and node.id in allowed:
            return allowed[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div) and b.is_Rational and b != 0:
                return a / b
            if isinstance(node.op, ast.Pow) and b.is_Integer and 0 <= b <= 512:
                return a ** int(b)
        raise ValueError("invalid polynomial certificate syntax")

    stack = [(tree.body, 1)]
    terms = []
    while stack:
        node, sign = stack.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            stack.append((node.right, -sign if isinstance(node.op, ast.Sub) else sign))
            stack.append((node.left, sign))
        else:
            terms.append(sign * visit(node))
    return sp.expand(sp.Add(*terms))


def _parse_native_basis(fields, variables):
    import flint

    names = tuple(map(str, variables)) or (str(sp.Dummy("cas")),)
    ctx = flint.fmpz_mpoly_ctx.get(names, "degrevlex")
    return tuple(
        flint.fmpz_mpoly(fields[f"GB_{i + 1}"], ctx)
        for i in range(int(fields["GB_SIZE"]))
    )


def _check_reduction(native, goal, factors, used, powers, exponent):
    if exponent not in (1, 2) or len(used) != len(powers):
        return False
    if any(not 0 <= i < len(factors) or factors[i] == 0 for i in used) or any(
        k < 0 for k in powers
    ):
        return False
    target = native.remainder(native.convert(goal))
    if exponent == 2 and target:
        target = native.remainder(target * target)
    for i, power in zip(used, powers):
        if not target:
            return True
        if power == 0:
            continue
        factor = native.remainder(native.convert(factors[i]))
        for _ in range(power):
            target = native.remainder(target * factor)
            if not target:
                return True
    return not target


def _verify_membership(
    inputs,
    basis,
    goal,
    factors,
    used,
    powers,
    exponent,
    variables,
    *,
    check_gb=True,
    required_factors=(),
):
    """Verify a new CAS basis against the original equations and return native basis."""
    import flint

    native = _reuse_verified_basis(basis, variables)
    if check_gb:
        original = flint.fmpz_mpoly_vec(
            [native.convert(p) for p in inputs if p != 0],
            native.context,
        )
        if not native.basis.is_groebner(original):
            return None
    if any(native.remainder(native.convert(p)) for p in inputs if p != 0):
        return None
    if not _check_reduction(native, goal, factors, used, powers, exponent):
        return None
    if not check_gb and not _native_domains_hold(native, required_factors):
        return None
    return native


def check_membership(inputs, basis, goal, factors, used, powers, exponent, variables):
    """Verify a new CAS basis against the original equations."""
    return (
        _verify_membership(
            inputs, basis, goal, factors, used, powers, exponent, variables
        )
        is not None
    )


def _small_basis(inputs, variables):
    """Compute a strictly bounded native basis for small polynomial systems."""
    is_native = bool(inputs) and isinstance(inputs[0], fmpz_mpoly)
    if len(inputs) > 4 or len(variables) > 8:
        return None
    term_total = (
        sum(len(p) for p in inputs)
        if is_native
        else sum(len(sp.Add.make_args(p)) for p in inputs)
    )
    if term_total > 48:
        return None
    try:
        return NativeBasis(inputs, variables, limits=(16, 128, 64))
    except NativeBasisLimit:
        return None


def _goal_remainders(native, goal):
    term_count = (
        len(goal) if isinstance(goal, fmpz_mpoly) else len(sp.Add.make_args(goal))
    )
    if term_count > 128:
        return None
    first = native.remainder(native.convert(goal))
    if len(first) > 16 or first.total_degree() > 12:
        return None
    return first, native.remainder(first**2) if first else first


def _native_domains_hold(native, factors):
    return bool(native.remainder(native.convert(1))) and all(
        native.remainder(native.convert(factor)) for factor in factors
    )


def _reuse_verified_basis(initial_basis, variables):
    import flint

    native = NativeBasis([], variables)
    native.basis = flint.fmpz_mpoly_vec(
        [native.convert(p) for p in initial_basis if p != 0],
        native.context,
    )
    native.empty = not tuple(native.basis)
    return native


_prepared_contexts = OrderedDict()
_verified_bases = OrderedDict()
_timed_out_bases = OrderedDict()
_unproved_queries = OrderedDict()
_AFFINE_PREDICATES = frozenset({"coll", "ncoll", "para", "midp", "diff", "eqpoint"})


def _compile_model(axiom, g):
    """Compile only symbolic equations; each goal still needs its own certificate."""
    key = None
    _, premises, goals, *guards = axiom.split("|")
    facts = tuple(
        p.strip()
        for text in (premises, *guards[:1])
        for p in text.split(",")
        if p.strip()
    )
    parsed = [parse_statement(p) for p in facts]
    # Without explicit nonzero assumptions, the collapsed-model check
    # depends on the goal and must run independently.
    if any(kind in EXPLICIT_NONZERO for kind, _, _ in parsed):
        parsed.extend(parse_statement(p.strip()) for p in goals.split(",") if p.strip())
        names = frozenset(p for _, points, _ in parsed for p in points)
        affine = all(kind in _AFFINE_PREDICATES for kind, _, _ in parsed)
        key = (facts, names, affine)
    if key is not None and key in _prepared_contexts:
        _prepared_contexts.move_to_end(key)
        model, context = _prepared_contexts[key]
    else:
        model = build_model_native(axiom)
        if model is not None:
            if "coordinates" not in model:
                return model, None
            context = _encode_context_native(model)
        else:
            model = build_model(axiom)
            if "coordinates" not in model:
                return model, None
            context = _encode_context(model)
        if key is not None:
            _prepared_contexts[key] = (model, context)
            if len(_prepared_contexts) > 64:
                _prepared_contexts.popitem(last=False)
    substituted_coordinates, cas_variables, integral, inputs, required_factors = context
    goal_equations, _ = encode(g, substituted_coordinates, premise=False)
    if not goal_equations:
        return model, None
    # Over real coordinates, zero sum of squares requires every component zero.
    goal_sum = (
        goal_equations[0]
        if len(goal_equations) == 1
        else sum(e * e for e in goal_equations)
    )
    goal = integral(goal_sum)
    return model, (
        substituted_coordinates,
        cas_variables,
        integral,
        inputs,
        goal,
        required_factors,
    )


def _primitive_fmpz_from_q(poly, zctx):
    coeffs = poly.coeffs()
    if not coeffs:
        return fmpz_mpoly(0, zctx)
    monoms = poly.monoms()
    denominators = [int(coeff.q) for coeff in coeffs]
    if all(denom == 1 for denom in denominators):
        ints = [int(coeff.p) for coeff in coeffs]
    else:
        denominator = math.lcm(*denominators)
        ints = [
            int(coeff.p) * (denominator // denom)
            for coeff, denom in zip(coeffs, denominators)
        ]
    content = math.gcd(*ints)
    if ints[0] < 0:
        content = -content
    if content == 1:
        return zctx.from_dict(dict(zip(monoms, ints)))
    return zctx.from_dict(dict(zip(monoms, (value // content for value in ints))))


def _encode_context_native(model):
    qctx = model["qctx"]
    active = model["active"]
    nvars = len(qctx.gens())
    zero_mon = (0,) * nvars
    q_eqs = model["equations"]

    if active:
        occ = [sum(1 for eq in q_eqs if eq.degrees()[idx] > 0) for idx in active]
        ordered_active = tuple(
            active[pos] for pos in sorted(range(len(active)), key=occ.__getitem__)
        )
        cas_names = tuple(f"z{i + 1}" for i in range(len(ordered_active)))
    else:
        ordered_active = ()
        cas_names = ("z0",)

    z_qctx = fmpq_mpoly_ctx.get(cas_names, "degrevlex")
    z_zctx = fmpz_mpoly_ctx.get(cas_names, "degrevlex")

    def project_dict(poly):
        terms = poly.to_dict()
        if not ordered_active:
            coeff = terms.get(zero_mon, 0)
            return {(0,): coeff} if coeff else {}
        return {
            tuple(monomial[idx] for idx in ordered_active): coeff
            for monomial, coeff in terms.items()
            if coeff
        }

    substituted_coordinates = {
        point: (
            z_qctx.from_dict(project_dict(x)),
            z_qctx.from_dict(project_dict(y)),
        )
        for point, (x, y) in model["substituted_coordinates"].items()
    }
    inputs = [
        prim
        for eq in q_eqs
        if eq
        and (prim := _primitive_fmpz_from_q(z_qctx.from_dict(project_dict(eq)), z_zctx))
    ] or [fmpz_mpoly(0, z_zctx)]

    required_factors = []
    seen_factors = set()
    for factor in model["explicit_nonzero_factors"]:
        projected = z_zctx.from_dict(project_dict(factor))
        if not projected:
            continue
        if projected.leading_coefficient() < 0:
            projected = -projected
        key = tuple(projected.to_dict().items())
        if key not in seen_factors:
            seen_factors.add(key)
            required_factors.append(projected)

    def integral(expression):
        return _primitive_fmpz_from_q(expression, z_zctx)

    return substituted_coordinates, cas_names, integral, inputs, required_factors


def _encode_context(model):
    coordinates = model["coordinates"]
    variables = model["variables"]
    substitutions = model["substitutions"]
    substituted_coordinates = {
        name: tuple(substitute_coordinates(c, substitutions) for c in pair)
        for name, pair in coordinates.items()
    }
    cas_variables = list(
        sp.symbols(" ".join("z" + str(i + 1) for i in range(len(variables))))
        if len(variables) > 1
        else ([sp.Symbol("z1")] if variables else [sp.Symbol("z0")])
    )
    renaming = dict(zip(variables, cas_variables))

    def integral(expression):
        e = sp.expand(sp.sympify(expression).xreplace(renaming))
        return _primitive_polynomial(e, cas_variables)

    def rename_primitive(expression):
        try:
            return _primitive_from_terms(
                integer_terms(sp.sympify(expression), variables),
                cas_variables,
            )
        except (sp.PolynomialError, sp.CoercionFailed, AttributeError, TypeError):
            return integral(expression)

    inputs = [rename_primitive(e) for e in model["equations"] if e != 0] or [
        sp.Integer(0)
    ]
    required_factors = list(
        dict.fromkeys(rename_primitive(f) for f in model["explicit_nonzero_factors"])
    )
    return substituted_coordinates, cas_variables, integral, inputs, required_factors


def _primitive_from_terms(terms, variables):
    if not terms:
        return sp.S.Zero
    content = math.gcd(*terms.values())
    if terms[max(terms)] < 0:
        content = -content
    return sp.Add(
        *(
            sp.Integer(coefficient // content)
            * sp.Mul(
                *(
                    variable**exponent
                    for variable, exponent in zip(variables, monomial)
                    if exponent
                )
            )
            for monomial, coefficient in terms.items()
        )
    )


def _primitive_polynomial(expression, variables):
    return _primitive_from_terms(integer_terms(expression, variables), variables)


def _guard_coordinates(coordinates, variables, renamed):
    """Move substituted coordinates to FLINT once before testing guard polynomials."""
    context = fmpq_mpoly_ctx.get(tuple(map(str, variables)), "degrevlex")

    @cache
    def convert(expression):
        expression = expression.xreplace(renamed)
        return context.from_dict(
            {
                monomial: fmpq(int(value.p), int(value.q))
                for monomial, value in rational_terms(expression, variables).items()
                if value
            }
        )

    return {
        name: tuple(map(convert, pair)) for name, pair in coordinates.items()
    }, convert


def _factor_key(polynomial):
    return str(polynomial / polynomial.leading_coefficient())


@lru_cache(maxsize=1)
def _model(rule_text, required):
    premises, goal = split_rule_text(rule_text)
    axiom = "candidate|" + ", ".join([*premises, *required]) + "|" + goal
    return _compile_model(axiom, goal)


def _optional_factors(
    candidates,
    coordinates,
    variables,
    renaming,
    required,
    affine_frame,
    *,
    is_native=False,
):
    priority = {
        "npara": 0,
        "ncoll": 1,
        "diff": 2,
        "nperp": 3,
        "ncyclic": 3,
        "sameclock": 4,
        "sameside": 4,
    }
    candidates = [
        guard
        for guard in candidates
        if not (affine_frame and guard.startswith(("nperp ", "ncyclic ")))
    ]
    if not candidates:
        return [], []
    if is_native:
        native = coordinates
        z_zctx = fmpz_mpoly_ctx.get(tuple(map(str, variables)), "degrevlex")
        seen = {tuple(poly.to_dict().items()) for poly in required if poly}
    else:
        native, convert = _guard_coordinates(coordinates, variables, renaming)
        seen = {_factor_key(poly) for factor in required if (poly := convert(factor))}
    factors, guards = [], []
    for guard in sorted(
        set(candidates), key=lambda text: (priority[text.split()[0]], text)
    ):
        kind = guard.split()[0]
        if kind == "sameclock":
            expressions = nonzero_consequences(guard, native)
        elif kind == "sameside":
            expressions = side_nonzero_consequences(guard, native)
        else:
            _, obligations = encode(guard, native, premise=True)
            last = obligations[-1]
            expressions = [
                sum(x * x for x in last) if isinstance(last, tuple) else last
            ]
        for raw in expressions:
            polynomial = _primitive_fmpz_from_q(raw, z_zctx) if is_native else raw
            if polynomial and polynomial.total_degree() > 0:
                key = (
                    tuple(polynomial.to_dict().items())
                    if is_native
                    else _factor_key(polynomial)
                )
                if key not in seen:
                    seen.add(key)
                    factors.append(polynomial)
                    guards.append(guard)
    return factors, guards


def _strict_domains(selected):
    for guard in selected:
        kind, *points = guard.split()
        if kind == "sameclock":
            yield "ncoll " + " ".join(sorted(points[:3]))
            yield "ncoll " + " ".join(sorted(points[3:]))
        elif kind == "sameside":
            yield from side_strict_guards(guard)


def _inputs_cache_key(variables, inputs, is_native):
    vars_key = tuple(map(str, variables))
    eqs_key = (
        tuple(tuple(poly.to_dict().items()) for poly in inputs)
        if is_native
        else tuple(inputs)
    )
    return vars_key, eqs_key


def _sat_eligibility(inputs, goal, factors):
    if not factors:
        return None
    comp_vars = {i for i, d in enumerate(goal.degrees()) if d}
    if not comp_vars:
        return [0] * len(factors)
    polys = [poly for poly in inputs if poly]
    changed = True
    while changed:
        changed = False
        for poly in polys:
            degs = poly.degrees()
            if any(i in comp_vars for i, d in enumerate(degs) if d):
                for i, d in enumerate(degs):
                    if d and i not in comp_vars:
                        comp_vars.add(i)
                        changed = True
    return [
        1 if any(i in comp_vars for i, d in enumerate(factor.degrees()) if d) else 0
        for factor in factors
    ]


def prove(rule_text, required, propose, *, seconds, timings):
    started = perf_counter()
    model, encoded = _model(rule_text, tuple(required))
    timings["model"] = perf_counter() - started
    if "coordinates" not in model:
        return "rejected_model", (), None
    if encoded is None:
        return "unsupported_goal", (), None

    coordinates, variables, _, inputs, goal, required_factors = encoded
    is_native = bool(model.get("native"))
    if is_native:
        renaming = {}
    else:
        renaming = dict(zip(model["variables"], variables))
        occurrences = Counter(
            symbol for equation in inputs for symbol in equation.free_symbols
        )
        variables = sorted(variables, key=occurrences.__getitem__)
    key = _inputs_cache_key(variables, inputs, is_native)
    cached = _verified_bases.get(key)
    if cached is not None:
        _verified_bases.move_to_end(key)
    basis, native = (
        cached if cached is not None else ((), _small_basis(inputs, variables))
    )
    if native is not None:
        remainders = _goal_remainders(native, goal)
        if (
            remainders is not None
            and not remainders[1]
            and _native_domains_hold(native, required_factors)
        ):
            if cached is None:
                stored = (
                    tuple(native.basis)
                    if is_native
                    else tuple(native.expression(p) for p in native.basis)
                )
                _remember(key, stored, native)
            timings["proof"] = perf_counter() - started - timings["model"]
            return "certified", (), "flint"

    goal_key = tuple(goal.to_dict().items()) if is_native else goal
    to_key = (key, goal_key)
    if not basis:
        prev_to = _timed_out_bases.get(to_key)
        if prev_to is not None and seconds <= prev_to:
            _timed_out_bases.move_to_end(to_key)
            timings["proof"] = perf_counter() - started - timings["model"]
            return "backend_timeout", (), "singular"

    premises, conclusion = split_rule_text(rule_text)
    facts = [*premises, *required, conclusion]
    names = {name for fact in facts for name in fact.split()[1:]}
    affine_frame = len(model.get("anchor") or ()) == 3 and all(
        fact.split()[0] in _AFFINE_PREDICATES for fact in facts
    )
    candidates = [
        guard
        for guard in propose()
        if guard not in facts and set(guard.split()[1:]) <= names
    ]
    optional, guards = _optional_factors(
        candidates,
        coordinates,
        variables,
        renaming,
        required_factors,
        affine_frame,
        is_native=is_native,
    )
    factors = required_factors + optional
    factors_key = (
        tuple(tuple(p.to_dict().items()) for p in factors)
        if is_native
        else tuple(factors)
    )
    unp_key = (to_key, factors_key)
    if unp_key in _unproved_queries:
        _unproved_queries.move_to_end(unp_key)
        timings["proof"] = perf_counter() - started - timings["model"]
        return "unproved", (), "singular"
    sat_eligible = _sat_eligibility(inputs, goal, factors) if is_native else None
    status, fields = search(
        inputs,
        variables,
        goal,
        factors,
        len(required_factors),
        basis,
        seconds,
        sat_eligible=sat_eligible,
    )
    if status != "certified":
        if status == "backend_timeout" and not basis:
            prev_to = _timed_out_bases.get(to_key, 0.0)
            if seconds > prev_to:
                _timed_out_bases[to_key] = seconds
                _timed_out_bases.move_to_end(to_key)
                if len(_timed_out_bases) > 256:
                    _timed_out_bases.popitem(last=False)
        elif status == "unproved":
            _unproved_queries[unp_key] = True
            _unproved_queries.move_to_end(unp_key)
            if len(_unproved_queries) > 512:
                _unproved_queries.popitem(last=False)
        timings["proof"] = perf_counter() - started - timings["model"]
        return status, (), "singular"
    _timed_out_bases.pop(to_key, None)

    used = [int(i) - 1 for i in fields["USED"].split(",") if int(i) > 0]
    powers = list(map(int, fields["POWERS"].split(","))) if used else []
    exponent = int(fields["EXPONENT"])
    if not basis:
        basis = _parse_native_basis(fields, variables)
        check_gb = len(basis) <= 24
        verified_native = _verify_membership(
            inputs,
            basis,
            goal,
            factors,
            used,
            powers,
            exponent,
            variables,
            check_gb=check_gb,
            required_factors=required_factors,
        )
        verified = verified_native is not None
        if verified and check_gb:
            _remember(key, basis, verified_native)
    else:
        verified = _check_reduction(native, goal, factors, used, powers, exponent)
    timings["proof"] = perf_counter() - started - timings["model"]
    if not verified:
        return "rejected_certificate", (), "singular"
    selected = [
        guards[index - len(required_factors)]
        for index in used
        if index >= len(required_factors)
    ]
    return "certified", (*selected, *_strict_domains(selected)), "singular"


def _remember(key, basis, native):
    if basis:
        _verified_bases[key] = (basis, native)
        if len(_verified_bases) > 256:
            _verified_bases.popitem(last=False)
