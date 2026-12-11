"""Cancel polynomial factors whose nonzero domains are explicit."""

from functools import lru_cache
from math import gcd, lcm

import sympy as sp

from .exact_geometry import substitute_coordinates
from .native_basis import integer_terms, rational_terms

_FLINT_FACTOR_CACHE = {}
_FLINT_FACTOR_CACHE_MAX = 8192


def rational_row_basis(expressions, variables, *, expanded=False):
    import flint

    expressions = [e if expanded else sp.expand(e) for e in expressions if e != 0]
    if not expressions:
        return []
    if not variables:
        return [sp.Integer(1)]
    # Clearing each row's denominators is multiplication by a nonzero
    # rational unit. The row space and its reduced basis stay identical.
    terms = [integer_terms(expression, variables) for expression in expressions]
    monomials = sorted(
        {monomial for row in terms for monomial in row},
        key=lambda monomial: (sum(monomial), monomial),
        reverse=True,
    )
    if not monomials:
        return []
    columns = {monomial: i for i, monomial in enumerate(monomials)}
    matrix = flint.fmpq_mat(len(terms), len(columns))
    for i, row in enumerate(terms):
        for monomial, coefficient in row.items():
            matrix[i, columns[monomial]] = coefficient
    reduced, rank = matrix.rref()
    monomial_expressions = [
        sp.Mul(
            *(variable**power for variable, power in zip(variables, monomial) if power)
        )
        for monomial in monomials
    ]
    return [
        sp.Add(
            *(
                sp.Rational(int(c.p), int(c.q)) * monomial_expressions[j]
                for j in range(len(monomials))
                if (c := reduced[i, j]) != 0
            )
        )
        for i in range(rank)
    ]


@lru_cache(maxsize=8192)
def _nonzero_expression(obligation, substitutions):
    if not isinstance(obligation, tuple):
        return substitute_coordinates(obligation, substitutions)
    components = [
        component
        for expression in obligation
        if (component := substitute_coordinates(expression, substitutions)) != 0
    ]
    # A single component and its square have the same irreducible factors.
    if len(components) == 1:
        return components[0]
    return sum(component**2 for component in components)


def cancel_guarded_factors(equations, variables, nonzero, substitutions):
    """Simplify equations on the explicitly guarded nondegenerate branch.

    From a*b=0 and a!=0 derive b=0. Every cancelled irreducible factor
    comes from a declared nonzero fact, never from a positive equation or
    a numerical source alone.
    """
    from .exact_geometry import eliminate_linear_variables
    from .native_basis import NativeBasis

    equations, variables, substitutions = (
        list(equations),
        list(variables),
        list(substitutions),
    )
    native = NativeBasis([], variables)
    factor = lru_cache(maxsize=None)(native.factor_for_zero_tests)

    def nonzero_factors():
        result = set()
        current_substitutions = tuple(substitutions)
        for obligation in nonzero:
            expression = _nonzero_expression(obligation, current_substitutions)
            valid, factors = factor(expression)
            if not valid:
                return None
            result.update(f for f, _ in factors)
        return result

    known = None
    already_reduced = False
    for _ in range(2 * len(variables) + 4):
        before = tuple(equations), tuple(variables)
        if known is None:
            known = nonzero_factors()
            if known is None:
                return equations, variables, substitutions, None
        changed = False
        updated = []
        for equation in equations:
            _, factors = factor(equation)
            cancelled = [(f, k) for f, k in factors if f in known]
            if cancelled:
                remainder = sp.expand(
                    sp.prod(f**k for f, k in factors if f not in known)
                )
                changed = True
                updated.append(remainder)
            else:
                updated.append(equation)
        # The previous row basis is already canonical if it needed no
        # coordinate elimination. With no new cancellation it is unchanged.
        if already_reduced and not changed:
            break
        # The input compiler expands the equations, and cancellations above
        # and the row basis both produce sums of monomials.
        equations = rational_row_basis(updated, variables, expanded=True)
        equations, variables, extra = eliminate_linear_variables(
            equations, variables, expanded=True
        )
        substitutions.extend(extra)
        already_reduced = not extra
        if extra:
            known = None
        after = tuple(equations), tuple(variables)
        if after == before:
            break
        if after[1] != before[1]:
            native = NativeBasis([], variables)
            factor = lru_cache(maxsize=None)(native.factor_for_zero_tests)
    return (
        equations,
        variables,
        substitutions,
        known if known is not None else nonzero_factors(),
    )


def simplify_flint_system(qctx, zctx, q_eqs, q_nz, nvars):
    """Run affine elimination, guarded factor cancellation, and RREF in FLINT.

    Returns ``(q_eqs, active, substitutions_q, comp_map, final_known)`` where
    ``final_known`` is ``None`` when an explicit nonzero guard is contradicted.
    """
    import flint
    from flint.utils.flint_exceptions import DomainError

    q_zero = flint.fmpq_mpoly(0, qctx)
    z_zero = flint.fmpz_mpoly(0, zctx)
    gens = list(qctx.gens())

    def q_to_z_denom(poly):
        coeffs = poly.coeffs()
        if not coeffs:
            return z_zero, 1
        monoms = poly.monoms()
        denominators = [int(coeff.q) for coeff in coeffs]
        if all(denom == 1 for denom in denominators):
            return (
                zctx.from_dict(dict(zip(monoms, (int(coeff.p) for coeff in coeffs)))),
                1,
            )
        denominator = lcm(*denominators)
        return (
            zctx.from_dict(
                dict(
                    zip(
                        monoms,
                        (
                            int(coeff.p) * (denominator // denom)
                            for coeff, denom in zip(coeffs, denominators)
                        ),
                    )
                )
            ),
            denominator,
        )

    def q_to_z(poly):
        return q_to_z_denom(poly)[0]

    def z_prim(poly):
        if not poly:
            return poly
        pr = poly.primitive()[1]
        return -pr if pr.leading_coefficient() < 0 else pr

    def z_to_q(poly):
        return qctx.from_dict(
            dict(zip(poly.monoms(), (int(coeff) for coeff in poly.coeffs())))
        )

    def z_key(poly):
        return (tuple(poly.monoms()), tuple(map(int, poly.coeffs())))

    active = list(range(nvars))
    comp_map = list(gens)
    substitutions_q = []
    cur_nz = list(q_nz)
    nz_factors_cache = [None] * len(cur_nz)
    pending_mask = 0

    def elim_native(polys):
        nonlocal pending_mask
        changed = False
        while polys and active:
            pivot = None
            for poly in polys:
                if poly.total_degree() != 1:
                    continue
                degrees = poly.degrees()
                index = next((idx for idx in active if degrees[idx]), None)
                if index is None:
                    continue
                score = (len(poly), index)
                if pivot is None or score < pivot[0]:
                    pivot = (score, poly, index)
            if pivot is None:
                break
            _, selected, index = pivot
            unit = tuple(1 if j == index else 0 for j in range(nvars))
            coeff = selected[unit]
            value = -(selected - coeff * gens[index]) / coeff
            active.remove(index)
            changed = True
            substitutions_q.append((index, value))
            repl = list(gens)
            repl[index] = value
            pending_mask |= 1 << index
            for j, target in enumerate(comp_map):
                if target.degrees()[index] > 0:
                    comp_map[j] = target.compose(*repl)
            remaining = []
            for poly in polys:
                if poly == selected:
                    continue
                if poly.degrees()[index] > 0:
                    poly = poly.compose(*repl)
                if poly:
                    remaining.append(poly)
            polys = remaining
        return polys, changed

    def rref_native(polys):
        nz = [poly for poly in polys if poly]
        if not nz:
            return []
        if len(nz) == 1:
            poly = nz[0]
            monoms = poly.monoms()
            coeffs = poly.coeffs()
            lead_idx = max(
                range(len(monoms)),
                key=lambda i: (sum(monoms[i]), monoms[i]),
            )
            lead = coeffs[lead_idx]
            return [poly if lead == 1 else poly / lead]
        dicts = [dict(zip(poly.monoms(), poly.coeffs())) for poly in nz]
        monomials = sorted(
            {monomial for row in dicts for monomial in row},
            key=lambda monomial: (sum(monomial), monomial),
            reverse=True,
        )
        columns = {monomial: i for i, monomial in enumerate(monomials)}
        matrix = flint.fmpq_mat(len(dicts), len(columns))
        for i, row in enumerate(dicts):
            for monomial, coeff in row.items():
                matrix[i, columns[monomial]] = coeff
        reduced, rank = matrix.rref()
        rows = reduced.tolist()
        return [
            qctx.from_dict(
                {monomials[j]: row[j] for j in range(len(monomials)) if row[j] != 0}
            )
            for row in rows[:rank]
        ]

    def factor_z(poly):
        deg = poly.total_degree()
        if deg <= 0:
            return ()
        poly = z_prim(poly)
        key = z_key(poly)
        if deg == 1:
            return ((key, poly, 1),)
        ctx_key = (zctx, key)
        cached = _FLINT_FACTOR_CACHE.get(ctx_key)
        if cached is None:
            _, raw_factors = poly.factor()
            cached = tuple(
                (z_key(factor), factor, int(power)) for factor, power in raw_factors
            )
            if len(_FLINT_FACTOR_CACHE) >= _FLINT_FACTOR_CACHE_MAX:
                _FLINT_FACTOR_CACHE.clear()
            _FLINT_FACTOR_CACHE[ctx_key] = cached
        return cached

    def _var_mask(degs):
        mask = 0
        for idx, deg in enumerate(degs):
            if deg:
                mask |= 1 << idx
        return mask

    def _known_divisors(known_map):
        items = []
        for factor in known_map.values():
            fd = factor.total_degree()
            if fd <= 0:
                continue
            fdegs = factor.degrees()
            items.append((factor, fd, fdegs, _var_mask(fdegs)))
        return items

    def _apply_pending_repls():
        nonlocal pending_mask
        mask = pending_mask
        if not mask:
            return True
        for i, entry in enumerate(cur_nz):
            if isinstance(entry, tuple):
                changed_entry = False
                new_components = []
                for comp in entry:
                    if _var_mask(comp.degrees()) & mask:
                        changed_entry = True
                        substituted = comp.compose(*comp_map)
                        if substituted:
                            new_components.append(substituted)
                    else:
                        new_components.append(comp)
                if not changed_entry:
                    continue
                if not new_components:
                    pending_mask = 0
                    return False
                cur_nz[i] = (
                    new_components[0]
                    if len(new_components) == 1
                    else tuple(new_components)
                )
                nz_factors_cache[i] = None
            elif _var_mask(entry.degrees()) & mask:
                substituted = entry.compose(*comp_map)
                if not substituted:
                    pending_mask = 0
                    return False
                cur_nz[i] = substituted
                nz_factors_cache[i] = None
        pending_mask = 0
        return True

    def factor_obligation(entry):
        if isinstance(entry, tuple):
            components = [comp for comp in entry if comp]
            if not components:
                return None
            if len(components) == 1:
                zp = q_to_z(components[0])
                return factor_z(zp) if zp else None
            if (
                len(components) == 2
                and components[0].total_degree() <= 1
                and components[1].total_degree() <= 1
            ):
                c0, c1 = components
                d0 = c0.total_degree()
                d1 = c1.total_degree()
                if d0 == 0 and d1 == 0:
                    return ()
                z0_raw, den0 = q_to_z_denom(c0)
                z1_raw, den1 = q_to_z_denom(c1)
                if d0 == d1:
                    z0 = z_prim(z0_raw)
                    z1 = z_prim(z1_raw)
                    if z0 == z1:
                        return ((z_key(z0), z0, 2),)
                if den0 == den1:
                    expr_z = z0_raw * z0_raw + z1_raw * z1_raw
                else:
                    g_den = gcd(den0, den1)
                    s0 = den1 // g_den
                    s1 = den0 // g_den
                    t0 = z0_raw * s0 if s0 != 1 else z0_raw
                    t1 = z1_raw * s1 if s1 != 1 else z1_raw
                    expr_z = t0 * t0 + t1 * t1
                zp = z_prim(expr_z)
                if not zp:
                    return None
                return ((z_key(zp), zp, 1),)
            expr = sum((comp * comp for comp in components), q_zero)
            zp = q_to_z(expr)
            return factor_z(zp) if zp else None
        if not entry:
            return None
        zp = q_to_z(entry)
        return factor_z(zp) if zp else None

    def nonzero_factors():
        if pending_mask and not _apply_pending_repls():
            return None
        result = {}
        for i, entry in enumerate(cur_nz):
            factors = nz_factors_cache[i]
            if factors is None:
                factors = factor_obligation(entry)
                if factors is None:
                    return None
                nz_factors_cache[i] = factors
            for fkey, factor, _ in factors:
                result[fkey] = factor
        return result

    q_eqs, _ = elim_native(q_eqs)
    while True:
        q_eqs = rref_native(q_eqs)
        q_eqs, _eliminated = elim_native(q_eqs)
        if not _eliminated:
            break
    known = None
    known_items = None
    already_reduced = True
    for _ in range(2 * nvars + 4):
        before = (tuple(q_eqs), tuple(active))
        if known is None:
            known = nonzero_factors()
            if known is None:
                return q_eqs, active, substitutions_q, comp_map, None
            known_items = _known_divisors(known)
        changed = False
        if known_items:
            updated = []
            for poly in q_eqs:
                pd = poly.total_degree()
                if pd <= 0:
                    updated.append(poly)
                    continue
                pdegs = poly.degrees()
                pmask = _var_mask(pdegs)
                divisors = [
                    item
                    for item in known_items
                    if not (
                        item[1] > pd
                        or (item[3] & ~pmask)
                        or any(a > b for a, b in zip(item[2], pdegs))
                    )
                ]
                if not divisors:
                    updated.append(poly)
                    continue
                zp = q_to_z(poly)
                poly_changed = False
                zd = zp.total_degree()
                if zd > 0:
                    zdegs = zp.degrees()
                    zmask = _var_mask(zdegs)
                    for factor, fd, fdegs, fmask in divisors:
                        if (
                            fd > zd
                            or (fmask & ~zmask)
                            or any(a > b for a, b in zip(fdegs, zdegs))
                        ):
                            continue
                        while True:
                            try:
                                q = zp / factor
                            except DomainError:
                                break
                            zp = q
                            poly_changed = True
                            zd = zp.total_degree()
                            if zd == 0:
                                break
                            zdegs = zp.degrees()
                            zmask = _var_mask(zdegs)
                            if (
                                fd > zd
                                or (fmask & ~zmask)
                                or any(a > b for a, b in zip(fdegs, zdegs))
                            ):
                                break
                        if zd == 0:
                            break
                if poly_changed:
                    changed = True
                    updated.append(z_to_q(zp))
                else:
                    updated.append(poly)
        else:
            updated = q_eqs
        if already_reduced and not changed:
            break
        q_eqs = rref_native(updated)
        q_eqs, eliminated = elim_native(q_eqs)
        already_reduced = not eliminated
        if eliminated:
            known = None
            known_items = None
        if (tuple(q_eqs), tuple(active)) == before:
            break

    final_known = known if known is not None else nonzero_factors()
    return q_eqs, active, substitutions_q, comp_map, final_known


def simplify_polynomial_system_native(equations, variables, nonzero):
    """Run affine elimination, guarded factor cancellation, and RREF natively in FLINT.

    Returns ``None`` if any expression cannot be represented cleanly as an exact
    rational polynomial (e.g., irrational parameters), allowing SymPy fallback.
    """
    import flint

    variables = list(variables)
    if not variables:
        return None
    names = tuple(map(str, variables))
    qctx = flint.fmpq_mpoly_ctx.get(names, "degrevlex")
    zctx = flint.fmpz_mpoly_ctx.get(names, "degrevlex")

    def to_q(expression):
        terms = rational_terms(sp.expand(expression), variables)
        mapped = {}
        for monomial, coeff in terms.items():
            if not coeff:
                continue
            if (
                isinstance(coeff, sp.Float)
                or getattr(coeff, "is_Rational", None) is False
            ):
                raise TypeError("non-rational coefficient")
            numerator = int(coeff.p if hasattr(coeff, "p") else coeff.numerator)
            denominator = int(coeff.q if hasattr(coeff, "q") else coeff.denominator)
            mapped[monomial] = flint.fmpq(numerator, denominator)
        return qctx.from_dict(mapped)

    def decode_q(poly):
        return sp.Add(
            *(
                sp.Rational(int(coeff.p), int(coeff.q))
                * sp.Mul(*(variables[j] ** p for j, p in enumerate(monomial) if p))
                for monomial, coeff in poly.to_dict().items()
            )
        )

    def decode_z(poly):
        return sp.Add(
            *(
                sp.Integer(int(coeff))
                * sp.Mul(*(variables[j] ** p for j, p in enumerate(monomial) if p))
                for monomial, coeff in poly.to_dict().items()
            )
        )

    try:
        q_eqs = [poly for eq in equations if eq != 0 and (poly := to_q(eq))]
        q_nz = [
            tuple(to_q(component) for component in obligation)
            if isinstance(obligation, tuple)
            else to_q(obligation)
            for obligation in nonzero
        ]
    except (sp.PolynomialError, sp.CoercionFailed, AttributeError, TypeError):
        return None

    q_eqs, active, substitutions_q, _, final_known = simplify_flint_system(
        qctx, zctx, q_eqs, q_nz, len(variables)
    )
    return (
        list(map(decode_q, q_eqs)),
        [variables[idx] for idx in active],
        [(variables[idx], decode_q(val)) for idx, val in substitutions_q],
        None
        if final_known is None
        else {decode_z(factor) for factor in final_known.values()},
    )
