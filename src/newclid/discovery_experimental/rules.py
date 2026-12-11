"""Pure operations on rule text, predicate symmetries, and source point names."""

import re
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import factorial, prod


@lru_cache(maxsize=4096)
def is_point(token):
    return re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token) is not None


@lru_cache(maxsize=65536)
def parse(text):
    predicate, *args = text.split()
    return predicate, tuple(args)


# Each entry can retain dozens of argument tuples and each proof worker
# has its own cache. Canonicalization caches its smaller result separately.
@lru_cache(maxsize=8192)
def orbit(text):
    predicate, args = parse(text)
    if predicate in {"coll", "ncoll", "cyclic", "ncyclic", "diff", "eqpoint"}:
        values = permutations(args)
    elif predicate in {"cong", "perp", "para", "nperp", "npara"}:
        first, second = args[:2], args[2:]
        values = (
            left + right
            for a, b in ((first, second), (second, first))
            for left in (a, a[::-1])
            for right in (b, b[::-1])
        )
    elif predicate in {"eqangle", "eqratio"}:
        segments = [
            ((args[i], args[i + 1]), (args[i + 1], args[i])) for i in (0, 2, 4, 6)
        ]
        values = set()
        for a, b, c, d in product(*segments):
            # Exchange segments within each side of the equation and exchange
            # the two sides. The sides are (a, d) and (b, c).
            values.update(
                (
                    a + b + c + d,
                    a + c + b + d,
                    d + b + c + a,
                    d + c + b + a,
                    b + a + d + c,
                    b + d + a + c,
                    c + a + d + b,
                    c + d + a + b,
                )
            )
        return tuple(sorted(values))
    elif predicate == "rconst" and len(args) == 5:
        first, second, ratio = args[:2], args[2:4], args[4]
        try:
            frac = Fraction(ratio)
            if frac > 0:
                norm_ratio = f"{frac.numerator}/{frac.denominator}"
                inv_ratio = f"{frac.denominator}/{frac.numerator}"
                values = [
                    *(
                        left + right + (norm_ratio,)
                        for left in (first, first[::-1])
                        for right in (second, second[::-1])
                    ),
                    *(
                        left + right + (inv_ratio,)
                        for left in (second, second[::-1])
                        for right in (first, first[::-1])
                    ),
                ]
            else:
                values = [args]
        except (ValueError, ZeroDivisionError):
            values = [args]
    elif predicate == "midp":
        values = [args, (args[0], args[2], args[1])]
    elif predicate == "circle":
        values = (args[:1] + p for p in permutations(args[1:]))
    elif predicate == "sameclock":

        def rotations(triangle):
            return triangle, triangle[1:] + triangle[:1], triangle[2:] + triangle[:2]

        ordered = [a + b for a in rotations(args[:3]) for b in rotations(args[3:])]
        values = ordered + [v[3:] + v[:3] for v in ordered]
    elif predicate in {"contri", "contrir", "simtri", "simtrir"}:
        ordered = [
            tuple(args[i] for i in p) + tuple(args[i + 3] for i in p)
            for p in permutations(range(3))
        ]
        values = ordered + [v[3:] + v[:3] for v in ordered]
    else:
        values = [args]
    return tuple(sorted(set(values)))


def _four_segment_minimum(args):
    # Sort each segment, exchange lengths or directions within each side
    # of the equation, and exchange the two sides.
    a, b, c, d = (tuple(sorted(args[i : i + 2])) for i in (0, 2, 4, 6))
    left, right = sorted((a, d))
    first, second = sorted((b, c))
    return min(left + first + second + right, first + left + right + second)


@lru_cache(maxsize=65536)
def canonical(text):
    predicate, args = parse(text)
    if predicate in {"eqangle", "eqratio"} and len(args) == 8:
        return predicate, _four_segment_minimum(args)
    return predicate, min(orbit(text))


def _mapped_minimum(kind, variants, transform):
    if kind in {"eqangle", "eqratio"} and len(variants[0]) == 8:
        return _four_segment_minimum(transform(variants[0]))
    return min(map(transform, variants))


def _point_form(literals, mapping, has_conclusion):
    def renamed(args):
        return tuple(mapping.get(arg, arg) for arg in args)

    rendered = [
        (
            kind,
            _mapped_minimum(kind, variants, renamed),
        )
        for _, kind, variants in literals
    ]
    if has_conclusion:
        return tuple(sorted(rendered[:-1])), rendered[-1]
    return tuple(sorted(rendered))


def canonical_point_names(
    premises, conclusion=None, *, permutation_limit=720, all_mappings=False
):
    """Name points by rule structure, or return the form and all minimizers."""

    incidence = defaultdict(list)
    literals = []
    conclusions = (conclusion,) if conclusion is not None else ()
    for field, facts in enumerate((premises, conclusions)):
        for fact in facts:
            kind, args = parse(fact)
            variants = (
                (args,)
                if kind in {"eqangle", "eqratio"} and len(args) == 8
                else orbit(fact)
            )
            literal = (field, kind, variants)
            literals.append(literal)
            for name in set(filter(is_point, args)):
                incidence[name].append(literal)
    colors = dict.fromkeys(incidence, 0)
    while True:
        signatures = {}
        for name, attached in incidence.items():

            def marked(args, *, target_name=name, palette=colors):
                return tuple(
                    (0, "")
                    if arg == target_name
                    else (1, palette[arg])
                    if arg in palette
                    else (2, arg)
                    for arg in args
                )

            signatures[name] = (
                colors[name],
                tuple(
                    sorted(
                        (field, kind, _mapped_minimum(kind, variants, marked))
                        for field, kind, variants in attached
                    )
                ),
            )
        ranks = {
            signature: index
            for index, signature in enumerate(sorted(set(signatures.values())))
        }
        refined = {name: ranks[signature] for name, signature in signatures.items()}
        if len(ranks) == len(incidence):
            # Singleton classes already determine the unique point order.
            ordered = sorted(refined, key=refined.__getitem__)
            mapping = {name: f"p{index}" for index, name in enumerate(ordered)}
            if all_mappings:
                return _point_form(literals, mapping, bool(conclusions)), [mapping]
            return mapping
        if refined == colors:
            break
        colors = refined
    cells = defaultdict(list)
    for name, color in colors.items():
        cells[color].append(name)
    ordered = [sorted(cells[color]) for color in sorted(cells)]
    if prod(factorial(len(cell)) for cell in ordered) > permutation_limit:
        return None
    best = None
    best_names = None
    for order in product(*(permutations(cell) for cell in ordered)):
        mapping = {
            name: f"p{index}"
            for index, name in enumerate(name for cell in order for name in cell)
        }
        key = _point_form(literals, mapping, bool(conclusions))
        if best is None or key < best:
            best, best_names = key, [mapping] if all_mappings else mapping
        elif all_mappings and key == best:
            best_names.append(mapping)
    if all_mappings:
        return best, best_names
    return best_names


def split_rule_text(text):
    premises, conclusion = text.split(" => ", 1)
    return [
        item.strip() for item in premises.split(",") if item.strip()
    ], conclusion.strip()


@lru_cache(maxsize=131072)
def parse_predicate(text):
    predicate, *args = text.split()
    return predicate, tuple(args)


def rule_points(text, guards=""):
    premises, conclusion = split_rule_text(text)
    literals = [*premises, conclusion, *filter(None, map(str.strip, guards.split(",")))]
    return frozenset(
        name for item in literals for name in item.split()[1:] if is_point(name)
    )


def to_pipe_format(identifier, text, guards=""):
    premises, conclusion = split_rule_text(text)
    fields = [identifier, ",".join(premises), conclusion]
    if guards:
        fields.append(guards)
    return "|".join(fields)
