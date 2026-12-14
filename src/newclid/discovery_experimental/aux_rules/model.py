"""Shared Tier-2 auxiliary-rule data model, JSON I/O, and calibration helpers."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from ..extraction import normalize_fact, point_names
from ..rules import parse_predicate
from .geometry import PointCoord, expand_aux_premises


@dataclass(frozen=True)
class AuxRule:
    """A high-precision Tier-2 single- or multi-point auxiliary construction rule."""

    rule_id: str
    premises: tuple[str, ...]
    aux_point: str
    construct: tuple[str, ...]
    support: int = 0
    avg_triggers: float = 0.0
    reverse_solved: int = 0
    reverse_checked: int = 0
    yield_per_trigger: float = 0.0
    extra_aux: tuple[tuple[str, tuple[str, ...]], ...] = ()


def rename_fact(fact: str, mapping: dict[str, str]) -> str:
    """Rename points in a single predicate fact and re-normalize it."""
    kind, args = parse_predicate(fact)
    return normalize_fact(" ".join((kind, *(mapping.get(a, a) for a in args))))


def precompile_calib_diagrams(
    calib_diagrams: list[tuple[list[str], dict[str, PointCoord]]] | None,
) -> list[tuple[tuple[str, ...], dict[str, PointCoord], object, frozenset[str]]]:
    """Expand and index calibration diagrams once for fast aux-rule trigger measurement."""
    from ..compression.matching import build_match_options, extract_literals
    from ..compression.model import Rule

    precomp = []
    for pf, co in calib_diagrams or ():
        exp_pf = expand_aux_premises(pf)
        precomp.append(
            (
                exp_pf,
                co,
                build_match_options(extract_literals(Rule("calib", exp_pf, (), ()))),
                frozenset(p.split()[0] for p in exp_pf if p),
            )
        )
    return precomp


def merge_aux_rules_by_premises(rules: list[AuxRule]) -> list[dict]:
    """Losslessly merge 1-pt rules with bijectively isomorphic premises into multi-construct groups."""
    from ..compression.matching import build_match_options, extract_literals, find_match
    from ..compression.model import Rule

    r1 = [r for r in rules if not r.extra_aux]
    rk = [r for r in rules if r.extra_aux]
    by_prem: dict[tuple[str, ...], list[AuxRule]] = defaultdict(list)
    for r in r1:
        by_prem[r.premises].append(r)

    def _entry(r: AuxRule, construct: tuple[str, ...]) -> dict:
        return {
            "rule_id": r.rule_id,
            "aux_point": r.aux_point,
            "construct": list(construct),
            "support": r.support,
            "avg_triggers": r.avg_triggers,
            "reverse_solved": r.reverse_solved,
            "reverse_checked": r.reverse_checked,
            "yield_per_trigger": r.yield_per_trigger,
        }

    def _rename_construct(
        cons: tuple[str, ...], mapping: dict[str, str]
    ) -> tuple[str, ...]:
        return tuple(sorted(rename_fact(fact, mapping) for fact in cons))

    groups: list[tuple[tuple[str, ...], tuple, object, list[dict]]] = []
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for prems, rlist in sorted(by_prem.items(), key=lambda kv: -len(kv[1])):
        pts = {pt for f in prems for pt in point_names(f)}
        sig = (len(prems), len(pts), tuple(sorted(f.split()[0] for f in prems)))
        lits = extract_literals(Rule("p", prems, (), ()))
        opts = build_match_options(lits)
        matched_idx = -1
        witness: dict[str, str] = {}
        for idx in buckets[sig]:
            _, rlits, ropts, _ = groups[idx]
            w: dict[str, str] = {}
            if find_match(lits, ropts, witness=w, injective=True) and find_match(
                rlits, opts, injective=True
            ):
                matched_idx = idx
                witness = w
                break
        if matched_idx >= 0:
            entries = groups[matched_idx][3]
            for r in rlist:
                entries.append(_entry(r, _rename_construct(r.construct, witness)))
        else:
            buckets[sig].append(len(groups))
            groups.append((prems, lits, opts, [_entry(r, r.construct) for r in rlist]))

    payload: list[dict] = []
    for prems, _, _, entries in groups:
        if len(entries) == 1:
            e = dict(entries[0])
            e["premises"] = list(prems)
            payload.append(e)
        else:
            payload.append({"premises": list(prems), "constructs": entries})
    for r in rk:
        payload.append(asdict(r))
    return payload


def save_aux_rules(
    rules: list[AuxRule], path: Path, *, merge_premises: bool = True
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if merge_premises:
        payload = merge_aux_rules_by_premises(rules)
    else:
        payload = []
        for r in rules:
            d = asdict(r)
            if not r.extra_aux:
                d.pop("extra_aux", None)
            payload.append(d)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_aux_rules(path: Path) -> list[AuxRule]:
    raw = json.loads(path.read_text())
    out: list[AuxRule] = []
    for item in raw:
        prems = tuple(item["premises"])
        if "constructs" in item:
            for c in item["constructs"]:
                out.append(
                    AuxRule(
                        rule_id=c["rule_id"],
                        premises=prems,
                        aux_point=c["aux_point"],
                        construct=tuple(c["construct"]),
                        support=int(c.get("support", 0)),
                        avg_triggers=float(c.get("avg_triggers", 0.0)),
                        reverse_solved=int(c.get("reverse_solved", 0)),
                        reverse_checked=int(c.get("reverse_checked", 0)),
                        yield_per_trigger=float(c.get("yield_per_trigger", 0.0)),
                    )
                )
        else:
            out.append(
                AuxRule(
                    rule_id=item["rule_id"],
                    premises=prems,
                    aux_point=item["aux_point"],
                    construct=tuple(item["construct"]),
                    support=int(item.get("support", 0)),
                    avg_triggers=float(item.get("avg_triggers", 0.0)),
                    reverse_solved=int(item.get("reverse_solved", 0)),
                    reverse_checked=int(item.get("reverse_checked", 0)),
                    yield_per_trigger=float(item.get("yield_per_trigger", 0.0)),
                    extra_aux=tuple(
                        (ap, tuple(cs)) for ap, cs in item.get("extra_aux", ())
                    ),
                )
            )
    return out
