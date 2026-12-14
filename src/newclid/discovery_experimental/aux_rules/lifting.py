"""Pass T2-3: spectator parent lifting for Tier-2 aux rules."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256

from ..extraction import point_names
from ..rules import canonical_point_names
from .geometry import PointCoord
from .model import (
    AuxRule,
    precompile_calib_diagrams as _precompile_calib_diagrams,
    rename_fact as _rename_fact,
)


def _canonicalize_full_aux_rule(
    prems: tuple[str, ...],
    steps: list[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]]:
    """Canonicalize an arbitrary 1-pt or k-pt rule after dropping a spectator premise."""
    ax_set = {ax for ax, _ in steps}
    ren = canonical_point_names(tuple(sorted(prems)), None)
    if ren is None:
        pts = sorted({p for f in prems for p in point_names(f)} - ax_set)
        ren = {p: f"p{i}" for i, p in enumerate(pts)}
    non_aux = sorted(k for k in ren if k not in ax_set)
    order = sorted(non_aux, key=lambda k: ren[k])
    ren2 = {k: f"p{i}" for i, k in enumerate(order)}
    for i, (ax, _) in enumerate(steps):
        ren2[ax] = f"x{i}"

    ren_prems = tuple(sorted({_rename_fact(p, ren2) for p in prems}))
    ren_steps = tuple(
        (f"x{i}", tuple(sorted({_rename_fact(c, ren2) for c in cons})))
        for i, (_, cons) in enumerate(steps)
    )
    return ren_prems, ren_steps


def _init_lift_calib_state(raw_state):
    calib_diagrams, is_multi = raw_state
    return _precompile_calib_diagrams(calib_diagrams), is_multi


def _eval_lift_probes_chunk(probes, state) -> list[tuple[str, float]]:
    from .runtime import match_aux_rule, match_multi_point_aux_rule

    precomp, is_multi = state
    n_calib = max(len(precomp), 1)
    fn = match_multi_point_aux_rule if is_multi else match_aux_rule
    out: list[tuple[str, float]] = []
    for probe in probes:
        tot_hits = sum(
            len(
                fn(
                    probe,
                    pf,
                    co,
                    tgt_opts=opts,
                    prob_kinds=pk,
                    max_hits=16,
                    match_budget=128,
                )
            )
            for pf, co, opts, pk in precomp
        )
        out.append((probe.rule_id, tot_hits / n_calib))
    return out


def _spectator_parent_lifting(
    one_pt: list[AuxRule],
    multi_pt: list[AuxRule],
    calib_diagrams: list[tuple[list[str], dict[str, PointCoord]]],
    *,
    workers: int = 1,
) -> tuple[list[AuxRule], list[AuxRule]]:
    """Pass T2-3: Cost-aware dangling-spectator premise lifting for both 1-pt and k-pt."""
    from ..ray_backend import is_ray_enabled, ray_map_chunks
    from .miner import AuxRule

    if not calib_diagrams:
        return one_pt, multi_pt

    use_ray = is_ray_enabled() and workers > 1
    precomp = None if use_ray else _precompile_calib_diagrams(calib_diagrams)

    def _lift_list(rules: list[AuxRule], *, is_multi: bool) -> list[AuxRule]:
        nonlocal precomp
        cur = list(rules)
        base_cap = 0.50 if is_multi else 1.00
        for _ in range(3):
            existing_sigs = {
                _canonicalize_full_aux_rule(
                    r.premises,
                    [(r.aux_point, r.construct)] + list(r.extra_aux),
                )
                for r in cur
            }
            parent_groups: dict[
                tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]],
                list[int],
            ] = defaultdict(list)
            subsumed_by_existing: set[int] = set()

            for idx, r in enumerate(cur):
                if len(r.premises) <= 1:
                    continue
                steps = [(r.aux_point, r.construct)] + list(r.extra_aux)
                ax_set = {ax for ax, _ in steps}
                anchors = {
                    pt for _, cons in steps for f in cons for pt in point_names(f)
                } - ax_set
                deg = Counter(pt for f in r.premises for pt in point_names(f))
                cands = []
                for p_drop in r.premises:
                    p_pts = point_names(p_drop)
                    if not any(deg[pt] == 1 and pt not in anchors for pt in p_pts):
                        continue
                    rem = tuple(f for f in r.premises if f != p_drop)
                    rem_pts = {pt for f in rem for pt in point_names(f)}
                    if not (anchors <= rem_pts):
                        continue
                    cands.append(_canonicalize_full_aux_rule(rem, steps))
                if not cands:
                    continue
                if any(sig in existing_sigs for sig in cands):
                    subsumed_by_existing.add(idx)
                    continue
                for sig in set(cands):
                    parent_groups[sig].append(idx)

            def _make_probe(
                p_prems: tuple[str, ...],
                p_steps: tuple[tuple[str, tuple[str, ...]], ...],
                support: int = 1,
            ) -> AuxRule:
                ax0, cons0 = p_steps[0]
                extra = tuple((ax, tuple(cs)) for ax, cs in p_steps[1:])
                rid_prefix = f"aux{len(p_steps)}_" if is_multi else "aux_"
                rid_hash = sha256(
                    f"{','.join(p_prems)}=>{p_steps}".encode()
                ).hexdigest()[: 16 if not is_multi else 12]
                return AuxRule(
                    rule_id=f"{rid_prefix}{rid_hash}",
                    premises=p_prems,
                    aux_point=ax0,
                    construct=cons0,
                    extra_aux=extra,
                    support=support,
                )

            lifted: list[AuxRule] = []
            removed: set[int] = set(subsumed_by_existing)
            ordered_groups = sorted(parent_groups.items(), key=lambda x: -len(x[1]))
            # Pre-evaluate all candidate parent probes in parallel on Ray when available.
            parent_t_map: dict[str, float] = {}
            if use_ray and len(ordered_groups) > 32:
                all_probes = [
                    _make_probe(p_prems, p_steps)
                    for (p_prems, p_steps), _ in ordered_groups
                ]
                n_ch = min(workers, len(all_probes))
                chunks = [all_probes[i::n_ch] for i in range(n_ch)]
                for batch_res in ray_map_chunks(
                    _eval_lift_probes_chunk,
                    chunks,
                    workers=workers,
                    state=(calib_diagrams, is_multi),
                    state_init=_init_lift_calib_state,
                    pass_state=True,
                    ordered=False,
                ):
                    for rid_p, pt_val in batch_res:
                        parent_t_map[rid_p] = pt_val

            for (p_prems, p_steps), idxs in ordered_groups:
                active = [i for i in idxs if i not in removed]
                if not active:
                    continue
                clones = [cur[i] for i in active]
                clones_sum_t = sum(r.avg_triggers for r in clones)
                allowed_t = min(
                    4.0,
                    max(
                        base_cap if len(active) >= 2 else (0.50 if is_multi else 0.80),
                        clones_sum_t * (1.20 if len(active) >= 2 else 1.05) + 0.01,
                    ),
                )
                probe = _make_probe(
                    p_prems, p_steps, support=sum(r.support for r in clones)
                )
                if probe.rule_id in parent_t_map:
                    parent_t = parent_t_map[probe.rule_id]
                else:
                    if precomp is None:
                        precomp = _precompile_calib_diagrams(calib_diagrams)
                    parent_t = _eval_lift_probes_chunk([probe], (precomp, is_multi))[0][
                        1
                    ]
                if parent_t <= allowed_t:
                    rev_solved = sum(r.reverse_solved for r in clones)
                    rev_checked = sum(r.reverse_checked for r in clones)
                    ypt = (rev_solved / max(rev_checked, 1)) / max(parent_t, 0.25)
                    lifted.append(
                        AuxRule(
                            rule_id=probe.rule_id,
                            premises=p_prems,
                            aux_point=probe.aux_point,
                            construct=probe.construct,
                            extra_aux=probe.extra_aux,
                            support=probe.support,
                            avg_triggers=round(parent_t, 4),
                            reverse_solved=rev_solved,
                            reverse_checked=rev_checked,
                            yield_per_trigger=round(ypt, 4),
                        )
                    )
                    removed.update(active)

            if not removed and not lifted:
                break
            cur = lifted + [r for i, r in enumerate(cur) if i not in removed]
        return cur

    return _lift_list(one_pt, is_multi=False), _lift_list(multi_pt, is_multi=True)
