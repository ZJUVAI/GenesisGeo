"""Jacobian nullspace + Gauss-Newton counterexample filter for algebraic shortening."""

from __future__ import annotations

import numpy as np

from ...api import DDAR
from ..rules import is_point, parse_predicate
from ..runtime import check_statements

_FAST_RESIDUAL_CLS = getattr(DDAR, "FastResidualSystem", None)

_ZERO_RESIDUAL_TOL = 1e-10
_INITIAL_RESIDUAL_TOL = 1e-3
_GOAL_VIOLATION_TOL = 1e-3
_FD_STEP = 1e-6
_GN_STEPS = 5
_GN_TRIALS = ((1.0, 0.08), (-1.0, 0.08), (1.0, 0.25))


def _parse_spec(fact: str, point_index: dict[str, int]):
    kind, names = parse_predicate(fact)
    try:
        idx = tuple(point_index[name] for name in names)
    except KeyError:
        return None
    n = len(idx)
    if (
        (kind == "eqpoint" and n == 2)
        or (kind in {"coll", "midp"} and n == 3)
        or (kind in {"para", "perp", "cong", "cyclic"} and n == 4)
        or (kind == "circle" and n >= 3)
        or (kind in {"eqangle", "eqratio"} and n == 8)
        or (kind in {"simtri", "simtrir", "contri", "contrir"} and n == 6)
    ):
        return kind, idx
    return None


class _GroupedEvaluator:
    """Vectorized batch residual & Jacobian evaluator grouped by predicate kind."""

    def __init__(self, specs, n_pts: int) -> None:
        self.n_pts = n_pts
        self._cpp = (
            _FAST_RESIDUAL_CLS([(kind, list(idx)) for kind, idx in specs], n_pts)
            if _FAST_RESIDUAL_CLS is not None
            else None
        )
        if self._cpp is not None:
            self.empty = self._cpp.empty
            self._groups = []
            self._simtri_signs = None
            self._contri_signs = None
            return
        by_kind: dict[str, list[tuple[int, ...]]] = {}
        simtri_signs: list[float] = []
        contri_signs: list[float] = []
        for kind, idx in specs:
            if kind == "circle":
                cong_rows = by_kind.setdefault("cong", [])
                for pos in range(2, len(idx)):
                    cong_rows.append((idx[0], idx[1], idx[0], idx[pos]))
            elif kind in {"simtri", "simtrir"}:
                by_kind.setdefault("simtri", []).append(idx)
                simtri_signs.append(1.0 if kind == "simtri" else -1.0)
            elif kind in {"contri", "contrir"}:
                by_kind.setdefault("contri", []).append(idx)
                contri_signs.append(1.0 if kind == "contri" else -1.0)
            else:
                by_kind.setdefault(kind, []).append(idx)
        groups = []
        for kind, rows in by_kind.items():
            if rows:
                arr = np.asarray(rows, dtype=np.intp)
                groups.append((kind, tuple(arr[:, col] for col in range(arr.shape[1]))))
        self._groups = groups
        self._simtri_signs = (
            np.asarray(simtri_signs, dtype=np.float64)[:, None]
            if simtri_signs
            else None
        )
        self._contri_signs = (
            np.asarray(contri_signs, dtype=np.float64)[:, None]
            if contri_signs
            else None
        )
        self.empty = not self._groups

    def eval_batch(self, x_batch: np.ndarray) -> np.ndarray:
        if self._cpp is not None:
            return self._cpp.eval_batch(x_batch)
        if self.empty:
            return np.zeros((0, len(x_batch)), dtype=np.float64)
        pts = x_batch.reshape(-1, self.n_pts, 2)
        px = pts[..., 0].T
        py = pts[..., 1].T
        blocks = []

        for kind, cols in self._groups:
            if kind == "eqpoint":
                c0, c1 = cols
                blocks.append(px[c1] - px[c0])
                blocks.append(py[c1] - py[c0])
            elif kind == "coll":
                c0, c1, c2 = cols
                u0 = px[c1] - px[c0]
                u1 = py[c1] - py[c0]
                v0 = px[c2] - px[c0]
                v1 = py[c2] - py[c0]
                blocks.append(u0 * v1 - u1 * v0)
            elif kind == "midp":
                c0, c1, c2 = cols
                blocks.append(2.0 * px[c0] - px[c1] - px[c2])
                blocks.append(2.0 * py[c0] - py[c1] - py[c2])
            elif kind == "para":
                c0, c1, c2, c3 = cols
                u0 = px[c1] - px[c0]
                u1 = py[c1] - py[c0]
                v0 = px[c3] - px[c2]
                v1 = py[c3] - py[c2]
                blocks.append(u0 * v1 - u1 * v0)
            elif kind == "perp":
                c0, c1, c2, c3 = cols
                u0 = px[c1] - px[c0]
                u1 = py[c1] - py[c0]
                v0 = px[c3] - px[c2]
                v1 = py[c3] - py[c2]
                blocks.append(u0 * v0 + u1 * v1)
            elif kind == "cong":
                c0, c1, c2, c3 = cols
                d0x = px[c1] - px[c0]
                d0y = py[c1] - py[c0]
                d1x = px[c3] - px[c2]
                d1y = py[c3] - py[c2]
                blocks.append((d0x * d0x + d0y * d0y) - (d1x * d1x + d1y * d1y))
            elif kind == "cyclic":
                c0, c1, c2, c3 = cols
                s01x = px[c1] - px[c0]
                s01y = py[c1] - py[c0]
                s02x = px[c2] - px[c0]
                s02y = py[c2] - py[c0]
                s03x = px[c3] - px[c0]
                s03y = py[c3] - py[c0]
                q01 = s01x * s01x + s01y * s01y
                q02 = s02x * s02x + s02y * s02y
                q03 = s03x * s03x + s03y * s03y
                blocks.append(
                    q01 * (s02x * s03y - s02y * s03x)
                    - q02 * (s01x * s03y - s01y * s03x)
                    + q03 * (s01x * s02y - s01y * s02x)
                )
            elif kind == "eqangle":
                c0, c1, c2, c3, c4, c5, c6, c7 = cols
                u0 = px[c1] - px[c0]
                u1 = py[c1] - py[c0]
                v0 = px[c3] - px[c2]
                v1 = py[c3] - py[c2]
                w0 = px[c5] - px[c4]
                w1 = py[c5] - py[c4]
                z0 = px[c7] - px[c6]
                z1 = py[c7] - py[c6]
                blocks.append(
                    (u0 * v1 - u1 * v0) * (w0 * z0 + w1 * z1)
                    - (u0 * v0 + u1 * v1) * (w0 * z1 - w1 * z0)
                )
            elif kind == "eqratio":
                c0, c1, c2, c3, c4, c5, c6, c7 = cols
                d0x = px[c1] - px[c0]
                d0y = py[c1] - py[c0]
                d1x = px[c3] - px[c2]
                d1y = py[c3] - py[c2]
                d2x = px[c5] - px[c4]
                d2y = py[c5] - py[c4]
                d3x = px[c7] - px[c6]
                d3y = py[c7] - py[c6]
                blocks.append(
                    (d0x * d0x + d0y * d0y) * (d3x * d3x + d3y * d3y)
                    - (d1x * d1x + d1y * d1y) * (d2x * d2x + d2y * d2y)
                )
            elif kind == "simtri":
                c0, c1, c2, c3, c4, c5 = cols
                ux = px[c1] - px[c0]
                uy = py[c1] - py[c0]
                vx = px[c2] - px[c0]
                vy = self._simtri_signs * (py[c2] - py[c0])
                bux = px[c4] - px[c3]
                buy = py[c4] - py[c3]
                bvx = px[c5] - px[c3]
                bvy = py[c5] - py[c3]
                blocks.append((bux * vx - buy * vy) - (bvx * ux - bvy * uy))
                blocks.append((bux * vy + buy * vx) - (bvx * uy + bvy * ux))
            elif kind == "contri":
                c0, c1, c2, c3, c4, c5 = cols
                u0 = px[c1] - px[c0]
                u1 = py[c1] - py[c0]
                v0 = px[c2] - px[c0]
                v1 = py[c2] - py[c0]
                bu0 = px[c4] - px[c3]
                bu1 = py[c4] - py[c3]
                bv0 = px[c5] - px[c3]
                bv1 = py[c5] - py[c3]
                d12x = px[c2] - px[c1]
                d12y = py[c2] - py[c1]
                d45x = px[c5] - px[c4]
                d45y = py[c5] - py[c4]
                blocks.append((u0 * u0 + u1 * u1) - (bu0 * bu0 + bu1 * bu1))
                blocks.append((v0 * v0 + v1 * v1) - (bv0 * bv0 + bv1 * bv1))
                blocks.append((d12x * d12x + d12y * d12y) - (d45x * d45x + d45y * d45y))
                blocks.append(
                    (u0 * v1 - u1 * v0) - self._contri_signs * (bu0 * bv1 - bu1 * bv0)
                )
        return np.vstack(blocks) if len(blocks) > 1 else blocks[0]

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        if self._cpp is not None:
            return self._cpp.jacobian(x, _FD_STEP)
        if self.empty:
            return np.zeros((0, len(x)), dtype=np.float64)
        dim = len(x)
        x_fd = np.broadcast_to(x, (2 * dim, dim)).copy()
        idx = np.arange(dim)
        x_fd[2 * idx, idx] += _FD_STEP
        x_fd[2 * idx + 1, idx] -= _FD_STEP
        vals = self.eval_batch(x_fd)
        return (vals[:, 0::2] - vals[:, 1::2]) / (2.0 * _FD_STEP)


def _compiled_specs(statements, point_index):
    specs = []
    for fact in statements:
        spec = _parse_spec(fact, point_index)
        if spec is None:
            return None
        specs.append(spec)
    return specs


def _compiled_predicates(statements, point_index):
    """Compile smooth residual evaluators over batched point coordinates (B, N, 2)."""
    compiled = []
    for fact in statements:
        kind, names = parse_predicate(fact)
        try:
            idx = tuple(point_index[name] for name in names)
        except KeyError:
            return None
        evaluator = _make_evaluator(kind, idx)
        if evaluator is None:
            return None
        compiled.append((fact, evaluator))
    return compiled


def _make_evaluator(kind: str, idx: tuple[int, ...]):
    n = len(idx)

    def seg(pts, a: int, b: int):
        return pts[..., idx[b], :] - pts[..., idx[a], :]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    def dot(u, v):
        return u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1]

    def sq(pts, a: int, b: int):
        d = seg(pts, a, b)
        return dot(d, d)

    if kind == "eqpoint" and n == 2:
        return lambda pts: (
            pts[..., idx[1], 0] - pts[..., idx[0], 0],
            pts[..., idx[1], 1] - pts[..., idx[0], 1],
        )
    if kind == "coll" and n == 3:
        return lambda pts: (cross(seg(pts, 0, 1), seg(pts, 0, 2)),)
    if kind == "midp" and n == 3:
        return lambda pts: (
            2.0 * pts[..., idx[0], 0] - pts[..., idx[1], 0] - pts[..., idx[2], 0],
            2.0 * pts[..., idx[0], 1] - pts[..., idx[1], 1] - pts[..., idx[2], 1],
        )
    if kind == "para" and n == 4:
        return lambda pts: (cross(seg(pts, 0, 1), seg(pts, 2, 3)),)
    if kind == "perp" and n == 4:
        return lambda pts: (dot(seg(pts, 0, 1), seg(pts, 2, 3)),)
    if kind == "cong" and n == 4:
        return lambda pts: (sq(pts, 0, 1) - sq(pts, 2, 3),)
    if kind == "cyclic" and n == 4:
        return lambda pts: (
            (
                sq(pts, 0, 1) * cross(seg(pts, 0, 2), seg(pts, 0, 3))
                - sq(pts, 0, 2) * cross(seg(pts, 0, 1), seg(pts, 0, 3))
                + sq(pts, 0, 3) * cross(seg(pts, 0, 1), seg(pts, 0, 2))
            ),
        )
    if kind == "circle" and n >= 3:
        return lambda pts: tuple(sq(pts, 0, 1) - sq(pts, 0, i) for i in range(2, n))
    if kind == "eqangle" and n == 8:
        return lambda pts: (
            (
                cross(seg(pts, 0, 1), seg(pts, 2, 3))
                * dot(seg(pts, 4, 5), seg(pts, 6, 7))
                - dot(seg(pts, 0, 1), seg(pts, 2, 3))
                * cross(seg(pts, 4, 5), seg(pts, 6, 7))
            ),
        )
    if kind == "eqratio" and n == 8:
        return lambda pts: (
            sq(pts, 0, 1) * sq(pts, 6, 7) - sq(pts, 2, 3) * sq(pts, 4, 5),
        )
    if kind in {"simtri", "simtrir"} and n == 6:
        sign = 1.0 if kind == "simtri" else -1.0

        def eval_simtri(pts):
            u = seg(pts, 0, 1)
            v = seg(pts, 0, 2)
            big_u = seg(pts, 3, 4)
            big_v = seg(pts, 3, 5)
            vx, vy = v[..., 0], sign * v[..., 1]
            left0 = big_u[..., 0] * vx - big_u[..., 1] * vy
            left1 = big_u[..., 0] * vy + big_u[..., 1] * vx
            right0 = big_v[..., 0] * u[..., 0] - big_v[..., 1] * u[..., 1]
            right1 = big_v[..., 0] * u[..., 1] + big_v[..., 1] * u[..., 0]
            return left0 - right0, left1 - right1

        return eval_simtri
    if kind in {"contri", "contrir"} and n == 6:
        sign = 1.0 if kind == "contri" else -1.0

        def eval_contri(pts):
            c1 = cross(seg(pts, 0, 1), seg(pts, 0, 2))
            c2 = cross(seg(pts, 3, 4), seg(pts, 3, 5))
            return (
                sq(pts, 0, 1) - sq(pts, 3, 4),
                sq(pts, 0, 2) - sq(pts, 3, 5),
                sq(pts, 1, 2) - sq(pts, 4, 5),
                c1 - sign * c2,
            )

        return eval_contri
    return None


def _normalize_points(points, needed_names):
    if not points or not needed_names:
        return None
    coord_map = {}
    for name, x, y in points:
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        coord_map[name] = (float(x), float(y))
    if not needed_names <= coord_map.keys():
        return None
    names = sorted(needed_names)
    raw = np.array([coord_map[name] for name in names], dtype=np.float64)
    center = raw.mean(axis=0)
    shifted = raw - center
    scale = float(max(np.linalg.norm(shifted, axis=1).max(initial=0.0), 1e-9))
    x0 = (shifted / scale).reshape(-1)
    point_index = {name: i for i, name in enumerate(names)}
    return names, point_index, x0, center, scale


def _eval_batch(compiled, x_batch: np.ndarray, n_pts: int) -> np.ndarray:
    if isinstance(compiled, _GroupedEvaluator):
        return compiled.eval_batch(x_batch)
    pts = x_batch.reshape(-1, n_pts, 2)
    rows = []
    for _, evaluator in compiled:
        rows.extend(evaluator(pts))
    if not rows:
        return np.zeros((0, len(x_batch)), dtype=np.float64)
    return np.stack(rows, axis=0)


def _jacobian(compiled, x: np.ndarray, n_pts: int) -> np.ndarray:
    if isinstance(compiled, _GroupedEvaluator):
        return compiled.jacobian(x)
    if not compiled:
        return np.zeros((0, len(x)), dtype=np.float64)
    dim = len(x)
    x_fd = np.broadcast_to(x, (2 * dim, dim)).copy()
    idx = np.arange(dim)
    x_fd[2 * idx, idx] += _FD_STEP
    x_fd[2 * idx + 1, idx] -= _FD_STEP
    vals = _eval_batch(compiled, x_fd, n_pts)
    return (vals[:, 0::2] - vals[:, 1::2]) / (2.0 * _FD_STEP)


def _eval_slices(compiled, x_batch: np.ndarray, n_pts: int):
    pts = x_batch.reshape(-1, n_pts, 2)
    rows = []
    slices = []
    offset = 0
    for fact, evaluator in compiled:
        res = evaluator(pts)
        rows.extend(res)
        slices.append((fact, offset, offset + len(res)))
        offset += len(res)
    arr = (
        np.stack(rows, axis=0)
        if rows
        else np.zeros((0, len(x_batch)), dtype=np.float64)
    )
    return arr, slices


def _jacobian_with_slices(compiled, x: np.ndarray, n_pts: int):
    if not compiled:
        return np.zeros((0, len(x)), dtype=np.float64), []
    dim = len(x)
    x_fd = np.broadcast_to(x, (2 * dim, dim)).copy()
    idx = np.arange(dim)
    x_fd[2 * idx, idx] += _FD_STEP
    x_fd[2 * idx + 1, idx] -= _FD_STEP
    vals, slices = _eval_slices(compiled, x_fd, n_pts)
    return (vals[:, 0::2] - vals[:, 1::2]) / (2.0 * _FD_STEP), slices


def _similarity_gauge_basis(x0: np.ndarray, n_pts: int) -> np.ndarray:
    dim = len(x0)
    coords = x0.reshape(n_pts, 2)
    tx = np.zeros((n_pts, 2), dtype=np.float64)
    tx[:, 0] = 1.0
    ty = np.zeros((n_pts, 2), dtype=np.float64)
    ty[:, 1] = 1.0
    rot = np.empty((n_pts, 2), dtype=np.float64)
    rot[:, 0] = -coords[:, 1]
    rot[:, 1] = coords[:, 0]
    raw = np.column_stack([tx.reshape(dim), ty.reshape(dim), x0, rot.reshape(dim)])
    q, r = np.linalg.qr(raw, mode="reduced")
    keep = np.abs(np.diag(r)) > 1e-9
    return q[:, keep]


def _orthonormal_complement(cols: np.ndarray, exclude: np.ndarray) -> np.ndarray:
    if exclude.shape[1] > 0:
        eq, er = np.linalg.qr(exclude, mode="reduced")
        eq = eq[:, np.abs(np.diag(er)) > 1e-9]
        if eq.shape[1] > 0:
            cols = cols - eq @ (eq.T @ cols)
    norms = np.linalg.norm(cols, axis=0)
    keep = norms > 1e-6
    if not np.any(keep):
        return np.zeros((cols.shape[0], 0), dtype=np.float64)
    q, r = np.linalg.qr(cols[:, keep], mode="reduced")
    return q[:, np.abs(np.diag(r)) > 1e-6]


def _nullspace_directions(
    jac_ret: np.ndarray,
    jac_goal: np.ndarray,
    ret_compiled,
    goal_compiled,
    x0: np.ndarray,
    n_pts: int,
    *,
    nonlinear_directions: int = 0,
    skip_linear: bool = False,
    gauge_basis: np.ndarray | None = None,
):
    dim = len(x0)
    if jac_goal.shape[0] == 0:
        return []
    if jac_ret.shape[0] == 0:
        null = np.eye(dim, dtype=np.float64)
    else:
        _, s, vt = np.linalg.svd(jac_ret, full_matrices=True)
        tol = max(1e-8 * float(s[0]), 1e-10) if s.size else 1e-10
        rank = int(np.sum(s > tol))
        if rank >= dim:
            return []
        null = vt[rank:].T
    directions = []
    linear_dir = None
    projected = jac_goal @ null
    if np.linalg.norm(projected) > 1e-7:
        _, _, pv = np.linalg.svd(projected, full_matrices=False)
        v = null @ pv[0]
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            linear_dir = v / norm
            if not skip_linear:
                directions.append(linear_dir)
    if nonlinear_directions > 0 and null.shape[1] > 0:
        exclude = (
            gauge_basis
            if gauge_basis is not None
            else _similarity_gauge_basis(x0, n_pts)
        )
        if linear_dir is not None:
            exclude = np.column_stack([exclude, linear_dir])
        basis = _orthonormal_complement(null, exclude)
        if basis.shape[1] > 0:
            cand = basis.T
            trial = x0[None, :] + 0.15 * cand
            goal_eval = _eval_batch(goal_compiled, trial, n_pts)
            goal_vals = (
                np.max(np.abs(goal_eval), axis=0)
                if goal_eval.shape[0] > 0
                else np.zeros(len(cand), dtype=np.float64)
            )
            ret_eval = _eval_batch(ret_compiled, trial, n_pts)
            ret_vals = (
                np.max(np.abs(ret_eval), axis=0)
                if ret_eval.shape[0] > 0
                else np.zeros(len(cand), dtype=np.float64)
            )
            ranked = sorted(
                (
                    idx
                    for idx in range(len(cand))
                    if goal_vals[idx] > 1e-10 or ret_vals[idx] > 1e-10
                ),
                key=lambda idx: (
                    goal_vals[idx] > 1e-10,
                    float(goal_vals[idx]),
                    float(ret_vals[idx]),
                ),
                reverse=True,
            )
            for idx in ranked[:nonlinear_directions]:
                directions.append(cand[idx])
    return directions


def _confirm_with_ddar(
    proposal, names, x: np.ndarray, center: np.ndarray, scale: float
) -> bool:
    unscaled = x.reshape(-1, 2) * scale + center
    if not np.all(np.isfinite(unscaled)):
        return False
    row = {
        "points": [
            {"name": name, "x": float(px), "y": float(py)}
            for name, (px, py) in zip(names, unscaled, strict=True)
        ]
    }
    obligations = (*proposal.premises, *proposal.guards)
    if obligations and not all(check_statements(row, obligations)):
        return False
    return not all(check_statements(row, proposal.conclusions))


def _search_counterexample(
    proposal,
    names,
    x0,
    center,
    scale,
    ret_compiled,
    goal_compiled,
    jac_ret,
    jac_goal,
    *,
    nonlinear_directions: int = 0,
    skip_linear: bool = False,
    gauge_basis: np.ndarray | None = None,
) -> bool:
    n_pts = len(names)
    if (
        isinstance(ret_compiled, _GroupedEvaluator)
        and isinstance(goal_compiled, _GroupedEvaluator)
        and ret_compiled._cpp is not None
        and goal_compiled._cpp is not None
        and hasattr(ret_compiled._cpp, "search_counterexample_trials")
    ):
        gb = (
            gauge_basis
            if gauge_basis is not None
            else (
                _similarity_gauge_basis(x0, n_pts)
                if nonlinear_directions > 0
                else np.empty((len(x0), 0), dtype=np.float64)
            )
        )
        for cand_x in ret_compiled._cpp.search_counterexample_trials(
            x0,
            jac_ret,
            jac_goal,
            goal_compiled._cpp,
            gb,
            nonlinear_directions,
            skip_linear,
            _GN_STEPS,
            _ZERO_RESIDUAL_TOL,
            _GOAL_VIOLATION_TOL,
        ):
            if _confirm_with_ddar(proposal, names, cand_x, center, scale):
                return True
        return False
    directions = _nullspace_directions(
        jac_ret,
        jac_goal,
        ret_compiled,
        goal_compiled,
        x0,
        n_pts,
        nonlinear_directions=nonlinear_directions,
        skip_linear=skip_linear,
        gauge_basis=gauge_basis,
    )
    if not directions:
        return False
    if (
        isinstance(ret_compiled, _GroupedEvaluator)
        and isinstance(goal_compiled, _GroupedEvaluator)
        and ret_compiled._cpp is not None
        and goal_compiled._cpp is not None
        and hasattr(ret_compiled._cpp, "gauss_newton_trials")
    ):
        dirs_arr = np.asarray(directions, dtype=np.float64)
        for cand_x in ret_compiled._cpp.gauss_newton_trials(
            x0,
            dirs_arr,
            goal_compiled._cpp,
            _GN_STEPS,
            _ZERO_RESIDUAL_TOL,
            _GOAL_VIOLATION_TOL,
        ):
            if _confirm_with_ddar(proposal, names, cand_x, center, scale):
                return True
        return False
    for direction in directions:
        for sign, step in _GN_TRIALS:
            x = x0 + step * (sign * direction)
            converged = True
            prev_res = None
            jac_x = None
            for it in range(_GN_STEPS):
                f_ret = _eval_batch(ret_compiled, x[None, :], n_pts)[:, 0]
                if f_ret.size == 0:
                    break
                max_res = float(np.max(np.abs(f_ret)))
                if max_res < _ZERO_RESIDUAL_TOL:
                    break
                if not np.isfinite(max_res) or max_res > 1.0:
                    converged = False
                    break
                if (
                    jac_x is None
                    or it % 2 == 0
                    or prev_res is None
                    or max_res >= 0.5 * prev_res
                ):
                    jac_x = _jacobian(ret_compiled, x, n_pts)
                delta, *_ = np.linalg.lstsq(jac_x, f_ret, rcond=1e-10)
                if not np.all(np.isfinite(delta)) or np.linalg.norm(delta) > 2.0:
                    converged = False
                    break
                x = x - delta
                prev_res = max_res
            else:
                f_ret = _eval_batch(ret_compiled, x[None, :], n_pts)[:, 0]
                converged = f_ret.size == 0 or float(np.max(np.abs(f_ret))) < 1e-9
            if not converged:
                continue
            f_goal = _eval_batch(goal_compiled, x[None, :], n_pts)[:, 0]
            if float(np.max(np.abs(f_goal))) <= _GOAL_VIOLATION_TOL:
                continue
            if _confirm_with_ddar(proposal, names, x, center, scale):
                return True
    return False


class RuleCounterexampleFilter:
    """Cache point normalization and per-premise Jacobians for repeated shortening checks."""

    def __init__(self, rule, points) -> None:
        self.rule = rule
        self._raw_points = points
        self._ready = False
        self._essential_ready = False
        self._names = ()
        self._x0 = None
        self._center = None
        self._scale = 1.0
        self._goal_compiled = None
        self._jac_goal = None
        self._gauge_basis = None
        self._fact_data = {}
        self._fact_specs = {}
        self._linear_checked: set[frozenset[str]] = set()
        self._checked_level: dict[frozenset[str], int] = {}

        if not rule.conclusions or not points:
            return
        needed = {
            pt
            for fact in (*rule.premises, *rule.guards, *rule.conclusions)
            for pt in parse_predicate(fact)[1]
            if is_point(pt)
        }
        normalized = _normalize_points(points, needed)
        if normalized is None:
            return
        names, point_index, x0, center, scale = normalized
        goal_specs = _compiled_specs(rule.conclusions, point_index)
        if goal_specs is None:
            return

        n_pts = len(names)
        self._ready = True
        self._names = names
        self._x0 = x0
        self._center = center
        self._scale = scale
        self._goal_compiled = _GroupedEvaluator(goal_specs, n_pts)
        self._jac_goal = self._goal_compiled.jacobian(x0)
        self._gauge_basis = _similarity_gauge_basis(x0, n_pts)

        compilable = []
        for fact in dict.fromkeys(rule.premises):
            spec = _parse_spec(fact, point_index)
            parsed_eval = _compiled_predicates((fact,), point_index)
            if spec is not None and parsed_eval is not None:
                self._fact_specs[fact] = spec
                compilable.append(parsed_eval[0])
        if compilable:
            init_vals, slices = _eval_slices(compilable, x0[None, :], n_pts)
            jac_all, _ = _jacobian_with_slices(compilable, x0, n_pts)
            for (fact, fact_ev), (_, start, end) in zip(
                compilable, slices, strict=True
            ):
                row_slice = init_vals[start:end, 0]
                init_ok = (
                    row_slice.size == 0
                    or float(np.max(np.abs(row_slice))) <= _INITIAL_RESIDUAL_TOL
                )
                self._fact_data[fact] = (fact_ev, init_ok, jac_all[start:end])

        self._essential_ready = (
            len(rule.premises) > 1
            and all(fact in self._fact_data for fact in rule.premises)
            and all(self._fact_data[fact][1] for fact in rule.premises)
        )

    def essential_premises(self) -> set[str]:
        """Identify premises whose individual removal admits a verified counterexample."""
        if not self._essential_ready:
            return set()
        head_pts = {
            pt
            for p in self.rule.conclusions
            for pt in parse_predicate(p)[1]
            if is_point(pt)
        }
        essential = set()
        premises = self.rule.premises
        dim = len(self._x0)
        n_pts = len(self._names)
        for idx, fact in enumerate(premises):
            retained = tuple(p for j, p in enumerate(premises) if j != idx)
            # If dropping this premise leaves a required head point unbound,
            # no superset drop can pass is_valid_shortening.
            bound = {
                pt for p in retained for pt in parse_predicate(p)[1] if is_point(pt)
            }
            if not head_pts <= bound:
                essential.add(fact)
                continue
            proposal = self.rule._replace(
                premises=retained,
                guards=tuple(
                    guard
                    for guard in self.rule.guards
                    if bound.issuperset(
                        pt for pt in parse_predicate(guard)[1] if is_point(pt)
                    )
                ),
            )
            ret_compiled = _GroupedEvaluator(
                [self._fact_specs[p] for p in retained], n_pts
            )
            jac_blocks = [
                self._fact_data[p][2]
                for p in retained
                if self._fact_data[p][2].shape[0] > 0
            ]
            jac_ret = (
                np.vstack(jac_blocks)
                if jac_blocks
                else np.zeros((0, dim), dtype=np.float64)
            )
            if _search_counterexample(
                proposal,
                self._names,
                self._x0,
                self._center,
                self._scale,
                ret_compiled,
                self._goal_compiled,
                jac_ret,
                self._jac_goal,
            ):
                essential.add(fact)
            else:
                prem_key = frozenset(retained)
                self._linear_checked.add(prem_key)
                self._checked_level[prem_key] = max(
                    self._checked_level.get(prem_key, -1), 0
                )
        return essential

    def has_counterexample(self, proposal, *, nonlinear_directions: int = 0) -> bool:
        """Return True if a DDAR-verified counterexample refutes `proposal`."""
        if not self._ready or not proposal.conclusions:
            return False
        prem_key = frozenset(proposal.premises)
        if self._checked_level.get(prem_key, -1) >= nonlinear_directions:
            return False
        if not all(fact in self._fact_data for fact in proposal.premises):
            found = has_counterexample(
                self.rule,
                proposal,
                self._raw_points,
                nonlinear_directions=nonlinear_directions,
            )
            if not found:
                self._linear_checked.add(prem_key)
                self._checked_level[prem_key] = max(
                    self._checked_level.get(prem_key, -1), nonlinear_directions
                )
            return found
        if not all(self._fact_data[fact][1] for fact in proposal.premises):
            return False
        n_pts = len(self._names)
        ret_compiled = _GroupedEvaluator(
            [self._fact_specs[fact] for fact in proposal.premises], n_pts
        )
        jac_blocks = [
            self._fact_data[fact][2]
            for fact in proposal.premises
            if self._fact_data[fact][2].shape[0] > 0
        ]
        jac_ret = (
            np.vstack(jac_blocks)
            if jac_blocks
            else np.zeros((0, len(self._x0)), dtype=np.float64)
        )
        skip_linear = nonlinear_directions > 0 and prem_key in self._linear_checked
        found = _search_counterexample(
            proposal,
            self._names,
            self._x0,
            self._center,
            self._scale,
            ret_compiled,
            self._goal_compiled,
            jac_ret,
            self._jac_goal,
            nonlinear_directions=nonlinear_directions,
            skip_linear=skip_linear,
            gauge_basis=self._gauge_basis,
        )
        if not found:
            self._linear_checked.add(prem_key)
            self._checked_level[prem_key] = max(
                self._checked_level.get(prem_key, -1), nonlinear_directions
            )
        return found


def has_counterexample(
    original, proposal, points, *, nonlinear_directions: int = 0
) -> bool:
    """Return True if a DDAR-verified counterexample refutes `proposal`."""
    del original
    if not proposal.conclusions or not points:
        return False
    needed = {
        pt
        for fact in (*proposal.premises, *proposal.guards, *proposal.conclusions)
        for pt in parse_predicate(fact)[1]
        if is_point(pt)
    }
    normalized = _normalize_points(points, needed)
    if normalized is None:
        return False
    names, point_index, x0, center, scale = normalized
    n_pts = len(names)
    ret_specs = _compiled_specs(proposal.premises, point_index)
    goal_specs = _compiled_specs(proposal.conclusions, point_index)
    if ret_specs is None or goal_specs is None:
        return False
    ret_compiled = _GroupedEvaluator(ret_specs, n_pts)
    goal_compiled = _GroupedEvaluator(goal_specs, n_pts)
    init_vals = ret_compiled.eval_batch(x0[None, :])
    if init_vals.size and float(np.max(np.abs(init_vals))) > _INITIAL_RESIDUAL_TOL:
        return False
    jac_ret = ret_compiled.jacobian(x0)
    jac_goal = goal_compiled.jacobian(x0)
    return _search_counterexample(
        proposal,
        names,
        x0,
        center,
        scale,
        ret_compiled,
        goal_compiled,
        jac_ret,
        jac_goal,
        nonlinear_directions=nonlinear_directions,
    )


def essential_premises(rule, points) -> set[str]:
    """Identify premises whose individual removal admits a verified counterexample."""
    return RuleCounterexampleFilter(rule, points).essential_premises()
