#ifndef DDAR_NUMERICAL_FILTER_HPP
#define DDAR_NUMERICAL_FILTER_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

class FastResidualSystem
{
public:
    enum Kind : uint8_t
    {
        EQPOINT = 0,
        COLL = 1,
        MIDP = 2,
        PARA = 3,
        PERP = 4,
        CONG = 5,
        CYCLIC = 6,
        EQANGLE = 7,
        EQRATIO = 8,
        SIMTRI = 9,
        CONTRI = 10,
    };

    struct Term
    {
        Kind kind;
        double sign;
        std::array<int, 8> idx;
    };

    FastResidualSystem(const std::vector<std::pair<std::string, std::vector<int>>> &specs, int n_pts)
        : _n_pts(n_pts), _n_rows(0)
    {
        _terms.reserve(specs.size() * 2);
        for (const auto &[kind_s, idx] : specs)
        {
            if (kind_s == "circle" && idx.size() >= 3)
            {
                for (size_t pos = 2; pos < idx.size(); ++pos)
                {
                    Term t{CONG, 1.0, {idx[0], idx[1], idx[0], idx[pos], 0, 0, 0, 0}};
                    _terms.push_back(t);
                    _n_rows += 1;
                }
                continue;
            }
            Term t{EQPOINT, 1.0, {0, 0, 0, 0, 0, 0, 0, 0}};
            for (size_t i = 0; i < idx.size() && i < 8; ++i)
                t.idx[i] = idx[i];
            if (kind_s == "eqpoint" && idx.size() == 2)
            {
                t.kind = EQPOINT;
                _n_rows += 2;
            }
            else if (kind_s == "coll" && idx.size() == 3)
            {
                t.kind = COLL;
                _n_rows += 1;
            }
            else if (kind_s == "midp" && idx.size() == 3)
            {
                t.kind = MIDP;
                _n_rows += 2;
            }
            else if (kind_s == "para" && idx.size() == 4)
            {
                t.kind = PARA;
                _n_rows += 1;
            }
            else if (kind_s == "perp" && idx.size() == 4)
            {
                t.kind = PERP;
                _n_rows += 1;
            }
            else if (kind_s == "cong" && idx.size() == 4)
            {
                t.kind = CONG;
                _n_rows += 1;
            }
            else if (kind_s == "cyclic" && idx.size() == 4)
            {
                t.kind = CYCLIC;
                _n_rows += 1;
            }
            else if (kind_s == "eqangle" && idx.size() == 8)
            {
                t.kind = EQANGLE;
                _n_rows += 1;
            }
            else if (kind_s == "eqratio" && idx.size() == 8)
            {
                t.kind = EQRATIO;
                _n_rows += 1;
            }
            else if ((kind_s == "simtri" || kind_s == "simtrir") && idx.size() == 6)
            {
                t.kind = SIMTRI;
                t.sign = (kind_s == "simtri") ? 1.0 : -1.0;
                _n_rows += 2;
            }
            else if ((kind_s == "contri" || kind_s == "contrir") && idx.size() == 6)
            {
                t.kind = CONTRI;
                t.sign = (kind_s == "contri") ? 1.0 : -1.0;
                _n_rows += 4;
            }
            else
            {
                continue;
            }
            _terms.push_back(t);
        }
    }

    bool empty() const { return _n_rows == 0; }
    int num_rows() const { return _n_rows; }

    inline void eval_single(const double *xy, double *out, int stride) const noexcept
    {
        int row = 0;
        for (const auto &t : _terms)
        {
            const auto &c = t.idx;
            switch (t.kind)
            {
            case EQPOINT:
            {
                out[row * stride] = xy[2 * c[1]] - xy[2 * c[0]];
                ++row;
                out[row * stride] = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                ++row;
                break;
            }
            case COLL:
            {
                const double u0 = xy[2 * c[1]] - xy[2 * c[0]];
                const double u1 = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double v0 = xy[2 * c[2]] - xy[2 * c[0]];
                const double v1 = xy[2 * c[2] + 1] - xy[2 * c[0] + 1];
                out[row * stride] = u0 * v1 - u1 * v0;
                ++row;
                break;
            }
            case MIDP:
            {
                out[row * stride] = 2.0 * xy[2 * c[0]] - xy[2 * c[1]] - xy[2 * c[2]];
                ++row;
                out[row * stride] = 2.0 * xy[2 * c[0] + 1] - xy[2 * c[1] + 1] - xy[2 * c[2] + 1];
                ++row;
                break;
            }
            case PARA:
            {
                const double u0 = xy[2 * c[1]] - xy[2 * c[0]];
                const double u1 = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double v0 = xy[2 * c[3]] - xy[2 * c[2]];
                const double v1 = xy[2 * c[3] + 1] - xy[2 * c[2] + 1];
                out[row * stride] = u0 * v1 - u1 * v0;
                ++row;
                break;
            }
            case PERP:
            {
                const double u0 = xy[2 * c[1]] - xy[2 * c[0]];
                const double u1 = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double v0 = xy[2 * c[3]] - xy[2 * c[2]];
                const double v1 = xy[2 * c[3] + 1] - xy[2 * c[2] + 1];
                out[row * stride] = u0 * v0 + u1 * v1;
                ++row;
                break;
            }
            case CONG:
            {
                const double d0x = xy[2 * c[1]] - xy[2 * c[0]];
                const double d0y = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double d1x = xy[2 * c[3]] - xy[2 * c[2]];
                const double d1y = xy[2 * c[3] + 1] - xy[2 * c[2] + 1];
                out[row * stride] = (d0x * d0x + d0y * d0y) - (d1x * d1x + d1y * d1y);
                ++row;
                break;
            }
            case CYCLIC:
            {
                const double s01x = xy[2 * c[1]] - xy[2 * c[0]];
                const double s01y = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double s02x = xy[2 * c[2]] - xy[2 * c[0]];
                const double s02y = xy[2 * c[2] + 1] - xy[2 * c[0] + 1];
                const double s03x = xy[2 * c[3]] - xy[2 * c[0]];
                const double s03y = xy[2 * c[3] + 1] - xy[2 * c[0] + 1];
                const double q01 = s01x * s01x + s01y * s01y;
                const double q02 = s02x * s02x + s02y * s02y;
                const double q03 = s03x * s03x + s03y * s03y;
                out[row * stride] = q01 * (s02x * s03y - s02y * s03x)
                                    - q02 * (s01x * s03y - s01y * s03x)
                                    + q03 * (s01x * s02y - s01y * s02x);
                ++row;
                break;
            }
            case EQANGLE:
            {
                const double u0 = xy[2 * c[1]] - xy[2 * c[0]];
                const double u1 = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double v0 = xy[2 * c[3]] - xy[2 * c[2]];
                const double v1 = xy[2 * c[3] + 1] - xy[2 * c[2] + 1];
                const double w0 = xy[2 * c[5]] - xy[2 * c[4]];
                const double w1 = xy[2 * c[5] + 1] - xy[2 * c[4] + 1];
                const double z0 = xy[2 * c[7]] - xy[2 * c[6]];
                const double z1 = xy[2 * c[7] + 1] - xy[2 * c[6] + 1];
                out[row * stride] = (u0 * v1 - u1 * v0) * (w0 * z0 + w1 * z1)
                                    - (u0 * v0 + u1 * v1) * (w0 * z1 - w1 * z0);
                ++row;
                break;
            }
            case EQRATIO:
            {
                const double d0x = xy[2 * c[1]] - xy[2 * c[0]];
                const double d0y = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double d1x = xy[2 * c[3]] - xy[2 * c[2]];
                const double d1y = xy[2 * c[3] + 1] - xy[2 * c[2] + 1];
                const double d2x = xy[2 * c[5]] - xy[2 * c[4]];
                const double d2y = xy[2 * c[5] + 1] - xy[2 * c[4] + 1];
                const double d3x = xy[2 * c[7]] - xy[2 * c[6]];
                const double d3y = xy[2 * c[7] + 1] - xy[2 * c[6] + 1];
                out[row * stride] = (d0x * d0x + d0y * d0y) * (d3x * d3x + d3y * d3y)
                                    - (d1x * d1x + d1y * d1y) * (d2x * d2x + d2y * d2y);
                ++row;
                break;
            }
            case SIMTRI:
            {
                const double ux = xy[2 * c[1]] - xy[2 * c[0]];
                const double uy = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double vx = xy[2 * c[2]] - xy[2 * c[0]];
                const double vy = t.sign * (xy[2 * c[2] + 1] - xy[2 * c[0] + 1]);
                const double bux = xy[2 * c[4]] - xy[2 * c[3]];
                const double buy = xy[2 * c[4] + 1] - xy[2 * c[3] + 1];
                const double bvx = xy[2 * c[5]] - xy[2 * c[3]];
                const double bvy = xy[2 * c[5] + 1] - xy[2 * c[3] + 1];
                out[row * stride] = (bux * vx - buy * vy) - (bvx * ux - bvy * uy);
                ++row;
                out[row * stride] = (bux * vy + buy * vx) - (bvx * uy + bvy * ux);
                ++row;
                break;
            }
            case CONTRI:
            {
                const double u0 = xy[2 * c[1]] - xy[2 * c[0]];
                const double u1 = xy[2 * c[1] + 1] - xy[2 * c[0] + 1];
                const double v0 = xy[2 * c[2]] - xy[2 * c[0]];
                const double v1 = xy[2 * c[2] + 1] - xy[2 * c[0] + 1];
                const double bu0 = xy[2 * c[4]] - xy[2 * c[3]];
                const double bu1 = xy[2 * c[4] + 1] - xy[2 * c[3] + 1];
                const double bv0 = xy[2 * c[5]] - xy[2 * c[3]];
                const double bv1 = xy[2 * c[5] + 1] - xy[2 * c[3] + 1];
                const double d12x = xy[2 * c[2]] - xy[2 * c[1]];
                const double d12y = xy[2 * c[2] + 1] - xy[2 * c[1] + 1];
                const double d45x = xy[2 * c[5]] - xy[2 * c[4]];
                const double d45y = xy[2 * c[5] + 1] - xy[2 * c[4] + 1];
                out[row * stride] = (u0 * u0 + u1 * u1) - (bu0 * bu0 + bu1 * bu1);
                ++row;
                out[row * stride] = (v0 * v0 + v1 * v1) - (bv0 * bv0 + bv1 * bv1);
                ++row;
                out[row * stride] = (d12x * d12x + d12y * d12y) - (d45x * d45x + d45y * d45y);
                ++row;
                out[row * stride] = (u0 * v1 - u1 * v0) - t.sign * (bu0 * bv1 - bu1 * bv0);
                ++row;
                break;
            }
            }
        }
    }

    py::array_t<double> eval_batch(py::array_t<double, py::array::c_style | py::array::forcecast> x_batch) const
    {
        auto buf = x_batch.request();
        if (buf.ndim != 2 || static_cast<int>(buf.shape[1]) != 2 * _n_pts)
            throw std::invalid_argument("eval_batch expects a 2D array of shape (batch, 2 * n_pts)");
        const int batch = static_cast<int>(buf.shape[0]);
        py::array_t<double> res({_n_rows, batch});
        if (_n_rows == 0 || batch == 0)
            return res;
        const double *in_ptr = static_cast<const double *>(buf.ptr);
        double *out_ptr = static_cast<double *>(res.request().ptr);
        const int dim = 2 * _n_pts;
        for (int b = 0; b < batch; ++b)
        {
            eval_single(in_ptr + b * dim, out_ptr + b, batch);
        }
        return res;
    }

    // Minimum-norm least squares: solve (J * J^T + eps*I) y = f, delta = J^T y.
    // J is (m x d) row-major, f is (m), out_delta is (d). Returns false if singular/non-finite.
    static bool solve_min_norm_lstsq(const double *J, int m, int d, const double *f, double *out_delta)
    {
        if (m == 0)
        {
            std::fill(out_delta, out_delta + d, 0.0);
            return true;
        }
        // Build A = J * J^T (m x m) and rhs = f (m)
        std::vector<double> A(static_cast<size_t>(m) * m, 0.0);
        std::vector<double> b(f, f + m);
        double max_diag = 0.0;
        for (int i = 0; i < m; ++i)
        {
            const double *Ji = J + i * d;
            for (int j = i; j < m; ++j)
            {
                const double *Jj = J + j * d;
                double s = 0.0;
                for (int k = 0; k < d; ++k) s += Ji[k] * Jj[k];
                A[i * m + j] = A[j * m + i] = s;
            }
            if (A[i * m + i] > max_diag) max_diag = A[i * m + i];
        }
        const double reg = std::max(1e-18, max_diag * 1e-14);
        for (int i = 0; i < m; ++i) A[i * m + i] += reg;

        // Gaussian elimination with partial pivoting on (m x m)
        for (int col = 0; col < m; ++col)
        {
            int piv = col;
            double best = std::fabs(A[col * m + col]);
            for (int r = col + 1; r < m; ++r)
            {
                const double v = std::fabs(A[r * m + col]);
                if (v > best) { best = v; piv = r; }
            }
            if (best < 1e-20 || !std::isfinite(best)) return false;
            if (piv != col)
            {
                for (int k = col; k < m; ++k) std::swap(A[col * m + k], A[piv * m + k]);
                std::swap(b[col], b[piv]);
            }
            const double diag = A[col * m + col];
            for (int r = col + 1; r < m; ++r)
            {
                const double fac = A[r * m + col] / diag;
                if (fac == 0.0) continue;
                for (int k = col + 1; k < m; ++k) A[r * m + k] -= fac * A[col * m + k];
                b[r] -= fac * b[col];
            }
        }
        std::vector<double> y(m, 0.0);
        for (int r = m - 1; r >= 0; --r)
        {
            double s = b[r];
            for (int k = r + 1; k < m; ++k) s -= A[r * m + k] * y[k];
            y[r] = s / A[r * m + r];
            if (!std::isfinite(y[r])) return false;
        }
        std::fill(out_delta, out_delta + d, 0.0);
        for (int i = 0; i < m; ++i)
        {
            const double yi = y[i];
            const double *Ji = J + i * d;
            for (int k = 0; k < d; ++k) out_delta[k] += Ji[k] * yi;
        }
        return true;
    }

    void jacobian_raw(const double *x, double *jac_out, double fd_step = 1e-6) const
    {
        const int dim = 2 * _n_pts;
        std::vector<double> tmp(x, x + dim);
        std::vector<double> f_plus(_n_rows);
        std::vector<double> f_minus(_n_rows);
        const double inv_2h = 0.5 / fd_step;
        for (int j = 0; j < dim; ++j)
        {
            const double orig = tmp[j];
            tmp[j] = orig + fd_step;
            eval_single(tmp.data(), f_plus.data(), 1);
            tmp[j] = orig - fd_step;
            eval_single(tmp.data(), f_minus.data(), 1);
            tmp[j] = orig;
            for (int r = 0; r < _n_rows; ++r)
                jac_out[r * dim + j] = (f_plus[r] - f_minus[r]) * inv_2h;
        }
    }

    // Run all Gauss-Newton trials for candidate directions in pure C++ (zero Python/NumPy loop overhead).
    // Returns list of converged candidate x vectors whose goal residual exceeds goal_tol.
    std::vector<py::array_t<double>> gauss_newton_trials(
        py::array_t<double, py::array::c_style | py::array::forcecast> x0_arr,
        py::array_t<double, py::array::c_style | py::array::forcecast> dirs_arr,
        const FastResidualSystem &goal_sys,
        int gn_steps = 5,
        double zero_tol = 1e-10,
        double goal_tol = 1e-3) const
    {
        auto x0_buf = x0_arr.request();
        auto d_buf = dirs_arr.request();
        const int dim = static_cast<int>(x0_buf.size);
        const int n_dirs = (d_buf.ndim == 2) ? static_cast<int>(d_buf.shape[0]) : 0;
        const double *x0 = static_cast<const double *>(x0_buf.ptr);
        const double *dirs = static_cast<const double *>(d_buf.ptr);

        std::vector<double> x(dim), f_ret(_n_rows), f_goal(goal_sys._n_rows);
        std::vector<double> jac(static_cast<size_t>(_n_rows) * dim), delta(dim);
        std::vector<py::array_t<double>> candidates;

        for (int di = 0; di < n_dirs; ++di)
        {
            run_gn_for_direction(x0, dim, dirs + di * dim, goal_sys, gn_steps, zero_tol, goal_tol,
                                 x, f_ret, f_goal, jac, delta, candidates);
        }
        return candidates;
    }

    // Full C++ counterexample search: Householder QR nullspace + linear/nonlinear directions + Gauss-Newton trials.
    std::vector<py::array_t<double>> search_counterexample_trials(
        py::array_t<double, py::array::c_style | py::array::forcecast> x0_arr,
        py::array_t<double, py::array::c_style | py::array::forcecast> jac_ret_arr,
        py::array_t<double, py::array::c_style | py::array::forcecast> jac_goal_arr,
        const FastResidualSystem &goal_sys,
        py::array_t<double, py::array::c_style | py::array::forcecast> gauge_arr,
        int nonlinear_directions = 0,
        bool skip_linear = false,
        int gn_steps = 5,
        double zero_tol = 1e-10,
        double goal_tol = 1e-3) const
    {
        auto x0_buf = x0_arr.request();
        auto jr_buf = jac_ret_arr.request();
        auto jg_buf = jac_goal_arr.request();
        auto gb_buf = gauge_arr.request();
        const int dim = static_cast<int>(x0_buf.size);
        const int m_ret = (jr_buf.ndim == 2) ? static_cast<int>(jr_buf.shape[0]) : 0;
        const int m_goal = (jg_buf.ndim == 2) ? static_cast<int>(jg_buf.shape[0]) : 0;
        if (m_goal == 0 || dim == 0)
            return {};

        const double *x0 = static_cast<const double *>(x0_buf.ptr);
        const double *jac_ret = static_cast<const double *>(jr_buf.ptr);
        const double *jac_goal = static_cast<const double *>(jg_buf.ptr);

        // 1. Orthonormal basis of ker(jac_ret) via Householder QR with column pivoting on jac_ret^T (dim x m_ret)
        std::vector<std::vector<double>> null_cols;
        if (m_ret == 0)
        {
            null_cols.resize(dim, std::vector<double>(dim, 0.0));
            for (int i = 0; i < dim; ++i) null_cols[i][i] = 1.0;
        }
        else
        {
            // Store A = jac_ret^T as m_ret columns of length dim
            std::vector<std::vector<double>> cols(m_ret, std::vector<double>(dim));
            for (int r = 0; r < m_ret; ++r)
                for (int c = 0; c < dim; ++c)
                    cols[r][c] = jac_ret[r * dim + c];

            const int max_k = std::min(dim, m_ret);
            struct Reflector { int k; double beta; std::vector<double> v; };
            std::vector<Reflector> refls;
            refls.reserve(max_k);
            double first_norm = 0.0;
            int rank = 0;

            for (int k = 0; k < max_k; ++k)
            {
                int piv = k;
                double max_n2 = -1.0;
                for (int j = k; j < m_ret; ++j)
                {
                    double n2 = 0.0;
                    const auto &col = cols[j];
                    for (int i = k; i < dim; ++i) n2 += col[i] * col[i];
                    if (n2 > max_n2) { max_n2 = n2; piv = j; }
                }
                const double col_norm = std::sqrt(std::max(0.0, max_n2));
                if (k == 0) first_norm = col_norm;
                const double tol = std::max(1e-8 * first_norm, 1e-10);
                if (col_norm <= tol)
                    break;
                if (piv != k)
                    std::swap(cols[k], cols[piv]);

                auto &ck = cols[k];
                double sigma = 0.0;
                for (int i = k + 1; i < dim; ++i) sigma += ck[i] * ck[i];
                std::vector<double> v(dim - k, 0.0);
                double beta = 0.0;
                if (sigma > 0.0)
                {
                    const double vk0 = (ck[k] >= 0.0) ? (ck[k] + col_norm) : (ck[k] - col_norm);
                    v[0] = vk0;
                    for (int i = k + 1; i < dim; ++i) v[i - k] = ck[i];
                    const double vn2 = vk0 * vk0 + sigma;
                    beta = 2.0 / vn2;
                    // Apply reflector to remaining columns j = k+1..m_ret-1
                    for (int j = k + 1; j < m_ret; ++j)
                    {
                        auto &cj = cols[j];
                        double dot = 0.0;
                        for (int i = k; i < dim; ++i) dot += v[i - k] * cj[i];
                        const double scale = beta * dot;
                        for (int i = k; i < dim; ++i) cj[i] -= scale * v[i - k];
                    }
                }
                refls.push_back({k, beta, std::move(v)});
                ++rank;
            }
            if (rank >= dim)
                return {};
            const int k_null = dim - rank;
            null_cols.resize(k_null, std::vector<double>(dim, 0.0));
            for (int c = 0; c < k_null; ++c)
                null_cols[c][rank + c] = 1.0;
            // Apply reflectors in reverse order to obtain Q[:, rank:]
            for (int s = static_cast<int>(refls.size()) - 1; s >= 0; --s)
            {
                const int k = refls[s].k;
                const double beta = refls[s].beta;
                if (beta == 0.0) continue;
                const auto &v = refls[s].v;
                for (int c = 0; c < k_null; ++c)
                {
                    auto &nc = null_cols[c];
                    double dot = 0.0;
                    for (int i = k; i < dim; ++i) dot += v[i - k] * nc[i];
                    const double scale = beta * dot;
                    for (int i = k; i < dim; ++i) nc[i] -= scale * v[i - k];
                }
            }
        }

        const int k_null = static_cast<int>(null_cols.size());
        std::vector<std::vector<double>> directions;
        std::vector<double> linear_dir;
        bool has_linear = false;

        // 2. Linear direction: top right singular vector of projected = jac_goal @ null (m_goal x k_null)
        std::vector<double> proj(static_cast<size_t>(m_goal) * k_null, 0.0);
        double frob2 = 0.0;
        for (int r = 0; r < m_goal; ++r)
        {
            const double *jg_r = jac_goal + r * dim;
            for (int c = 0; c < k_null; ++c)
            {
                double s = 0.0;
                const auto &nc = null_cols[c];
                for (int i = 0; i < dim; ++i) s += jg_r[i] * nc[i];
                proj[r * k_null + c] = s;
                frob2 += s * s;
            }
        }
        if (frob2 > 1e-14)
        {
            std::vector<double> pv0(k_null, 0.0);
            if (m_goal == 1)
            {
                const double inv = 1.0 / std::sqrt(frob2);
                for (int c = 0; c < k_null; ++c) pv0[c] = proj[c] * inv;
            }
            else
            {
                // Top left singular vector u of proj via power iteration on G = proj @ proj^T (m_goal x m_goal)
                std::vector<double> G(static_cast<size_t>(m_goal) * m_goal, 0.0);
                int best_r = 0;
                double best_rn2 = -1.0;
                for (int r = 0; r < m_goal; ++r)
                {
                    for (int r2 = r; r2 < m_goal; ++r2)
                    {
                        double s = 0.0;
                        for (int c = 0; c < k_null; ++c) s += proj[r * k_null + c] * proj[r2 * k_null + c];
                        G[r * m_goal + r2] = s;
                        G[r2 * m_goal + r] = s;
                    }
                    if (G[r * m_goal + r] > best_rn2) { best_rn2 = G[r * m_goal + r]; best_r = r; }
                }
                std::vector<double> u(m_goal, 0.0), u_next(m_goal, 0.0);
                u[best_r] = 1.0;
                for (int it = 0; it < 24; ++it)
                {
                    double n2 = 0.0;
                    for (int r = 0; r < m_goal; ++r)
                    {
                        double s = 0.0;
                        for (int r2 = 0; r2 < m_goal; ++r2) s += G[r * m_goal + r2] * u[r2];
                        u_next[r] = s;
                        n2 += s * s;
                    }
                    if (n2 <= 1e-30) break;
                    const double inv = 1.0 / std::sqrt(n2);
                    for (int r = 0; r < m_goal; ++r) u[r] = u_next[r] * inv;
                }
                double pn2 = 0.0;
                for (int c = 0; c < k_null; ++c)
                {
                    double s = 0.0;
                    for (int r = 0; r < m_goal; ++r) s += u[r] * proj[r * k_null + c];
                    pv0[c] = s;
                    pn2 += s * s;
                }
                if (pn2 > 1e-30)
                {
                    const double inv = 1.0 / std::sqrt(pn2);
                    for (int c = 0; c < k_null; ++c) pv0[c] *= inv;
                }
            }
            linear_dir.assign(dim, 0.0);
            for (int c = 0; c < k_null; ++c)
            {
                const double w = pv0[c];
                const auto &nc = null_cols[c];
                for (int i = 0; i < dim; ++i) linear_dir[i] += w * nc[i];
            }
            double ln2 = 0.0;
            for (int i = 0; i < dim; ++i) ln2 += linear_dir[i] * linear_dir[i];
            if (ln2 > 1e-24)
            {
                const double inv = 1.0 / std::sqrt(ln2);
                for (int i = 0; i < dim; ++i) linear_dir[i] *= inv;
                has_linear = true;
                if (!skip_linear)
                    directions.push_back(linear_dir);
            }
        }

        // 3. Nonlinear directions: project out gauge_basis (+ linear_dir), orthonormalize, score by 0.15 step
        if (nonlinear_directions > 0 && k_null > 0)
        {
            std::vector<std::vector<double>> excl_cols;
            if (gb_buf.ndim == 2 && gb_buf.shape[0] == dim && gb_buf.shape[1] > 0)
            {
                const int ng = static_cast<int>(gb_buf.shape[1]);
                const double *gb = static_cast<const double *>(gb_buf.ptr);
                excl_cols.reserve(ng + 1);
                for (int c = 0; c < ng; ++c)
                {
                    std::vector<double> col(dim);
                    for (int i = 0; i < dim; ++i) col[i] = gb[i * ng + c];
                    excl_cols.push_back(std::move(col));
                }
            }
            if (has_linear)
            {
                std::vector<double> ld = linear_dir;
                for (int pass = 0; pass < 2; ++pass)
                {
                    for (const auto &ec : excl_cols)
                    {
                        double dot = 0.0;
                        for (int i = 0; i < dim; ++i) dot += ec[i] * ld[i];
                        for (int i = 0; i < dim; ++i) ld[i] -= dot * ec[i];
                    }
                }
                double n2 = 0.0;
                for (int i = 0; i < dim; ++i) n2 += ld[i] * ld[i];
                if (n2 > 1e-18)
                {
                    const double inv = 1.0 / std::sqrt(n2);
                    for (int i = 0; i < dim; ++i) ld[i] *= inv;
                    excl_cols.push_back(std::move(ld));
                }
            }

            // Orthonormal complement of null_cols against excl_cols (2-pass MGS)
            std::vector<std::vector<double>> basis;
            basis.reserve(k_null);
            for (int c = 0; c < k_null; ++c)
            {
                std::vector<double> col = null_cols[c];
                for (int pass = 0; pass < 2; ++pass)
                {
                    for (const auto &ec : excl_cols)
                    {
                        double dot = 0.0;
                        for (int i = 0; i < dim; ++i) dot += ec[i] * col[i];
                        for (int i = 0; i < dim; ++i) col[i] -= dot * ec[i];
                    }
                    for (const auto &bc : basis)
                    {
                        double dot = 0.0;
                        for (int i = 0; i < dim; ++i) dot += bc[i] * col[i];
                        for (int i = 0; i < dim; ++i) col[i] -= dot * bc[i];
                    }
                }
                double n2 = 0.0;
                for (int i = 0; i < dim; ++i) n2 += col[i] * col[i];
                if (n2 > 1e-12)
                {
                    const double inv = 1.0 / std::sqrt(n2);
                    for (int i = 0; i < dim; ++i) col[i] *= inv;
                    basis.push_back(std::move(col));
                }
            }

            if (!basis.empty())
            {
                struct ScoredDir { bool has_goal; double gval; double rval; int idx; };
                std::vector<ScoredDir> scored;
                scored.reserve(basis.size());
                std::vector<double> trial(dim), fg(goal_sys._n_rows), fr(_n_rows);
                for (int bi = 0; bi < static_cast<int>(basis.size()); ++bi)
                {
                    const auto &b = basis[bi];
                    for (int i = 0; i < dim; ++i) trial[i] = x0[i] + 0.15 * b[i];
                    double gmax = 0.0;
                    if (goal_sys._n_rows > 0)
                    {
                        goal_sys.eval_single(trial.data(), fg.data(), 1);
                        for (int r = 0; r < goal_sys._n_rows; ++r)
                            gmax = std::max(gmax, std::fabs(fg[r]));
                    }
                    double rmax = 0.0;
                    if (_n_rows > 0)
                    {
                        eval_single(trial.data(), fr.data(), 1);
                        for (int r = 0; r < _n_rows; ++r)
                            rmax = std::max(rmax, std::fabs(fr[r]));
                    }
                    if (gmax > 1e-10 || rmax > 1e-10)
                        scored.push_back({gmax > 1e-10, gmax, rmax, bi});
                }
                std::sort(scored.begin(), scored.end(), [](const ScoredDir &a, const ScoredDir &b) {
                    if (a.has_goal != b.has_goal) return a.has_goal > b.has_goal;
                    if (a.gval != b.gval) return a.gval > b.gval;
                    return a.rval > b.rval;
                });
                const int take = std::min(nonlinear_directions, static_cast<int>(scored.size()));
                for (int i = 0; i < take; ++i)
                    directions.push_back(basis[scored[i].idx]);
            }
        }

        if (directions.empty())
            return {};

        // 4. Run Gauss-Newton trials on selected directions
        std::vector<double> x(dim), f_ret(_n_rows), f_goal(goal_sys._n_rows);
        std::vector<double> jac(static_cast<size_t>(_n_rows) * dim), delta(dim);
        std::vector<py::array_t<double>> candidates;
        for (const auto &dir : directions)
        {
            run_gn_for_direction(x0, dim, dir.data(), goal_sys, gn_steps, zero_tol, goal_tol,
                                 x, f_ret, f_goal, jac, delta, candidates);
        }
        return candidates;
    }

private:
    void run_gn_for_direction(
        const double *x0,
        int dim,
        const double *dir,
        const FastResidualSystem &goal_sys,
        int gn_steps,
        double zero_tol,
        double goal_tol,
        std::vector<double> &x,
        std::vector<double> &f_ret,
        std::vector<double> &f_goal,
        std::vector<double> &jac,
        std::vector<double> &delta,
        std::vector<py::array_t<double>> &candidates) const
    {
        static constexpr double trials[3][2] = {{1.0, 0.08}, {-1.0, 0.08}, {1.0, 0.25}};
        for (int ti = 0; ti < 3; ++ti)
        {
            const double scale = trials[ti][0] * trials[ti][1];
            for (int k = 0; k < dim; ++k) x[k] = x0[k] + scale * dir[k];

            bool converged = true;
            double prev_res = -1.0;
            bool has_jac = false;
            for (int it = 0; it < gn_steps; ++it)
            {
                if (_n_rows == 0) break;
                eval_single(x.data(), f_ret.data(), 1);
                double max_res = 0.0;
                for (int r = 0; r < _n_rows; ++r)
                {
                    const double v = std::fabs(f_ret[r]);
                    if (!std::isfinite(v)) { max_res = 1e9; break; }
                    if (v > max_res) max_res = v;
                }
                if (max_res < zero_tol) break;
                if (!std::isfinite(max_res) || max_res > 1.0) { converged = false; break; }
                if (!has_jac || (it & 1) == 0 || prev_res < 0.0 || max_res >= 0.5 * prev_res)
                {
                    jacobian_raw(x.data(), jac.data(), 1e-6);
                    has_jac = true;
                }
                if (!solve_min_norm_lstsq(jac.data(), _n_rows, dim, f_ret.data(), delta.data()))
                {
                    converged = false;
                    break;
                }
                double dnorm2 = 0.0;
                for (int k = 0; k < dim; ++k)
                {
                    if (!std::isfinite(delta[k])) { dnorm2 = 1e9; break; }
                    dnorm2 += delta[k] * delta[k];
                }
                if (dnorm2 > 4.0) { converged = false; break; }
                for (int k = 0; k < dim; ++k) x[k] -= delta[k];
                prev_res = max_res;
            }
            if (converged && _n_rows > 0)
            {
                eval_single(x.data(), f_ret.data(), 1);
                double max_res = 0.0;
                for (int r = 0; r < _n_rows; ++r)
                {
                    const double v = std::fabs(f_ret[r]);
                    if (!std::isfinite(v)) { max_res = 1e9; break; }
                    if (v > max_res) max_res = v;
                }
                if (max_res >= 1e-9) converged = false;
            }
            if (!converged) continue;
            if (goal_sys._n_rows == 0) continue;
            goal_sys.eval_single(x.data(), f_goal.data(), 1);
            double max_goal = 0.0;
            for (int r = 0; r < goal_sys._n_rows; ++r)
            {
                const double v = std::fabs(f_goal[r]);
                if (v > max_goal) max_goal = v;
            }
            if (max_goal <= goal_tol) continue;

            py::array_t<double> out_x(dim);
            std::copy(x.begin(), x.end(), static_cast<double *>(out_x.request().ptr));
            candidates.push_back(std::move(out_x));
        }
    }

public:

    py::array_t<double> jacobian(py::array_t<double, py::array::c_style | py::array::forcecast> x, double fd_step = 1e-6) const
    {
        auto buf = x.request();
        const int dim = static_cast<int>(buf.size);
        py::array_t<double> jac({_n_rows, dim});
        if (_n_rows == 0 || dim == 0)
            return jac;
        const double *in_ptr = static_cast<const double *>(buf.ptr);
        double *jac_ptr = static_cast<double *>(jac.request().ptr);
        std::vector<double> tmp(in_ptr, in_ptr + dim);
        std::vector<double> f_plus(_n_rows);
        std::vector<double> f_minus(_n_rows);
        const double inv_2h = 0.5 / fd_step;
        for (int j = 0; j < dim; ++j)
        {
            const double orig = tmp[j];
            tmp[j] = orig + fd_step;
            eval_single(tmp.data(), f_plus.data(), 1);
            tmp[j] = orig - fd_step;
            eval_single(tmp.data(), f_minus.data(), 1);
            tmp[j] = orig;
            for (int r = 0; r < _n_rows; ++r)
            {
                jac_ptr[r * dim + j] = (f_plus[r] - f_minus[r]) * inv_2h;
            }
        }
        return jac;
    }

private:
    int _n_pts;
    int _n_rows;
    std::vector<Term> _terms;
};

#endif // DDAR_NUMERICAL_FILTER_HPP
