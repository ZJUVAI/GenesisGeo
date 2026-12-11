#include "matcher_internal.hpp"

using namespace std;
using namespace ddar_matcher_internal;

void CustomTheoremMatcher::match_eqangle_lazy(
    const vector<Stmt> &stmts, size_t stmt_idx,
    const array<int, 8> &bound, const array<size_t, 8> &first,
    Mapping &current, vector<bool> &used,
    vector<Mapping> &results) const
{
    const auto &stmt = stmts[stmt_idx];
    const bool left_bound = bound[0] >= 0 && bound[1] >= 0 && bound[2] >= 0 && bound[3] >= 0;
    const bool right_bound = bound[4] >= 0 && bound[5] >= 0 && bound[6] >= 0 && bound[7] >= 0;
    const HalfFilter left_filter = HalfFilter::prepare(stmt, 0, bound);
    const HalfFilter right_filter = HalfFilter::prepare(stmt, 4, bound);
    if ((!left_bound && left_filter.impossible) || (!right_bound && right_filter.impossible))
        return;

    ensure_angles();
    if (_angle_buckets[0].angles.empty() && _angle_buckets[1].angles.empty() && _angle_buckets[2].angles.empty())
        return;

    const bool allow_duplicate = _allow_duplicates;

    auto angle_eps = [](double len_prod, double min_prod)
    {
        const double prod = len_prod * min_prod;
        if (2.0 * Numerical::absolute_tolerance() >= M_PI * prod)
            return M_PI;
        return std::min(M_PI, std::max(2e-3, 2.0 * Numerical::absolute_tolerance() / prod) + 1e-6);
    };

    auto scan_window = [&](double val, double len_prod, auto &&on_candidate)
    {
        for (const auto &bucket : _angle_buckets)
        {
            if (bucket.angles.empty())
                continue;
            const double eps = angle_eps(len_prod, bucket.min_prod);
            auto scan_range = [&](double lo, double hi)
            {
                auto begin = std::lower_bound(
                    bucket.angles.begin(), bucket.angles.end(), lo,
                    [](const AngleInfo &info, double target) { return info.value < target; });
                auto end = std::upper_bound(
                    begin, bucket.angles.end(), hi,
                    [](double target, const AngleInfo &info) { return target < info.value; });
                for (auto it = begin; it != end; ++it)
                {
                    if (results.size() >= _result_limit)
                        return;
                    on_candidate(*it);
                }
            };
            if (eps >= M_PI * 0.5)
            {
                scan_range(0.0, M_PI);
            }
            else
            {
                scan_range(std::max(0.0, val - eps), std::min(M_PI, val + eps));
                if (val - eps < 0.0)
                    scan_range(M_PI + val - eps, M_PI);
                if (val + eps > M_PI)
                    scan_range(0.0, val + eps - M_PI);
            }
        }
    };

    auto try_complete = [&](size_t free_off, const HalfFilter &filter, const AngleInfo &cand, array<int, 8> &vals)
    {
        if (!filter.accepts(cand.p1, cand.p2, cand.p3, cand.p4))
            return;
        const array<array<int, 4>, 4> flips{{
            {cand.p1, cand.p2, cand.p3, cand.p4},
            {cand.p1, cand.p2, cand.p4, cand.p3},
            {cand.p2, cand.p1, cand.p3, cand.p4},
            {cand.p2, cand.p1, cand.p4, cand.p3},
        }};
        for (const auto &flip : flips)
        {
            if (results.size() >= _result_limit)
                return;
            size_t added = 0;
            if (!try_bind_half(stmt, free_off, flip, bound, first, vals, current, used, allow_duplicate, added))
                continue;
            if (verify_bound_stmt(stmt, vals))
                backtrack(stmts, stmt_idx + 1, current, used, results);
            while (added--)
            {
                used[current.back().second] = false;
                current.pop_back();
            }
        }
    };

    if (left_bound || right_bound)
    {
        const size_t bound_off = left_bound ? 0 : 4;
        const size_t free_off = left_bound ? 4 : 0;
        const HalfFilter &free_filter = left_bound ? right_filter : left_filter;
        const Point &p0 = _problem->point(bound[bound_off]);
        const Point &p1 = _problem->point(bound[bound_off + 1]);
        const Point &p2 = _problem->point(bound[bound_off + 2]);
        const Point &p3 = _problem->point(bound[bound_off + 3]);
        if (!Slope(p0, p1).check_nondegen() || !Slope(p2, p3).check_nondegen())
            return;
        const double dx1 = p1.x() - p0.x(), dy1 = p1.y() - p0.y();
        const double dx2 = p3.x() - p2.x(), dy2 = p3.y() - p2.y();
        const double len1_sq = dx1 * dx1 + dy1 * dy1;
        const double len2_sq = dx2 * dx2 + dy2 * dy2;
        if (!(len1_sq > 0) || !(len2_sq > 0) || !std::isfinite(len1_sq) || !std::isfinite(len2_sq))
            return;
        const double dot = dx1 * dx2 + dy1 * dy2;
        const double cross = dx1 * dy2 - dy1 * dx2;
        double val = std::atan2(cross, dot);
        if (val < 0.0)
            val += M_PI;
        if (val >= M_PI)
            val -= M_PI;
        const double len_prod = std::sqrt(len1_sq * len2_sq);
        if (!std::isfinite(len_prod) || !(len_prod > 0))
            return;
        scan_window(val, len_prod, [&](const AngleInfo &cand)
        {
            array<int, 8> vals = bound;
            try_complete(free_off, free_filter, cand, vals);
        });
        return;
    }

    for (const auto &bucket : _angle_buckets)
    {
        for (const auto &left : bucket.angles)
        {
            if (results.size() >= _result_limit)
                break;
            if (!left_filter.accepts(left.p1, left.p2, left.p3, left.p4))
                continue;
            const array<array<int, 4>, 4> left_flips{{
                {left.p1, left.p2, left.p3, left.p4},
                {left.p1, left.p2, left.p4, left.p3},
                {left.p2, left.p1, left.p3, left.p4},
                {left.p2, left.p1, left.p4, left.p3},
            }};
            for (const auto &flip : left_flips)
            {
                if (results.size() >= _result_limit)
                    break;
                array<int, 8> vals = bound;
                size_t added_left = 0;
                if (!try_bind_half(stmt, 0, flip, bound, first, vals, current, used, allow_duplicate, added_left))
                    continue;
                scan_window(left.value, left.len_prod, [&](const AngleInfo &right)
                {
                    try_complete(4, right_filter, right, vals);
                });
                while (added_left--)
                {
                    used[current.back().second] = false;
                    current.pop_back();
                }
            }
        }
    }
}

void CustomTheoremMatcher::match_eqratio_lazy(
    const vector<Stmt> &stmts, size_t stmt_idx,
    const array<int, 8> &bound, const array<size_t, 8> &first,
    Mapping &current, vector<bool> &used,
    vector<Mapping> &results) const
{
    const auto &stmt = stmts[stmt_idx];
    const bool left_bound = bound[0] >= 0 && bound[1] >= 0 && bound[2] >= 0 && bound[3] >= 0;
    const bool right_bound = bound[4] >= 0 && bound[5] >= 0 && bound[6] >= 0 && bound[7] >= 0;
    const HalfFilter left_filter = HalfFilter::prepare(stmt, 0, bound);
    const HalfFilter right_filter = HalfFilter::prepare(stmt, 4, bound);
    if ((!left_bound && left_filter.impossible) || (!right_bound && right_filter.impossible))
        return;

    ensure_ratios();
    if (_ratios.empty())
        return;

    const bool allow_duplicate = _allow_duplicates;

    auto scan_window = [&](double ratio, double up, double down, auto &&on_candidate)
    {
        const double rel = Numerical::relative_tolerance();
        const double abs_delta = Numerical::absolute_tolerance() / down / _ratio_min_denom;
        double lower = std::max(0.0, std::min(ratio * (1.0 - rel), ratio - abs_delta));
        double upper = std::max(ratio / (1.0 - rel), ratio + abs_delta);
        const double margin = 64 * std::numeric_limits<double>::epsilon() * std::max(1.0, upper);
        lower = std::max(0.0, lower - margin);
        upper += margin;
        auto begin = std::lower_bound(
            _ratios.begin(), _ratios.end(), lower,
            [](const RatioInfo &info, double target) { return info.value < target; });
        auto end = std::upper_bound(
            begin, _ratios.end(), upper,
            [](double target, const RatioInfo &info) { return target < info.value; });
        for (auto it = begin; it != end; ++it)
        {
            if (results.size() >= _result_limit)
                return;
            if (!Numerical::close_enough(up * it->down, down * it->up))
                continue;
            on_candidate(*it);
        }
    };

    auto try_complete = [&](size_t free_off, const HalfFilter &filter, const RatioInfo &cand, array<int, 8> &vals)
    {
        if (!filter.accepts(cand.a, cand.b, cand.c, cand.d))
            return;
        const array<array<int, 4>, 4> flips{{
            {cand.a, cand.b, cand.c, cand.d},
            {cand.a, cand.b, cand.d, cand.c},
            {cand.b, cand.a, cand.c, cand.d},
            {cand.b, cand.a, cand.d, cand.c},
        }};
        for (const auto &flip : flips)
        {
            if (results.size() >= _result_limit)
                return;
            size_t added = 0;
            if (!try_bind_half(stmt, free_off, flip, bound, first, vals, current, used, allow_duplicate, added))
                continue;
            if (verify_bound_stmt(stmt, vals))
                backtrack(stmts, stmt_idx + 1, current, used, results);
            while (added--)
            {
                used[current.back().second] = false;
                current.pop_back();
            }
        }
    };

    if (left_bound || right_bound)
    {
        const size_t bound_off = left_bound ? 0 : 4;
        const size_t free_off = left_bound ? 4 : 0;
        const HalfFilter &free_filter = left_bound ? right_filter : left_filter;
        const Dist dist_up(_problem->point(bound[bound_off]), _problem->point(bound[bound_off + 1]));
        const Dist dist_down(_problem->point(bound[bound_off + 2]), _problem->point(bound[bound_off + 3]));
        if (!dist_up.check_nondegen() || !dist_down.check_nondegen())
            return;
        const double up = dist_up.to_double();
        const double down = dist_down.to_double();
        const double ratio = up / down;
        if (!(down > 0) || !std::isfinite(ratio) || !std::isfinite(up) || !std::isfinite(down))
            return;
        scan_window(ratio, up, down, [&](const RatioInfo &cand)
        {
            array<int, 8> vals = bound;
            try_complete(free_off, free_filter, cand, vals);
        });
        return;
    }

    for (const auto &left : _ratios)
    {
        if (results.size() >= _result_limit)
            break;
        if (!left_filter.accepts(left.a, left.b, left.c, left.d))
            continue;
        const array<array<int, 4>, 4> left_flips{{
            {left.a, left.b, left.c, left.d},
            {left.a, left.b, left.d, left.c},
            {left.b, left.a, left.c, left.d},
            {left.b, left.a, left.d, left.c},
        }};
        for (const auto &flip : left_flips)
        {
            if (results.size() >= _result_limit)
                break;
            array<int, 8> vals = bound;
            size_t added_left = 0;
            if (!try_bind_half(stmt, 0, flip, bound, first, vals, current, used, allow_duplicate, added_left))
                continue;
            scan_window(left.value, left.up, left.down, [&](const RatioInfo &right)
            {
                try_complete(4, right_filter, right, vals);
            });
            while (added_left--)
            {
                used[current.back().second] = false;
                current.pop_back();
            }
        }
    }
}

void CustomTheoremMatcher::match_eqratio_by_segment(
    const vector<Stmt> &stmts, size_t stmt_idx, size_t target_seg,
    const array<int, 8> &bound, const array<size_t, 8> &first,
    Mapping &current, vector<bool> &used,
    vector<Mapping> &results) const
{
    ensure_dists();
    if (_dists.empty())
        return;

    const auto &stmt = stmts[stmt_idx];
    const size_t n_pts = _problem->num_points();
    const bool allow_duplicate = _allow_duplicates;
    const size_t c0 = 2 * target_seg;
    const size_t c1 = c0 + 1;
    const size_t partner = 3 - target_seg;
    const size_t other_a = (target_seg == 0 || target_seg == 3) ? 1 : 0;
    const size_t other_b = (target_seg == 0 || target_seg == 3) ? 2 : 3;

    array<size_t, 6> other_new{};
    size_t other_count = 0;
    for (size_t col = 0; col < 8; ++col)
    {
        if (col != c0 && col != c1 && bound[col] < 0 && first[col] == col)
            other_new[other_count++] = col;
    }

    array<int, 8> vals = bound;
    auto bind_and_recurse = [&](int u, int v)
    {
        if (results.size() >= _result_limit)
            return;
        if (!allow_duplicate && (used[u] || used[v]))
            return;
        vals[c0] = u;
        vals[c1] = v;
        current.push_back({stmt.second[c0], u});
        current.push_back({stmt.second[c1], v});
        used[u] = true;
        used[v] = true;
        if (verify_bound_stmt(stmt, vals))
            backtrack(stmts, stmt_idx + 1, current, used, results);
        used[v] = false;
        used[u] = false;
        current.pop_back();
        current.pop_back();
    };

    const auto enum_other = [&](auto &&self, size_t k) -> void
    {
        if (results.size() >= _result_limit)
            return;
        if (k == other_count)
        {
            for (size_t col = 0; col < 8; ++col)
                if (col != c0 && col != c1 && bound[col] < 0 && first[col] < col)
                    vals[col] = vals[first[col]];

            array<double, 4> lens{};
            for (size_t s = 0; s < 4; ++s)
            {
                if (s == target_seg)
                    continue;
                const Dist d(_problem->point(vals[2 * s]), _problem->point(vals[2 * s + 1]));
                if (!d.check_nondegen())
                    return;
                const double len = d.to_double();
                if (!std::isfinite(len) || !(len > 0))
                    return;
                lens[s] = len;
            }
            const double P = lens[partner];
            const double Q = lens[other_a] * lens[other_b];
            const double target = Q / P;
            if (!std::isfinite(target) || !(target > 0))
                return;

            const double rel = Numerical::relative_tolerance();
            const double abs_delta = Numerical::absolute_tolerance() / P;
            double lower = std::max(0.0, std::min(target * (1.0 - rel), target - abs_delta));
            double upper = std::max(target / (1.0 - rel), target + abs_delta);
            const double margin = 64 * std::numeric_limits<double>::epsilon() * std::max(1.0, upper);
            lower = std::max(0.0, lower - margin);
            upper += margin;

            auto begin = std::lower_bound(
                _dists.begin(), _dists.end(), lower,
                [](const DistInfo &info, double t) { return info.len < t; });
            auto end = std::upper_bound(
                begin, _dists.end(), upper,
                [](double t, const DistInfo &info) { return t < info.len; });
            for (auto it = begin; it != end; ++it)
            {
                if (results.size() >= _result_limit)
                    return;
                if (!Numerical::close_enough(it->len * P, Q))
                    continue;
                if (!allow_duplicate && (used[it->p1] || used[it->p2]))
                    continue;
                bind_and_recurse(it->p1, it->p2);
                bind_and_recurse(it->p2, it->p1);
            }
            return;
        }

        const size_t col = other_new[k];
        for (size_t p = 0; p < n_pts; ++p)
        {
            if (results.size() >= _result_limit)
                return;
            if (!allow_duplicate && used[p])
                continue;
            vals[col] = static_cast<int>(p);
            current.push_back({stmt.second[col], static_cast<int>(p)});
            used[p] = true;
            self(self, k + 1);
            used[p] = false;
            current.pop_back();
        }
    };
    enum_other(enum_other, 0);
}

void CustomTheoremMatcher::match_eqangle_by_slope(
    const vector<Stmt> &stmts, size_t stmt_idx, size_t target_seg,
    const array<int, 8> &bound, const array<size_t, 8> &first,
    Mapping &current, vector<bool> &used,
    vector<Mapping> &results) const
{
    ensure_slopes();
    if (_slopes.empty())
        return;

    const auto &stmt = stmts[stmt_idx];
    const size_t n_pts = _problem->num_points();
    const bool allow_duplicate = _allow_duplicates;
    const size_t c0 = 2 * target_seg;
    const size_t c1 = c0 + 1;
    const size_t partner = 3 - target_seg;
    const size_t other_a = (target_seg == 0 || target_seg == 3) ? 1 : 0;
    const size_t other_b = (target_seg == 0 || target_seg == 3) ? 2 : 3;

    array<size_t, 6> other_new{};
    size_t other_count = 0;
    for (size_t col = 0; col < 8; ++col)
    {
        if (col != c0 && col != c1 && bound[col] < 0 && first[col] == col)
            other_new[other_count++] = col;
    }

    array<int, 8> vals = bound;
    auto bind_and_recurse = [&](int u, int v)
    {
        if (results.size() >= _result_limit)
            return;
        if (!allow_duplicate && (used[u] || used[v]))
            return;
        vals[c0] = u;
        vals[c1] = v;
        current.push_back({stmt.second[c0], u});
        current.push_back({stmt.second[c1], v});
        used[u] = true;
        used[v] = true;
        if (verify_bound_stmt(stmt, vals))
            backtrack(stmts, stmt_idx + 1, current, used, results);
        used[v] = false;
        used[u] = false;
        current.pop_back();
        current.pop_back();
    };

    const auto enum_other = [&](auto &&self, size_t k) -> void
    {
        if (results.size() >= _result_limit)
            return;
        if (k == other_count)
        {
            for (size_t col = 0; col < 8; ++col)
                if (col != c0 && col != c1 && bound[col] < 0 && first[col] < col)
                    vals[col] = vals[first[col]];

            array<double, 4> theta{};
            array<double, 4> lens{};
            for (size_t s = 0; s < 4; ++s)
            {
                if (s == target_seg)
                    continue;
                const Point &p1 = _problem->point(vals[2 * s]);
                const Point &p2 = _problem->point(vals[2 * s + 1]);
                if (!Slope(p1, p2).check_nondegen())
                    return;
                const double dx = p2.x() - p1.x();
                const double dy = p2.y() - p1.y();
                const double len = std::hypot(dx, dy);
                if (!std::isfinite(len) || !(len > 0))
                    return;
                double ang = std::atan2(dy, dx);
                if (ang < 0.0)
                    ang += M_PI;
                if (ang >= M_PI)
                    ang -= M_PI;
                theta[s] = ang;
                lens[s] = len;
            }

            double target = std::fmod(theta[other_a] + theta[other_b] - theta[partner], M_PI);
            if (target < 0.0)
                target += M_PI;
            if (target >= M_PI)
                target -= M_PI;

            const double prod = lens[other_a] * lens[other_b] * lens[partner] * _slope_min_len;
            const double eps =
                (Numerical::absolute_tolerance() >= prod)
                    ? M_PI
                    : std::min(M_PI, (M_PI * 0.5) * (Numerical::absolute_tolerance() / prod +
                                                     Numerical::relative_tolerance()) +
                                         1e-6);

            auto scan_range = [&](double lo, double hi)
            {
                auto begin = std::lower_bound(
                    _slopes.begin(), _slopes.end(), lo,
                    [](const SlopeInfo &info, double t) { return info.angle < t; });
                auto end = std::upper_bound(
                    begin, _slopes.end(), hi,
                    [](double t, const SlopeInfo &info) { return t < info.angle; });
                for (auto it = begin; it != end; ++it)
                {
                    if (results.size() >= _result_limit)
                        return;
                    if (!allow_duplicate && (used[it->p1] || used[it->p2]))
                        continue;
                    bind_and_recurse(it->p1, it->p2);
                    bind_and_recurse(it->p2, it->p1);
                }
            };
            if (eps >= M_PI * 0.5)
            {
                scan_range(0.0, M_PI);
            }
            else
            {
                scan_range(std::max(0.0, target - eps), std::min(M_PI, target + eps));
                if (target - eps < 0.0)
                    scan_range(M_PI + target - eps, M_PI);
                if (target + eps > M_PI)
                    scan_range(0.0, target + eps - M_PI);
            }
            return;
        }

        const size_t col = other_new[k];
        for (size_t p = 0; p < n_pts; ++p)
        {
            if (results.size() >= _result_limit)
                return;
            if (!allow_duplicate && used[p])
                continue;
            vals[col] = static_cast<int>(p);
            current.push_back({stmt.second[col], static_cast<int>(p)});
            used[p] = true;
            self(self, k + 1);
            used[p] = false;
            current.pop_back();
        }
    };
    enum_other(enum_other, 0);
}


void CustomTheoremMatcher::enumerate_brute_force(
    const vector<Stmt> &stmts,
    size_t stmt_idx,
    span<const size_t> new_columns, span<const size_t> first_columns, span<int> points,
    Mapping &current,
    vector<bool> &used,
    vector<Mapping> &results) const
{
    const size_t n_pts = _problem->num_points();
    const auto &stmt = stmts[stmt_idx];
    bool allow_duplicate = _allow_duplicates;

    // 内部递归 Lambda 函数用于生成笛卡尔积
    const auto generate_combinations = [&](auto &&self, size_t v_idx)
    {
        if (results.size() >= _result_limit) return;
        // 所有新变量都已绑定
        if (v_idx == new_columns.size())
        {
            for (size_t i = 0; i < points.size(); ++i)
                points[i] = points[first_columns[i]];
            if (verify_bound_stmt(stmt, points))
            {
                // 当前谓词数值校验通过，进入下一条 Stmt 的匹配
                backtrack(stmts, stmt_idx + 1, current, used, results);
            }
            return;
        }

        // 为第 v_idx 个新变量尝试绑定每一个点
        const size_t column = new_columns[v_idx];
        for (size_t p = 0; p < n_pts; ++p)
        {
            if (!allow_duplicate && used[p])
                continue;
            points[column] = int(p);
            current.push_back({stmt.second[column], int(p)});
            used[p] = true;
            self(self, v_idx + 1);
            used[p] = false;
            current.pop_back();
            if (results.size() >= _result_limit) break;
        }
    };

    generate_combinations(generate_combinations, 0);
}

void CustomTheoremMatcher::backtrack(const vector<Stmt> &stmts, size_t stmt_idx,
                                     Mapping &current, vector<bool> &used,
                                     vector<Mapping> &results) const
{
    if (results.size() >= _result_limit) return;
    static thread_local uint32_t bt_ticks = 0;
    if (_solver != nullptr && (++bt_ticks & 255u) == 0u && _solver->deadline_exceeded())
        return;
    if (stmt_idx == stmts.size())
    {
        results.push_back(current);
        return;
    }

    const auto &stmt = stmts[stmt_idx];
    struct Argument
    {
        int bound;
        size_t first;
    };
    const size_t count = GetPointArgsCount(stmt);
    array<Argument, 8> small_arguments;
    array<int, 8> small_points;
    array<size_t, 8> small_cols;
    vector<Argument> wide_arguments;
    vector<int> wide_points;
    vector<size_t> wide_cols;
    if (count > small_arguments.size())
    {
        wide_arguments.resize(count);
        wide_points.resize(count);
        wide_cols.resize(count);
    }
    const bool small = count <= small_arguments.size();
    auto *arguments = small ? small_arguments.data() : wide_arguments.data();
    auto *points = small ? small_points.data() : wide_points.data();
    auto *new_columns = small ? small_cols.data() : wide_cols.data();
    size_t new_count = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const auto &name = stmt.second[i];
        points[i] = FindBinding(current, name);
        size_t first = i;
        if (points[i] < 0)
        {
            for (size_t j = 0; j < i; ++j)
                if (stmt.second[j] == name)
                {
                    first = j;
                    break;
                }
            if (first == i)
                new_columns[new_count++] = i;
        }
        arguments[i] = {points[i], first};
    }

    // A fully bound premise can use the same lookup for its numerical check.
    if (new_count == 0)
    {
        if (stmt.first == "__guard_ne_idx")
        {
            if (count == 2 && points[0] != points[1])
                backtrack(stmts, stmt_idx + 1, current, used, results);
            return;
        }
        if (verify_bound_stmt(stmt, {points, count}))
            backtrack(stmts, stmt_idx + 1, current, used, results);
        return;
    }

    const size_t n_pts = _problem->num_points();
    const size_t avail = _allow_duplicates ? n_pts : (n_pts > current.size() ? n_pts - current.size() : 0);
    const size_t bf_cost = compute_bf_cost(avail, new_count, _allow_duplicates);
    if ((stmt.first == "eqangle" || stmt.first == "eqratio") &&
        count == 8 && stmt.second.size() == 8 && _use_cache)
    {
        array<int, 8> bound_vals{};
        array<size_t, 8> first_cols{};
        for (size_t i = 0; i < 8; ++i)
        {
            bound_vals[i] = arguments[i].bound;
            first_cols[i] = arguments[i].first;
        }
        const bool left_bound = bound_vals[0] >= 0 && bound_vals[1] >= 0 &&
                                bound_vals[2] >= 0 && bound_vals[3] >= 0;
        const bool right_bound = bound_vals[4] >= 0 && bound_vals[5] >= 0 &&
                                 bound_vals[6] >= 0 && bound_vals[7] >= 0;
        const size_t n_pairs = n_pts * (n_pts > 0 ? n_pts - 1 : 0) / 2;
        const size_t half_table = n_pairs <= (size_t(1) << 20) ? n_pairs * n_pairs : (size_t(1) << 40);
        const bool is_eqangle = (stmt.first == "eqangle");

        if ((left_bound || right_bound) && bf_cost > 512)
        {
            if (is_eqangle)
                match_eqangle_lazy(stmts, stmt_idx, bound_vals, first_cols, current, used, results);
            else
                match_eqratio_lazy(stmts, stmt_idx, bound_vals, first_cols, current, used, results);
            return;
        }
        const int isolated_seg = find_isolated_segment(stmt, bound_vals, first_cols);
        if (isolated_seg >= 0 && bf_cost > 512 && new_count <= 5)
        {
            if (is_eqangle)
                match_eqangle_by_slope(stmts, stmt_idx, static_cast<size_t>(isolated_seg),
                                       bound_vals, first_cols, current, used, results);
            else
                match_eqratio_by_segment(stmts, stmt_idx, static_cast<size_t>(isolated_seg),
                                         bound_vals, first_cols, current, used, results);
            return;
        }
        if (new_count >= 5 && half_table <= (size_t(1) << 38) && bf_cost > 4 * half_table)
        {
            if (is_eqangle)
                match_eqangle_lazy(stmts, stmt_idx, bound_vals, first_cols, current, used, results);
            else
                match_eqratio_lazy(stmts, stmt_idx, bound_vals, first_cols, current, used, results);
            return;
        }
    }
    // 情况 B：利用预计算索引快速匹配
    else if (auto it = _index.find(stmt.first);
             it != _index.end() &&
             (it->second.empty() || it->second.arity == stmt.second.size()) &&
             count == stmt.second.size() &&
             (new_count > 1 || it->second.size() <= _problem->num_points()))
    {
        bool allow_duplicate = _allow_duplicates;

        // Compile a shared CSR projection index for bound argument columns under strict memory caps.
        const ProjectionIndex *selected_proj = nullptr;
        size_t sel_begin = 0;
        size_t sel_end = it->second.size();
        if (_problem->num_points() <= 256 && stmt.second.size() <= 8 && _projection_enabled)
        {
            unsigned mask = 0;
            uint64_t key = 0;
            for (size_t i = 0; i < stmt.second.size(); ++i)
            {
                const int value = arguments[i].bound;
                if (value != -1)
                {
                    mask |= (1u << i);
                    key = (key << 8) | uint64_t(value);
                }
            }
            if (mask)
            {
                auto [projection, inserted] = _projections.try_emplace({stmt.first, mask});
                auto &proj = projection->second;
                if (inserted)
                {
                    constexpr size_t projection_max_rows = 262144;
                    constexpr size_t projection_byte_limit = 32 * 1024 * 1024;
                    const size_t n_rows = it->second.size();
                    const size_t est_bytes = n_rows * (sizeof(uint32_t) + sizeof(uint64_t));
                    if (n_rows == 0 || n_rows > projection_max_rows ||
                        n_rows > UINT32_MAX ||
                        est_bytes > projection_byte_limit - _projection_bytes)
                    {
                        proj.skipped = true;
                    }
                    else
                    {
                        vector<pair<uint64_t, uint32_t>> entries;
                        entries.reserve(n_rows);
                        for (size_t row = 0; row < n_rows; ++row)
                        {
                            uint64_t row_key = 0;
                            for (size_t column = 0; column < stmt.second.size(); ++column)
                                if (mask & (1u << column))
                                    row_key = (row_key << 8) | uint64_t(it->second[row][column]);
                            entries.emplace_back(row_key, static_cast<uint32_t>(row));
                        }
                        std::stable_sort(entries.begin(), entries.end(),
                                         [](const auto &a, const auto &b) { return a.first < b.first; });
                        proj.rows.reserve(n_rows);
                        for (size_t idx = 0; idx < n_rows; ++idx)
                        {
                            if (idx == 0 || entries[idx].first != entries[idx - 1].first)
                            {
                                proj.keys.push_back(entries[idx].first);
                                proj.offsets.push_back(static_cast<uint32_t>(proj.rows.size()));
                            }
                            proj.rows.push_back(entries[idx].second);
                        }
                        proj.offsets.push_back(static_cast<uint32_t>(proj.rows.size()));
                        _projection_bytes += proj.keys.size() * sizeof(uint64_t) +
                                             proj.offsets.size() * sizeof(uint32_t) +
                                             proj.rows.size() * sizeof(uint32_t);
                    }
                }
                if (!proj.skipped)
                {
                    auto found = std::lower_bound(proj.keys.begin(), proj.keys.end(), key);
                    if (found == proj.keys.end() || *found != key)
                        return;
                    const size_t pos = static_cast<size_t>(found - proj.keys.begin());
                    selected_proj = &proj;
                    sel_begin = proj.offsets[pos];
                    sel_end = proj.offsets[pos + 1];
                }
            }
        }
        if (selected_proj || !(bf_cost < it->second.size() && bf_cost <= 8192))
        {
            const size_t candidate_count = sel_end - sel_begin;
            const size_t permutations = it->second.permutations_per_row();
            const bool skip_incompatible_groups = !selected_proj && !allow_duplicate &&
                permutations > 1 && _problem->num_points() <= 64;
            size_t distinct_variables = 0;
            if (skip_incompatible_groups)
                for (size_t column = 0; column < count; ++column)
                    distinct_variables += std::find(stmt.second.begin(),
                        stmt.second.begin() + column, stmt.second[column]) ==
                        stmt.second.begin() + column;
            for (size_t candidate = 0; candidate < candidate_count; ++candidate)
            {
                const auto combo = it->second[selected_proj ? selected_proj->rows[sel_begin + candidate] : candidate];
                if (skip_incompatible_groups && candidate % permutations == 0)
                {
                    // Swapping endpoints and halves preserves the distinct point
                    // count. An injective binding must match the variable count.
                    uint64_t point_mask = 0;
                    for (size_t column = 0; column < count; ++column)
                        point_mask |= uint64_t(1) << combo[column];
                    if (size_t(std::popcount(point_mask)) != distinct_variables)
                    {
                        candidate += permutations - 1;
                        continue;
                    }
                }
                size_t added_count = 0;
                bool conflict = false;

                for (size_t i = 0; i < stmt.second.size(); ++i)
                {
                    const auto [bound, first] = arguments[i];
                    const int bound_val = first == i ? bound : combo[first];
                    if (bound_val != -1)
                    {
                        if (bound_val != combo[i])
                        {
                            conflict = true;
                            break;
                        }
                    }
                    else
                    {
                        if (!allow_duplicate && used[combo[i]])
                        {
                            conflict = true;
                            break;
                        }
                        current.push_back({stmt.second[i], combo[i]});
                        used[combo[i]] = true;
                        added_count++;
                    }
                }

                if (!conflict)
                    backtrack(stmts, stmt_idx + 1, current, used, results);

                // 回溯清理
                while (added_count--)
                {
                    used[current.back().second] = false;
                    current.pop_back();
                }
                if (results.size() >= _result_limit) break;
            }
            return;
        }
    }
    // 情况 C：暴力枚举（无索引谓词、关闭缓存的 eqangle/eqratio，或低代价小范围回退）
    array<size_t, 8> small_first;
    vector<size_t> wide_first;
    if (!small)
        wide_first.resize(count);
    auto *first_columns = small ? small_first.data() : wide_first.data();
    for (size_t i = 0; i < count; ++i)
        first_columns[i] = arguments[i].first;
    enumerate_brute_force(stmts, stmt_idx, {new_columns, new_count},
                          {first_columns, count}, {points, count}, current, used, results);
}


void CustomTheoremMatcher::match_rule(const CustomRule &rule, span<const Mapping> anchors)
{
    auto planning_start = chrono::steady_clock::now();
    auto sorted_stmts = _static_plans ? static_plan(rule) : legacy_plan(rule);
    if (_validate_plan && sorted_stmts != legacy_plan(rule))
        throw std::runtime_error("Static plan differs for rule " + rule.rule);
    if (_early_guards && _implied_distance_checks)
    {
        const size_t implied = add_implied_distance_checks(sorted_stmts);
        if (implied && _debug_custom_match)
            cerr << "Implied distance checks for " << rule.rule << ": " << implied << '\n';
    }
    if (_solver != nullptr && _allow_duplicates && _early_guards && _implied_nontrivial_checks)
    {
        add_implied_nontrivial_checks(sorted_stmts, rule);
    }
    auto backtrack_start = chrono::steady_clock::now();
    _planning_seconds += chrono::duration<double>(backtrack_start-planning_start).count();
    // 2. 执行匹配（仅前提）
    Mapping current;
    vector<bool> used(_problem->num_points(), false);
    vector<Mapping> raw_results;
    if (!anchors.empty())
    {
        for (const auto &anchor : anchors)
        {
            current = anchor;
            std::fill(used.begin(), used.end(), false);
            for (const auto &entry : current) used[entry.second] = true;
            backtrack(sorted_stmts, 0, current, used, raw_results);
        }
    }
    else if (_shared_prefix && sorted_stmts.size() >= 2)
    {
        size_t depth = 0;
        set<string> prefix_variables;
        for (size_t i = 0; i < std::min(size_t(6), sorted_stmts.size()); ++i)
        {
            for (size_t j = 0; j < GetPointArgsCount(sorted_stmts[i]); ++j)
                prefix_variables.insert(sorted_stmts[i].second[j]);
            if (prefix_variables.size() > 8) break;
            ++depth;
        }
        if (depth == 0)
            backtrack(sorted_stmts, 0, current, used, raw_results);
        else
        {
            vector<Stmt> prefix(sorted_stmts.begin(), sorted_stmts.begin() + depth);
            vector<string> original_variables;
            if (_alpha_prefix)
            {
                for (auto &stmt : prefix)
                {
                    for (size_t i = 0; i < GetPointArgsCount(stmt); ++i)
                    {
                        auto &name = stmt.second[i];
                        auto existing = std::find(original_variables.begin(), original_variables.end(), name);
                        const size_t slot = existing - original_variables.begin();
                        if (existing == original_variables.end())
                            original_variables.push_back(name);
                        name.assign(1, char('A' + slot));
                    }
                }
            }
            auto cached = _prefix_matches.find(prefix);
            PrefixBindings temporary;
            const PrefixBindings *bindings = nullptr;
            if (cached != _prefix_matches.end())
            {
                ++_prefix_hits;
                bindings = &cached->second;
            }
            else
            {
                // Bound temporary materialization. An incomplete prefix is never
                // cached or used: rerun the complete original search instead.
                _result_limit = 5001;
                backtrack(prefix, 0, current, used, temporary.full);
                _result_limit = size_t(-1);
                const size_t match_count = temporary.full.size();
                if (match_count >= 5001)
                    backtrack(sorted_stmts, 0, current, used, raw_results);
                else if (_prefix_binding_count + match_count <= 100000)
                {
                    if (_compact_prefix)
                    {
                        temporary.compact.resize(match_count);
                        for (size_t i = 0; i < match_count; ++i)
                            for (const auto &[variable, point] : temporary.full[i])
                                temporary.compact[i][variable[0] - 'A'] = point;
                        vector<Mapping>().swap(temporary.full);
                    }
                    _prefix_binding_count += match_count;
                    bindings = &_prefix_matches.emplace(std::move(prefix), std::move(temporary)).first->second;
                }
                else
                    bindings = &temporary;
            }
            if (bindings)
            {
                for (const auto &binding : bindings->compact)
                {
                    current.clear();
                    std::fill(used.begin(), used.end(), false);
                    for (size_t i = 0; i < original_variables.size(); ++i)
                    {
                        current.push_back({original_variables[i], binding[i]});
                        used[binding[i]] = true;
                    }
                    backtrack(sorted_stmts, depth, current, used, raw_results);
                }
                for (const auto &binding : bindings->full)
                {
                    if (_alpha_prefix)
                    {
                        current.clear();
                        for (const auto &[variable, point] : binding)
                            current.push_back({original_variables[variable[0] - 'A'], point});
                    }
                    else
                        current = binding;
                    std::fill(used.begin(), used.end(), false);
                    for (const auto &entry : current) used[entry.second] = true;
                    backtrack(sorted_stmts, depth, current, used, raw_results);
                }
            }
        }
    }
    else
        backtrack(sorted_stmts, 0, current, used, raw_results);

    auto emitting_start = chrono::steady_clock::now();
    _backtrack_seconds += chrono::duration<double>(emitting_start-backtrack_start).count();
    // 3. 结果转换与去重
    struct BindingHash
    {
        size_t operator()(const vector<int> &indices) const
        {
            size_t value = 0;
            for (int index : indices)
                value = value * 31 + static_cast<size_t>(index);
            return value;
        }
    };
    std::unordered_set<vector<int>, BindingHash> unique_mappings;
    vector<int> indices;
    const bool dedup_implications = _deduplicate_grounded_early || _deduplicate_grounded;
    const bool fast_stream =
        _solver != nullptr &&
        _problem->num_points() <= 256 &&
        std::all_of(rule.premises.begin(), rule.premises.end(), [](const Stmt &s) {
            return s.second.size() <= 8 && s.second.size() == GetPointArgsCount(s);
        }) &&
        std::all_of(rule.conclusions.begin(), rule.conclusions.end(), [](const Stmt &s) {
            return s.second.size() <= 8 && s.second.size() == GetPointArgsCount(s);
        });
    const uint32_t rule_id = _solver ? _solver->intern_rule_name(rule.rule) : 0;
    const bool debug_match = _debug_custom_match;
    vector<uint32_t> hyp_ids;
    vector<uint32_t> conc_ids;
    vector<uint32_t> key_hyps;
    vector<uint32_t> key_concs;
    vector<Proof *> hyp_ptrs;
    vector<Proof *> conc_ptrs;
    string grounded_key;
    for (const auto &mapping : raw_results)
    {
        // The plan introduces variables in a fixed order on every branch.
        indices.clear();
        for (const auto &[name, point] : mapping)
            indices.push_back(point);
        if (anchors.empty() && !unique_mappings.insert(indices).second)
            continue;

        // Guard checks only depend on the binding and share the early-check cache.
        if (!std::all_of(rule.guards.begin(), rule.guards.end(), [&](const Stmt &guard) {
                return verify_stmt(guard, mapping, true);
            }))
            continue;

        auto build_stmt = [&](const Stmt &s_stmt) -> unique_ptr<Statement>
        {
            vector<string> args;
            const size_t point_args = GetPointArgsCount(s_stmt);
            for (size_t i = 0; i < point_args; ++i)
            {
                const int point = mapping.find(s_stmt.second[i]);
                if (point < 0)
                {
                    // Variable not mapped to any concrete point in this
                    // problem — the rule does not apply.  Return nullptr
                    // so the caller silently skips this match.
                    return nullptr;
                }
                args.push_back(_problem->point(point).name());
            }
            if (point_args < s_stmt.second.size())
                args.push_back(s_stmt.second.back());
            try
            {
                return _problem->create_statement(s_stmt.first, args);
            }
            catch (const exception &)
            {
                return nullptr; // silently skip invalid statements
            }
        };

        if (fast_stream)
        {
            auto resolve_stmt_id = [&](const Stmt &s_stmt, bool skip_trivial) -> uint32_t
            {
                const size_t count = s_stmt.second.size();
                array<int, 8> pts{};
                for (size_t i = 0; i < count; ++i)
                {
                    const int pt = mapping.find(s_stmt.second[i]);
                    if (pt < 0)
                        return UINT32_MAX;
                    pts[i] = pt;
                }
                if (skip_trivial && IsTrivialConclusion(s_stmt, {pts.data(), count}))
                    return UINT32_MAX;
                if (!verify_bound_stmt(s_stmt, {pts.data(), count}))
                    return UINT32_MAX;

                canonicalize_points(s_stmt.first, {pts.data(), count});
                uint64_t canon_key = 0;
                for (size_t i = 0; i < count; ++i)
                    canon_key = (canon_key << 8) | uint64_t(pts[i]);

                auto &cache = _grounded_argument_ids[s_stmt.first][count];
                if (auto found = cache.find(canon_key); found != cache.end())
                    return found->second;

                auto statement = build_stmt(s_stmt);
                if (!statement)
                    return UINT32_MAX;
                auto normalized = statement->normalize();
                auto norm_str = normalized->to_string();
                auto [it, inserted] = _grounded_statement_ids.try_emplace(
                    std::move(norm_str), static_cast<uint32_t>(_id_to_proof.size()));
                if (inserted)
                {
                    _id_to_proof.push_back(nullptr);
                    _id_to_pending_stmt.push_back(std::move(normalized));
                }
                const uint32_t id = it->second;
                if (_grounded_argument_count < 1000000)
                {
                    cache.emplace(canon_key, id);
                    ++_grounded_argument_count;
                }
                return id;
            };

            hyp_ids.clear();
            hyp_ids.reserve(rule.premises.size());
            bool premises_ok = true;
            for (const auto &s_stmt : rule.premises)
            {
                const uint32_t hid = resolve_stmt_id(s_stmt, false);
                if (hid == UINT32_MAX)
                {
                    premises_ok = false;
                    break;
                }
                hyp_ids.push_back(hid);
            }
            if (!premises_ok)
                continue;

            conc_ids.clear();
            conc_ids.reserve(rule.conclusions.size());
            for (const auto &s_stmt : rule.conclusions)
            {
                const uint32_t cid = resolve_stmt_id(s_stmt, _filter_trivial_conclusions);
                if (cid == UINT32_MAX)
                    continue;
                if (std::find(hyp_ids.begin(), hyp_ids.end(), cid) != hyp_ids.end())
                    continue;
                if (std::find(conc_ids.begin(), conc_ids.end(), cid) == conc_ids.end())
                    conc_ids.push_back(cid);
            }
            if (conc_ids.empty())
                continue;

            if (dedup_implications)
            {
                key_hyps = hyp_ids;
                std::sort(key_hyps.begin(), key_hyps.end());
                key_hyps.erase(std::unique(key_hyps.begin(), key_hyps.end()), key_hyps.end());
                key_concs = conc_ids;
                std::sort(key_concs.begin(), key_concs.end());

                grounded_key.assign(1, 'B');
                auto append_u32 = [&](uint32_t value)
                {
                    grounded_key.append(reinterpret_cast<const char *>(&value), sizeof(value));
                };
                append_u32(static_cast<uint32_t>(key_hyps.size()));
                for (uint32_t hid : key_hyps)
                    append_u32(hid);
                for (uint32_t cid : key_concs)
                    append_u32(cid);

                if (_grounded_theorem_keys.contains(grounded_key))
                    continue;
                constexpr size_t key_byte_limit = 64 * 1024 * 1024;
                if (grounded_key.size() <= key_byte_limit - _grounded_key_bytes)
                {
                    _grounded_key_bytes += grounded_key.size();
                    _grounded_theorem_keys.insert(std::move(grounded_key));
                }
            }

            auto materialize = [&](uint32_t id) -> Proof *
            {
                Proof *&pf = _id_to_proof[id];
                if (!pf)
                {
                    pf = _solver->insert_statement(_id_to_pending_stmt[id]);
                    _id_to_pending_stmt[id].reset();
                }
                return pf;
            };
            hyp_ptrs.clear();
            hyp_ptrs.reserve(hyp_ids.size());
            for (uint32_t hid : hyp_ids)
                hyp_ptrs.push_back(materialize(hid));
            conc_ptrs.clear();
            conc_ptrs.reserve(conc_ids.size());
            for (uint32_t cid : conc_ids)
                conc_ptrs.push_back(materialize(cid));

            _solver->insert_application(rule_id, hyp_ptrs, conc_ptrs);
            ++_emitted_count;
            if (debug_match)
                ++_debug_by_rule[rule.rule];
            continue;
        }

        Theorem thm(rule.name, rule.rule);

        bool premises_ok = true;
        for (const auto &s_stmt : rule.premises)
        {
            if (auto res_stmt = build_stmt(s_stmt))
            {
                thm.add_hypothesis(move(res_stmt));
            }
            else
            {
                premises_ok = false;
                break;
            }
        }
        if (!premises_ok)
            continue;

        // 前提须整体通过数值校验，否则这组匹配本身不成立。
        if (!thm.check_hypotheses_numerically())
            continue;

        // 结论逐条数值校验：merge_same_premise 合并出的多结论规则，某条结论
        // 在具体坐标下可能因精度或退化而校验失败——只丢弃该结论，而非因为
        // 一条结论没过就连带丢弃同一前提下已经验证通过的其它结论。
        //
        // 结论不参与 backtrack 匹配（见上），意味着结论里出现的点必须全部来自
        // 前提绑定的 mapping；如果规则本身有问题、结论引用了前提里没出现的点
        // （如 rule_text 写成 "... => eqangle A B C D X Y X Y" 但前提只有
        // A B C D），build_stmt 会把未绑定的原始变量名当成点名传给
        // create_statement，导致该点在当前 problem 中查找失败而崩溃。跳过
        // 这类结论，而不是让整条匹配崩掉。
        for (const auto &s_stmt : rule.conclusions)
        {
            auto res_stmt = build_stmt(s_stmt);
            if (res_stmt &&
                !(_solver != nullptr && _filter_trivial_conclusions && res_stmt->trivial()) &&
                res_stmt->check_numerically() &&
                stmt_instance_ok(s_stmt, mapping))
            {
                thm.add_conclusion(move(res_stmt));
            }
        }

        if (!thm.conclusions().empty())
        {
            emit_theorem(thm.normalize());
        }
    }
    _emitting_seconds += chrono::duration<double>(chrono::steady_clock::now()-emitting_start).count();
}
