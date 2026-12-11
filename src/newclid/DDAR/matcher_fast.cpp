#include "matcher_internal.hpp"
#include "fast_ddar_proto.hpp"

using namespace std;
using namespace ddar_matcher_internal;

static inline bool pack_static_atom_fast(const StaticAtom &atom, const uint8_t *row,
                                         uint64_t &out_key, bool &is_guard) noexcept
{
    is_guard = false;
    uint8_t p[8];
    for (uint8_t i = 0; i < atom.arity; ++i)
    {
        const uint8_t pt = row[atom.vars[i]];
        if (pt >= fast_ddar::MAX_PTS) return false;
        p[i] = pt;
    }
    switch (atom.pred)
    {
    case FastPred::COLL:
        if (atom.arity != 3) return false;
        out_key = fast_ddar::k_coll(p[0], p[1], p[2]);
        return true;
    case FastPred::PARA:
        if (atom.arity != 4) return false;
        out_key = fast_ddar::k_para(p[0], p[1], p[2], p[3]);
        return true;
    case FastPred::PERP:
        if (atom.arity != 4) return false;
        out_key = fast_ddar::k_perp(p[0], p[1], p[2], p[3]);
        return true;
    case FastPred::CONG:
        if (atom.arity != 4) return false;
        out_key = fast_ddar::k_cong(p[0], p[1], p[2], p[3]);
        return true;
    case FastPred::MIDP:
        if (atom.arity != 3) return false;
        out_key = fast_ddar::k_midp(p[0], p[1], p[2]);
        return true;
    case FastPred::CYCLIC:
        if (atom.arity != 4) return false;
        out_key = fast_ddar::k_cyclic(p[0], p[1], p[2], p[3]);
        return true;
    case FastPred::CIRCLE:
        if (atom.arity != 4) return false;
        out_key = fast_ddar::k_circle(p[0], p[1], p[2], p[3]);
        return true;
    case FastPred::SIMTRI:
        if (atom.arity != 6) return false;
        out_key = fast_ddar::k_tri2(fast_ddar::P_SIMTRI, p[0], p[1], p[2], p[3], p[4], p[5]);
        return true;
    case FastPred::SIMTRIR:
        if (atom.arity != 6) return false;
        out_key = fast_ddar::k_tri2(fast_ddar::P_SIMTRIR, p[0], p[1], p[2], p[3], p[4], p[5]);
        return true;
    case FastPred::CONTRI:
        if (atom.arity != 6) return false;
        out_key = fast_ddar::k_tri2(fast_ddar::P_CONTRI, p[0], p[1], p[2], p[3], p[4], p[5]);
        return true;
    case FastPred::CONTRIR:
        if (atom.arity != 6) return false;
        out_key = fast_ddar::k_tri2(fast_ddar::P_CONTRIR, p[0], p[1], p[2], p[3], p[4], p[5]);
        return true;
    case FastPred::EQANGLE:
        if (atom.arity != 8) return false;
        out_key = fast_ddar::k_eqangle(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        return true;
    case FastPred::EQRATIO:
        if (atom.arity != 8) return false;
        out_key = fast_ddar::k_eqratio(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        return true;
    case FastPred::EQPOINT:
        if (atom.arity != 2) return false;
        out_key = fast_ddar::k_eqpoint(p[0], p[1]);
        return true;
    case FastPred::NCOLL:
    case FastPred::NPARA:
    case FastPred::NPERP:
    case FastPred::SAMECLOCK:
    case FastPred::SAMESIDE:
    case FastPred::NSAMESIDE:
    case FastPred::GUARD_DIFF:
    case FastPred::GUARD_ANGLE_DEFINED:
    case FastPred::GUARD_NEQANGLE:
    case FastPred::GUARD_NCYCLIC:
    case FastPred::GUARD_NE_IDX:
        is_guard = true;
        return true;
    default:
        return false;
    }
}

struct CustomTheoremMatcher::HalfFilterFast
{
    bool impossible = false;
    bool needs_shared = false;
    bool needs_same_seg = false;
    int b0 = -1, b1 = -1, b2 = -1, b3 = -1;

    static HalfFilterFast prepare(const FastStep &step, size_t off, const array<int, 8> &bound)
    {
        HalfFilterFast filter;
        const uint8_t s0 = step.vars[off];
        const uint8_t s1 = step.vars[off + 1];
        const uint8_t s2 = step.vars[off + 2];
        const uint8_t s3 = step.vars[off + 3];
        filter.b0 = bound[off];
        filter.b1 = bound[off + 1];
        filter.b2 = bound[off + 2];
        filter.b3 = bound[off + 3];
        if (s0 == s1 || s2 == s3 ||
            (filter.b0 >= 0 && filter.b0 == filter.b1) ||
            (filter.b2 >= 0 && filter.b2 == filter.b3))
        {
            filter.impossible = true;
            return filter;
        }
        filter.needs_shared = (off == 0) ? step.left_shared : step.right_shared;
        filter.needs_same_seg = (off == 0) ? step.left_same_seg : step.right_same_seg;
        return filter;
    }

    bool accepts(int u1, int u2, int v1, int v2) const
    {
        if (needs_same_seg && !(u1 == v1 && u2 == v2))
            return false;
        if (needs_shared && u1 != v1 && u1 != v2 && u2 != v1 && u2 != v2)
            return false;
        if (b0 >= 0 && b0 != u1 && b0 != u2)
            return false;
        if (b1 >= 0 && b1 != u1 && b1 != u2)
            return false;
        if (b2 >= 0 && b2 != v1 && b2 != v2)
            return false;
        if (b3 >= 0 && b3 != v1 && b3 != v2)
            return false;
        return true;
    }
};

bool CustomTheoremMatcher::try_bind_half_fast(
    const FastStep &step, size_t offset,
    const array<int, 4> &pts, const array<int, 8> &bound,
    array<int, 8> &vals, array<int, 64> &binding,
    uint8_t *used, bool allow_duplicate,
    array<uint8_t, 4> &added_vars, size_t &added_count)
{
    added_count = 0;
    for (size_t k = 0; k < 4; ++k)
    {
        const size_t col = offset + k;
        const int pt = pts[k];
        if (bound[col] != -1)
        {
            if (pt != bound[col])
            {
                while (added_count--)
                {
                    const uint8_t v = added_vars[added_count];
                    used[binding[v]] = 0;
                    binding[v] = -1;
                }
                return false;
            }
            vals[col] = pt;
        }
        else if (step.first_cols[col] < col)
        {
            if (pt != vals[step.first_cols[col]])
            {
                while (added_count--)
                {
                    const uint8_t v = added_vars[added_count];
                    used[binding[v]] = 0;
                    binding[v] = -1;
                }
                return false;
            }
            vals[col] = pt;
        }
        else
        {
            if (!allow_duplicate && used[pt])
            {
                while (added_count--)
                {
                    const uint8_t v = added_vars[added_count];
                    used[binding[v]] = 0;
                    binding[v] = -1;
                }
                return false;
            }
            vals[col] = pt;
            const uint8_t v = step.vars[col];
            binding[v] = pt;
            used[pt] = 1;
            added_vars[added_count++] = v;
        }
    }
    return true;
}

void CustomTheoremMatcher::match_eqangle_bound_half_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    size_t free_off, const array<int, 8> &bound,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    const FastStep &step = steps[step_idx];
    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    const size_t bound_off = 4 - free_off;
    const HalfFilterFast free_filter = HalfFilterFast::prepare(step, free_off, bound);
    if (free_filter.impossible)
        return;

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
    if ((free_off == 4 && step.right_same_seg) || (free_off == 0 && step.left_same_seg))
    {
        ensure_dists();
        if (_dists.empty())
            return;
        const double min_d = _dists.front().len;
        if (!Numerical::close_enough(cross * min_d * min_d, 0.0))
            return;
    }

    ensure_angles();
    if (_angle_buckets[0].angles.empty() && _angle_buckets[1].angles.empty() && _angle_buckets[2].angles.empty())
        return;

    double val = std::atan2(cross, dot);
    if (val < 0.0) val += M_PI;
    if (val >= M_PI) val -= M_PI;
    const double len_prod = std::sqrt(len1_sq * len2_sq);
    if (!std::isfinite(len_prod) || !(len_prod > 0))
        return;

    const bool allow_duplicate = _allow_duplicates;
    auto try_cand = [&](const AngleInfo &cand)
    {
        if (!free_filter.accepts(cand.p1, cand.p2, cand.p3, cand.p4))
            return;
        if (!Numerical::close_enough(cross * cand.dot, cand.cross * dot))
            return;
        array<int, 8> once_vals = bound;
        once_vals[free_off] = cand.p1;
        once_vals[free_off + 1] = cand.p2;
        once_vals[free_off + 2] = cand.p3;
        once_vals[free_off + 3] = cand.p4;
        if (!verify_bound_fast(step.pred, once_vals, step.memo))
            return;
        const array<array<int, 4>, 4> flips{{
            {cand.p1, cand.p2, cand.p3, cand.p4},
            {cand.p1, cand.p2, cand.p4, cand.p3},
            {cand.p2, cand.p1, cand.p3, cand.p4},
            {cand.p2, cand.p1, cand.p4, cand.p3},
        }};
        array<uint8_t, 4> added_vars{};
        for (const auto &flip : flips)
        {
            if (out_buf.size() >= byte_limit)
                return;
            array<int, 8> vals = bound;
            size_t added = 0;
            if (!try_bind_half_fast(step, free_off, flip, bound, vals, binding, used, allow_duplicate, added_vars, added))
                continue;
            backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
            while (added--)
            {
                const uint8_t v = added_vars[added];
                used[binding[v]] = 0;
                binding[v] = -1;
            }
        }
    };

    for (const auto &bucket : _angle_buckets)
    {
        if (bucket.angles.empty())
            continue;
        const double prod = len_prod * bucket.min_prod;
        const double eps =
            (2.0 * Numerical::absolute_tolerance() >= M_PI * prod)
                ? M_PI
                : std::min(M_PI, std::max(2e-3, 2.0 * Numerical::absolute_tolerance() / prod) + 1e-6);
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
                if (out_buf.size() >= byte_limit)
                    return;
                try_cand(*it);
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
}

void CustomTheoremMatcher::match_eqratio_bound_half_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    size_t free_off, const array<int, 8> &bound,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    const FastStep &step = steps[step_idx];
    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    const size_t bound_off = 4 - free_off;
    const HalfFilterFast free_filter = HalfFilterFast::prepare(step, free_off, bound);
    if (free_filter.impossible)
        return;

    const Dist dist_up(_problem->point(bound[bound_off]), _problem->point(bound[bound_off + 1]));
    const Dist dist_down(_problem->point(bound[bound_off + 2]), _problem->point(bound[bound_off + 3]));
    if (!dist_up.check_nondegen() || !dist_down.check_nondegen())
        return;
    const double up = dist_up.to_double();
    const double down = dist_down.to_double();
    const double ratio = up / down;
    if (!(down > 0) || !std::isfinite(ratio) || !std::isfinite(up) || !std::isfinite(down))
        return;
    if ((free_off == 4 && step.right_same_seg) || (free_off == 0 && step.left_same_seg))
    {
        ensure_dists();
        if (_dists.empty())
            return;
        const double min_d = _dists.front().len;
        if (!Numerical::close_enough(up * min_d, down * min_d))
            return;
    }

    ensure_ratios();
    if (_ratios.empty())
        return;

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

    const bool allow_duplicate = _allow_duplicates;
    array<uint8_t, 4> added_vars{};
    for (auto it = begin; it != end; ++it)
    {
        if (out_buf.size() >= byte_limit)
            return;
        if (!Numerical::close_enough(up * it->down, down * it->up))
            continue;
        if (!free_filter.accepts(it->a, it->b, it->c, it->d))
            continue;
        array<int, 8> once_vals = bound;
        once_vals[free_off] = it->a;
        once_vals[free_off + 1] = it->b;
        once_vals[free_off + 2] = it->c;
        once_vals[free_off + 3] = it->d;
        if (!verify_bound_fast(step.pred, once_vals, step.memo))
            continue;
        const array<array<int, 4>, 4> flips{{
            {it->a, it->b, it->c, it->d},
            {it->a, it->b, it->d, it->c},
            {it->b, it->a, it->c, it->d},
            {it->b, it->a, it->d, it->c},
        }};
        for (const auto &flip : flips)
        {
            if (out_buf.size() >= byte_limit)
                return;
            array<int, 8> vals = bound;
            size_t added = 0;
            if (!try_bind_half_fast(step, free_off, flip, bound, vals, binding, used, allow_duplicate, added_vars, added))
                continue;
            backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
            while (added--)
            {
                const uint8_t v = added_vars[added];
                used[binding[v]] = 0;
                binding[v] = -1;
            }
        }
    }
}

void CustomTheoremMatcher::match_eqangle_lazy_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    const array<int, 8> &bound,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    const FastStep &step = steps[step_idx];
    if (step.left_bound || step.right_bound)
    {
        match_eqangle_bound_half_fast(steps, step_idx, step_limit, step.left_bound ? 4 : 0,
                                      bound, binding, used, out_buf, stride, out_vars, max_depth_reached);
        return;
    }

    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    const HalfFilterFast left_filter = HalfFilterFast::prepare(step, 0, bound);
    const HalfFilterFast right_filter = HalfFilterFast::prepare(step, 4, bound);
    if (left_filter.impossible || right_filter.impossible)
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
                    if (out_buf.size() >= byte_limit)
                        return;
                    on_candidate(*it);
                }
            };
            if (eps >= M_PI * 0.5)
                scan_range(0.0, M_PI);
            else
            {
                scan_range(std::max(0.0, val - eps), std::min(M_PI, val + eps));
                if (val - eps < 0.0) scan_range(M_PI + val - eps, M_PI);
                if (val + eps > M_PI) scan_range(0.0, val + eps - M_PI);
            }
        }
    };

    array<uint8_t, 4> added_left_vars{};
    array<uint8_t, 4> added_right_vars{};
    for (const auto &left_bucket : _angle_buckets)
    {
        for (const auto &left : left_bucket.angles)
        {
            if (out_buf.size() >= byte_limit)
                break;
            if (!left_filter.accepts(left.p1, left.p2, left.p3, left.p4))
                continue;
            const array<array<int, 4>, 4> left_flips{{
                {left.p1, left.p2, left.p3, left.p4},
                {left.p1, left.p2, left.p4, left.p3},
                {left.p2, left.p1, left.p3, left.p4},
                {left.p2, left.p1, left.p4, left.p3},
            }};
            array<size_t, 4> valid_lflips{};
            size_t n_valid_lflips = 0;
            for (size_t fi = 0; fi < 4; ++fi)
            {
                array<int, 8> probe_vals = bound;
                size_t added_left = 0;
                if (try_bind_half_fast(step, 0, left_flips[fi], bound, probe_vals, binding, used, allow_duplicate, added_left_vars, added_left))
                {
                    valid_lflips[n_valid_lflips++] = fi;
                    while (added_left--)
                    {
                        const uint8_t v = added_left_vars[added_left];
                        used[binding[v]] = 0;
                        binding[v] = -1;
                    }
                }
            }
            if (n_valid_lflips == 0)
                continue;
            scan_window(left.value, left.len_prod, [&](const AngleInfo &right)
            {
                if (!right_filter.accepts(right.p1, right.p2, right.p3, right.p4))
                    return;
                if (!Numerical::close_enough(left.cross * right.dot, right.cross * left.dot))
                    return;
                const array<int, 8> once_vals{left.p1, left.p2, left.p3, left.p4, right.p1, right.p2, right.p3, right.p4};
                if (!verify_bound_fast(step.pred, once_vals, step.memo))
                    return;
                const array<array<int, 4>, 4> right_flips{{
                    {right.p1, right.p2, right.p3, right.p4},
                    {right.p1, right.p2, right.p4, right.p3},
                    {right.p2, right.p1, right.p3, right.p4},
                    {right.p2, right.p1, right.p4, right.p3},
                }};
                for (size_t li = 0; li < n_valid_lflips; ++li)
                {
                    if (out_buf.size() >= byte_limit)
                        return;
                    array<int, 8> vals = bound;
                    size_t added_left = 0;
                    if (!try_bind_half_fast(step, 0, left_flips[valid_lflips[li]], bound, vals, binding, used, allow_duplicate, added_left_vars, added_left))
                        continue;
                    for (const auto &rflip : right_flips)
                    {
                        if (out_buf.size() >= byte_limit)
                            break;
                        size_t added_right = 0;
                        if (!try_bind_half_fast(step, 4, rflip, bound, vals, binding, used, allow_duplicate, added_right_vars, added_right))
                            continue;
                        backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
                        while (added_right--)
                        {
                            const uint8_t v = added_right_vars[added_right];
                            used[binding[v]] = 0;
                            binding[v] = -1;
                        }
                    }
                    while (added_left--)
                    {
                        const uint8_t v = added_left_vars[added_left];
                        used[binding[v]] = 0;
                        binding[v] = -1;
                    }
                }
            });
        }
    }
}

void CustomTheoremMatcher::match_eqratio_lazy_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    const array<int, 8> &bound,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    const FastStep &step = steps[step_idx];
    if (step.left_bound || step.right_bound)
    {
        match_eqratio_bound_half_fast(steps, step_idx, step_limit, step.left_bound ? 4 : 0,
                                      bound, binding, used, out_buf, stride, out_vars, max_depth_reached);
        return;
    }

    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    const HalfFilterFast left_filter = HalfFilterFast::prepare(step, 0, bound);
    const HalfFilterFast right_filter = HalfFilterFast::prepare(step, 4, bound);
    if (left_filter.impossible || right_filter.impossible)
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
            if (out_buf.size() >= byte_limit)
                return;
            if (!Numerical::close_enough(up * it->down, down * it->up))
                continue;
            on_candidate(*it);
        }
    };
    array<uint8_t, 4> added_left_vars{};
    array<uint8_t, 4> added_right_vars{};
    for (const auto &left : _ratios)
    {
        if (out_buf.size() >= byte_limit)
            break;
        if (!left_filter.accepts(left.a, left.b, left.c, left.d))
            continue;
        const array<array<int, 4>, 4> left_flips{{
            {left.a, left.b, left.c, left.d},
            {left.a, left.b, left.d, left.c},
            {left.b, left.a, left.c, left.d},
            {left.b, left.a, left.d, left.c},
        }};
        array<size_t, 4> valid_lflips{};
        size_t n_valid_lflips = 0;
        for (size_t fi = 0; fi < 4; ++fi)
        {
            array<int, 8> probe_vals = bound;
            size_t added_left = 0;
            if (try_bind_half_fast(step, 0, left_flips[fi], bound, probe_vals, binding, used, allow_duplicate, added_left_vars, added_left))
            {
                valid_lflips[n_valid_lflips++] = fi;
                while (added_left--)
                {
                    const uint8_t v = added_left_vars[added_left];
                    used[binding[v]] = 0;
                    binding[v] = -1;
                }
            }
        }
        if (n_valid_lflips == 0)
            continue;
        scan_window(left.value, left.up, left.down, [&](const RatioInfo &right)
        {
            if (!right_filter.accepts(right.a, right.b, right.c, right.d))
                return;
            const array<int, 8> once_vals{left.a, left.b, left.c, left.d, right.a, right.b, right.c, right.d};
            if (!verify_bound_fast(step.pred, once_vals, step.memo))
                return;
            const array<array<int, 4>, 4> right_flips{{
                {right.a, right.b, right.c, right.d},
                {right.a, right.b, right.d, right.c},
                {right.b, right.a, right.c, right.d},
                {right.b, right.a, right.d, right.c},
            }};
            for (size_t li = 0; li < n_valid_lflips; ++li)
            {
                if (out_buf.size() >= byte_limit)
                    return;
                array<int, 8> vals = bound;
                size_t added_left = 0;
                if (!try_bind_half_fast(step, 0, left_flips[valid_lflips[li]], bound, vals, binding, used, allow_duplicate, added_left_vars, added_left))
                    continue;
                for (const auto &rflip : right_flips)
                {
                    if (out_buf.size() >= byte_limit)
                        break;
                    size_t added_right = 0;
                    if (!try_bind_half_fast(step, 4, rflip, bound, vals, binding, used, allow_duplicate, added_right_vars, added_right))
                        continue;
                    backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
                    while (added_right--)
                    {
                        const uint8_t v = added_right_vars[added_right];
                        used[binding[v]] = 0;
                        binding[v] = -1;
                    }
                }
                while (added_left--)
                {
                    const uint8_t v = added_left_vars[added_left];
                    used[binding[v]] = 0;
                    binding[v] = -1;
                }
            }
        });
    }
}

void CustomTheoremMatcher::match_eqratio_by_segment_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    size_t target_seg, const array<int, 8> &bound,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    ensure_dists();
    if (_dists.empty())
        return;

    const FastStep &step = steps[step_idx];
    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    const size_t n_pts = _problem->num_points();
    const bool allow_duplicate = _allow_duplicates;
    const size_t c0 = 2 * target_seg;
    const size_t c1 = c0 + 1;
    const size_t partner = 3 - target_seg;
    const size_t other_a = (target_seg == 0 || target_seg == 3) ? 1 : 0;
    const size_t other_b = (target_seg == 0 || target_seg == 3) ? 2 : 3;
    const uint8_t v0 = step.vars[c0];
    const uint8_t v1 = step.vars[c1];

    array<size_t, 6> other_new{};
    size_t other_count = 0;
    for (size_t col = 0; col < 8; ++col)
        if (col != c0 && col != c1 && bound[col] < 0 && step.first_cols[col] == col)
            other_new[other_count++] = col;

    array<int, 8> vals = bound;
    auto bind_and_recurse = [&](int u, int v)
    {
        if (out_buf.size() >= byte_limit)
            return;
        if (!allow_duplicate && (used[u] || used[v]))
            return;
        vals[c0] = u;
        vals[c1] = v;
        binding[v0] = u;
        binding[v1] = v;
        used[u] = 1;
        used[v] = 1;
        if (verify_bound_fast(step.pred, vals, step.memo))
            backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
        used[v] = 0;
        used[u] = 0;
        binding[v1] = -1;
        binding[v0] = -1;
    };

    const auto enum_other = [&](auto &&self, size_t k) -> void
    {
        if (out_buf.size() >= byte_limit)
            return;
        if (k == other_count)
        {
            for (size_t col = 0; col < 8; ++col)
                if (col != c0 && col != c1 && bound[col] < 0 && step.first_cols[col] < col)
                    vals[col] = vals[step.first_cols[col]];

            array<double, 4> lens{};
            for (size_t s = 0; s < 4; ++s)
            {
                if (s == target_seg) continue;
                const Dist d(_problem->point(vals[2 * s]), _problem->point(vals[2 * s + 1]));
                if (!d.check_nondegen()) return;
                const double len = d.to_double();
                if (!std::isfinite(len) || !(len > 0)) return;
                lens[s] = len;
            }
            const double P = lens[partner];
            const double Q = lens[other_a] * lens[other_b];
            const double target = Q / P;
            if (!std::isfinite(target) || !(target > 0)) return;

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
                if (out_buf.size() >= byte_limit) return;
                if (!Numerical::close_enough(it->len * P, Q)) continue;
                if (!allow_duplicate && (used[it->p1] || used[it->p2])) continue;
                bind_and_recurse(it->p1, it->p2);
                bind_and_recurse(it->p2, it->p1);
            }
            return;
        }
        const size_t col = other_new[k];
        const uint8_t vc = step.vars[col];
        for (size_t p = 0; p < n_pts; ++p)
        {
            if (out_buf.size() >= byte_limit) return;
            if (!allow_duplicate && used[p]) continue;
            vals[col] = static_cast<int>(p);
            binding[vc] = static_cast<int>(p);
            used[p] = 1;
            self(self, k + 1);
            used[p] = 0;
            binding[vc] = -1;
        }
    };
    enum_other(enum_other, 0);
}

void CustomTheoremMatcher::match_eqangle_by_slope_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    size_t target_seg, const array<int, 8> &bound,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    ensure_slopes();
    if (_slopes.empty())
        return;

    const FastStep &step = steps[step_idx];
    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    const size_t n_pts = _problem->num_points();
    const bool allow_duplicate = _allow_duplicates;
    const size_t c0 = 2 * target_seg;
    const size_t c1 = c0 + 1;
    const size_t partner = 3 - target_seg;
    const size_t other_a = (target_seg == 0 || target_seg == 3) ? 1 : 0;
    const size_t other_b = (target_seg == 0 || target_seg == 3) ? 2 : 3;
    const uint8_t v0 = step.vars[c0];
    const uint8_t v1 = step.vars[c1];

    array<size_t, 6> other_new{};
    size_t other_count = 0;
    for (size_t col = 0; col < 8; ++col)
        if (col != c0 && col != c1 && bound[col] < 0 && step.first_cols[col] == col)
            other_new[other_count++] = col;

    array<int, 8> vals = bound;
    auto bind_and_recurse = [&](int u, int v)
    {
        if (out_buf.size() >= byte_limit)
            return;
        if (!allow_duplicate && (used[u] || used[v]))
            return;
        vals[c0] = u;
        vals[c1] = v;
        binding[v0] = u;
        binding[v1] = v;
        used[u] = 1;
        used[v] = 1;
        if (verify_bound_fast(step.pred, vals, step.memo))
            backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
        used[v] = 0;
        used[u] = 0;
        binding[v1] = -1;
        binding[v0] = -1;
    };

    const auto enum_other = [&](auto &&self, size_t k) -> void
    {
        if (out_buf.size() >= byte_limit)
            return;
        if (k == other_count)
        {
            for (size_t col = 0; col < 8; ++col)
                if (col != c0 && col != c1 && bound[col] < 0 && step.first_cols[col] < col)
                    vals[col] = vals[step.first_cols[col]];

            array<double, 4> theta{};
            array<double, 4> lens{};
            for (size_t s = 0; s < 4; ++s)
            {
                if (s == target_seg) continue;
                const Point &p1 = _problem->point(vals[2 * s]);
                const Point &p2 = _problem->point(vals[2 * s + 1]);
                if (!Slope(p1, p2).check_nondegen()) return;
                const double dx = p2.x() - p1.x();
                const double dy = p2.y() - p1.y();
                const double len = std::hypot(dx, dy);
                if (!std::isfinite(len) || !(len > 0)) return;
                double ang = std::atan2(dy, dx);
                if (ang < 0.0) ang += M_PI;
                if (ang >= M_PI) ang -= M_PI;
                theta[s] = ang;
                lens[s] = len;
            }
            double target = std::fmod(theta[other_a] + theta[other_b] - theta[partner], M_PI);
            if (target < 0.0) target += M_PI;
            if (target >= M_PI) target -= M_PI;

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
                    if (out_buf.size() >= byte_limit) return;
                    if (!allow_duplicate && (used[it->p1] || used[it->p2])) continue;
                    bind_and_recurse(it->p1, it->p2);
                    bind_and_recurse(it->p2, it->p1);
                }
            };
            if (eps >= M_PI * 0.5)
                scan_range(0.0, M_PI);
            else
            {
                scan_range(std::max(0.0, target - eps), std::min(M_PI, target + eps));
                if (target - eps < 0.0) scan_range(M_PI + target - eps, M_PI);
                if (target + eps > M_PI) scan_range(0.0, target + eps - M_PI);
            }
            return;
        }
        const size_t col = other_new[k];
        const uint8_t vc = step.vars[col];
        for (size_t p = 0; p < n_pts; ++p)
        {
            if (out_buf.size() >= byte_limit) return;
            if (!allow_duplicate && used[p]) continue;
            vals[col] = static_cast<int>(p);
            binding[vc] = static_cast<int>(p);
            used[p] = 1;
            self(self, k + 1);
            used[p] = 0;
            binding[vc] = -1;
        }
    };
    enum_other(enum_other, 0);
}

void CustomTheoremMatcher::backtrack_fast(
    span<const FastStep> steps, size_t step_idx, size_t step_limit,
    array<int, 64> &binding, uint8_t *used,
    vector<uint8_t> &out_buf, size_t stride,
    const array<uint8_t, 64> *out_vars,
    size_t &max_depth_reached) const
{
    const size_t byte_limit = (_result_limit == size_t(-1)) ? size_t(-1) : (_result_limit * stride);
    if (out_buf.size() >= byte_limit)
        return;
    static thread_local uint32_t bt_ticks_fast = 0;
    if ((++bt_ticks_fast & 255u) == 0u && matcher_deadline_exceeded())
        return;

    const size_t n_pts = _problem->num_points();
    if (_enforce_require_point && !used[_require_point] && _rem_new_vars[step_idx] == 0)
        return;
    while (step_idx < step_limit && steps[step_idx].new_count == 0)
    {
        if (step_idx > max_depth_reached)
            max_depth_reached = step_idx;
        const FastStep &st = steps[step_idx];
        if (st.pred == FastPred::GUARD_NE_IDX)
        {
            if (binding[st.vars[0]] == binding[st.vars[1]])
                return;
        }
        else if (st.pred == FastPred::GUARD_DIFF && st.arity == 2 && !_diff_table.empty())
        {
            if (_profile_custom_match)
                ++_numeric_hits;
            if (!_diff_table[static_cast<size_t>(binding[st.vars[0]]) * n_pts +
                             static_cast<size_t>(binding[st.vars[1]])])
                return;
        }
        else
        {
            array<int, 8> gpts{};
            for (size_t i = 0; i < st.arity; ++i)
                gpts[i] = binding[st.vars[i]];
            if (!verify_bound_fast(st.pred, {gpts.data(), st.arity}, st.memo))
                return;
        }
        ++step_idx;
    }

    if (step_idx == step_limit)
    {
        if (_enforce_require_point && !used[_require_point])
            return;
        for (size_t i = 0; i < stride; ++i)
            out_buf.push_back(static_cast<uint8_t>(binding[(*out_vars)[i]]));
        return;
    }
    if (step_idx > max_depth_reached)
        max_depth_reached = step_idx;

    const FastStep &step = steps[step_idx];
    const size_t arity = step.arity;
    array<int, 8> pts{};
    for (size_t i = 0; i < arity; ++i)
        pts[i] = (step.arg_bound_mask & (1u << i)) ? binding[step.vars[i]] : -1;

    // Exact pruning: if _require_point has not been used yet and only 1 unbound
    // candidate variable remains in the entire rule and it is in this single-var step,
    // that variable MUST be _require_point.
    if (_enforce_require_point && !used[_require_point] &&
        _rem_new_vars[step_idx] == 1 && _rem_new_vars[step_idx + 1] == 0 && step.new_count == 1)
    {
        const int pt = _require_point;
        const uint8_t vc = step.new_vars[0];
        pts[step.new_cols[0]] = pt;
        for (size_t i = 0; i < arity; ++i)
            pts[i] = pts[step.first_cols[i]];
        if (verify_bound_fast(step.pred, {pts.data(), arity}, step.memo))
        {
            binding[vc] = pt;
            used[pt] = 1;
            backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
            used[pt] = 0;
            binding[vc] = -1;
        }
        return;
    }

    const size_t avail = _allow_duplicates ? n_pts : (n_pts > step.bound_var_cnt ? n_pts - step.bound_var_cnt : 0);
    const size_t bf_cost = compute_bf_cost(avail, step.new_count, _allow_duplicates);

    if ((step.pred == FastPred::EQANGLE || step.pred == FastPred::EQRATIO) && arity == 8 && _use_cache)
    {
        const size_t n_pairs = n_pts * (n_pts > 0 ? n_pts - 1 : 0) / 2;
        const size_t half_table = n_pairs <= (size_t(1) << 20) ? n_pairs * n_pairs : (size_t(1) << 40);
        const bool is_eqangle = (step.pred == FastPred::EQANGLE);
        if ((step.left_bound && step.right_same_seg) || (step.right_bound && step.left_same_seg))
        {
            const size_t bound_off = step.left_bound ? 0 : 4;
            ensure_dists();
            if (_dists.empty())
                return;
            const double min_d = _dists.front().len;
            const Point &p0 = _problem->point(pts[bound_off]);
            const Point &p1 = _problem->point(pts[bound_off + 1]);
            const Point &p2 = _problem->point(pts[bound_off + 2]);
            const Point &p3 = _problem->point(pts[bound_off + 3]);
            if (is_eqangle)
            {
                if (!Slope(p0, p1).check_nondegen() || !Slope(p2, p3).check_nondegen())
                    return;
                const double cross = (p1.x() - p0.x()) * (p3.y() - p2.y()) -
                                     (p1.y() - p0.y()) * (p3.x() - p2.x());
                if (!Numerical::close_enough(cross * min_d * min_d, 0.0))
                    return;
            }
            else
            {
                const Dist du(p0, p1), dd(p2, p3);
                if (!du.check_nondegen() || !dd.check_nondegen())
                    return;
                if (!Numerical::close_enough(du.to_double() * min_d, dd.to_double() * min_d))
                    return;
            }
        }
        if ((step.left_bound || step.right_bound) && bf_cost > 512)
        {
            const size_t free_off = step.left_bound ? 4 : 0;
            if (is_eqangle)
                match_eqangle_bound_half_fast(steps, step_idx, step_limit, free_off, pts, binding, used, out_buf, stride, out_vars, max_depth_reached);
            else
                match_eqratio_bound_half_fast(steps, step_idx, step_limit, free_off, pts, binding, used, out_buf, stride, out_vars, max_depth_reached);
            return;
        }
        if (step.isolated_seg >= 0 && bf_cost > 512 && step.new_count <= 5)
        {
            if (is_eqangle)
                match_eqangle_by_slope_fast(steps, step_idx, step_limit, static_cast<size_t>(step.isolated_seg),
                                            pts, binding, used, out_buf, stride, out_vars, max_depth_reached);
            else
                match_eqratio_by_segment_fast(steps, step_idx, step_limit, static_cast<size_t>(step.isolated_seg),
                                              pts, binding, used, out_buf, stride, out_vars, max_depth_reached);
            return;
        }
        const uint8_t small_free = std::min(step.left_free, step.right_free);
        if (!step.left_bound && !step.right_bound && bf_cost > 512 &&
            small_free >= 1 && small_free <= 2 && step.new_count >= small_free + 2)
        {
            const size_t small_off = (step.left_free <= step.right_free) ? 0 : 4;
            if (step.vars[small_off] == step.vars[small_off + 1] ||
                step.vars[small_off + 2] == step.vars[small_off + 3])
                return;
            const size_t free_off = 4 - small_off;
            array<uint8_t, 2> sv{};
            size_t sv_cnt = 0;
            for (size_t c = small_off; c < small_off + 4; ++c)
            {
                if (!(step.arg_bound_mask & (1u << c)))
                {
                    const uint8_t v = step.vars[c];
                    if (sv_cnt == 0 || sv[0] != v)
                        sv[sv_cnt++] = v;
                }
            }
            const bool allow_duplicate = _allow_duplicates;
            const auto enum_small = [&](auto &&self, size_t k) -> void
            {
                if (out_buf.size() >= byte_limit)
                    return;
                if (k == sv_cnt)
                {
                    array<int, 8> cur_bound{};
                    for (size_t c = 0; c < 8; ++c)
                        cur_bound[c] = binding[step.vars[c]];
                    if (is_eqangle)
                        match_eqangle_bound_half_fast(steps, step_idx, step_limit, free_off,
                                                      cur_bound, binding, used, out_buf, stride, out_vars, max_depth_reached);
                    else
                        match_eqratio_bound_half_fast(steps, step_idx, step_limit, free_off,
                                                      cur_bound, binding, used, out_buf, stride, out_vars, max_depth_reached);
                    return;
                }
                const uint8_t vc = sv[k];
                for (size_t p = 0; p < n_pts; ++p)
                {
                    if (out_buf.size() >= byte_limit)
                        return;
                    if (!allow_duplicate && used[p])
                        continue;
                    binding[vc] = static_cast<int>(p);
                    used[p] = 1;
                    self(self, k + 1);
                    used[p] = 0;
                    binding[vc] = -1;
                }
            };
            enum_small(enum_small, 0);
            return;
        }
        if (step.new_count >= 5 && half_table <= (size_t(1) << 38) && bf_cost > 4 * half_table)
        {
            if (is_eqangle)
                match_eqangle_lazy_fast(steps, step_idx, step_limit, pts, binding, used, out_buf, stride, out_vars, max_depth_reached);
            else
                match_eqratio_lazy_fast(steps, step_idx, step_limit, pts, binding, used, out_buf, stride, out_vars, max_depth_reached);
            return;
        }
    }
    else if (step.rows != nullptr && (step.rows->empty() || step.rows->arity == arity))
    {
        const PredicateRows &rows = *step.rows;
        const ProjectionIndex *selected_proj = step.proj;
        if (step.proj_state == 1)
        {
            selected_proj = get_fast_projection(step.pred_bit, step.arg_bound_mask);
            step.proj = selected_proj;
            step.proj_state = 2;
        }
        if (selected_proj ||
            ((step.new_count > 1 || rows.size() <= n_pts) &&
             !(bf_cost < rows.size() && bf_cost <= 8192)))
        {
            size_t sel_begin = 0;
            size_t sel_end = rows.size();
            if (selected_proj)
            {
                uint64_t key = 0;
                for (size_t i = 0; i < arity; ++i)
                    if (step.arg_bound_mask & (1u << i))
                        key = (key << 8) | uint64_t(pts[i]);
                auto found = std::lower_bound(selected_proj->keys.begin(), selected_proj->keys.end(), key);
                if (found == selected_proj->keys.end() || *found != key)
                    return;
                const size_t pos = static_cast<size_t>(found - selected_proj->keys.begin());
                sel_begin = selected_proj->offsets[pos];
                sel_end = selected_proj->offsets[pos + 1];
            }
            const bool allow_duplicate = _allow_duplicates;
            const size_t candidate_count = sel_end - sel_begin;
            const bool must_bind_req = _enforce_require_point && !used[_require_point] &&
                                       _rem_new_vars[step_idx + 1] == 0;
            if (selected_proj && step.new_count == 1 &&
                static_cast<size_t>(std::popcount(step.arg_bound_mask)) == arity - 1)
            {
                const size_t col = step.new_cols[0];
                const uint8_t vc = step.new_vars[0];
                const uint32_t *proj_rows = selected_proj->rows.data() + sel_begin;
                for (size_t candidate = 0; candidate < candidate_count; ++candidate)
                {
                    const int pt_c = rows[proj_rows[candidate]][col];
                    if (must_bind_req && pt_c != _require_point)
                        continue;
                    if (!allow_duplicate && used[pt_c])
                        continue;
                    binding[vc] = pt_c;
                    used[pt_c] = 1;
                    backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
                    used[pt_c] = 0;
                    binding[vc] = -1;
                    if (out_buf.size() >= byte_limit)
                        break;
                }
                return;
            }
            if (selected_proj && step.new_count == 2 &&
                static_cast<size_t>(std::popcount(step.arg_bound_mask)) == arity - 2)
            {
                const size_t col0 = step.new_cols[0];
                const size_t col1 = step.new_cols[1];
                const uint8_t vc0 = step.new_vars[0];
                const uint8_t vc1 = step.new_vars[1];
                const uint32_t *proj_rows = selected_proj->rows.data() + sel_begin;
                for (size_t candidate = 0; candidate < candidate_count; ++candidate)
                {
                    const auto combo = rows[proj_rows[candidate]];
                    const int pt0 = combo[col0];
                    const int pt1 = combo[col1];
                    if (must_bind_req && pt0 != _require_point && pt1 != _require_point)
                        continue;
                    if (!allow_duplicate && (pt0 == pt1 || used[pt0] || used[pt1]))
                        continue;
                    binding[vc0] = pt0;
                    binding[vc1] = pt1;
                    used[pt0] = 1;
                    used[pt1] = 1;
                    backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
                    used[pt1] = 0;
                    used[pt0] = 0;
                    binding[vc1] = -1;
                    binding[vc0] = -1;
                    if (out_buf.size() >= byte_limit)
                        break;
                }
                return;
            }
            const size_t permutations = rows.permutations_per_row();
            const bool skip_incompatible_groups = !selected_proj && !allow_duplicate &&
                permutations > 1 && n_pts <= 64;
            const uint64_t req_bit = (must_bind_req && n_pts <= 64) ? (uint64_t(1) << _require_point) : 0;
            size_t distinct_variables = 0;
            if (skip_incompatible_groups)
            {
                for (size_t column = 0; column < arity; ++column)
                    distinct_variables += (step.first_cols[column] == column);
            }
            for (size_t candidate = 0; candidate < candidate_count; ++candidate)
            {
                const auto combo = rows[selected_proj ? selected_proj->rows[sel_begin + candidate] : candidate];
                if (skip_incompatible_groups && candidate % permutations == 0)
                {
                    uint64_t point_mask = 0;
                    for (size_t column = 0; column < arity; ++column)
                        point_mask |= uint64_t(1) << combo[column];
                    if (size_t(std::popcount(point_mask)) != distinct_variables ||
                        (req_bit && !(point_mask & req_bit)))
                    {
                        candidate += permutations - 1;
                        continue;
                    }
                }
                if (must_bind_req && !skip_incompatible_groups)
                {
                    bool has_req = false;
                    for (size_t k = 0; k < step.new_count; ++k)
                    {
                        if (combo[step.new_cols[k]] == _require_point)
                        {
                            has_req = true;
                            break;
                        }
                    }
                    if (!has_req)
                        continue;
                }
                bool conflict = false;
                for (size_t i = 0; i < arity; ++i)
                {
                    if (step.first_cols[i] == i)
                    {
                        if (pts[i] != -1)
                        {
                            if (pts[i] != combo[i])
                            {
                                conflict = true;
                                break;
                            }
                        }
                        else if (!allow_duplicate && used[combo[i]])
                        {
                            conflict = true;
                            break;
                        }
                    }
                    else if (combo[step.first_cols[i]] != combo[i])
                    {
                        conflict = true;
                        break;
                    }
                }
                if (conflict)
                    continue;
                if (!allow_duplicate && step.new_count >= 2)
                {
                    for (size_t a = 1; a < step.new_count && !conflict; ++a)
                    {
                        const int pa = combo[step.new_cols[a]];
                        for (size_t b = 0; b < a; ++b)
                        {
                            if (combo[step.new_cols[b]] == pa)
                            {
                                conflict = true;
                                break;
                            }
                        }
                    }
                    if (conflict)
                        continue;
                }
                for (size_t k = 0; k < step.new_count; ++k)
                {
                    const int pt_c = combo[step.new_cols[k]];
                    binding[step.new_vars[k]] = pt_c;
                    used[pt_c] = 1;
                }
                backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
                for (size_t k = step.new_count; k-- > 0;)
                {
                    const uint8_t vc = step.new_vars[k];
                    used[binding[vc]] = 0;
                    binding[vc] = -1;
                }
                if (out_buf.size() >= byte_limit)
                    break;
            }
            return;
        }
    }

    // Brute force fallback
    const bool allow_duplicate = _allow_duplicates;
    const bool bf_must_bind_req = _enforce_require_point && !used[_require_point] &&
                                  _rem_new_vars[step_idx + 1] == 0;
    const auto gen = [&](auto &&self, size_t v_idx) -> void
    {
        if (out_buf.size() >= byte_limit)
            return;
        if (v_idx == step.new_count)
        {
            for (size_t i = 0; i < arity; ++i)
                pts[i] = pts[step.first_cols[i]];
            if (verify_bound_fast(step.pred, {pts.data(), arity}, step.memo))
                backtrack_fast(steps, step_idx + 1, step_limit, binding, used, out_buf, stride, out_vars, max_depth_reached);
            return;
        }
        const size_t col = step.new_cols[v_idx];
        const uint8_t vc = step.new_vars[v_idx];
        if (bf_must_bind_req && v_idx + 1 == step.new_count && !used[_require_point])
        {
            const int p = _require_point;
            pts[col] = p;
            binding[vc] = p;
            used[p] = 1;
            self(self, v_idx + 1);
            used[p] = 0;
            binding[vc] = -1;
            return;
        }
        for (size_t p = 0; p < n_pts; ++p)
        {
            if (!allow_duplicate && used[p])
                continue;
            pts[col] = static_cast<int>(p);
            binding[vc] = static_cast<int>(p);
            used[p] = 1;
            self(self, v_idx + 1);
            used[p] = 0;
            binding[vc] = -1;
            if (out_buf.size() >= byte_limit)
                break;
        }
    };
    gen(gen, 0);
}

void CustomTheoremMatcher::match_rule_fast(const CustomRule &rule, span<const FastAnchor> fast_anchors)
{
    chrono::steady_clock::time_point planning_start{};
    if (_profile_custom_match)
        planning_start = chrono::steady_clock::now();
    const size_t n_prem = rule.static_premises.size();
    const size_t num_vars = rule.num_vars;
    const uint64_t all_vars_mask = (num_vars >= 64) ? ~0ULL : ((uint64_t(1) << num_vars) - 1ULL);
    const bool bound_checks_first = _bound_checks_first;

    array<size_t, 64> base_order_arr;
    vector<size_t> base_order_vec;
    size_t *base_order_ptr = base_order_arr.data();
    if (n_prem > 64)
    {
        base_order_vec.resize(n_prem);
        base_order_ptr = base_order_vec.data();
    }
    span<size_t> base_order(base_order_ptr, n_prem);
    array<size_t, 64> sizes_arr;
    vector<size_t> sizes_vec;
    size_t *sizes_ptr = sizes_arr.data();
    if (n_prem > 64)
    {
        sizes_vec.resize(n_prem);
        sizes_ptr = sizes_vec.data();
    }
    for (size_t i = 0; i < n_prem; ++i)
    {
        base_order[i] = i;
        const int8_t bit = rule.static_premises[i].pred_bit;
        sizes_ptr[i] = bit >= 0 ? _indexed_sizes[static_cast<size_t>(bit)] : 999999;
    }
    if (n_prem <= 32)
    {
        for (size_t i = 1; i < n_prem; ++i)
        {
            const size_t key = base_order[i];
            const uint8_t dk = rule.static_premises[key].deferred;
            const size_t sk = sizes_ptr[key];
            size_t j = i;
            while (j > 0)
            {
                const size_t prev = base_order[j - 1];
                const uint8_t dp = rule.static_premises[prev].deferred;
                if (dp == dk ? (sizes_ptr[prev] <= sk) : (dp < dk))
                    break;
                base_order[j] = prev;
                --j;
            }
            base_order[j] = key;
        }
    }
    else
    {
        std::sort(base_order.begin(), base_order.end(), [&](size_t a, size_t b)
        {
            const uint8_t da = rule.static_premises[a].deferred;
            const uint8_t db = rule.static_premises[b].deferred;
            if (da != db)
                return bool(db);
            return sizes_ptr[a] < sizes_ptr[b];
        });
    }

    auto build_plan_for_anchor = [&](uint64_t initial_bound_mask)
    {
        array<size_t, 64> order_arr;
        vector<size_t> order_vec;
        size_t *order_ptr = order_arr.data();
        if (n_prem > 64)
        {
            order_vec.resize(n_prem);
            order_ptr = order_vec.data();
        }
        span<size_t> order(order_ptr, n_prem);
        std::copy(base_order.begin(), base_order.end(), order.begin());

        uint64_t bound_bits = initial_bound_mask;
        if (n_prem <= 64)
        {
            array<uint64_t, 64> masks_arr;
            array<uint8_t, 64> defs_arr;
            for (size_t i = 0; i < n_prem; ++i)
            {
                const StaticAtom &pa = rule.static_premises[order[i]];
                masks_arr[i] = pa.var_mask;
                defs_arr[i] = pa.deferred;
            }
            for (size_t first = 0; first < n_prem; ++first)
            {
                if (bound_bits == all_vars_mask)
                    break;
                size_t best = first;
                int best_new = std::popcount(masks_arr[first] & ~bound_bits);
                bool best_def = defs_arr[first] != 0;
                for (size_t candidate = first + 1; candidate < n_prem; ++candidate)
                {
                    const int cand_new = std::popcount(masks_arr[candidate] & ~bound_bits);
                    const bool cand_def = defs_arr[candidate] != 0;
                    if (PreferMatchStep(cand_new, cand_def, best_new, best_def, bound_checks_first))
                    {
                        best = candidate;
                        best_new = cand_new;
                        best_def = cand_def;
                    }
                }
                if (best != first)
                {
                    const size_t ord_best = order[best];
                    const uint64_t mask_best = masks_arr[best];
                    const uint8_t def_best = defs_arr[best];
                    for (size_t k = best; k > first; --k)
                    {
                        order[k] = order[k - 1];
                        masks_arr[k] = masks_arr[k - 1];
                        defs_arr[k] = defs_arr[k - 1];
                    }
                    order[first] = ord_best;
                    masks_arr[first] = mask_best;
                    defs_arr[first] = def_best;
                }
                bound_bits |= masks_arr[first];
            }
        }
        else
        {
            for (size_t first = 0; first < n_prem; ++first)
            {
                if (bound_bits == all_vars_mask)
                    break;
                size_t best = first;
                for (size_t candidate = first + 1; candidate < n_prem; ++candidate)
                {
                    const size_t a = order[candidate], b = order[best];
                    if (PreferMatchStep(
                            std::popcount(rule.static_premises[a].var_mask & ~bound_bits),
                            rule.static_premises[a].deferred != 0,
                            std::popcount(rule.static_premises[b].var_mask & ~bound_bits),
                            rule.static_premises[b].deferred != 0,
                            bound_checks_first))
                        best = candidate;
                }
                std::rotate(order.begin() + first, order.begin() + best, order.begin() + best + 1);
                bound_bits |= rule.static_premises[order[first]].var_mask;
            }
        }

        _plan_scratch.clear();
        _plan_scratch.reserve(n_prem + rule.static_early_guards.size() + 8);
        bound_bits = initial_bound_mask;
        const bool skip_diff_guards = !_has_eqpoint && !_allow_duplicates;
        const size_t n_eg = rule.static_early_guards.size();
        uint64_t rem_guards = (n_eg == 64) ? ~0ULL : ((n_eg < 64) ? ((1ULL << n_eg) - 1ULL) : 0ULL);
        auto emit_ready_guards = [&]()
        {
            if (n_eg <= 64)
            {
                uint64_t rem = rem_guards;
                while (rem)
                {
                    const unsigned g = static_cast<unsigned>(std::countr_zero(rem));
                    rem &= (rem - 1);
                    const auto &eg = rule.static_early_guards[g];
                    if (skip_diff_guards && eg.pred == FastPred::GUARD_DIFF && eg.arity == 2 &&
                        eg.vars[0] != eg.vars[1])
                    {
                        rem_guards &= ~(1ULL << g);
                        continue;
                    }
                    if ((eg.var_mask & ~bound_bits) == 0)
                    {
                        _plan_scratch.emplace_back(eg);
                        rem_guards &= ~(1ULL << g);
                    }
                }
            }
        };
        if (n_eg <= 64)
        {
            if (initial_bound_mask != 0)
                emit_ready_guards();
            for (size_t idx : order)
            {
                const StaticAtom &patom = rule.static_premises[idx];
                _plan_scratch.emplace_back(patom);
                bound_bits |= patom.var_mask;
                emit_ready_guards();
            }
        }
        else
        {
            vector<uint8_t> guard_sched(n_eg, 0);
            if (initial_bound_mask != 0)
            {
                for (size_t g = 0; g < n_eg; ++g)
                {
                    if ((rule.static_early_guards[g].var_mask & ~bound_bits) == 0)
                    {
                        _plan_scratch.emplace_back(rule.static_early_guards[g]);
                        guard_sched[g] = 1;
                    }
                }
            }
            for (size_t idx : order)
            {
                const StaticAtom &patom = rule.static_premises[idx];
                _plan_scratch.emplace_back(patom);
                bound_bits |= patom.var_mask;
                for (size_t g = 0; g < n_eg; ++g)
                {
                    if (!guard_sched[g] && (rule.static_early_guards[g].var_mask & ~bound_bits) == 0)
                    {
                        _plan_scratch.emplace_back(rule.static_early_guards[g]);
                        guard_sched[g] = 1;
                    }
                }
            }
        }

        const int unbound_sentinel = (initial_bound_mask != 0) ? -2 : -1;
        const int min_bound_idx = (initial_bound_mask != 0) ? -1 : 0;

        // Implied distance checks (O(1) bitwise pair mask).
        if (_implied_distance_checks && rule.has_cong_or_eqratio && (!skip_diff_guards || _debug_custom_match))
        {
            array<int, 64> bound_at;
            std::fill_n(bound_at.data(), num_vars, unbound_sentinel);
            for (size_t v = 0; v < num_vars; ++v)
                if ((initial_bound_mask >> v) & 1ULL)
                    bound_at[v] = -1;
            array<uint64_t, 64> checked_adj;
            std::fill_n(checked_adj.data(), num_vars, 0ULL);
            for (uint16_t seg : rule.static_explicit_diff_pairs)
            {
                const uint8_t va = static_cast<uint8_t>(seg >> 8);
                const uint8_t vb = static_cast<uint8_t>(seg & 0xFFu);
                checked_adj[va] |= (uint64_t(1) << vb);
                checked_adj[vb] |= (uint64_t(1) << va);
            }
            _plan_additions_scratch.clear();
            for (size_t i = 0; i < _plan_scratch.size(); ++i)
            {
                const auto &st = _plan_scratch[i];
                if ((st.pred == FastPred::CONG && st.arity == 4) ||
                    (st.pred == FastPred::EQRATIO && st.arity == 8))
                {
                    for (size_t j = 0; j < st.arity; j += 2)
                    {
                        const uint8_t va = st.vars[j];
                        const uint8_t vb = st.vars[j + 1];
                        if ((checked_adj[va] >> vb) & 1ULL)
                            continue;
                        checked_adj[va] |= (uint64_t(1) << vb);
                        checked_adj[vb] |= (uint64_t(1) << va);
                        const int ba = bound_at[va];
                        const int bb = bound_at[vb];
                        if (ba >= min_bound_idx && bb >= min_bound_idx)
                        {
                            const size_t prefix = static_cast<size_t>(std::max(ba, bb) + 1);
                            if (prefix < i)
                            {
                                StaticAtom da;
                                da.pred = FastPred::GUARD_DIFF;
                                da.arity = 2;
                                da.vars[0] = std::min(va, vb);
                                da.vars[1] = std::max(va, vb);
                                da.var_mask = (uint64_t(1) << va) | (uint64_t(1) << vb);
                                _plan_additions_scratch.emplace_back(prefix, FastStep(da));
                            }
                        }
                    }
                }
                for (size_t j = 0; j < st.arity; ++j)
                    if (bound_at[st.vars[j]] == unbound_sentinel)
                        bound_at[st.vars[j]] = static_cast<int>(i);
            }
            if (!_plan_additions_scratch.empty())
            {
                if (_debug_custom_match)
                    cerr << "Implied distance checks for " << rule.rule << ": " << _plan_additions_scratch.size() << '\n';
                std::stable_sort(_plan_additions_scratch.begin(), _plan_additions_scratch.end(),
                                 [](const auto &a, const auto &b) { return a.first < b.first; });
                _plan_filtered_scratch.clear();
                _plan_filtered_scratch.reserve(_plan_scratch.size() + _plan_additions_scratch.size());
                auto g = _plan_additions_scratch.begin();
                for (size_t i = 0; i < _plan_scratch.size(); ++i)
                {
                    while (g != _plan_additions_scratch.end() && g->first == i)
                    {
                        _plan_filtered_scratch.push_back(g->second);
                        ++g;
                    }
                    _plan_filtered_scratch.push_back(_plan_scratch[i]);
                }
                _plan_scratch.swap(_plan_filtered_scratch);
            }
        }

        // Implied nontrivial & premise-distinct checks when allow_duplicate_points=True
        if (_solver != nullptr && _allow_duplicates && _implied_nontrivial_checks)
        {
            array<int, 64> bound_at;
            std::fill_n(bound_at.data(), num_vars, unbound_sentinel);
            for (size_t v = 0; v < num_vars; ++v)
                if ((initial_bound_mask >> v) & 1ULL)
                    bound_at[v] = -1;
            array<uint64_t, 64> distinct_adj;
            std::fill_n(distinct_adj.data(), num_vars, 0ULL);
            _plan_additions_scratch.clear();

            auto emit_distinct_pairs = [&](size_t i, uint8_t a, uint8_t b, bool can_prune)
            {
                if (a == b || ((distinct_adj[a] >> b) & 1ULL))
                    return;
                if (can_prune)
                {
                    const int ba = bound_at[a];
                    const int bb = bound_at[b];
                    if (ba >= min_bound_idx && bb >= min_bound_idx)
                    {
                        const size_t prefix = static_cast<size_t>(std::max(ba, bb) + 1);
                        if (prefix < i)
                        {
                            StaticAtom na;
                            na.pred = FastPred::GUARD_NE_IDX;
                            na.arity = 2;
                            na.vars[0] = std::min(a, b);
                            na.vars[1] = std::max(a, b);
                            na.var_mask = (uint64_t(1) << a) | (uint64_t(1) << b);
                            _plan_additions_scratch.emplace_back(prefix, FastStep(na));
                        }
                    }
                }
                distinct_adj[a] |= (uint64_t(1) << b);
                distinct_adj[b] |= (uint64_t(1) << a);
            };

            for (size_t i = 0; i < _plan_scratch.size(); ++i)
            {
                const auto &st = _plan_scratch[i];
                if (st.pred == FastPred::GUARD_DIFF && st.arity == 2)
                {
                    emit_distinct_pairs(i, st.vars[0], st.vars[1], false);
                }
                else if ((st.pred == FastPred::COLL || st.pred == FastPred::MIDP) && st.arity == 3)
                {
                    emit_distinct_pairs(i, st.vars[0], st.vars[1], true);
                    emit_distinct_pairs(i, st.vars[0], st.vars[2], true);
                    emit_distinct_pairs(i, st.vars[1], st.vars[2], true);
                }
                else if ((st.pred == FastPred::CYCLIC || st.pred == FastPred::CIRCLE ||
                          st.pred == FastPred::GUARD_NCYCLIC) && st.arity == 4)
                {
                    for (size_t a = 0; a < 4; ++a)
                        for (size_t b = a + 1; b < 4; ++b)
                            emit_distinct_pairs(i, st.vars[a], st.vars[b], true);
                }
                else if ((st.pred == FastPred::CONG || st.pred == FastPred::PERP) && st.arity == 4)
                {
                    emit_distinct_pairs(i, st.vars[0], st.vars[1], true);
                    emit_distinct_pairs(i, st.vars[2], st.vars[3], true);
                }
                else if (st.pred == FastPred::PARA && st.arity == 4)
                {
                    if (_para_no_collinear)
                    {
                        for (size_t a = 0; a < 4; ++a)
                            for (size_t b = a + 1; b < 4; ++b)
                                emit_distinct_pairs(i, st.vars[a], st.vars[b], true);
                    }
                    else
                    {
                        emit_distinct_pairs(i, st.vars[0], st.vars[1], true);
                        emit_distinct_pairs(i, st.vars[2], st.vars[3], true);
                    }
                }
                else if ((st.pred == FastPred::EQANGLE || st.pred == FastPred::EQRATIO) && st.arity == 8)
                {
                    emit_distinct_pairs(i, st.vars[0], st.vars[1], true);
                    emit_distinct_pairs(i, st.vars[2], st.vars[3], true);
                    emit_distinct_pairs(i, st.vars[4], st.vars[5], true);
                    emit_distinct_pairs(i, st.vars[6], st.vars[7], true);
                }
                else if (st.pred == FastPred::EQANGLE && st.arity == 6)
                {
                    emit_distinct_pairs(i, st.vars[0], st.vars[1], true);
                    emit_distinct_pairs(i, st.vars[1], st.vars[2], true);
                    emit_distinct_pairs(i, st.vars[3], st.vars[4], true);
                    emit_distinct_pairs(i, st.vars[4], st.vars[5], true);
                }
                else if ((st.pred == FastPred::SIMTRI || st.pred == FastPred::SIMTRIR ||
                          st.pred == FastPred::CONTRI || st.pred == FastPred::CONTRIR) && st.arity == 6)
                {
                    emit_distinct_pairs(i, st.vars[0], st.vars[1], true);
                    emit_distinct_pairs(i, st.vars[1], st.vars[2], true);
                    emit_distinct_pairs(i, st.vars[0], st.vars[2], true);
                    emit_distinct_pairs(i, st.vars[3], st.vars[4], true);
                    emit_distinct_pairs(i, st.vars[4], st.vars[5], true);
                    emit_distinct_pairs(i, st.vars[3], st.vars[5], true);
                }
                for (size_t j = 0; j < st.arity; ++j)
                    if (bound_at[st.vars[j]] == unbound_sentinel)
                        bound_at[st.vars[j]] = static_cast<int>(i);
            }

            const size_t total_steps = _plan_scratch.size();
            for (uint16_t seg : rule.static_implied_ne_pairs)
            {
                const uint8_t u = static_cast<uint8_t>(seg >> 8);
                const uint8_t v = static_cast<uint8_t>(seg & 0xFFu);
                emit_distinct_pairs(total_steps, u, v, true);
            }
            if (!_plan_additions_scratch.empty())
            {
                std::stable_sort(_plan_additions_scratch.begin(), _plan_additions_scratch.end(),
                                 [](const auto &a, const auto &b) { return a.first < b.first; });
                _plan_filtered_scratch.clear();
                _plan_filtered_scratch.reserve(_plan_scratch.size() + _plan_additions_scratch.size());
                auto g = _plan_additions_scratch.begin();
                for (size_t i = 0; i < _plan_scratch.size(); ++i)
                {
                    while (g != _plan_additions_scratch.end() && g->first == i)
                    {
                        _plan_filtered_scratch.push_back(g->second);
                        ++g;
                    }
                    _plan_filtered_scratch.push_back(_plan_scratch[i]);
                }
                _plan_scratch.swap(_plan_filtered_scratch);
            }
        }
    };

    chrono::steady_clock::time_point emitting_start{};
    if (!fast_anchors.empty())
    {
        chrono::steady_clock::time_point backtrack_start{};
        if (_profile_custom_match)
        {
            backtrack_start = chrono::steady_clock::now();
            _planning_seconds += chrono::duration<double>(backtrack_start - planning_start).count();
        }
        _fast_results_buf.clear();
        array<int, 64> binding;
        array<uint8_t, 256> used;
        array<uint8_t, 64> all_vars;
        for (size_t v = 0; v < num_vars; ++v)
            all_vars[v] = static_cast<uint8_t>(v);
        size_t max_depth_reached = 0;

        auto finalize_range_anchored = [&](size_t from, size_t to, uint64_t &bound_vars, uint8_t &total_bound_cnt)
        {
            for (size_t s = from; s < to; ++s)
            {
                auto &st = _plan_scratch[s];
                uint8_t arg_bound = 0;
                uint8_t new_cnt = 0;
                st.bound_var_cnt = total_bound_cnt;
                for (uint8_t i = 0; i < st.arity; ++i)
                {
                    const uint8_t v = st.vars[i];
                    if (bound_vars & (uint64_t(1) << v))
                    {
                        arg_bound |= static_cast<uint8_t>(1u << i);
                        st.first_cols[i] = i;
                    }
                    else
                    {
                        uint8_t first = i;
                        for (uint8_t j = 0; j < i; ++j)
                            if (st.vars[j] == v)
                            {
                                first = j;
                                break;
                            }
                        st.first_cols[i] = first;
                        if (first == i)
                        {
                            st.new_cols[new_cnt] = i;
                            st.new_vars[new_cnt] = v;
                            ++new_cnt;
                        }
                    }
                }
                st.arg_bound_mask = arg_bound;
                st.new_count = new_cnt;
                st.memo = &_fast_memo[static_cast<size_t>(st.pred)][st.arity];
                st.proj = nullptr;
                st.proj_state = 0;
                if (st.pred_bit >= 0)
                {
                    st.rows = _indexed_rows[static_cast<size_t>(st.pred_bit)];
                    if (st.rows != nullptr && st.new_count > 0 && st.arg_bound_mask != 0 &&
                        _projection_enabled &&
                        !(_allow_duplicates && st.new_count == 1 && st.pred_bit >= 7))
                    {
                        if (_fast_proj_built[st.pred_bit][st.arg_bound_mask])
                        {
                            st.proj = _fast_projections[st.pred_bit][st.arg_bound_mask].skipped
                                          ? nullptr
                                          : &_fast_projections[st.pred_bit][st.arg_bound_mask];
                            st.proj_state = 2;
                        }
                        else
                        {
                            st.proj_state = 1;
                        }
                    }
                }
                if ((st.pred == FastPred::EQANGLE || st.pred == FastPred::EQRATIO) && st.arity == 8)
                {
                    st.left_bound = (st.arg_bound_mask & 0x0Fu) == 0x0Fu;
                    st.right_bound = (st.arg_bound_mask & 0xF0u) == 0xF0u;
                    uint64_t lm = 0, rm = 0;
                    for (size_t c = 0; c < 4; ++c)
                        if (!(st.arg_bound_mask & (1u << c)))
                            lm |= (uint64_t(1) << st.vars[c]);
                    for (size_t c = 4; c < 8; ++c)
                        if (!(st.arg_bound_mask & (1u << c)))
                            rm |= (uint64_t(1) << st.vars[c]);
                    st.left_free = static_cast<uint8_t>(std::popcount(lm));
                    st.right_free = static_cast<uint8_t>(std::popcount(rm));
                    int8_t iso = -1;
                    for (size_t seg = 0; seg < 4; ++seg)
                    {
                        const size_t c0 = 2 * seg;
                        const size_t c1 = c0 + 1;
                        if ((st.arg_bound_mask & (1u << c0)) != 0 || (st.arg_bound_mask & (1u << c1)) != 0 ||
                            st.first_cols[c0] != c0 || st.first_cols[c1] != c1)
                            continue;
                        bool isolated = true;
                        for (size_t j = 0; j < 8; ++j)
                        {
                            if (j != c0 && j != c1 && (st.vars[j] == st.vars[c0] || st.vars[j] == st.vars[c1]))
                            {
                                isolated = false;
                                break;
                            }
                        }
                        if (isolated)
                        {
                            iso = static_cast<int8_t>(seg);
                            break;
                        }
                    }
                    st.isolated_seg = iso;
                }
                bound_vars |= st.var_mask;
                total_bound_cnt = static_cast<uint8_t>(std::popcount(bound_vars));
            }
        };

        const bool use_req_anc = (_require_point >= 0 && !_allow_duplicates &&
                                  static_cast<size_t>(_require_point) < _problem->num_points());
        vector<uint8_t> processed(fast_anchors.size(), 0);
        for (size_t idx = 0; idx < fast_anchors.size(); ++idx)
        {
            if (processed[idx])
                continue;
            const uint64_t anchor_mask = fast_anchors[idx].var_mask;
            build_plan_for_anchor(anchor_mask);
            uint64_t bound_vars = anchor_mask;
            uint8_t total_bound_cnt = static_cast<uint8_t>(std::popcount(anchor_mask));
            finalize_range_anchored(0, _plan_scratch.size(), bound_vars, total_bound_cnt);
            if (use_req_anc)
            {
                const uint16_t missing_req_mask =
                    static_cast<uint16_t>(_built_index_mask & ~_req_point_index_mask);
                const size_t ns = _plan_scratch.size();
                _rem_new_vars[ns] = 0;
                for (size_t i = ns; i-- > 0;)
                {
                    uint8_t c = 0;
                    for (uint8_t k = 0; k < _plan_scratch[i].new_count; ++k)
                        if ((rule.var_indexed_mask[_plan_scratch[i].new_vars[k]] & missing_req_mask) == 0)
                            ++c;
                    _rem_new_vars[i] = static_cast<uint8_t>(_rem_new_vars[i + 1] + c);
                }
                _enforce_require_point = true;
            }
            for (size_t j = idx; j < fast_anchors.size(); ++j)
            {
                if (processed[j] || fast_anchors[j].var_mask != anchor_mask)
                    continue;
                processed[j] = 1;
                const auto &anc = fast_anchors[j];
                if (use_req_anc && _rem_new_vars[0] == 0)
                {
                    bool has_r = false;
                    for (uint8_t k = 0; k < anc.count; ++k)
                        if (anc.pts[k] == _require_point) { has_r = true; break; }
                    if (!has_r) continue;
                }
                std::fill_n(binding.data(), num_vars, -1);
                std::fill_n(used.data(), _problem->num_points(), uint8_t(0));
                for (uint8_t k = 0; k < anc.count; ++k)
                {
                    binding[anc.vars[k]] = anc.pts[k];
                    used[anc.pts[k]] = 1;
                }
                backtrack_fast(_plan_scratch, 0, _plan_scratch.size(), binding, used.data(), _fast_results_buf, num_vars, &all_vars, max_depth_reached);
            }
            _enforce_require_point = false;
        }

        if (_profile_custom_match)
        {
            emitting_start = chrono::steady_clock::now();
            _backtrack_seconds += chrono::duration<double>(emitting_start - backtrack_start).count();
        }
        if (_fast_results_buf.empty())
        {
            if (_profile_custom_match)
                _emitting_seconds += chrono::duration<double>(chrono::steady_clock::now() - emitting_start).count();
            return;
        }
    }
    else
    {
        build_plan_for_anchor(0ULL);

    // Finalize step execution metadata lazily for [from, to) once needed.
    auto finalize_range = [&](size_t from, size_t to, uint64_t &bound_vars, uint8_t &total_bound_cnt)
    {
        for (size_t s = from; s < to; ++s)
        {
            auto &st = _plan_scratch[s];
            uint8_t arg_bound = 0;
            uint8_t new_cnt = 0;
            st.bound_var_cnt = total_bound_cnt;
            for (uint8_t i = 0; i < st.arity; ++i)
            {
                const uint8_t v = st.vars[i];
                if (bound_vars & (uint64_t(1) << v))
                {
                    arg_bound |= static_cast<uint8_t>(1u << i);
                    st.first_cols[i] = i;
                }
                else
                {
                    uint8_t first = i;
                    for (uint8_t j = 0; j < i; ++j)
                        if (st.vars[j] == v)
                        {
                            first = j;
                            break;
                        }
                    st.first_cols[i] = first;
                    if (first == i)
                    {
                        st.new_cols[new_cnt] = i;
                        st.new_vars[new_cnt] = v;
                        ++new_cnt;
                    }
                }
            }
            st.arg_bound_mask = arg_bound;
            st.new_count = new_cnt;
            st.memo = &_fast_memo[static_cast<size_t>(st.pred)][st.arity];
            st.proj = nullptr;
            st.proj_state = 0;
            if (st.pred_bit >= 0)
            {
                st.rows = _indexed_rows[static_cast<size_t>(st.pred_bit)];
                if (st.rows != nullptr && st.new_count > 0 && st.arg_bound_mask != 0 &&
                    _projection_enabled &&
                    !(_allow_duplicates && st.new_count == 1 && st.pred_bit >= 7))
                {
                    if (_fast_proj_built[st.pred_bit][st.arg_bound_mask])
                    {
                        st.proj = _fast_projections[st.pred_bit][st.arg_bound_mask].skipped
                                      ? nullptr
                                      : &_fast_projections[st.pred_bit][st.arg_bound_mask];
                        st.proj_state = 2;
                    }
                    else
                    {
                        st.proj_state = 1;
                    }
                }
            }
            if ((st.pred == FastPred::EQANGLE || st.pred == FastPred::EQRATIO) && st.arity == 8)
            {
                st.left_bound = (st.arg_bound_mask & 0x0Fu) == 0x0Fu;
                st.right_bound = (st.arg_bound_mask & 0xF0u) == 0xF0u;
                uint64_t lm = 0, rm = 0;
                for (size_t c = 0; c < 4; ++c)
                    if (!(st.arg_bound_mask & (1u << c)))
                        lm |= (uint64_t(1) << st.vars[c]);
                for (size_t c = 4; c < 8; ++c)
                    if (!(st.arg_bound_mask & (1u << c)))
                        rm |= (uint64_t(1) << st.vars[c]);
                st.left_free = static_cast<uint8_t>(std::popcount(lm));
                st.right_free = static_cast<uint8_t>(std::popcount(rm));
                int8_t iso = -1;
                for (size_t seg = 0; seg < 4; ++seg)
                {
                    const size_t c0 = 2 * seg;
                    const size_t c1 = c0 + 1;
                    if ((st.arg_bound_mask & (1u << c0)) != 0 || (st.arg_bound_mask & (1u << c1)) != 0 ||
                        st.first_cols[c0] != c0 || st.first_cols[c1] != c1)
                        continue;
                    bool isolated = true;
                    for (size_t j = 0; j < 8; ++j)
                    {
                        if (j != c0 && j != c1 && (st.vars[j] == st.vars[c0] || st.vars[j] == st.vars[c1]))
                        {
                            isolated = false;
                            break;
                        }
                    }
                    if (isolated)
                    {
                        iso = static_cast<int8_t>(seg);
                        break;
                    }
                }
                st.isolated_seg = iso;
            }
            bound_vars |= st.var_mask;
            total_bound_cnt = static_cast<uint8_t>(std::popcount(bound_vars));
        }
    };

    chrono::steady_clock::time_point backtrack_start{};
    if (_profile_custom_match)
    {
        backtrack_start = chrono::steady_clock::now();
        _planning_seconds += chrono::duration<double>(backtrack_start - planning_start).count();
    }

    uint64_t bound_vars = 0;
    uint8_t total_bound_cnt = 0;

    const size_t n_steps = _plan_scratch.size();

    array<int, 64> binding;
    std::fill_n(binding.data(), num_vars, -1);
    array<uint8_t, 256> used;
    std::fill_n(used.data(), _problem->num_points(), uint8_t(0));
    array<uint8_t, 64> all_vars;
    for (size_t v = 0; v < num_vars; ++v)
        all_vars[v] = static_cast<uint8_t>(v);

    _fast_results_buf.clear();
    size_t max_depth_reached = 0;

    const bool use_req = (_require_point >= 0 && !_allow_duplicates &&
                          static_cast<size_t>(_require_point) < _problem->num_points());
    auto prep_rem = [&](size_t from) {
        const uint16_t missing_req_mask =
            static_cast<uint16_t>(_built_index_mask & ~_req_point_index_mask);
        _rem_new_vars[n_steps] = 0;
        for (size_t i = n_steps; i-- > from;)
        {
            uint8_t c = 0;
            for (uint8_t k = 0; k < _plan_scratch[i].new_count; ++k)
                if ((rule.var_indexed_mask[_plan_scratch[i].new_vars[k]] & missing_req_mask) == 0)
                    ++c;
            _rem_new_vars[i] = static_cast<uint8_t>(_rem_new_vars[i + 1] + c);
        }
    };

    if (_shared_prefix && n_steps >= 2)
    {
        size_t depth = 0;
        size_t premise_cnt = 0;
        uint64_t prefix_mask = 0;
        const size_t max_d = std::min<size_t>(12, n_steps);
        for (size_t i = 0; i < max_d; ++i)
        {
            const FastStep &st = _plan_scratch[i];
            const bool is_guard = IsEarlyGuardFastPred(st.pred) || st.pred == FastPred::GUARD_NE_IDX;
            if (!is_guard && premise_cnt >= 6)
                break;
            if (std::popcount(prefix_mask | st.var_mask) > 8)
                break;
            prefix_mask |= st.var_mask;
            if (!is_guard)
                ++premise_cnt;
            ++depth;
        }
        if (depth == 0)
        {
            finalize_range(0, n_steps, bound_vars, total_bound_cnt);
            if (use_req) { prep_rem(0); _enforce_require_point = true; }
            backtrack_fast(_plan_scratch, 0, n_steps, binding, used.data(), _fast_results_buf, num_vars, &all_vars, max_depth_reached);
            _enforce_require_point = false;
        }
        else
        {
            array<uint8_t, 64> alpha_slot;
            std::fill_n(alpha_slot.data(), num_vars, uint8_t(255));
            array<uint8_t, 64> prefix_vars;
            uint8_t n_prefix_vars = 0;
            FastPrefixKey key{};
            key.len = static_cast<uint8_t>(depth);
            for (size_t i = 0; i < depth; ++i)
            {
                const FastStep &st = _plan_scratch[i];
                uint64_t code = (static_cast<uint64_t>(st.pred) << 56) | (static_cast<uint64_t>(st.arity) << 52);
                for (uint8_t c = 0; c < st.arity; ++c)
                {
                    const uint8_t v = st.vars[c];
                    if (alpha_slot[v] == 255)
                    {
                        alpha_slot[v] = n_prefix_vars;
                        prefix_vars[n_prefix_vars++] = v;
                    }
                    code |= static_cast<uint64_t>(alpha_slot[v]) << (c * 4);
                }
                key.codes[i] = code;
            }

            // 1. Check any known empty sub-prefix [0..k-1]
            FastPrefixKey probe = key;
            bool known_empty = false;
            for (uint8_t k = 1; k <= depth; ++k)
            {
                probe.len = k;
                if (_fast_empty_prefixes.contains(probe))
                {
                    known_empty = true;
                    break;
                }
            }
            if (known_empty)
            {
                ++_prefix_hits;
                if (_profile_custom_match)
                    _backtrack_seconds += chrono::duration<double>(chrono::steady_clock::now() - backtrack_start).count();
                return;
            }

            // 2. Look up longest cached non-empty prefix [depth down to 2]
            const FastPrefixEntry *cached_entry = nullptr;
            size_t cached_k = 0;
            for (size_t k = depth; k >= 2; --k)
            {
                probe.len = static_cast<uint8_t>(k);
                auto found = _fast_prefix_cache.find(probe);
                if (found != _fast_prefix_cache.end())
                {
                    cached_entry = &found->second;
                    cached_k = k;
                    break;
                }
            }

            if (cached_entry != nullptr)
            {
                ++_prefix_hits;
                for (size_t i = 0; i < cached_k; ++i)
                    bound_vars |= _plan_scratch[i].var_mask;
                total_bound_cnt = static_cast<uint8_t>(std::popcount(bound_vars));
                finalize_range(cached_k, n_steps, bound_vars, total_bound_cnt);
                if (use_req) { prep_rem(cached_k); _enforce_require_point = true; }
                const uint8_t cv = cached_entry->n_vars;
                const auto &cb = cached_entry->bindings;
                const bool need_req_in_prefix = use_req && _rem_new_vars[cached_k] == 0;
                const uint8_t req_u8 = static_cast<uint8_t>(_require_point);
                for (size_t off = 0; off < cb.size(); off += cv)
                {
                    if (need_req_in_prefix)
                    {
                        bool has_r = false;
                        for (uint8_t a = 0; a < cv; ++a)
                            if (cb[off + a] == req_u8) { has_r = true; break; }
                        if (!has_r) continue;
                    }
                    for (uint8_t a = 0; a < cv; ++a)
                    {
                        const int pt = cb[off + a];
                        binding[prefix_vars[a]] = pt;
                        used[pt] = 1;
                    }
                    backtrack_fast(_plan_scratch, cached_k, n_steps, binding, used.data(), _fast_results_buf, num_vars, &all_vars, max_depth_reached);
                    for (uint8_t a = 0; a < cv; ++a)
                    {
                        used[cb[off + a]] = 0;
                        binding[prefix_vars[a]] = -1;
                    }
                }
                _enforce_require_point = false;
            }
            else
            {
                finalize_range(0, depth, bound_vars, total_bound_cnt);
                _result_limit = 5001;
                _fast_prefix_buf.clear();
                max_depth_reached = 0;
                backtrack_fast(_plan_scratch, 0, depth, binding, used.data(), _fast_prefix_buf, n_prefix_vars, &prefix_vars, max_depth_reached);
                const bool aborted = matcher_deadline_exceeded();
                _result_limit = size_t(-1);
                const size_t pmatches = n_prefix_vars ? (_fast_prefix_buf.size() / n_prefix_vars) : 0;
                if (!aborted && pmatches == 0)
                {
                    if (_fast_empty_prefixes.size() < 250000)
                    {
                        probe.len = static_cast<uint8_t>(std::min<size_t>(depth, max_depth_reached + 1));
                        _fast_empty_prefixes.insert(probe);
                    }
                    if (_profile_custom_match)
                        _backtrack_seconds += chrono::duration<double>(chrono::steady_clock::now() - backtrack_start).count();
                    return;
                }
                if (!aborted && pmatches >= 5001)
                {
                    finalize_range(depth, n_steps, bound_vars, total_bound_cnt);
                    if (use_req) { prep_rem(0); _enforce_require_point = true; }
                    backtrack_fast(_plan_scratch, 0, n_steps, binding, used.data(), _fast_results_buf, num_vars, &all_vars, max_depth_reached);
                    _enforce_require_point = false;
                }
                else if (!aborted)
                {
                    finalize_range(depth, n_steps, bound_vars, total_bound_cnt);
                    const vector<uint8_t> *pbuf = &_fast_prefix_buf;
                    constexpr size_t kFastPrefixByteLimit = 32 * 1024 * 1024;
                    if (depth >= 2 &&
                        _fast_prefix_cache.size() < 100000 &&
                        _fast_prefix_buf.size() <= kFastPrefixByteLimit - _fast_prefix_bytes)
                    {
                        _fast_prefix_bytes += _fast_prefix_buf.size();
                        FastPrefixEntry entry;
                        entry.n_vars = n_prefix_vars;
                        entry.bindings.swap(_fast_prefix_buf);
                        pbuf = &_fast_prefix_cache.emplace(key, std::move(entry)).first->second.bindings;
                    }
                    const auto &pb = *pbuf;
                    if (use_req) { prep_rem(depth); _enforce_require_point = true; }
                    const bool need_req_in_prefix = use_req && _rem_new_vars[depth] == 0;
                    const uint8_t req_u8 = static_cast<uint8_t>(_require_point);
                    for (size_t off = 0; off < pb.size(); off += n_prefix_vars)
                    {
                        if (need_req_in_prefix)
                        {
                            bool has_r = false;
                            for (uint8_t a = 0; a < n_prefix_vars; ++a)
                                if (pb[off + a] == req_u8) { has_r = true; break; }
                            if (!has_r) continue;
                        }
                        for (uint8_t a = 0; a < n_prefix_vars; ++a)
                        {
                            const int pt = pb[off + a];
                            binding[prefix_vars[a]] = pt;
                            used[pt] = 1;
                        }
                        backtrack_fast(_plan_scratch, depth, n_steps, binding, used.data(), _fast_results_buf, num_vars, &all_vars, max_depth_reached);
                        for (uint8_t a = 0; a < n_prefix_vars; ++a)
                        {
                            used[pb[off + a]] = 0;
                            binding[prefix_vars[a]] = -1;
                        }
                    }
                    _enforce_require_point = false;
                }
            }
        }
    }
    else
    {
        finalize_range(0, n_steps, bound_vars, total_bound_cnt);
        if (use_req) { prep_rem(0); _enforce_require_point = true; }
        backtrack_fast(_plan_scratch, 0, n_steps, binding, used.data(), _fast_results_buf, num_vars, &all_vars, max_depth_reached);
        _enforce_require_point = false;
    }

    if (_profile_custom_match)
    {
        emitting_start = chrono::steady_clock::now();
        _backtrack_seconds += chrono::duration<double>(emitting_start - backtrack_start).count();
    }

    if (_fast_results_buf.empty())
    {
        if (_profile_custom_match)
            _emitting_seconds += chrono::duration<double>(chrono::steady_clock::now() - emitting_start).count();
        return;
    }
    }

    const size_t num_results = _fast_results_buf.size() / num_vars;
    unordered_set<string_view> unique_rows;
    if (num_results > 1)
        unique_rows.reserve(num_results);

    const bool dedup_implications = _deduplicate_grounded_early || _deduplicate_grounded;
    const uint32_t rule_id = _solver ? _solver->intern_rule_name(rule.rule) : 0;
    const bool debug_match = _debug_custom_match;
    vector<uint32_t> &hyp_ids = _hyp_ids_scratch;
    vector<uint32_t> &conc_ids = _conc_ids_scratch;
    vector<uint32_t> &key_hyps = _key_hyps_scratch;
    vector<uint32_t> &key_concs = _key_concs_scratch;
    vector<Proof *> &hyp_ptrs = _hyp_ptrs_scratch;
    vector<Proof *> &conc_ptrs = _conc_ptrs_scratch;
    string &grounded_key = _grounded_key_scratch;

    auto late_guards_ok = [&](const uint8_t *row) -> bool
    {
        for (const auto &g : rule.static_late_guards)
        {
            array<int, 8> gpts{};
            for (uint8_t i = 0; i < g.arity; ++i)
                gpts[i] = row[g.vars[i]];
            if (!verify_bound_fast(g.pred, {gpts.data(), g.arity}, &_fast_memo[static_cast<size_t>(g.pred)][g.arity]))
                return false;
        }
        return true;
    };

    for (size_t r = 0; r < num_results; ++r)
    {
        const uint8_t *row = &_fast_results_buf[r * num_vars];
        if (_require_point >= 0)
        {
            bool has_req = false;
            for (size_t v = 0; v < num_vars; ++v)
            {
                if (row[v] == static_cast<uint8_t>(_require_point))
                {
                    has_req = true;
                    break;
                }
            }
            if (!has_req)
                continue;
        }
        if (num_results > 1 &&
            !unique_rows.emplace(reinterpret_cast<const char *>(row), num_vars).second)
            continue;
        if (!late_guards_ok(row))
            continue;

        if (_fast_state != nullptr)
        {
            uint64_t hyps[32];
            uint8_t nh = 0;
            bool ok = true;
            for (const auto &atom : rule.static_premises)
            {
                uint64_t fk = 0;
                bool is_guard = false;
                if (!pack_static_atom_fast(atom, row, fk, is_guard)) { ok = false; break; }
                if (!is_guard)
                {
                    if (nh >= 32) { ok = false; break; }
                    hyps[nh++] = fk;
                }
            }
            if (!ok) continue;
            uint64_t concs[16];
            uint8_t nc = 0;
            for (const auto &atom : rule.static_conclusions)
            {
                array<int, 8> ipts{};
                for (uint8_t i = 0; i < atom.arity; ++i) ipts[i] = row[atom.vars[i]];
                if (IsTrivialFast(atom.pred, {ipts.data(), atom.arity})) continue;
                if (!verify_bound_fast(atom.pred, {ipts.data(), atom.arity},
                                       &_fast_memo[static_cast<size_t>(atom.pred)][atom.arity]))
                    continue;
                uint64_t fk = 0;
                bool is_guard = false;
                if (pack_static_atom_fast(atom, row, fk, is_guard) && !is_guard && nc < 16)
                    concs[nc++] = fk;
            }
            if (nc > 0)
            {
                _fast_state->add_app_vec(hyps, nh, concs, nc, _current_rule_idx);
                ++_emitted_count;
            }
            continue;
        }

        if (_solver != nullptr)
        {
            auto resolve_stmt_id_fast = [&](const StaticAtom &atom, bool skip_trivial) -> uint32_t
            {
                array<int, 8> ipts{};
                for (uint8_t i = 0; i < atom.arity; ++i)
                    ipts[i] = row[atom.vars[i]];
                if (skip_trivial && IsTrivialFast(atom.pred, {ipts.data(), atom.arity}))
                    return UINT32_MAX;
                if (!verify_bound_fast(atom.pred, {ipts.data(), atom.arity},
                                       &_fast_memo[static_cast<size_t>(atom.pred)][atom.arity]))
                    return UINT32_MAX;

                CanonicalizePointsFast(atom.pred, {ipts.data(), atom.arity});
                uint64_t canon_key = 0;
                for (uint8_t i = 0; i < atom.arity; ++i)
                    canon_key = (canon_key << 8) | uint64_t(ipts[i]);

                auto &cache = _fast_grounded_arg_ids[static_cast<size_t>(atom.pred)][atom.arity];
                if (auto found = cache.find(canon_key); found != cache.end())
                    return found->second;

                vector<string> args;
                args.reserve(atom.arity);
                for (uint8_t i = 0; i < atom.arity; ++i)
                    args.push_back(_problem->point(row[atom.vars[i]]).name());
                unique_ptr<Statement> statement;
                try
                {
                    statement = _problem->create_statement(FastPredName(atom.pred), args);
                }
                catch (const exception &)
                {
                    return UINT32_MAX;
                }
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
            hyp_ids.reserve(rule.static_premises.size());
            bool premises_ok = true;
            for (const auto &atom : rule.static_premises)
            {
                const uint32_t hid = resolve_stmt_id_fast(atom, false);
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
            conc_ids.reserve(rule.static_conclusions.size());
            for (const auto &atom : rule.static_conclusions)
            {
                const uint32_t cid = resolve_stmt_id_fast(atom, _filter_trivial_conclusions);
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
                for (uint32_t hid : key_hyps) append_u32(hid);
                for (uint32_t cid : key_concs) append_u32(cid);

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
            for (uint32_t hid : hyp_ids) hyp_ptrs.push_back(materialize(hid));
            conc_ptrs.clear();
            conc_ptrs.reserve(conc_ids.size());
            for (uint32_t cid : conc_ids) conc_ptrs.push_back(materialize(cid));

            _solver->insert_application(rule_id, hyp_ptrs, conc_ptrs);
            ++_emitted_count;
            if (debug_match)
                ++_debug_by_rule[rule.rule];
            continue;
        }

        // Non-solver test path (_solver == nullptr)
        Theorem thm(rule.name, rule.rule);
        auto build_atom = [&](const StaticAtom &atom) -> unique_ptr<Statement>
        {
            vector<string> args;
            args.reserve(atom.arity);
            for (uint8_t i = 0; i < atom.arity; ++i)
                args.push_back(_problem->point(row[atom.vars[i]]).name());
            try
            {
                return _problem->create_statement(FastPredName(atom.pred), args);
            }
            catch (const exception &)
            {
                return nullptr;
            }
        };
        bool premises_ok = true;
        for (const auto &atom : rule.static_premises)
        {
            if (auto res_stmt = build_atom(atom))
                thm.add_hypothesis(move(res_stmt));
            else
            {
                premises_ok = false;
                break;
            }
        }
        if (!premises_ok || !thm.check_hypotheses_numerically())
            continue;
        for (const auto &atom : rule.static_conclusions)
        {
            auto res_stmt = build_atom(atom);
            array<int, 8> pts{};
            for (uint8_t i = 0; i < atom.arity; ++i)
                pts[i] = row[atom.vars[i]];
            if (res_stmt && res_stmt->check_numerically() &&
                (atom.pred != FastPred::PARA || para_instance_ok({pts.data(), atom.arity})))
            {
                thm.add_conclusion(move(res_stmt));
            }
        }
        if (!thm.conclusions().empty())
            emit_theorem(thm.normalize());
    }
    if (_profile_custom_match)
        _emitting_seconds += chrono::duration<double>(chrono::steady_clock::now() - emitting_start).count();
}
