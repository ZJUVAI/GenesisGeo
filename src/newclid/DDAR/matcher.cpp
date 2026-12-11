#include "matcher_internal.hpp"

using namespace std;
using namespace ddar_matcher_internal;

void CustomTheoremMatcher::DebugLog(const string &msg) const
{
    if (get_config("verbose", false))
    {
        cout << "[DEBUG] " << msg << endl;
    }
}

bool CustomTheoremMatcher::matcher_deadline_exceeded() const
{
    if (_has_deadline && chrono::steady_clock::now() >= _deadline)
        return true;
    return _solver != nullptr && _solver->deadline_exceeded();
}


// ----------------------------------------------------------------------------
// 核心逻辑：谓词索引构建
// ----------------------------------------------------------------------------

CustomTheoremMatcher::PredicateRows &
CustomTheoremMatcher::predicate_rows(const string &name, bool expand_segments)
{
    return _index.try_emplace(name, _problem->num_points() <= 256, expand_segments).first->second;
}

void CustomTheoremMatcher::build_triangle_indices(size_t n, bool want_sim, bool want_con)
{
    struct TriangleInfo
    {
        double ratio1, ratio2, ac; // 形状签名：ab/ac, ab/bc, 最大边 ac
        int a, b, c;               // 原始点索引
        bool ccw;                  // area > 0
    };

    vector<TriangleInfo> triangles;
    triangles.reserve(n * n * n / 6 + 8);
    const double eps = 1e-8;
    const bool has_mats = !_dist_mat.empty() && _dist_mat.size() == n * n;

    // 1. 遍历并过滤所有合法三角形 (use precomputed L1 _dist_mat & filter canonical order first)
    for (int a = 0; a < static_cast<int>(n); ++a)
    {
        const Point &pt_a = _problem->point(a);
        const double ax = pt_a.x(), ay = pt_a.y();
        const size_t row_a = static_cast<size_t>(a) * n;
        for (int b = 0; b < static_cast<int>(n); ++b)
        {
            if (a == b)
                continue;
            if (has_mats && !_diff_table[row_a + static_cast<size_t>(b)])
                continue;
            const Point &pt_b = _problem->point(b);
            const double bx = pt_b.x(), by = pt_b.y();
            const double ab = has_mats ? _dist_mat[row_a + static_cast<size_t>(b)] : Dist(pt_a, pt_b).to_double();
            const double ab_lim = ab / (1.0 + 1e-6);
            const size_t row_b = static_cast<size_t>(b) * n;
            for (int c = 0; c < static_cast<int>(n); ++c)
            {
                if (c == a || c == b)
                    continue;
                if (has_mats && (!_diff_table[row_a + static_cast<size_t>(c)] ||
                                 !_diff_table[row_b + static_cast<size_t>(c)]))
                    continue;
                const double bc = has_mats ? _dist_mat[row_b + static_cast<size_t>(c)] : Dist(pt_b, _problem->point(c)).to_double();
                if (ab > (1.0 + 1e-6) * bc)
                    continue;
                const double ac = has_mats ? _dist_mat[row_a + static_cast<size_t>(c)] : Dist(pt_a, _problem->point(c)).to_double();
                if (bc > (1.0 + 1e-6) * ac)
                    continue;
                (void)ab_lim;
                const Point &pt_c = _problem->point(c);
                const double cx = pt_c.x(), cy = pt_c.y();
                const double cross2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                // Exact collinearity check (only on canonical-order triples, 1/6 of total)
                if (Coll(pt_a, pt_b, pt_c).check_equations())
                    continue;
                triangles.push_back({ab / ac, ab / bc, ac, a, b, c, cross2 > 0.0});
            }
        }
    }

    // 2. 按形状签名排序
    std::sort(triangles.begin(), triangles.end(), [eps](const TriangleInfo &t1, const TriangleInfo &t2)
              {
        if (std::abs(t1.ratio1 - t2.ratio1) > eps) return t1.ratio1 < t2.ratio1;
        return t1.ratio2 < t2.ratio2; });

    // 3. 桶内配对
    PredicateRows *idx_simtri = want_sim ? &predicate_rows("simtri") : nullptr;
    PredicateRows *idx_simtrir = want_sim ? &predicate_rows("simtrir") : nullptr;
    PredicateRows *idx_contri = want_con ? &predicate_rows("contri") : nullptr;
    PredicateRows *idx_contrir = want_con ? &predicate_rows("contrir") : nullptr;

    auto push_all_perms = [](PredicateRows &target_idx, int a, int b, int c, int d, int e, int f)
    {
        target_idx.push_back({a, b, c, d, e, f});
        target_idx.push_back({b, c, a, e, f, d});
        target_idx.push_back({c, a, b, f, d, e});
        target_idx.push_back({a, c, b, d, f, e});
        target_idx.push_back({b, a, c, e, d, f});
        target_idx.push_back({c, b, a, f, e, d});
    };

    for (size_t i = 0; i < triangles.size(); ++i)
    {
        for (size_t j = i + 1; j < triangles.size(); ++j)
        {
            if (std::abs(triangles[i].ratio1 - triangles[j].ratio1) > eps ||
                std::abs(triangles[i].ratio2 - triangles[j].ratio2) > eps)
            {
                break;
            }

            const auto &t1 = triangles[i];
            const auto &t2 = triangles[j];
            const bool same_orientation = (t1.ccw == t2.ccw);

            if (want_sim)
            {
                auto &target_idx = same_orientation ? *idx_simtri : *idx_simtrir;
                push_all_perms(target_idx, t1.a, t1.b, t1.c, t2.a, t2.b, t2.c);
                push_all_perms(target_idx, t2.a, t2.b, t2.c, t1.a, t1.b, t1.c);
            }
            if (want_con)
            {
                const double ac_tol = 2e-3 * std::max(1.0, std::max(t1.ac, t2.ac));
                if (std::abs(t1.ac - t2.ac) <= ac_tol &&
                    CongruentTriangles(
                        Triangle(_problem->point(t1.a), _problem->point(t1.b), _problem->point(t1.c)),
                        Triangle(_problem->point(t2.a), _problem->point(t2.b), _problem->point(t2.c)),
                        same_orientation)
                        .check_numerically())
                {
                    auto &target_idx = same_orientation ? *idx_contri : *idx_contrir;
                    push_all_perms(target_idx, t1.a, t1.b, t1.c, t2.a, t2.b, t2.c);
                    push_all_perms(target_idx, t2.a, t2.b, t2.c, t1.a, t1.b, t1.c);
                }
            }
        }
    }
}

void CustomTheoremMatcher::ensure_angles() const
{
    if (_angles_built)
        return;
    _angles_built = true;
    for (auto &bucket : _angle_buckets)
    {
        bucket.angles.clear();
        bucket.min_prod = std::numeric_limits<double>::infinity();
    }
    const size_t n = _problem->num_points();
    const bool has_mats = !_dist_mat.empty() && _dist_mat.size() == n * n;
    struct ValidSeg { int p1, p2; double dx, dy, len, slope; };
    vector<ValidSeg> segs;
    segs.reserve(n * (n > 0 ? n - 1 : 0) / 2);
    for (int p1 = 0; p1 < static_cast<int>(n); ++p1)
    {
        const Point &pt1 = _problem->point(p1);
        for (int p2 = p1 + 1; p2 < static_cast<int>(n); ++p2)
        {
            const size_t off = static_cast<size_t>(p1) * n + static_cast<size_t>(p2);
            if (has_mats && !_diff_table[off])
                continue;
            const Point &pt2 = _problem->point(p2);
            if (!has_mats && !Slope(pt1, pt2).check_nondegen())
                continue;
            const double dx = pt2.x() - pt1.x();
            const double dy = pt2.y() - pt1.y();
            const double len = has_mats ? _dist_mat[off] : std::hypot(dx, dy);
            if (!(len > 0.0) || !std::isfinite(len))
                continue;
            const double sl = has_mats ? _slope_mat[off] : Slope(pt1, pt2).angle();
            segs.push_back({p1, p2, dx, dy, len, sl});
        }
    }
    const size_t ns = segs.size();
    for (size_t i = 0; i < ns; ++i)
    {
        const auto &s1 = segs[i];
        for (size_t j = 0; j < ns; ++j)
        {
            const auto &s2 = segs[j];
            const double dot = s1.dx * s2.dx + s1.dy * s2.dy;
            const double cross = s1.dx * s2.dy - s1.dy * s2.dx;
            double val = s2.slope - s1.slope;
            if (val < 0.0)
                val += M_PI;
            if (val >= M_PI)
                val -= M_PI;
            const double len_prod = s1.len * s2.len;
            if (!std::isfinite(len_prod) || !(len_prod > 0.0))
                continue;
            const size_t b = (len_prod >= 1e-1) ? 0 : (len_prod >= 1e-3 ? 1 : 2);
            _angle_buckets[b].min_prod = std::min(_angle_buckets[b].min_prod, len_prod);
            _angle_buckets[b].angles.push_back({val, len_prod, dot, cross, s1.p1, s1.p2, s2.p1, s2.p2});
        }
    }
    for (auto &bucket : _angle_buckets)
    {
        std::sort(bucket.angles.begin(), bucket.angles.end(), [](const AngleInfo &a1, const AngleInfo &a2)
                  { return a1.value < a2.value; });
    }
}

void CustomTheoremMatcher::ensure_ratios() const
{
    if (_ratios_built)
        return;
    _ratios_built = true;
    const size_t n = _problem->num_points();
    const bool has_mats = !_dist_mat.empty() && _dist_mat.size() == n * n;
    struct ValidDist { int a, b; double len; };
    vector<ValidDist> segs;
    segs.reserve(n * (n > 0 ? n - 1 : 0) / 2);
    for (int a = 0; a < static_cast<int>(n); ++a)
    {
        for (int b = a + 1; b < static_cast<int>(n); ++b)
        {
            const size_t off = static_cast<size_t>(a) * n + static_cast<size_t>(b);
            if (has_mats && !_diff_table[off])
                continue;
            const double len = has_mats ? _dist_mat[off] : Dist(_problem->point(a), _problem->point(b)).to_double();
            if (!has_mats && !Dist(_problem->point(a), _problem->point(b)).check_nondegen())
                continue;
            if (!std::isfinite(len) || !(len > 0.0))
                continue;
            segs.push_back({a, b, len});
        }
    }
    const size_t ns = segs.size();
    _ratios.reserve(ns * ns);
    for (size_t i = 0; i < ns; ++i)
    {
        const auto &s1 = segs[i];
        for (size_t j = 0; j < ns; ++j)
        {
            const auto &s2 = segs[j];
            const double ratio = s1.len / s2.len;
            if (!std::isfinite(ratio))
                continue;
            _ratio_min_denom = std::min(_ratio_min_denom, s2.len);
            _ratios.push_back({ratio, s1.len, s2.len, s1.a, s1.b, s2.a, s2.b});
        }
    }
    std::sort(_ratios.begin(), _ratios.end(), [](const RatioInfo &r1, const RatioInfo &r2)
              { return r1.value < r2.value; });
}

void CustomTheoremMatcher::ensure_dists() const
{
    if (_dists_built)
        return;
    _dists_built = true;
    const size_t n = _problem->num_points();
    _dists.reserve(n * (n > 0 ? n - 1 : 0) / 2);
    for (int p1 = 0; p1 < static_cast<int>(n); ++p1)
    {
        for (int p2 = p1 + 1; p2 < static_cast<int>(n); ++p2)
        {
            const Dist d(_problem->point(p1), _problem->point(p2));
            if (!d.check_nondegen())
                continue;
            const double len = d.to_double();
            if (!std::isfinite(len) || !(len > 0))
                continue;
            _dists.push_back({len, p1, p2});
        }
    }
    std::sort(_dists.begin(), _dists.end(), [](const DistInfo &d1, const DistInfo &d2)
              { return d1.len < d2.len; });
}

void CustomTheoremMatcher::ensure_slopes() const
{
    if (_slopes_built)
        return;
    _slopes_built = true;
    const size_t n = _problem->num_points();
    _slopes.reserve(n * (n > 0 ? n - 1 : 0) / 2);
    for (int p1 = 0; p1 < static_cast<int>(n); ++p1)
    {
        for (int p2 = p1 + 1; p2 < static_cast<int>(n); ++p2)
        {
            const Point &pt1 = _problem->point(p1);
            const Point &pt2 = _problem->point(p2);
            if (!Slope(pt1, pt2).check_nondegen())
                continue;
            const double dx = pt2.x() - pt1.x();
            const double dy = pt2.y() - pt1.y();
            const double len = std::hypot(dx, dy);
            if (!std::isfinite(len) || !(len > 0))
                continue;
            double ang = std::atan2(dy, dx);
            if (ang < 0.0)
                ang += M_PI;
            if (ang >= M_PI)
                ang -= M_PI;
            _slope_min_len = std::min(_slope_min_len, len);
            _slopes.push_back({ang, len, p1, p2});
        }
    }
    std::sort(_slopes.begin(), _slopes.end(), [](const SlopeInfo &s1, const SlopeInfo &s2)
              { return s1.angle < s2.angle; });
}


void CustomTheoremMatcher::build_predicate_index(span<const CustomRule> rules)
{
    uint16_t present_mask = 0;
    for (const auto &rule : rules)
    {
        if (rule.static_prepared)
        {
            present_mask |= rule.indexed_present_mask;
        }
        else
        {
            const auto deferred = DeferredPredicates(rule.premises);
            for (const auto &premise : rule.premises)
                if (!deferred.contains(premise.first))
                    if (const int bit = IndexedPredicateBit(premise.first); bit >= 0)
                        present_mask |= static_cast<uint16_t>(1u << bit);
        }
        if (present_mask == kAllIndexedPredicatesMask)
            break;
    }
    if (present_mask == 0)
        return;
    const uint16_t missing_mask = present_mask & ~_built_index_mask;
    if (missing_mask == 0)
        return;
    const int n_pts = static_cast<int>(_problem->num_points());

    // 1. 简单谓词对称归约索引 (midp, coll, cong, para, perp, cyclic, circle)
    const bool has_mats = !_dist_mat.empty() && static_cast<int>(_diff_table.size()) == n_pts * n_pts;
    if ((missing_mask & (1u << 0)) != 0)
    {
        auto &idx = predicate_rows("midp");
        for (int m = 0; m < n_pts; ++m)
        {
            const Point &pm = _problem->point(m);
            const double mx2 = 2.0 * pm.x(), my2 = 2.0 * pm.y();
            for (int a = 0; a < n_pts; ++a)
            {
                if (a == m) continue;
                const Point &pa = _problem->point(a);
                const double rx = mx2 - pa.x(), ry = my2 - pa.y();
                for (int b = a + 1; b < n_pts; ++b)
                {
                    if (b == m) continue;
                    const Point &pb = _problem->point(b);
                    if (std::abs(pb.x() - rx) > 1e-4 || std::abs(pb.y() - ry) > 1e-4)
                        continue;
                    if (Midp(pm, pa, pb).check_numerically())
                    {
                        idx.push_back({m, a, b});
                        idx.push_back({m, b, a});
                    }
                }
            }
        }
    }
    if ((missing_mask & (1u << 1)) != 0)
    {
        auto &idx = predicate_rows("coll");
        for (int a = 0; a < n_pts; ++a)
            for (int b = a + 1; b < n_pts; ++b)
            {
                if (has_mats && !_diff_table[static_cast<size_t>(a) * n_pts + b])
                    continue;
                const double sab = has_mats ? _slope_mat[static_cast<size_t>(a) * n_pts + b] : 0.0;
                for (int c = b + 1; c < n_pts; ++c)
                {
                    if (has_mats)
                    {
                        if (!_diff_table[static_cast<size_t>(a) * n_pts + c] ||
                            !_diff_table[static_cast<size_t>(b) * n_pts + c])
                            continue;
                        const double ds = std::abs(sab - _slope_mat[static_cast<size_t>(a) * n_pts + c]);
                        if (ds > 1e-3 && std::abs(ds - M_PI) > 1e-3)
                            continue;
                    }
                    const array<int, 3> pts{a, b, c};
                    if (evaluate_bound_direct_fast(FastPred::COLL, pts))
                    {
                        idx.push_back({a, b, c});
                        idx.push_back({a, c, b});
                        idx.push_back({b, a, c});
                        idx.push_back({b, c, a});
                        idx.push_back({c, a, b});
                        idx.push_back({c, b, a});
                    }
                }
            }
    }
    // O(n^2 log n) sorted-edge indexing for cong, para, perp (replaces 3x O(n^4) loops).
    if ((missing_mask & (1u << 2)) != 0)
    {
        auto &idx = predicate_rows("cong");
        if (has_mats)
        {
            struct DistEdge { double d; int a, b; };
            vector<DistEdge> edges;
            edges.reserve(static_cast<size_t>(n_pts) * (n_pts - 1) / 2);
            for (int a = 0; a < n_pts; ++a)
                for (int b = a + 1; b < n_pts; ++b)
                {
                    const size_t off = static_cast<size_t>(a) * n_pts + b;
                    if (_diff_table[off])
                        edges.push_back({_dist_mat[off], a, b});
                }
            std::sort(edges.begin(), edges.end(), [](const DistEdge &x, const DistEdge &y) {
                return x.d < y.d;
            });
            const size_t ne = edges.size();
            for (size_t i = 0; i < ne; ++i)
            {
                const int a = edges[i].a, b = edges[i].b;
                const double di = edges[i].d;
                idx.push_back({a, b, a, b});
                idx.push_back({a, b, b, a});
                idx.push_back({b, a, a, b});
                idx.push_back({b, a, b, a});
                const double tol = 1e-5 * std::max(1.0, di) + 1e-5;
                for (size_t j = i + 1; j < ne && edges[j].d - di <= tol; ++j)
                {
                    if (!Numerical::close_enough(di, edges[j].d))
                        continue;
                    const int c = edges[j].a, d = edges[j].b;
                    idx.push_back({a, b, c, d});
                    idx.push_back({a, b, d, c});
                    idx.push_back({b, a, c, d});
                    idx.push_back({b, a, d, c});
                    idx.push_back({c, d, a, b});
                    idx.push_back({c, d, b, a});
                    idx.push_back({d, c, a, b});
                    idx.push_back({d, c, b, a});
                }
            }
        }
        else
        {
            for (int a = 0; a < n_pts; ++a)
                for (int b = a + 1; b < n_pts; ++b)
                    for (int c = a; c < n_pts; ++c)
                        for (int d = (c == a ? b : c + 1); d < n_pts; ++d)
                        {
                            const array<int, 4> pts{a, b, c, d};
                            if (evaluate_bound_direct_fast(FastPred::CONG, pts))
                            {
                                idx.push_back({a, b, c, d});
                                idx.push_back({a, b, d, c});
                                idx.push_back({b, a, c, d});
                                idx.push_back({b, a, d, c});
                                if (a != c || b != d)
                                {
                                    idx.push_back({c, d, a, b});
                                    idx.push_back({c, d, b, a});
                                    idx.push_back({d, c, a, b});
                                    idx.push_back({d, c, b, a});
                                }
                            }
                        }
        }
    }
    if ((missing_mask & ((1u << 3) | (1u << 4))) != 0)
    {
        if (has_mats)
        {
            struct SlopeEdge { double s; int a, b; };
            vector<SlopeEdge> sedges;
            sedges.reserve(static_cast<size_t>(n_pts) * (n_pts - 1) / 2);
            for (int a = 0; a < n_pts; ++a)
                for (int b = a + 1; b < n_pts; ++b)
                {
                    const size_t off = static_cast<size_t>(a) * n_pts + b;
                    if (_diff_table[off])
                        sedges.push_back({_slope_mat[off], a, b});
                }
            std::sort(sedges.begin(), sedges.end(), [](const SlopeEdge &x, const SlopeEdge &y) {
                return x.s < y.s;
            });
            const size_t ns = sedges.size();
            if ((missing_mask & (1u << 3)) != 0)
            {
                auto &idx = predicate_rows("para");
                for (size_t i = 0; i < ns; ++i)
                {
                    const int a = sedges[i].a, b = sedges[i].b;
                    const double si = sedges[i].s;
                    if (para_instance_ok(array<int, 4>{a, b, a, b}))
                    {
                        idx.push_back({a, b, a, b});
                        idx.push_back({a, b, b, a});
                        idx.push_back({b, a, a, b});
                        idx.push_back({b, a, b, a});
                    }
                    for (size_t j = i + 1; j < ns && sedges[j].s - si <= 1e-4; ++j)
                    {
                        if (!Numerical::close_enough(si, sedges[j].s))
                            continue;
                        const int c = sedges[j].a, d = sedges[j].b;
                        if (!para_instance_ok(array<int, 4>{a, b, c, d}))
                            continue;
                        idx.push_back({a, b, c, d});
                        idx.push_back({a, b, d, c});
                        idx.push_back({b, a, c, d});
                        idx.push_back({b, a, d, c});
                        idx.push_back({c, d, a, b});
                        idx.push_back({c, d, b, a});
                        idx.push_back({d, c, a, b});
                        idx.push_back({d, c, b, a});
                    }
                }
            }
            if ((missing_mask & (1u << 4)) != 0)
            {
                auto &idx = predicate_rows("perp");
                constexpr double kHalfPi = M_PI * 0.5;
                constexpr double kPerpWin = 1e-3;
                size_t lo = 0;
                for (size_t i = 0; i < ns; ++i)
                {
                    const double target = sedges[i].s + kHalfPi;
                    if (target - kPerpWin > M_PI)
                        break;
                    while (lo < ns && sedges[lo].s < target - kPerpWin)
                        ++lo;
                    const int a = sedges[i].a, b = sedges[i].b;
                    for (size_t j = std::max(lo, i + 1); j < ns && sedges[j].s <= target + kPerpWin; ++j)
                    {
                        const int c = sedges[j].a, d = sedges[j].b;
                        const array<int, 4> pts{a, b, c, d};
                        if (!evaluate_bound_direct_fast(FastPred::PERP, pts))
                            continue;
                        idx.push_back({a, b, c, d});
                        idx.push_back({a, b, d, c});
                        idx.push_back({b, a, c, d});
                        idx.push_back({b, a, d, c});
                        idx.push_back({c, d, a, b});
                        idx.push_back({c, d, b, a});
                        idx.push_back({d, c, a, b});
                        idx.push_back({d, c, b, a});
                    }
                }
            }
        }
        else
        {
            for (const auto &[bit, pred, fpred] : {
                     tuple<int, const char *, FastPred>{3, "para", FastPred::PARA},
                     tuple<int, const char *, FastPred>{4, "perp", FastPred::PERP},
                 })
            {
                if ((missing_mask & (1u << bit)) == 0)
                    continue;
                auto &idx = predicate_rows(pred);
                for (int a = 0; a < n_pts; ++a)
                    for (int b = a + 1; b < n_pts; ++b)
                        for (int c = a; c < n_pts; ++c)
                            for (int d = (c == a ? b : c + 1); d < n_pts; ++d)
                            {
                                const array<int, 4> pts{a, b, c, d};
                                if (evaluate_bound_direct_fast(fpred, pts))
                                {
                                    idx.push_back({a, b, c, d});
                                    idx.push_back({a, b, d, c});
                                    idx.push_back({b, a, c, d});
                                    idx.push_back({b, a, d, c});
                                    if (a != c || b != d)
                                    {
                                        idx.push_back({c, d, a, b});
                                        idx.push_back({c, d, b, a});
                                        idx.push_back({d, c, a, b});
                                        idx.push_back({d, c, b, a});
                                    }
                                }
                            }
            }
        }
    }
    if ((missing_mask & (1u << 5)) != 0)
    {
        auto &idx = predicate_rows("cyclic");
        for (int a = 0; a < n_pts; ++a)
            for (int b = a + 1; b < n_pts; ++b)
                for (int c = b + 1; c < n_pts; ++c)
                    for (int d = c + 1; d < n_pts; ++d)
                    {
                        const array<int, 4> pts{a, b, c, d};
                        if (evaluate_bound_direct_fast(FastPred::CYCLIC, pts))
                        {
                            array<int, 4> p{a, b, c, d};
                            do
                            {
                                idx.push_back({p[0], p[1], p[2], p[3]});
                            } while (std::next_permutation(p.begin(), p.end()));
                        }
                    }
    }
    if ((missing_mask & (1u << 6)) != 0)
    {
        auto &idx = predicate_rows("circle");
        for (int o = 0; o < n_pts; ++o)
        {
            const Point &po = _problem->point(o);
            for (int a = 0; a < n_pts; ++a)
            {
                if (a == o) continue;
                const size_t ioa = static_cast<size_t>(o) * n_pts + a;
                if (has_mats && !_diff_table[ioa]) continue;
                const double doa = has_mats ? _dist_mat[ioa] : Dist(po, _problem->point(a)).to_double();
                for (int b = a + 1; b < n_pts; ++b)
                {
                    if (b == o) continue;
                    const size_t iob = static_cast<size_t>(o) * n_pts + b;
                    if (has_mats)
                    {
                        if (!_diff_table[iob] || !Numerical::close_enough(doa, _dist_mat[iob]))
                            continue;
                    }
                    else if (!Numerical::close_enough(doa, Dist(po, _problem->point(b)).to_double()))
                        continue;
                    for (int c = b + 1; c < n_pts; ++c)
                    {
                        if (c == o) continue;
                        const size_t ioc = static_cast<size_t>(o) * n_pts + c;
                        if (has_mats && (!_diff_table[ioc] || !Numerical::close_enough(doa, _dist_mat[ioc])))
                            continue;
                        const array<int, 4> pts{o, a, b, c};
                        if (evaluate_bound_direct_fast(FastPred::CIRCLE, pts))
                        {
                            idx.push_back({o, a, b, c});
                            idx.push_back({o, a, c, b});
                            idx.push_back({o, b, a, c});
                            idx.push_back({o, b, c, a});
                            idx.push_back({o, c, a, b});
                            idx.push_back({o, c, b, a});
                        }
                    }
                }
            }
        }
    }

    // 2. 处理三角形相似/全等 (simtri/simtrir/contri/contrir) - 保持形状签名算法
    const bool want_sim = (missing_mask & ((1u << 7) | (1u << 8))) != 0;
    const bool want_con = (missing_mask & ((1u << 9) | (1u << 10))) != 0;
    if (want_sim || want_con)
        build_triangle_indices(static_cast<size_t>(n_pts), want_sim, want_con);

    _built_index_mask |= missing_mask;
    if (want_sim)
        _built_index_mask |= static_cast<uint16_t>((1u << 7) | (1u << 8));
    if (want_con)
        _built_index_mask |= static_cast<uint16_t>((1u << 9) | (1u << 10));

    _indexed_sizes.fill(999999);
    _indexed_rows.fill(nullptr);
    _non_empty_index_mask = 0;
    _req_point_index_mask = 0;
    for (const auto &[pred, rows] : _index)
    {
        const int bit = IndexedPredicateBit(pred);
        if (bit >= 0)
        {
            _indexed_sizes[static_cast<size_t>(bit)] = rows.size();
            _indexed_rows[static_cast<size_t>(bit)] = &rows;
            if (!rows.empty())
            {
                _non_empty_index_mask |= static_cast<uint16_t>(1u << bit);
                if (_require_point >= 0 && rows.contains_point(_require_point))
                    _req_point_index_mask |= static_cast<uint16_t>(1u << bit);
            }
        }
    }
    // DebugLog("Predicate cache built in " + to_string(ms) + "ms");

    // // 输出所有谓词的缓存详细信息
    // bool verbose = get_config("verbose_cache_output", false);
    // if (verbose)
    // {
    //     DebugLog("=== Predicate Cache Details ===");
    //     size_t total_cached = 0;

    //     // 辅助函数：将点索引转换为点名
    //     auto idx_to_name = [&](int idx) -> string {
    //         return _problem->point(idx).name();
    //     };

    //     for (const auto &entry : _index)
    //     {
    //         const string &pred_name = entry.first;
    //         const auto &instances = entry.second;
    //         size_t count = instances.size();
    //         total_cached += count;

    //         DebugLog("\n[" + pred_name + "] " + to_string(count) + " instances:");

    //         // 根据谓词类型输出不同格式
    //         for (size_t i = 0; i < instances.size(); ++i)
    //         {
    //             const auto &inst = instances[i];
    //             string output = "  " + to_string(i) + ": " + pred_name + " ";

    //             for (size_t j = 0; j < inst.size(); ++j)
    //             {
    //                 output += idx_to_name(inst[j]);
    //                 if (j < inst.size() - 1)
    //                     output += " ";
    //             }

    //             DebugLog(output);
    //         }
    //     }

    //     DebugLog("\n=== Summary ===");
    //     DebugLog("Total cached instances: " + to_string(total_cached));
    //     DebugLog("===============");
    // }
    // else
    // {
    //     // 简要统计信息
    //     DebugLog("=== Predicate Cache Statistics ===");
    //     size_t total_cached = 0;
    //     for (const auto &entry : _index)
    //     {
    //         size_t count = entry.second.size();
    //         total_cached += count;
    //         DebugLog("  " + entry.first + ": " + to_string(count) + " cached instances");
    //     }
    //     DebugLog("Total cached instances: " + to_string(total_cached));
    //     DebugLog("===================================");
    // }
}

// ----------------------------------------------------------------------------
// 核心逻辑：回溯匹配
// ----------------------------------------------------------------------------


bool CustomTheoremMatcher::has_empty_indexed_premise(const CustomRule &rule) const
{
    if (!_use_cache || rule.premises.empty())
        return false;
    if (rule.static_prepared)
    {
        const uint16_t required = _allow_duplicates
                                      ? static_cast<uint16_t>(rule.required_index_mask & kSimpleIndexedPredicatesMask)
                                      : rule.required_index_mask;
        return (required & _non_empty_index_mask) != required;
    }
    const auto has_distinct_args = [](const vector<string> &args)
    {
        for (size_t i = 0; i < args.size(); ++i)
            for (size_t j = i + 1; j < args.size(); ++j)
                if (args[i] == args[j])
                    return false;
        return true;
    };
    for (size_t i = 0; i < rule.premises.size(); ++i)
    {
        if (rule.static_prepared && rule.static_deferred[i])
            continue;
        const auto &premise = rule.premises[i];
        const auto &pred = premise.first;
        const auto &args = premise.second;
        const bool is_all_distinct_pred =
            ((pred == "coll" || pred == "midp") && args.size() == 3) ||
            ((pred == "cyclic" || pred == "circle") && args.size() == 4);
        const bool is_triangle_pred =
            (pred == "simtri" || pred == "simtrir" || pred == "contri" || pred == "contrir") &&
            args.size() == 6;
        const bool is_segment_pred =
            (pred == "cong" || pred == "para" || pred == "perp") && args.size() == 4;
        if (is_all_distinct_pred)
        {
            if (!has_distinct_args(args))
                continue;
        }
        else if (is_triangle_pred)
        {
            if (_allow_duplicates)
                continue;
            const bool left_distinct =
                args[0] != args[1] && args[1] != args[2] && args[0] != args[2];
            const bool right_distinct =
                args[3] != args[4] && args[4] != args[5] && args[3] != args[5];
            const bool same_ordered =
                args[0] == args[3] && args[1] == args[4] && args[2] == args[5];
            if (!left_distinct || !right_distinct || same_ordered)
                continue;
        }
        else if (is_segment_pred)
        {
            if (args[0] == args[1] || args[2] == args[3])
                continue;
        }
        else
        {
            continue;
        }
        const auto found = _index.find(pred);
        if (found == _index.end() || found->second.empty())
            return true;
    }
    return false;
}

void CustomTheoremMatcher::emit_theorem(Theorem theorem)
{
    if (_deduplicate_grounded || (_solver != nullptr && _deduplicate_grounded_early))
    {
        string key = "T";
        auto append_statements = [&](const auto &statements)
        {
            vector<string> texts;
            texts.reserve(statements.size());
            for (const auto &statement : statements)
            {
                texts.push_back(statement->to_string());
            }
            std::sort(texts.begin(), texts.end());
            texts.erase(std::unique(texts.begin(), texts.end()), texts.end());
            key += to_string(texts.size()) + ':';
            for (const auto &text : texts)
            {
                key += to_string(text.size()) + ':' + text;
            }
        };
        append_statements(theorem.hypotheses());
        append_statements(theorem.conclusions());

        // Retain the first identical implication in solver order. A bounded
        // table can miss later duplicates without discarding new implications.
        constexpr size_t key_byte_limit = 64 * 1024 * 1024;
        if (key.size() <= key_byte_limit - _grounded_key_bytes)
        {
            auto [found, inserted] = _grounded_theorem_keys.insert(std::move(key));
            if (!inserted)
                return;
            _grounded_key_bytes += found->size();
        }
        else if (_grounded_theorem_keys.contains(key))
            return;
    }
    ++_emitted_count;
    if (_solver)
    {
        if (_debug_custom_match)
            ++_debug_by_rule[theorem.rule()];
        _solver->insert_application(std::move(theorem));
    }
    else
    {
        _theorems.push_back(std::move(theorem));
    }
}


CustomTheoremMatcher::CustomTheoremMatcher(Problem *prob, const map<string, bool> &config, DDARSolver *solver)
    : _problem(prob), _solver(solver), _config(config)
{
    _memo_enabled = get_config("custom_numeric_memo", true);
    _dense_memo_enabled = get_config("custom_dense_numeric_memo", true);
    _projection_enabled = get_config("custom_projection_index", true);
    _allow_duplicates = get_config("allow_duplicate_points", false);
    _static_plans = get_config("custom_static_plan", true);
    _alpha_prefix = get_config("custom_alpha_prefix", false);
    _compact_prefix = _alpha_prefix && get_config("custom_compact_prefix", false);
    _deduplicate_grounded_early = get_config("custom_deduplicate_grounded_early", false);
    _deduplicate_grounded = !_deduplicate_grounded_early &&
        get_config("custom_deduplicate_grounded", false);
    _bitset_plan = get_config("custom_bitset_plan", true);
    _early_guards = get_config("custom_early_guards", true);
    _bound_checks_first = get_config("custom_bound_checks_first", true);
    _validate_plan = get_config("custom_validate_plan", false);
    _implied_distance_checks = get_config("custom_implied_distance_checks", true);
    _implied_nontrivial_checks = get_config("custom_implied_nontrivial_checks", true);
    _filter_trivial_conclusions = get_config("custom_filter_trivial_conclusions", true);
    _shared_prefix = get_config("custom_shared_prefix", true);
    _profile_custom_match = get_config("profile_custom_match", false);
    _debug_custom_match = get_config("debug_custom_match", false);
    _para_no_collinear = get_config("custom_para_no_collinear", true);
    _indexed_sizes.fill(999999);
    _indexed_rows.fill(nullptr);
    _non_empty_index_mask = 0;
    _built_index_mask = 0;
    // 默认启用预计算索引
    _use_cache = get_config("use_predicate_cache", true);

    const size_t point_count = _problem->num_points();
    _has_eqpoint = (point_count > 256);
    if (point_count <= 256)
    {
        _diff_table.assign(point_count * point_count, 0);
        _dist_mat.assign(point_count * point_count, 0.0);
        _slope_mat.assign(point_count * point_count, 0.0);
        for (size_t a = 0; a < point_count; ++a)
        {
            const Point &pa = _problem->point(a);
            for (size_t b = a + 1; b < point_count; ++b)
            {
                const Point &pb = _problem->point(b);
                const double d = std::hypot(pa.x() - pb.x(), pa.y() - pb.y());
                _dist_mat[a * point_count + b] = d;
                _dist_mat[b * point_count + a] = d;
                const uint8_t ok = (std::isfinite(d) && !pa.is_close(pb)) ? 1 : 0;
                _diff_table[a * point_count + b] = ok;
                _diff_table[b * point_count + a] = ok;
                if (ok)
                {
                    const double sl = Slope(pa, pb).angle();
                    _slope_mat[a * point_count + b] = sl;
                    _slope_mat[b * point_count + a] = sl;
                }
                if (ok == 0 && !_has_eqpoint && EqPoint(pa, pb).check_numerically())
                    _has_eqpoint = true;
            }
        }
    }
}

CustomTheoremMatcher::CustomTheoremMatcher(Problem *prob, span<const CustomRule> rules,
                                           const map<string, bool> &config, const vector<Stmt> &anchor_facts,
                                           bool anchor_premises, DDARSolver *solver)
    : CustomTheoremMatcher(prob, config, solver)
{
    match_rules(rules, anchor_facts, anchor_premises);
}

void CustomTheoremMatcher::match_rules(span<const CustomRule> rules,
                                       const vector<Stmt> &anchor_facts,
                                       bool anchor_premises)
{
    const size_t emitted_before_call = _emitted_count;
    _planning_seconds = 0.0;
    _backtrack_seconds = 0.0;
    _emitting_seconds = 0.0;
    _prefix_hits = 0;
    const size_t numeric_hits_before = _numeric_hits;
    const size_t numeric_misses_before = _numeric_misses;

    chrono::steady_clock::time_point index_start{};
    if (_profile_custom_match)
        index_start = chrono::steady_clock::now();
    if (_use_cache)
        build_predicate_index(rules);

    chrono::steady_clock::time_point matching_start{};
    if (_profile_custom_match)
        matching_start = chrono::steady_clock::now();
    const bool filter_point_count = !_allow_duplicates &&
        get_config("custom_minimum_point_count", true);
    const size_t point_count = _problem->num_points();
    unordered_map<string, int> point_indices;
    array<array<vector<array<int, 8>>, 9>, kNumFastPreds> fast_known_by_shape;
    map<pair<string, size_t>, vector<const Stmt *>> known_by_shape;
    if (!anchor_facts.empty())
    {
        point_indices.reserve(point_count);
        for (size_t i = 0; i < point_count; ++i)
            point_indices.emplace(_problem->point(i).name(), static_cast<int>(i));
        for (const auto &fact : anchor_facts)
        {
            const size_t arity = fact.second.size();
            if (arity != GetPointArgsCount(fact))
                continue;
            if (anchor_premises)
                known_by_shape[{fact.first, arity}].push_back(&fact);
            const FastPred fp = ClassifyFastPred(fact.first, false);
            if (fp != FastPred::OTHER && arity <= 8)
            {
                array<int, 8> pts{};
                bool ok = true;
                for (size_t i = 0; i < arity; ++i)
                {
                    const auto it = point_indices.find(fact.second[i]);
                    if (it == point_indices.end())
                    {
                        ok = false;
                        break;
                    }
                    pts[i] = it->second;
                }
                if (ok)
                    fast_known_by_shape[static_cast<size_t>(fp)][arity].push_back(pts);
            }
        }
    }
    const bool skip_problem_name = get_config("custom_skip_problem_name", false);
    const string problem_name = skip_problem_name ? _problem->name() : string();
    size_t fact_rule_count = 0;
    size_t rule_checks = 0;
    for (size_t rule_i = 0; rule_i < rules.size(); ++rule_i)
    {
        const auto &rule = rules[rule_i];
        _current_rule_idx = _rule_idx_offset + static_cast<uint32_t>(rule_i);
        if ((++rule_checks & 63u) == 0u && matcher_deadline_exceeded())
            break;
        if (skip_problem_name && rule.rule == problem_name)
            continue;
        if (filter_point_count && rule.min_required_points > point_count)
            continue;
        if (!_has_eqpoint && rule.requires_eqpoint)
            continue;
        if (has_empty_indexed_premise(rule))
            continue;
        if (_require_point >= 0 && rule.fast_ready && !_allow_duplicates && _use_cache)
        {
            const uint16_t missing_req_mask =
                static_cast<uint16_t>(_built_index_mask & ~_req_point_index_mask);
            if (missing_req_mask != 0)
            {
                bool any_var_can_be_req = false;
                for (uint8_t v = 0; v < rule.num_vars; ++v)
                {
                    if ((rule.var_indexed_mask[v] & missing_req_mask) == 0)
                    {
                        any_var_can_be_req = true;
                        break;
                    }
                }
                if (!any_var_can_be_req)
                    continue;
            }
        }
        const bool use_fast = rule.fast_ready && _static_plans && _bitset_plan && _early_guards &&
                              !_validate_plan && point_count <= 256 && _use_cache;
        if (_fast_state && !use_fast)
            continue;
        if (anchor_facts.empty())
        {
            chrono::steady_clock::time_point started{};
            size_t before = 0;
            if (_profile_custom_match)
            {
                started = chrono::steady_clock::now();
                before = _emitted_count;
            }
            if (use_fast)
                match_rule_fast(rule);
            else
                match_rule(rule, {});
            if (_profile_custom_match)
            {
                double seconds = chrono::duration<double>(chrono::steady_clock::now() - started).count();
                if (seconds > 0.005)
                    cerr << "custom_profile " << rule.rule << " " << seconds << " " << (_emitted_count - before) << endl;
            }
            continue;
        }
        if (use_fast)
        {
            if (anchor_premises)
            {
                constexpr size_t max_rules = 2048;
                if (fact_rule_count == max_rules)
                    break;
                const StaticAtom *selected = nullptr;
                const vector<array<int, 8>> *facts = nullptr;
                for (const auto &atom : rule.static_premises)
                {
                    if (atom.pred == FastPred::OTHER || atom.arity > 8)
                        continue;
                    const size_t n_vars = static_cast<size_t>(std::popcount(atom.var_mask));
                    if (n_vars < 3 || n_vars * 2 < rule.min_required_points)
                        continue;
                    const auto &cand = fast_known_by_shape[static_cast<size_t>(atom.pred)][atom.arity];
                    if (!cand.empty() && cand.size() <= 8 && (!facts || cand.size() < facts->size()))
                    {
                        selected = &atom;
                        facts = &cand;
                    }
                }
                if (!facts)
                    continue;
                vector<FastAnchor> fast_anchors;
                fast_anchors.reserve(facts->size());
                for (const auto &fpts : *facts)
                {
                    FastAnchor fa;
                    array<int, 64> vmap;
                    std::fill_n(vmap.data(), rule.num_vars, -1);
                    array<uint8_t, 256> used_pt{};
                    bool ok = true;
                    for (uint8_t i = 0; i < selected->arity; ++i)
                    {
                        const uint8_t v = selected->vars[i];
                        const int pt = fpts[i];
                        if (vmap[v] >= 0)
                        {
                            if (vmap[v] != pt)
                            {
                                ok = false;
                                break;
                            }
                        }
                        else
                        {
                            if (!_allow_duplicates && used_pt[pt])
                            {
                                ok = false;
                                break;
                            }
                            vmap[v] = pt;
                            used_pt[pt] = 1;
                            fa.vars[fa.count] = v;
                            fa.pts[fa.count] = pt;
                            ++fa.count;
                            fa.var_mask |= (uint64_t(1) << v);
                        }
                    }
                    if (ok && fa.count > 0)
                        fast_anchors.push_back(fa);
                }
                if (fast_anchors.empty())
                    continue;
                ++fact_rule_count;
                chrono::steady_clock::time_point started{};
                size_t before = 0;
                if (_profile_custom_match)
                {
                    started = chrono::steady_clock::now();
                    before = _emitted_count;
                }
                match_rule_fast(rule, fast_anchors);
                if (_profile_custom_match)
                {
                    double seconds = chrono::duration<double>(chrono::steady_clock::now() - started).count();
                    if (seconds > 0.005)
                        cerr << "custom_profile " << rule.rule << " " << seconds << " " << (_emitted_count - before) << endl;
                }
                continue;
            }
            else if (rule.static_prepared &&
                     rule.conclusion_all_in_premises.size() == rule.conclusions.size() &&
                     rule.static_conclusions.size() == rule.conclusions.size())
            {
                bool all_fast_concl = true;
                for (const auto &catom : rule.static_conclusions)
                {
                    if (catom.pred == FastPred::OTHER || catom.arity > 8)
                    {
                        all_fast_concl = false;
                        break;
                    }
                }
                if (all_fast_concl)
                {
                    vector<FastAnchor> fast_anchors;
                    for (size_t hi = 0; hi < rule.static_conclusions.size(); ++hi)
                    {
                        if (!rule.conclusion_all_in_premises[hi])
                            continue;
                        const auto &catom = rule.static_conclusions[hi];
                        const auto &goals_list = fast_known_by_shape[static_cast<size_t>(catom.pred)][catom.arity];
                        for (const auto &gpts : goals_list)
                        {
                            FastAnchor fa;
                            array<int, 64> vmap;
                            std::fill_n(vmap.data(), rule.num_vars, -1);
                            array<uint8_t, 256> used_pt{};
                            bool ok = true;
                            for (uint8_t i = 0; i < catom.arity; ++i)
                            {
                                const uint8_t v = catom.vars[i];
                                const int pt = gpts[i];
                                if (vmap[v] >= 0)
                                {
                                    if (vmap[v] != pt)
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                                else
                                {
                                    if (!_allow_duplicates && used_pt[pt])
                                    {
                                        ok = false;
                                        break;
                                    }
                                    vmap[v] = pt;
                                    used_pt[pt] = 1;
                                    fa.vars[fa.count] = v;
                                    fa.pts[fa.count] = pt;
                                    ++fa.count;
                                    fa.var_mask |= (uint64_t(1) << v);
                                }
                            }
                            if (ok && fa.count > 0)
                                fast_anchors.push_back(fa);
                        }
                    }
                    if (fast_anchors.empty())
                        continue;
                    chrono::steady_clock::time_point started{};
                    size_t before = 0;
                    if (_profile_custom_match)
                    {
                        started = chrono::steady_clock::now();
                        before = _emitted_count;
                    }
                    match_rule_fast(rule, fast_anchors);
                    if (_profile_custom_match)
                    {
                        double seconds = chrono::duration<double>(chrono::steady_clock::now() - started).count();
                        if (seconds > 0.005)
                            cerr << "custom_profile " << rule.rule << " " << seconds << " " << (_emitted_count - before) << endl;
                    }
                    continue;
                }
            }
        }
        vector<Mapping> anchors;
        auto add_anchor = [&](const Stmt &literal, const Stmt &fact)
        {
            Mapping binding;
            set<int> used;
            for (size_t i = 0; i < literal.second.size(); ++i)
            {
                const auto point = point_indices.find(fact.second[i]);
                const int bound = binding.find(literal.second[i]);
                if (point == point_indices.end() ||
                    (bound >= 0 && bound != point->second) ||
                    (bound < 0 && !_allow_duplicates && used.contains(point->second)))
                    return;
                if (bound < 0)
                {
                    binding.push_back({literal.second[i], point->second});
                    used.insert(point->second);
                }
            }
            anchors.push_back(std::move(binding));
        };
        if (anchor_premises)
        {
            // Keep this pre-pass bounded before falling back to the full bank.
            constexpr size_t max_rules = 2048;
            if (fact_rule_count == max_rules)
                break;
            const Stmt *selected = nullptr;
            const vector<const Stmt *> *facts = nullptr;
            for (const auto &premise : rule.premises)
            {
                const size_t arity = GetPointArgsCount(premise);
                if (arity != premise.second.size())
                    continue;
                const set<string> variables(premise.second.begin(), premise.second.end());
                if (variables.size() < 3 || variables.size() * 2 < rule.min_required_points)
                    continue;
                const auto found = known_by_shape.find({premise.first, arity});
                if (found != known_by_shape.end() && found->second.size() <= 8 &&
                    (!facts || found->second.size() < facts->size()))
                {
                    selected = &premise;
                    facts = &found->second;
                }
            }
            if (facts)
                for (const auto *fact : *facts)
                    add_anchor(*selected, *fact);
            if (anchors.empty())
                continue;
            ++fact_rule_count;
        }
        else if (!anchor_facts.empty())
        {
            const bool have_static_concl =
                rule.static_prepared &&
                rule.conclusion_all_in_premises.size() == rule.conclusions.size();
            unordered_set<string> premise_points_storage;
            const unordered_set<string> *premise_points = nullptr;
            for (size_t hi = 0; hi < rule.conclusions.size(); ++hi)
            {
                if (have_static_concl && !rule.conclusion_all_in_premises[hi])
                    continue;
                const auto &head = rule.conclusions[hi];
                for (const auto &goal : anchor_facts)
                {
                    if (head.first != goal.first || head.second.size() != goal.second.size() ||
                        GetPointArgsCount(head) != head.second.size())
                        continue;
                    if (!have_static_concl)
                    {
                        if (!premise_points)
                        {
                            for (const auto &premise : rule.premises)
                                for (size_t i = 0; i < GetPointArgsCount(premise); ++i)
                                    premise_points_storage.insert(premise.second[i]);
                            premise_points = &premise_points_storage;
                        }
                        if (!all_of(head.second.begin(), head.second.end(), [&](const string &point) {
                                return premise_points->contains(point);
                            }))
                            continue;
                    }
                    add_anchor(head, goal);
                }
            }
            if (anchors.empty())
                continue;
        }
        chrono::steady_clock::time_point started{};
        size_t before = 0;
        if (_profile_custom_match)
        {
            started = chrono::steady_clock::now();
            before = _emitted_count;
        }
        if (rule.fast_ready && _static_plans && _bitset_plan && _early_guards &&
            !_validate_plan && anchors.empty() && point_count <= 256 && _use_cache)
            match_rule_fast(rule);
        else
            match_rule(rule, anchors);
        if (_profile_custom_match)
        {
            double seconds = chrono::duration<double>(chrono::steady_clock::now()-started).count();
            if (seconds > 0.005)
                cerr << "custom_profile " << rule.rule << " " << seconds << " " << (_emitted_count-before) << endl;
        }
    }

    if (_profile_custom_match)
    {
        cerr << "custom_stage index " << chrono::duration<double>(matching_start-index_start).count()
             << " matching " << chrono::duration<double>(chrono::steady_clock::now()-matching_start).count()
             << " theorems " << (_emitted_count - emitted_before_call)
             << " planning " << _planning_seconds << " backtrack " << _backtrack_seconds
             << " emitting " << _emitting_seconds
             << " prefix_hits " << _prefix_hits
             << " numeric_hits " << (_numeric_hits - numeric_hits_before)
             << " numeric_misses " << (_numeric_misses - numeric_misses_before) << endl;
        for (const auto &[name, rows] : _index)
        {
            set<vector<int>> unique;
            for (size_t i = 0; i < rows.size(); ++i)
            {
                const auto row = rows[i];
                vector<int> points;
                for (size_t column = 0; column < rows.arity; ++column)
                    points.push_back(row[column]);
                unique.insert(std::move(points));
            }
            cerr << "custom_index " << name << " rows " << rows.size() << " unique " << unique.size() << endl;
        }
    }

    // 调试用：打印每条 custom 规则实际匹配出的定理条数
    // （config "debug_custom_match"，默认关闭）。para 退化筛子的效果可直接由条数差异看出。
    if (_debug_custom_match)
    {
        if (_solver)
        {
            cout << "[CustomTheoremMatcher] points=" << _problem->num_points()
                 << " keys_rules=" << rules.size() << " theorems=" << _emitted_count
                 << " custom_para_no_collinear="
                 << (_para_no_collinear ? 1 : 0)
                 << " allow_duplicate_points="
                 << (_allow_duplicates ? 1 : 0) << endl;
            for (const auto &kv : _debug_by_rule)
                cout << "    " << kv.first << " x" << kv.second << endl;
        }
        else
        {
            map<string, int> by_rule;
            for (const auto &t : _theorems)
                by_rule[t.rule()]++;
            cout << "[CustomTheoremMatcher] points=" << _problem->num_points()
                 << " keys_rules=" << rules.size() << " theorems=" << _theorems.size()
                 << " custom_para_no_collinear="
                 << (_para_no_collinear ? 1 : 0)
                 << " allow_duplicate_points="
                 << (_allow_duplicates ? 1 : 0) << endl;
            for (const auto &kv : by_rule)
                cout << "    " << kv.first << " x" << kv.second << endl;
        }
    }
}

