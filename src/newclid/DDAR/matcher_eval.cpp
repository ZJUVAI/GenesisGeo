#include "matcher_internal.hpp"

using namespace std;
using namespace ddar_matcher_internal;

bool CustomTheoremMatcher::verify_stmt(const Stmt &stmt, const Mapping &mapping, bool as_guard) const
{
    const size_t count = GetPointArgsCount(stmt);
    array<int, 8> small;
    vector<int> wide;
    if (count > small.size())
        wide.resize(count);
    span<int> points(count <= small.size() ? small.data() : wide.data(), count);
    for (size_t i = 0; i < count; ++i)
    {
        points[i] = FindBinding(mapping, stmt.second[i]);
        if (points[i] < 0)
            return false;
    }
    return verify_bound_stmt(stmt, points, as_guard);
}

bool CustomTheoremMatcher::verify_bound_stmt(const Stmt &stmt, span<const int> points, bool as_guard) const
{
    static const string diff = "__guard_diff";
    static const string angle_defined = "__guard_angle_defined";
    static const string neqangle = "__guard_neqangle";
    static const string ncyclic = "__guard_ncyclic";
    const string *predicate = &stmt.first;
    if (as_guard)
    {
        if (stmt.first.starts_with("__guard_"))
            return false;
        if (stmt.first == "diff") predicate = &diff;
        if (stmt.first == "angle_defined") predicate = &angle_defined;
        if (stmt.first == "neqangle") predicate = &neqangle;
        if (stmt.first == "ncyclic") predicate = &ncyclic;
    }
    const string &name = *predicate;
    const size_t n_point_args = points.size();
    const bool cache = n_point_args <= 8 && n_point_args == stmt.second.size() &&
                       _problem->num_points() <= 256 && _memo_enabled;
    NumericMemo *memo = nullptr;
    uint64_t key = 0;
    if (cache)
    {
        const size_t point_count = _problem->num_points();
        memo = &_numeric_memo[name][n_point_args];
        if (!memo->initialized)
        {
            memo->initialized = true;
            constexpr size_t relation_limit = 65536;
            constexpr size_t total_limit = 1024 * 1024;
            size_t slots = 1;
            for (size_t i = 0; i < n_point_args && slots <= relation_limit; ++i)
                slots *= point_count;
            if (_dense_memo_enabled && slots != 0 &&
                slots <= relation_limit && slots <= total_limit - _dense_memo_bytes)
            {
                memo->dense.resize(slots);
                _dense_memo_bytes += slots;
            }
        }
        if (!memo->dense.empty())
        {
            for (int point : points)
                key = key * point_count + size_t(point);
            const auto cached = memo->dense[key];
            if (cached)
            {
                ++_numeric_hits;
                return cached == 2;
            }
        }
        else
        {
            for (int point : points)
                key = (key << 8) | uint64_t(point);
            if (auto found = memo->sparse.find(key); found != memo->sparse.end())
            {
                ++_numeric_hits;
                return found->second;
            }
        }
        ++_numeric_misses;
    }
    const auto evaluate = [&]() -> bool
    {
        if (n_point_args == stmt.second.size())
        {
            bool handled = false;
            const bool direct = evaluate_bound_direct(name, points, handled);
            if (handled)
                return direct;
        }
        vector<string> real_args;
        real_args.reserve(stmt.second.size());
        for (int index : points)
            real_args.push_back(_problem->point(index).name());
        for (size_t i = n_point_args; i < stmt.second.size(); ++i)
            real_args.push_back(stmt.second[i]);
        if (name == "__guard_angle_defined" || name == "__guard_neqangle")
        {
            try
            {
                auto angle = _problem->create_statement("eqangle", real_args);
                return angle && angle->check_nondegen() &&
                       (name == "__guard_angle_defined" || !angle->check_equations());
            }
            catch (...) { return false; }
        }

        try
        {
            auto s = _problem->create_statement(name, real_args);
            // 退化筛子只针对 para：其它 4 元谓词里出现重复变量是正常的
            // （例如 cong A B B C），不能一起拦掉。
            return s && s->check_numerically() &&
                   (name != "para" || para_instance_ok(points));
        }
        catch (...)
        {
            return false;
        }
    };
    const bool valid = evaluate();
    // Hitting the memory limit only causes recomputation, never pruning.
    if (memo && !memo->dense.empty())
        memo->dense[key] = valid ? 2 : 1;
    else if (memo && _numeric_memo_size < 500000)
    {
        memo->sparse.emplace(key, valid);
        ++_numeric_memo_size;
    }
    return valid;
}

bool CustomTheoremMatcher::evaluate_bound_direct(const string &name, span<const int> points, bool &handled) const
{
    handled = false;
    auto pt = [&](size_t i) -> const Point & { return _problem->point(points[i]); };
    const size_t arity = points.size();
    try
    {
        if (arity == 2)
        {
            if (name == "__guard_diff")
            {
                handled = true;
                const auto &a = pt(0);
                const auto &b = pt(1);
                return std::isfinite(std::hypot(a.x() - b.x(), a.y() - b.y())) && !a.is_close(b);
            }
            if (name == "eqpoint")
            {
                handled = true;
                return EqPoint(pt(0), pt(1)).check_numerically();
            }
        }
        else if (arity == 3)
        {
            if (name == "coll") { handled = true; return Coll(pt(0), pt(1), pt(2)).check_numerically(); }
            if (name == "ncoll") { handled = true; return NColl(pt(0), pt(1), pt(2)).check_numerically(); }
            if (name == "midp") { handled = true; return Midp(pt(0), pt(1), pt(2)).check_numerically(); }
        }
        else if (arity == 4)
        {
            if (name == "cong") { handled = true; return Cong(Dist(pt(0), pt(1)), Dist(pt(2), pt(3))).check_numerically(); }
            if (name == "para")
            {
                handled = true;
                return Para(Slope(pt(0), pt(1)), Slope(pt(2), pt(3))).check_numerically() && para_instance_ok(points);
            }
            if (name == "perp") { handled = true; return Perp(Slope(pt(0), pt(1)), Slope(pt(2), pt(3))).check_numerically(); }
            if (name == "npara") { handled = true; return NPara(Slope(pt(0), pt(1)), Slope(pt(2), pt(3))).check_numerically(); }
            if (name == "nperp") { handled = true; return NPerp(Slope(pt(0), pt(1)), Slope(pt(2), pt(3))).check_numerically(); }
            if (name == "cyclic") { handled = true; return Cyclic(pt(0), pt(1), pt(2), pt(3)).check_numerically(); }
            if (name == "__guard_ncyclic") { handled = true; return eval_ncyclic_guard(pt(0), pt(1), pt(2), pt(3)); }
            if (name == "circle") { handled = true; return CircumCenter(pt(0), Triangle(pt(1), pt(2), pt(3))).check_numerically(); }
        }
        else if (arity == 6)
        {
            if (name == "sameclock") { handled = true; return SameClock(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5))).check_numerically(); }
            if (name == "sameside") { handled = true; return SameSide(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5)).check_numerically(); }
            if (name == "nsameside") { handled = true; return NSameSide(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5)).check_numerically(); }
            if (name == "simtri") { handled = true; return SimilarTriangles(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5)), true).check_numerically(); }
            if (name == "simtrir") { handled = true; return SimilarTriangles(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5)), false).check_numerically(); }
            if (name == "contri") { handled = true; return CongruentTriangles(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5)), true).check_numerically(); }
            if (name == "contrir") { handled = true; return CongruentTriangles(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5)), false).check_numerically(); }
            if (name == "eqangle") { handled = true; return EqAngle(Angle(pt(0), pt(1), pt(2)), Angle(pt(3), pt(4), pt(5))).check_numerically(); }
        }
        else if (arity == 8)
        {
            if (name == "eqangle") { handled = true; return EqAngle(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5), pt(6), pt(7)).check_numerically(); }
            if (name == "__guard_angle_defined") { handled = true; return EqAngle(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5), pt(6), pt(7)).check_nondegen(); }
            if (name == "__guard_neqangle")
            {
                handled = true;
                EqAngle angle(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5), pt(6), pt(7));
                return angle.check_nondegen() && !angle.check_equations();
            }
            if (name == "eqratio") { handled = true; return EqRatio(Dist(pt(0), pt(1)), Dist(pt(2), pt(3)), Dist(pt(4), pt(5)), Dist(pt(6), pt(7))).check_numerically(); }
        }
    }
    catch (...)
    {
        return false;
    }
    return false;
}

const CustomTheoremMatcher::ProjectionIndex *CustomTheoremMatcher::get_fast_projection(int pred_bit, unsigned mask) const
{
    if (pred_bit < 0 || pred_bit >= 11 || mask == 0 || mask >= 64)
        return nullptr;
    if (_fast_proj_built[pred_bit][mask])
        return _fast_projections[pred_bit][mask].skipped ? nullptr : &_fast_projections[pred_bit][mask];
    _fast_proj_built[pred_bit][mask] = 1;
    ProjectionIndex &proj = _fast_projections[pred_bit][mask];
    const PredicateRows *rows_ptr = _indexed_rows[static_cast<size_t>(pred_bit)];
    if (!rows_ptr || rows_ptr->empty() || rows_ptr->arity > 6)
    {
        proj.skipped = true;
        return nullptr;
    }
    const auto &rows = *rows_ptr;
    const size_t n_rows = rows.size();
    constexpr size_t projection_max_rows = 262144;
    constexpr size_t projection_byte_limit = 32 * 1024 * 1024;
    const size_t est_bytes = n_rows * (sizeof(uint32_t) + sizeof(uint64_t));
    if (n_rows == 0 || n_rows > projection_max_rows ||
        n_rows > UINT32_MAX ||
        est_bytes > projection_byte_limit - _projection_bytes)
    {
        proj.skipped = true;
        return nullptr;
    }
    vector<pair<uint64_t, uint32_t>> entries;
    entries.reserve(n_rows);
    const size_t arity = rows.arity;
    for (size_t row = 0; row < n_rows; ++row)
    {
        const auto r = rows[row];
        uint64_t row_key = 0;
        for (size_t column = 0; column < arity; ++column)
            if (mask & (1u << column))
                row_key = (row_key << 8) | uint64_t(r[column]);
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
    return &proj;
}

namespace
{

inline bool coll_eq_fast(const Point &a, const Point &b, const Point &c)
{
    double ax = a.x(), ay = a.y();
    double bx = b.x(), by = b.y();
    double cx = c.x(), cy = c.y();
    if (ax > bx)
    {
        std::swap(ax, bx);
        std::swap(ay, by);
    }
    if (ax > cx)
    {
        std::swap(ax, cx);
        std::swap(ay, cy);
    }
    if (bx > cx)
    {
        std::swap(bx, cx);
        std::swap(by, cy);
    }
    return Numerical::close_enough((ax - bx) * (cy - by), (cx - bx) * (ay - by));
}

inline double slope_angle_fast(const Point &a, const Point &b)
{
    const Point *la = &a;
    const Point *lb = &b;
    if (*lb < *la)
        std::swap(la, lb);
    double ang = std::atan2(lb->y() - la->y(), lb->x() - la->x());
    if (ang < 0.0)
        ang += M_PI;
    if (Numerical::close_enough(ang, M_PI))
        return 0.0;
    return ang;
}

inline void ordered_delta(const Point &a, const Point &b, double &dx, double &dy)
{
    const Point *la = &a;
    const Point *lb = &b;
    if (*lb < *la)
        std::swap(la, lb);
    dx = lb->x() - la->x();
    dy = lb->y() - la->y();
}

inline bool eqangle_nondegen_fast(const Point &p0, const Point &p1, const Point &p2, const Point &p3,
                                  const Point &p4, const Point &p5, const Point &p6, const Point &p7)
{
    if (p0.is_close(p1) || p2.is_close(p3) || p4.is_close(p5) || p6.is_close(p7))
        return false;
    double dx1, dy1, dx2, dy2, dx3, dy3, dx4, dy4;
    ordered_delta(p0, p1, dx1, dy1);
    ordered_delta(p2, p3, dx2, dy2);
    ordered_delta(p4, p5, dx3, dy3);
    ordered_delta(p6, p7, dx4, dy4);
    return !(Numerical::close_enough(dx1 * dy2, dy1 * dx2) &&
             Numerical::close_enough(dx1 * dy3, dy1 * dx3) &&
             Numerical::close_enough(dx1 * dy4, dy1 * dx4));
}

inline bool eqangle_eq_fast(const Point &p0, const Point &p1, const Point &p2, const Point &p3,
                            const Point &p4, const Point &p5, const Point &p6, const Point &p7)
{
    double dx1, dy1, dx2, dy2, dx3, dy3, dx4, dy4;
    ordered_delta(p0, p1, dx1, dy1);
    ordered_delta(p2, p3, dx2, dy2);
    ordered_delta(p4, p5, dx3, dy3);
    ordered_delta(p6, p7, dx4, dy4);
    const double left_cross = dx1 * dy2 - dy1 * dx2;
    const double right_cross = dx3 * dy4 - dy3 * dx4;
    const double left_dot = dx1 * dx2 + dy1 * dy2;
    const double right_dot = dx3 * dx4 + dy3 * dy4;
    return Numerical::close_enough(left_cross * right_dot, right_cross * left_dot);
}

} // namespace

bool CustomTheoremMatcher::evaluate_bound_direct_fast(FastPred pred, span<const int> pts) const
{
    auto pt = [&](size_t i) -> const Point & { return _problem->point(pts[i]); };
    try
    {
        switch (pred)
        {
        case FastPred::MIDP:
            return pts.size() == 3 && Midp(pt(0), pt(1), pt(2)).check_numerically();
        case FastPred::COLL:
        {
            if (pts.size() != 3)
                return false;
            const Point &a = pt(0), &b = pt(1), &c = pt(2);
            return !a.is_close(b) && !a.is_close(c) && !b.is_close(c) && coll_eq_fast(a, b, c);
        }
        case FastPred::CONG:
        {
            if (pts.size() != 4)
                return false;
            if (!_dist_mat.empty())
            {
                const size_t n = _problem->num_points();
                const size_t i0 = static_cast<size_t>(pts[0]) * n + static_cast<size_t>(pts[1]);
                const size_t i1 = static_cast<size_t>(pts[2]) * n + static_cast<size_t>(pts[3]);
                if (!_diff_table[i0] || !_diff_table[i1]) return false;
                return Numerical::close_enough(_dist_mat[i0], _dist_mat[i1]);
            }
            const Point &a = pt(0), &b = pt(1), &c = pt(2), &d = pt(3);
            if (a.is_close(b) || c.is_close(d))
                return false;
            const double dx1 = a.x() - b.x(), dy1 = a.y() - b.y();
            const double dx2 = c.x() - d.x(), dy2 = c.y() - d.y();
            return Numerical::close_enough(std::sqrt(dx1 * dx1 + dy1 * dy1),
                                           std::sqrt(dx2 * dx2 + dy2 * dy2));
        }
        case FastPred::PARA:
        {
            if (pts.size() != 4)
                return false;
            if (!_slope_mat.empty())
            {
                const size_t n = _problem->num_points();
                const size_t i0 = static_cast<size_t>(pts[0]) * n + static_cast<size_t>(pts[1]);
                const size_t i1 = static_cast<size_t>(pts[2]) * n + static_cast<size_t>(pts[3]);
                return _diff_table[i0] && _diff_table[i1] &&
                       Numerical::close_enough(_slope_mat[i0], _slope_mat[i1]) &&
                       para_instance_ok(pts);
            }
            const Point &a = pt(0), &b = pt(1), &c = pt(2), &d = pt(3);
            return !a.is_close(b) && !c.is_close(d) &&
                   Numerical::close_enough(slope_angle_fast(a, b), slope_angle_fast(c, d)) &&
                   para_instance_ok(pts);
        }
        case FastPred::PERP:
        {
            if (pts.size() != 4)
                return false;
            const Point &a = pt(0), &b = pt(1), &c = pt(2), &d = pt(3);
            double dx1, dy1, dx2, dy2;
            ordered_delta(a, b, dx1, dy1);
            ordered_delta(c, d, dx2, dy2);
            return !a.is_close(b) && !c.is_close(d) &&
                   Numerical::close_enough(dx1 * dx2, -(dy1 * dy2));
        }
        case FastPred::CYCLIC:
            return pts.size() == 4 && Cyclic(pt(0), pt(1), pt(2), pt(3)).check_numerically();
        case FastPred::CIRCLE:
            return pts.size() == 4 && CircumCenter(pt(0), Triangle(pt(1), pt(2), pt(3))).check_numerically();
        case FastPred::SIMTRI:
        case FastPred::SIMTRIR:
        case FastPred::CONTRI:
        case FastPred::CONTRIR:
        {
            if (pts.size() != 6)
                return false;
            const bool same_ori = (pred == FastPred::SIMTRI || pred == FastPred::CONTRI);
            const bool is_cong = (pred == FastPred::CONTRI || pred == FastPred::CONTRIR);
            if (!_dist_mat.empty())
            {
                const size_t n = _problem->num_points();
                const size_t iab = static_cast<size_t>(pts[0]) * n + static_cast<size_t>(pts[1]);
                const size_t ibc = static_cast<size_t>(pts[1]) * n + static_cast<size_t>(pts[2]);
                const size_t iac = static_cast<size_t>(pts[0]) * n + static_cast<size_t>(pts[2]);
                const size_t ide = static_cast<size_t>(pts[3]) * n + static_cast<size_t>(pts[4]);
                const size_t ief = static_cast<size_t>(pts[4]) * n + static_cast<size_t>(pts[5]);
                const size_t idf = static_cast<size_t>(pts[3]) * n + static_cast<size_t>(pts[5]);
                if (!_diff_table[iab] || !_diff_table[ibc] || !_diff_table[iac] ||
                    !_diff_table[ide] || !_diff_table[ief] || !_diff_table[idf])
                    return false;
                const double dab = _dist_mat[iab], dbc = _dist_mat[ibc], dac = _dist_mat[iac];
                const double dde = _dist_mat[ide], def_ = _dist_mat[ief], ddf = _dist_mat[idf];
                if (is_cong)
                {
                    if (!Numerical::close_enough(dab, dde) ||
                        !Numerical::close_enough(dbc, def_) ||
                        !Numerical::close_enough(dac, ddf))
                        return false;
                }
                else
                {
                    if (!Numerical::close_enough(dab * ddf, dac * dde) ||
                        !Numerical::close_enough(dbc * ddf, dac * def_))
                        return false;
                }
                const Point &a = pt(0), &b = pt(1), &c = pt(2);
                const Point &d = pt(3), &e = pt(4), &f = pt(5);
                if (coll_eq_fast(a, b, c) || coll_eq_fast(d, e, f))
                    return false;
                const double area1 = (c.y() - a.y()) * (b.x() - a.x()) - (c.x() - a.x()) * (b.y() - a.y());
                const double area2 = (f.y() - d.y()) * (e.x() - d.x()) - (f.x() - d.x()) * (e.y() - d.y());
                return same_ori ? ((area1 > 0.0) == (area2 > 0.0)) : ((area1 > 0.0) != (area2 > 0.0));
            }
            if (is_cong)
                return CongruentTriangles(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5)), same_ori).check_numerically();
            return SimilarTriangles(Triangle(pt(0), pt(1), pt(2)), Triangle(pt(3), pt(4), pt(5)), same_ori).check_numerically();
        }
        case FastPred::EQANGLE:
            if (pts.size() == 8)
            {
                const Point &p0 = pt(0), &p1 = pt(1), &p2 = pt(2), &p3 = pt(3);
                const Point &p4 = pt(4), &p5 = pt(5), &p6 = pt(6), &p7 = pt(7);
                if (p0.is_close(p1) || p2.is_close(p3) || p4.is_close(p5) || p6.is_close(p7))
                    return false;
                const double dx1 = p1.x() - p0.x(), dy1 = p1.y() - p0.y();
                const double dx2 = p3.x() - p2.x(), dy2 = p3.y() - p2.y();
                const double dx3 = p5.x() - p4.x(), dy3 = p5.y() - p4.y();
                const double dx4 = p7.x() - p6.x(), dy4 = p7.y() - p6.y();
                const double left_cross = dx1 * dy2 - dy1 * dx2;
                const double right_cross = dx3 * dy4 - dy3 * dx4;
                const double left_dot = dx1 * dx2 + dy1 * dy2;
                const double right_dot = dx3 * dx4 + dy3 * dy4;
                if (!Numerical::close_enough(left_cross * right_dot, right_cross * left_dot))
                    return false;
                if (Numerical::close_enough(dx1 * dy2, dy1 * dx2) &&
                    Numerical::close_enough(dx1 * dy3, dy1 * dx3) &&
                    Numerical::close_enough(dx1 * dy4, dy1 * dx4))
                    return false;
                return true;
            }
            if (pts.size() == 6)
                return EqAngle(Angle(pt(0), pt(1), pt(2)), Angle(pt(3), pt(4), pt(5))).check_numerically();
            return false;
        case FastPred::EQRATIO:
            if (pts.size() == 8)
            {
                if (!_dist_mat.empty())
                {
                    const size_t n = _problem->num_points();
                    const size_t i0 = static_cast<size_t>(pts[0]) * n + static_cast<size_t>(pts[1]);
                    const size_t i1 = static_cast<size_t>(pts[2]) * n + static_cast<size_t>(pts[3]);
                    const size_t i2 = static_cast<size_t>(pts[4]) * n + static_cast<size_t>(pts[5]);
                    const size_t i3 = static_cast<size_t>(pts[6]) * n + static_cast<size_t>(pts[7]);
                    if (!_diff_table[i0] || !_diff_table[i1] || !_diff_table[i2] || !_diff_table[i3])
                        return false;
                    return Numerical::close_enough(_dist_mat[i0] * _dist_mat[i3],
                                                   _dist_mat[i1] * _dist_mat[i2]);
                }
                const Point &p0 = pt(0), &p1 = pt(1), &p2 = pt(2), &p3 = pt(3);
                const Point &p4 = pt(4), &p5 = pt(5), &p6 = pt(6), &p7 = pt(7);
                if (p0.is_close(p1) || p2.is_close(p3) || p4.is_close(p5) || p6.is_close(p7))
                    return false;
                const double d1 = std::hypot(p0.x() - p1.x(), p0.y() - p1.y());
                const double d2 = std::hypot(p2.x() - p3.x(), p2.y() - p3.y());
                const double d3 = std::hypot(p4.x() - p5.x(), p4.y() - p5.y());
                const double d4 = std::hypot(p6.x() - p7.x(), p6.y() - p7.y());
                if (!std::isfinite(d1) || !std::isfinite(d2) || !std::isfinite(d3) || !std::isfinite(d4))
                    return false;
                return Numerical::close_enough(d1 * d4, d2 * d3);
            }
            return false;
        case FastPred::EQPOINT:
            return pts.size() == 2 && EqPoint(pt(0), pt(1)).check_numerically();
        case FastPred::NCOLL:
        {
            if (pts.size() != 3)
                return false;
            const Point &a = pt(0), &b = pt(1), &c = pt(2);
            return !a.is_close(b) && !b.is_close(c) && !c.is_close(a) && !coll_eq_fast(a, b, c);
        }
        case FastPred::NPARA:
        {
            if (pts.size() != 4)
                return false;
            if (!_slope_mat.empty())
            {
                const size_t n = _problem->num_points();
                const size_t i0 = static_cast<size_t>(pts[0]) * n + static_cast<size_t>(pts[1]);
                const size_t i1 = static_cast<size_t>(pts[2]) * n + static_cast<size_t>(pts[3]);
                return _diff_table[i0] && _diff_table[i1] &&
                       !Numerical::close_enough(_slope_mat[i0], _slope_mat[i1]);
            }
            const Point &a = pt(0), &b = pt(1), &c = pt(2), &d = pt(3);
            return !a.is_close(b) && !c.is_close(d) &&
                   !Numerical::close_enough(slope_angle_fast(a, b), slope_angle_fast(c, d));
        }
        case FastPred::NPERP:
        {
            if (pts.size() != 4)
                return false;
            const Point &a = pt(0), &b = pt(1), &c = pt(2), &d = pt(3);
            double dx1, dy1, dx2, dy2;
            ordered_delta(a, b, dx1, dy1);
            ordered_delta(c, d, dx2, dy2);
            return !a.is_close(b) && !c.is_close(d) &&
                   !Numerical::close_enough(dx1 * dx2, -(dy1 * dy2));
        }
        case FastPred::SAMECLOCK:
        {
            if (pts.size() != 6)
                return false;
            const Point &a = pt(0), &b = pt(1), &c = pt(2);
            const Point &d = pt(3), &e = pt(4), &f = pt(5);
            const bool tri1_ok = a.is_close(b) || a.is_close(c) || b.is_close(c) || !coll_eq_fast(a, b, c);
            const bool tri2_ok = d.is_close(e) || d.is_close(f) || e.is_close(f) || !coll_eq_fast(d, e, f);
            if (!tri1_ok || !tri2_ok)
                return false;
            const double area1 = (c.y() - a.y()) * (b.x() - a.x()) - (c.x() - a.x()) * (b.y() - a.y());
            const double area2 = (f.y() - d.y()) * (e.x() - d.x()) - (f.x() - d.x()) * (e.y() - d.y());
            return (area1 > 0.0) == (area2 > 0.0);
        }
        case FastPred::SAMESIDE:
            return pts.size() == 6 && SameSide(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5)).check_numerically();
        case FastPred::NSAMESIDE:
            return pts.size() == 6 && NSameSide(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5)).check_numerically();
        case FastPred::GUARD_DIFF:
        {
            if (pts.size() != 2)
                return false;
            const auto &a = pt(0);
            const auto &b = pt(1);
            return std::isfinite(std::hypot(a.x() - b.x(), a.y() - b.y())) && !a.is_close(b);
        }
        case FastPred::GUARD_ANGLE_DEFINED:
            if (pts.size() == 8)
                return eqangle_nondegen_fast(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5), pt(6), pt(7));
            if (pts.size() == 6)
                return EqAngle(Angle(pt(0), pt(1), pt(2)), Angle(pt(3), pt(4), pt(5))).check_nondegen();
            break;
        case FastPred::GUARD_NEQANGLE:
            if (pts.size() == 8)
                return eqangle_nondegen_fast(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5), pt(6), pt(7)) &&
                       !eqangle_eq_fast(pt(0), pt(1), pt(2), pt(3), pt(4), pt(5), pt(6), pt(7));
            if (pts.size() == 6)
            {
                EqAngle angle(Angle(pt(0), pt(1), pt(2)), Angle(pt(3), pt(4), pt(5)));
                return angle.check_nondegen() && !angle.check_equations();
            }
            break;
        case FastPred::GUARD_NCYCLIC:
            return pts.size() == 4 && eval_ncyclic_guard(pt(0), pt(1), pt(2), pt(3));
        default:
            break;
        }
        vector<string> real_args;
        real_args.reserve(pts.size());
        for (int index : pts)
            real_args.push_back(_problem->point(index).name());
        const string &pname = FastPredName(pred);
        if (pred == FastPred::GUARD_ANGLE_DEFINED || pred == FastPred::GUARD_NEQANGLE)
        {
            auto angle = _problem->create_statement("eqangle", real_args);
            return angle && angle->check_nondegen() &&
                   (pred == FastPred::GUARD_ANGLE_DEFINED || !angle->check_equations());
        }
        auto s = _problem->create_statement(pname, real_args);
        return s && s->check_numerically();
    }
    catch (...)
    {
        return false;
    }
}

bool CustomTheoremMatcher::verify_bound_fast(FastPred pred, span<const int> pts, NumericMemo *memo) const
{
    const size_t n_pts = _problem->num_points();
    if (pred == FastPred::GUARD_DIFF && pts.size() == 2 && !_diff_table.empty())
    {
        if (_profile_custom_match)
            ++_numeric_hits;
        return _diff_table[static_cast<size_t>(pts[0]) * n_pts + static_cast<size_t>(pts[1])] != 0;
    }
    // Direct L1-resident arithmetic for fast predicates avoids dense/sparse memo
    // allocation, zeroing, and hash-table overhead across short-lived aux branches.
    switch (pred)
    {
    case FastPred::CONG:
    case FastPred::PARA:
    case FastPred::NPARA:
    case FastPred::PERP:
    case FastPred::NPERP:
    case FastPred::COLL:
    case FastPred::NCOLL:
    case FastPred::SAMECLOCK:
    case FastPred::SIMTRI:
    case FastPred::SIMTRIR:
    case FastPred::CONTRI:
    case FastPred::CONTRIR:
    case FastPred::EQANGLE:
    case FastPred::EQRATIO:
        if (_profile_custom_match)
            ++_numeric_misses;
        return evaluate_bound_direct_fast(pred, pts);
    default:
        break;
    }
    const size_t arity = pts.size();
    const bool use_memo = _memo_enabled && memo != nullptr && arity <= 8 && n_pts <= 256;
    uint64_t key = 0;
    if (use_memo)
    {
        if (!memo->initialized)
        {
            memo->initialized = true;
            constexpr size_t relation_limit = 65536;
            constexpr size_t total_limit = 1024 * 1024;
            size_t slots = 1;
            for (size_t i = 0; i < arity && slots <= relation_limit; ++i)
                slots *= n_pts;
            if (_dense_memo_enabled && slots != 0 &&
                slots <= relation_limit && slots <= total_limit - _dense_memo_bytes)
            {
                memo->dense.resize(slots);
                _dense_memo_bytes += slots;
            }
        }
        if (!memo->dense.empty())
        {
            for (size_t i = 0; i < arity; ++i)
                key = key * n_pts + static_cast<size_t>(pts[i]);
            const auto cached = memo->dense[key];
            if (cached)
            {
                if (_profile_custom_match)
                    ++_numeric_hits;
                return cached == 2;
            }
            if (_profile_custom_match)
                ++_numeric_misses;
            const bool valid = evaluate_bound_direct_fast(pred, pts);
            memo->dense[key] = valid ? 2 : 1;
            return valid;
        }
        if (arity <= 6)
        {
            if (pred == FastPred::PERP || pred == FastPred::NPERP ||
                pred == FastPred::SAMECLOCK || pred == FastPred::CONG ||
                pred == FastPred::PARA || pred == FastPred::NPARA ||
                pred == FastPred::COLL || pred == FastPred::NCOLL)
            {
                if (_profile_custom_match)
                    ++_numeric_misses;
                return evaluate_bound_direct_fast(pred, pts);
            }
            for (size_t i = 0; i < arity; ++i)
                key = (key << 8) | uint64_t(pts[i]);
            if (auto found = memo->sparse.find(key); found != memo->sparse.end())
            {
                if (_profile_custom_match)
                    ++_numeric_hits;
                return found->second;
            }
            if (_profile_custom_match)
                ++_numeric_misses;
            const bool valid = evaluate_bound_direct_fast(pred, pts);
            if (_numeric_memo_size < 500000)
            {
                memo->sparse.emplace(key, valid);
                ++_numeric_memo_size;
            }
            return valid;
        }
        if (arity == 8)
        {
            // Direct arithmetic for 8-point predicates (eqangle/eqratio/angle_defined/neqangle)
            // avoids millions of std::unordered_map heap lookups per problem.
            if (_profile_custom_match)
                ++_numeric_misses;
            return evaluate_bound_direct_fast(pred, pts);
        }
    }
    if (_profile_custom_match)
        ++_numeric_misses;
    return evaluate_bound_direct_fast(pred, pts);
}

bool CustomTheoremMatcher::para_instance_ok(span<const int> pts) const
{
    if (!_para_no_collinear)
        return true;
    if (pts.size() != 4)
        return true;

    // 情形 1：四点中存在重合点 —— 两条"直线"共享端点，此时平行成立 ⟺ 三点共线
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = i + 1; j < 4; ++j)
            if (pts[i] == pts[j])
            {
                if (_debug_custom_match)
                    cout << "[para-screen] 共享端点 " << _problem->point(pts[0]).name()
                         << _problem->point(pts[1]).name() << _problem->point(pts[2]).name()
                         << _problem->point(pts[3]).name() << endl;
                return false;
            }

    // 情形 2：四点互异但共线。调用方已先做过数值平行判定，故只需查一个三点组：
    // CD ∥ AB 且 A,B,C 共线 ⟹ C 在直线 AB 上，过 C 作 AB 的平行线即 AB 自身 ⟹ D 也在其上。
    try
    {
        const Point &pa = _problem->point(pts[0]);
        const Point &pb = _problem->point(pts[1]);
        const Point &pc = _problem->point(pts[2]);
        // 用 check_equations 而非 check_numerically：Coll::check_nondegen 对重合点返回 false，
        // 这里只关心"是否共线"这一几何事实，重合点情形已在上面单独拦掉。
        if (coll_eq_fast(pa, pb, pc))
        {
            if (_debug_custom_match)
                cout << "[para-screen] 四点共线 " << pa.name() << pb.name() << pc.name()
                     << _problem->point(pts[3]).name() << endl;
            return false;
        }
        return true;
    }
    catch (...)
    {
        return false;
    }
}

bool CustomTheoremMatcher::stmt_instance_ok(const Stmt &stmt, const Mapping &mapping) const
{
    if (stmt.first != "para")
        return true;

    vector<int> pts;
    size_t n_point_args = GetPointArgsCount(stmt);
    if (stmt.second.size() < n_point_args)
        return true;

    for (size_t i = 0; i < n_point_args; ++i)
    {
        const int point = mapping.find(stmt.second[i]);
        if (point < 0)
            return true;
        pts.push_back(point);
    }
    return para_instance_ok(pts);
}

bool eval_ncyclic_guard(const Point &a, const Point &b, const Point &c, const Point &d)
{
    std::array<Point, 4> p{a, b, c, d};
    for (const auto &pt : p)
    {
        if (!std::isfinite(pt.x()) || !std::isfinite(pt.y()))
            return false;
    }
    double scale = 0.0;
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t j = i + 1; j < 4; ++j)
        {
            const double dist = std::hypot(p[i].x() - p[j].x(), p[i].y() - p[j].y());
            if (!std::isfinite(dist) || p[i].is_close(p[j]))
                return false;
            scale = std::max(scale, dist);
        }
    }
    if (!(scale > 0.0))
        return false;

    std::sort(p.begin(), p.end());
    const int coll_triples =
        static_cast<int>(Coll(p[0], p[1], p[2]).check_equations()) +
        static_cast<int>(Coll(p[0], p[1], p[3]).check_equations()) +
        static_cast<int>(Coll(p[0], p[2], p[3]).check_equations()) +
        static_cast<int>(Coll(p[1], p[2], p[3]).check_equations());
    if (coll_triples >= 2)
        return false;

    const double cx = 0.25 * (p[0].x() + p[1].x() + p[2].x() + p[3].x());
    const double cy = 0.25 * (p[0].y() + p[1].y() + p[2].y() + p[3].y());
    std::array<double, 4> dx{};
    std::array<double, 4> dy{};
    for (size_t k = 0; k < 4; ++k)
    {
        dx[k] = (p[k].x() - cx) / scale;
        dy[k] = (p[k].y() - cy) / scale;
    }
    const double ux = dx[1] - dx[0], uy = dy[1] - dy[0];
    const double vx = dx[2] - dx[0], vy = dy[2] - dy[0];
    const double wx = dx[3] - dx[0], wy = dy[3] - dy[0];
    const double det =
        (ux * ux + uy * uy) * (vx * wy - vy * wx) -
        (vx * vx + vy * vy) * (ux * wy - uy * wx) +
        (wx * wx + wy * wy) * (ux * vy - uy * vx);
    if (!std::isfinite(det) || std::abs(det) <= 1e-9)
        return false;

    if (coll_triples == 0)
        return !Cyclic(p[0], p[1], p[2], p[3]).check_equations();
    return true;
}
