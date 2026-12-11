#include "matcher_internal.hpp"
#include "profiler.hpp"

using namespace std;

Matcher::Matcher(Problem *prob, const std::map<std::string, bool> &config, BaseMatcherCache *save_cache)
    : _problem(prob), _config(config)
{
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_simtri_ms);
        match_similar_triangles(save_cache);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_between_ms);
        match_between(save_cache);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_eqangle_ms);
        match_equal_angles(save_cache);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_circles_ms);
        match_circles(-1);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_ortho_ms);
        match_orthocenters(-1);
    }
}

Matcher::Matcher(Problem *prob, const std::map<std::string, bool> &config, const BaseMatcherCache &base_cache)
    : _problem(prob), _config(config)
{
    const int new_pt = static_cast<int>(base_cache.base_num_pts);
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_simtri_ms);
        match_similar_triangles_incremental(base_cache);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_between_ms);
        match_between_incremental(base_cache);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_eqangle_ms);
        match_equal_angles_incremental(base_cache);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_circles_ms);
        match_circles(new_pt);
    }
    {
        ScopedDDARTimer _t(g_ddar_profile.matcher_ortho_ms);
        match_orthocenters(new_pt);
    }
}

namespace
{
struct MatchPredicate
{
    const Statement &raw;
    unique_ptr<Statement> canonical{};
    optional<bool> valid{};

    bool check()
    {
        if (!valid)
            valid = raw.check_numerically();
        return *valid;
    }

    const Statement &canonical_predicate()
    {
        if (!canonical)
            canonical = raw.normalize();
        return *canonical;
    }
};
}

void Matcher::on_similar_triangles(const SimilarTriangles &simtri)
{
    const auto ratio_abbc = simtri.eqratio_abbc();
    const auto ratio_abac = simtri.eqratio_abac();
    const auto ratio_bcac = simtri.eqratio_bcac();
    const auto angle_abc = simtri.eqangle_abc();
    const auto angle_bca = simtri.eqangle_bca();
    const auto angle_cab = simtri.eqangle_cab();
    const auto clock = simtri.to_sameclock();
    MatchPredicate relation{simtri}, orientation{clock};
    MatchPredicate abbc{ratio_abbc}, abac{ratio_abac}, bcac{ratio_bcac};
    MatchPredicate abc{angle_abc}, bca{angle_bca}, cab{angle_cab};
    const auto emit = [&](const char *name, const char *rule,
                          initializer_list<MatchPredicate *> hypotheses,
                          initializer_list<MatchPredicate *> conclusions)
    {
        if (!get_config(rule, false))
            return;
        for (auto *predicate : hypotheses)
            if (!predicate->check())
                return;
        for (auto *predicate : conclusions)
            if (!predicate->check())
                return;

        Theorem theorem(name, rule);
        for (auto *predicate : hypotheses)
            theorem.add_hypothesis(predicate->canonical_predicate().clone());
        for (auto *predicate : conclusions)
            theorem.add_conclusion(predicate->canonical_predicate().clone());
        _theorems.push_back(move(theorem));
    };

    const bool sameclock = simtri.sameclock();
    const char *sas_rule = sameclock ? "r62" : "r63";
    if (get_config(sas_rule, false))
    {
        constexpr const char *sas_name = "SAS Similarity of triangles";
        emit(sas_name, sas_rule, {&abbc, &abc, &orientation}, {&relation});
        const auto &l = simtri.left();
        const auto &r = simtri.right();
        const auto emit_rotated = [&](const SimilarTriangles &rotated, MatchPredicate &angle)
        {
            const auto ratio = rotated.eqratio_abbc();
            const auto direction = rotated.to_sameclock();
            MatchPredicate rotated_ratio{ratio}, rotated_direction{direction}, rotated_relation{rotated};
            emit(sas_name, sas_rule, {&rotated_ratio, &angle, &rotated_direction}, {&rotated_relation});
        };
        emit_rotated({Triangle(l.c(), l.a(), l.b()), Triangle(r.c(), r.a(), r.b()), sameclock}, cab);
        emit_rotated({Triangle(l.b(), l.c(), l.a()), Triangle(r.b(), r.c(), r.a()), sameclock}, bca);
    }

    emit("Properties of similar triangles", sameclock ? "r52" : "r53",
         {&orientation, &relation}, {&abbc, &abac, &bcac, &abc, &bca});
    emit("AA Similarity of triangles", sameclock ? "r34" : "r35", {&abc, &bca, &orientation}, {&relation});
    emit("SSS Similarity of triangles", sameclock ? "r60" : "r61", {&abbc, &abac, &orientation}, {&relation});

    const CongruentTriangles congruent(simtri.left(), simtri.right(), sameclock);
    if (!congruent.check_nondegen())
        return;
    const auto length_ab = congruent.cong_ab();
    const auto length_bc = congruent.cong_bc();
    const auto length_ac = congruent.cong_ac();
    if (!length_ab.check_equations() || !length_bc.check_equations() || !length_ac.check_equations())
        return;

    MatchPredicate ab{length_ab}, bc{length_bc}, ac{length_ac};
    ab.valid = length_ab.check_nondegen();
    bc.valid = length_bc.check_nondegen();
    ac.valid = length_ac.check_nondegen();
    MatchPredicate congruence{congruent};
    congruence.valid = true;

    const char *congruent_sas = sameclock ? "r112" : "r113";
    if (get_config(congruent_sas, false))
    {
        constexpr const char *sas_name = "SAS Congruence of triangles";
        emit(sas_name, congruent_sas, {&ab, &bc, &abc, &orientation}, {&congruence});
        const auto &l = congruent.left();
        const auto &r = congruent.right();
        const Cong length_ca(Dist(l.c(), l.a()), Dist(r.c(), r.a()));
        MatchPredicate ca{length_ca};
        const auto emit_rotated = [&](const CongruentTriangles &rotated, MatchPredicate &first,
                                      MatchPredicate &second, MatchPredicate &angle)
        {
            const auto direction = rotated.to_sameclock();
            MatchPredicate rotated_direction{direction}, rotated_relation{rotated};
            emit(sas_name, congruent_sas, {&first, &second, &angle, &rotated_direction}, {&rotated_relation});
        };
        emit_rotated({Triangle(l.c(), l.a(), l.b()), Triangle(r.c(), r.a(), r.b()), sameclock},
                     ca, ab, cab);
        emit_rotated({Triangle(l.b(), l.c(), l.a()), Triangle(r.b(), r.c(), r.a()), sameclock},
                     bc, ca, bca);
    }
    emit("SSS Congruence of triangles", sameclock ? "r110" : "r111",
         {&ab, &ac, &bc, &orientation}, {&congruence});
    emit("Properties of congruent triangles", sameclock ? "r103" : "r104",
         {&congruence}, {&ab, &ac, &bc, &abc, &bca, &cab});
}

void Matcher::match_similar_triangles(BaseMatcherCache *save_cache)
{
    using item_type = tuple<double, double, array<size_t, 3>>;
    vector<item_type> triangles;
    const auto &points = _problem->points();
    const size_t num_pts = points.size();
    triangles.reserve(num_pts * (num_pts - 1) * (num_pts - 2) / 6);

    vector<double> distances(num_pts * num_pts);
    for (size_t a = 0; a < num_pts; ++a)
    {
        for (size_t b = 0; b < num_pts; ++b)
        {
            distances[a * num_pts + b] = Dist(points[a], points[b]).to_double();
        }
    }
    for (size_t a = 0; a < num_pts; ++a)
    {
        const auto &pt_a = points[a];
        for (size_t b = 0; b < num_pts; ++b)
        {
            const auto &pt_b = points[b];
            if (pt_a.is_close(pt_b))
            {
                continue;
            }
            const double ab = distances[a * num_pts + b];
            for (size_t c = 0; c < num_pts; ++c)
            {
                const auto &pt_c = points[c];
                if (pt_a.is_close(pt_c) || Coll(pt_a, pt_b, pt_c).check_equations())
                {
                    continue;
                }
                const double ac = distances[a * num_pts + c];
                const double bc = distances[b * num_pts + c];
                if (ab > (1 + REL_TOL) * bc || bc > (1 + REL_TOL) * ac)
                {
                    continue;
                }
                triangles.emplace_back(ab / ac,
                                 ab / bc,
                                 array<size_t, 3>{a, b, c});
            }
        }
    }

    if (save_cache != nullptr)
    {
        save_cache->base_num_pts = num_pts;
        save_cache->base_distances = distances;
    }

    if (triangles.empty())
    {
        return;
    }

    sort(triangles.begin(), triangles.end(),
         [](const item_type &a, const item_type &b)
         {
             double ratio1_a = get<0>(a);
             double ratio1_b = get<0>(b);
             if (fabs(ratio1_a - ratio1_b) >= 1e-8)
             {
                 return ratio1_a < ratio1_b;
             }
             else
             {
                 return get<1>(a) < get<1>(b);
             }
         });

    if (save_cache != nullptr)
    {
        save_cache->base_triangles = triangles;
    }

    const auto triangle_at = [&points](const item_type &item)
    {
        const auto &idx = get<2>(item);
        return Triangle(points[idx[0]], points[idx[1]], points[idx[2]]);
    };

    const auto match_bucket = [&](size_t begin, size_t end)
    {
        for (size_t left = begin; left + 1 < end; ++left)
        {
            const auto left_triangle = triangle_at(triangles[left]);
            const double area_left = left_triangle.area();
            for (size_t right = left + 1; right < end; ++right)
            {
                const auto right_triangle = triangle_at(triangles[right]);
                const bool sameclock = (area_left > 0) == (right_triangle.area() > 0);
                on_similar_triangles({left_triangle, right_triangle, sameclock});
            }
        }
    };

    size_t begin = 0;
    for (size_t i = 1; i < triangles.size(); ++i)
    {
        const auto &previous = triangles[i - 1];
        const auto &current = triangles[i];
        if (!Numerical::close_enough(get<0>(previous), get<0>(current)) ||
            !Numerical::close_enough(get<1>(previous), get<1>(current)))
        {
            match_bucket(begin, i);
            begin = i;
        }
    }
    match_bucket(begin, triangles.size());
}

void Matcher::match_similar_triangles_incremental(const BaseMatcherCache &base_cache)
{
    using item_type = tuple<double, double, array<size_t, 3>>;
    const auto &points = _problem->points();
    const size_t num_pts = points.size();
    const size_t B = base_cache.base_num_pts;
    if (num_pts != B + 1)
    {
        match_similar_triangles(nullptr);
        return;
    }

    vector<double> new_dist(num_pts, 0.0);
    for (size_t i = 0; i < B; ++i)
    {
        new_dist[i] = Dist(points[i], points[B]).to_double();
    }
    const auto get_dist = [&](size_t i, size_t j) -> double
    {
        if (i == B)
            return new_dist[j];
        if (j == B)
            return new_dist[i];
        return base_cache.base_distances[i * B + j];
    };

    vector<item_type> new_triangles;
    new_triangles.reserve(B * B);

    const auto try_add = [&](size_t a, size_t b, size_t c)
    {
        const auto &pt_a = points[a];
        const auto &pt_b = points[b];
        const auto &pt_c = points[c];
        if (pt_a.is_close(pt_b) || pt_a.is_close(pt_c) || Coll(pt_a, pt_b, pt_c).check_equations())
        {
            return;
        }
        const double ab = get_dist(a, b);
        const double ac = get_dist(a, c);
        const double bc = get_dist(b, c);
        if (ab > (1 + REL_TOL) * bc || bc > (1 + REL_TOL) * ac)
        {
            return;
        }
        new_triangles.emplace_back(ab / ac, ab / bc, array<size_t, 3>{a, b, c});
    };

    // Only triples containing the new point B (O(B^2) instead of O(B^3))
    for (size_t i = 0; i < B; ++i)
    {
        for (size_t j = 0; j < B; ++j)
        {
            if (i == j)
                continue;
            try_add(B, i, j);
            try_add(i, B, j);
            try_add(i, j, B);
        }
    }

    if (new_triangles.empty())
    {
        return;
    }

    sort(new_triangles.begin(), new_triangles.end(),
         [](const item_type &a, const item_type &b)
         {
             double ratio1_a = get<0>(a);
             double ratio1_b = get<0>(b);
             if (fabs(ratio1_a - ratio1_b) >= 1e-8)
             {
                 return ratio1_a < ratio1_b;
             }
             return get<1>(a) < get<1>(b);
         });

    const auto triangle_at = [&points](const item_type &item)
    {
        const auto &idx = get<2>(item);
        return Triangle(points[idx[0]], points[idx[1]], points[idx[2]]);
    };

    // 1. Match (new, new) pairs
    const auto match_bucket = [&](size_t begin, size_t end)
    {
        for (size_t left = begin; left + 1 < end; ++left)
        {
            const auto left_triangle = triangle_at(new_triangles[left]);
            const double area_left = left_triangle.area();
            for (size_t right = left + 1; right < end; ++right)
            {
                const auto right_triangle = triangle_at(new_triangles[right]);
                const bool sameclock = (area_left > 0) == (right_triangle.area() > 0);
                on_similar_triangles({left_triangle, right_triangle, sameclock});
            }
        }
    };
    size_t begin = 0;
    for (size_t i = 1; i < new_triangles.size(); ++i)
    {
        if (!Numerical::close_enough(get<0>(new_triangles[i - 1]), get<0>(new_triangles[i])) ||
            !Numerical::close_enough(get<1>(new_triangles[i - 1]), get<1>(new_triangles[i])))
        {
            match_bucket(begin, i);
            begin = i;
        }
    }
    match_bucket(begin, new_triangles.size());

    // 2. Two-pointer merge scan (new, base)
    const auto &base_triangles = base_cache.base_triangles;
    size_t lo = 0;
    for (const auto &nt : new_triangles)
    {
        const double nr0 = get<0>(nt);
        const double nr1 = get<1>(nt);
        while (lo < base_triangles.size() &&
               get<0>(base_triangles[lo]) < nr0 &&
               !Numerical::close_enough(get<0>(base_triangles[lo]), nr0))
        {
            ++lo;
        }
        bool built_new = false;
        Triangle new_tri(points[0], points[0], points[0]);
        double area_new = 0.0;
        for (size_t k = lo; k < base_triangles.size(); ++k)
        {
            const double br0 = get<0>(base_triangles[k]);
            if (br0 > nr0 && !Numerical::close_enough(br0, nr0))
            {
                break;
            }
            if (!Numerical::close_enough(get<1>(base_triangles[k]), nr1))
            {
                continue;
            }
            if (!built_new)
            {
                new_tri = triangle_at(nt);
                area_new = new_tri.area();
                built_new = true;
            }
            const auto base_tri = triangle_at(base_triangles[k]);
            const bool sameclock = (area_new > 0) == (base_tri.area() > 0);
            on_similar_triangles({base_tri, new_tri, sameclock});
        }
    }
}

vector<tuple<double, Coll>> Matcher::all_betweens()
{
    vector<tuple<double, Coll>> res;
    const size_t num_pts = _problem->num_points();
    res.reserve(num_pts * (num_pts - 1) / 2);
    for (const auto &right : _problem->points())
    {
        for (const auto &left : _problem->points())
        {
            for (const auto &middle : _problem->points())
            {
                if (left.is_close(middle) || middle.is_close(right))
                {
                    continue;
                }
                Coll const pred(left, middle, right);
                if (!pred.is_between())
                {
                    continue;
                }
                double const dist_left = Dist(left, middle).to_double();
                double const dist_right = Dist(middle, right).to_double();
                if (dist_left <= (1 + REL_TOL) * dist_right)
                {
                    res.emplace_back(dist_left / (dist_left + dist_right), pred);
                }
            }
        }
    }
    return res;
}

vector<pair<Point, Point>> Matcher::all_eqpoints()
{
    const auto &pts = _problem->points();
    vector<pair<Point, Point>> res;
    for (size_t i = 0; i < pts.size(); i++)
    {
        for (size_t j = i + 1; j < pts.size(); j++)
        {
            if (pts[i].is_close(pts[j]))
            {
                res.push_back(make_pair(pts[i], pts[j]));
            }
        }
    }
    return res;
}

void Matcher::on_pappus(const Pappus &pappus)
{
    for (const auto &rotated : pappus.permutations())
    {
        insert_theorem(Theorem::pappus(rotated));
    }
}

void Matcher::on_between(const Coll &coll)
{
    for (const auto &rotated : coll.cyclic_rotations())
    {
        insert_theorem(Theorem::coll_of_para(rotated));
        insert_theorem(Theorem::para_of_coll(rotated));
    }
}

void Matcher::on_midpoint(const Midp &midp)
{
    insert_theorem(Theorem::coll_cong_of_midpoint(midp));
    insert_theorem(Theorem::midpoint_of_coll_cong(midp));
    insert_theorem(Theorem::midpoint_ratio_dist(midp));
}

void Matcher::on_eqratio(const Coll &left, const Coll &right)
{
    auto l = left.cyclic_rotations();
    auto r = right.cyclic_rotations();
    insert_theorem(Theorem::eqratio_of_coll(l[0], r[0]));
    insert_theorem(Theorem::eqratio_of_coll(l[1], r[1]));
    insert_theorem(Theorem::eqratio_of_coll(l[2], r[2]));
    insert_theorem(Theorem::ratio_segment_to_whole(left, right));

    if (left.a() == right.a())
    {
        insert_theorem(Theorem::thales_para_of_eqratio_with_common_point(left, right));
        insert_theorem(Theorem::thales_para_of_eqratio_with_common_point(Coll(left.a(), left.c(), left.b()), Coll(right.a(), right.c(), right.b())));
        insert_theorem(Theorem::thales_eqratio_of_para_with_common_point(left, right));
        insert_theorem(Theorem::thales_eqratio_of_para_with_common_point(Coll(left.a(), left.c(), left.b()), Coll(right.a(), right.c(), right.b())));
    }
    else if (left.b() == right.b())
    {
        insert_theorem(Theorem::thales_para_of_eqratio_with_common_point(Coll(left.b(), left.a(), left.c()), Coll(right.b(), right.a(), right.c())));
        insert_theorem(Theorem::thales_para_of_eqratio_with_common_point(Coll(left.b(), left.c(), left.a()), Coll(right.b(), right.c(), right.a())));
        insert_theorem(Theorem::thales_eqratio_of_para_with_common_point(Coll(left.b(), left.a(), left.c()), Coll(right.b(), right.a(), right.c())));
        insert_theorem(Theorem::thales_eqratio_of_para_with_common_point(Coll(left.b(), left.c(), left.a()), Coll(right.b(), right.c(), right.a())));
    }
    else if (left.c() == right.c())
    {
        insert_theorem(Theorem::thales_para_of_eqratio_with_common_point(Coll(left.c(), left.a(), left.b()), Coll(right.c(), right.a(), right.b())));
        insert_theorem(Theorem::thales_para_of_eqratio_with_common_point(Coll(left.c(), left.b(), left.a()), Coll(right.c(), right.b(), right.a())));
        insert_theorem(Theorem::thales_eqratio_of_para_with_common_point(Coll(left.c(), left.a(), left.b()), Coll(right.c(), right.a(), right.b())));
        insert_theorem(Theorem::thales_eqratio_of_para_with_common_point(Coll(left.c(), left.b(), left.a()), Coll(right.c(), right.b(), right.a())));
    }

    Thales const thales(left, right);
    if (!thales.check_numerically())
    {
        return;
    }
    for (const auto &rotated : thales.permutations())
    {
        insert_theorem(Theorem::thales_para_of_eqratio(rotated));
    }
    insert_theorem(Theorem::thales_eqratio_of_para(thales));
}

void Matcher::match_between(BaseMatcherCache *save_cache)
{
    using item_type = tuple<double, Coll>;
    vector<item_type> betweens = all_betweens();

    vector<pair<Point, Point>> eqpoints = all_eqpoints();
    if (save_cache != nullptr)
    {
        save_cache->has_base_eqpoints = !eqpoints.empty();
    }

    for (const auto &eq_pair : eqpoints)
    {
        const Point &p1 = eq_pair.first;
        const Point &p2 = eq_pair.second;
        vector<Coll> colls;
        for (const auto &item : betweens)
        {
            const Coll &coll = get<1>(item);
            if (coll.a() == p1 || coll.b() == p1 || coll.c() == p1)
            {
                colls.push_back(coll);
            }
        }
        set<Point> used_points;
        vector<tuple<double, Point, Point>> candidates;
        for (const auto &coll : colls)
        {
            Point a = p1 == coll.a() ? coll.b() : coll.a();
            Point b = p1 == coll.c() ? coll.b() : coll.c();
            used_points.insert(a);
            used_points.insert(b);
            candidates.emplace_back(coll.angle(), a, b);
        }
        for (const Point &pt : _problem->points())
        {
            if (pt == p1 || p1.is_close(pt))
            {
                continue;
            }
            candidates.emplace_back(Slope(p1, pt).angle(), p1, pt);
            insert_theorem(Theorem::cong_of_eqpoints(EqPoint(p1, p2), pt));
        }

        std::sort(candidates.begin(), candidates.end());

        for (size_t i = 0; i < candidates.size(); ++i)
        {
            const Point &a = std::get<1>(candidates[i]);
            const Point &b = std::get<2>(candidates[i]);
            insert_theorem(Theorem::eqpoints_of_same_ratio_on_line(p1, p2, a, b));
            for (size_t j = i + 1; j < candidates.size(); ++j)
            {
                const Point &c = std::get<1>(candidates[j]);
                const Point &d = std::get<2>(candidates[j]);
                if (Coll(a, b, d).check_numerically())
                {
                    continue;
                }
                insert_theorem(Theorem::eqpoints_of_same_intersections(p1, p2, a, b, c, d));
            }
        }
    }

    if (betweens.empty())
    {
        return;
    }

    // for (size_t i = 0; i < betweens.size(); i++)
    // {
    //     for (size_t j = i + 1; j < betweens.size(); j++)
    //     {
    //         for (size_t k = j + 1; k < betweens.size(); k++)
    //         {
    //             Coll left1 = get<1>(betweens[i]);
    //             Coll middle1 = get<1>(betweens[j]);
    //             Coll right1 = get<1>(betweens[k]);
    //             Coll left2 = left1.reverse();
    //             Coll middle2 = middle1.reverse();
    //             Coll right2 = right1.reverse();
    //             Pappus p1(left1, middle1, right1);
    //             Pappus p2(left1, middle1, right2);
    //             Pappus p3(left1, middle2, right1);
    //             Pappus p4(left1, middle2, right2);
    //             Pappus p5(left2, middle1, right1);
    //             Pappus p6(left2, middle1, right2);
    //             Pappus p7(left2, middle2, right1);
    //             Pappus p8(left2, middle2, right2);
    //             if (p1.check_numerically())
    //             {
    //                 on_pappus(p1);
    //             }
    //             if (p2.check_numerically())
    //             {
    //                 on_pappus(p2);
    //             }
    //             if (p3.check_numerically())
    //             {
    //                 on_pappus(p3);
    //             }
    //             if (p4.check_numerically())
    //             {
    //                 on_pappus(p4);
    //             }
    //             if (p5.check_numerically())
    //             {
    //                 on_pappus(p5);
    //             }
    //             if (p6.check_numerically())
    //             {
    //                 on_pappus(p6);
    //             }
    //             if (p7.check_numerically())
    //             {
    //                 on_pappus(p7);
    //             }
    //             if (p8.check_numerically())
    //             {
    //                 on_pappus(p8);
    //             }
    //         }
    //     }
    // }

    sort(betweens.begin(), betweens.end(),
         [](const item_type &a, const item_type &b)
         {
             return get<0>(a) < get<0>(b);
         });

    if (save_cache != nullptr)
    {
        save_cache->base_betweens = betweens;
    }

    for (size_t i = 0; i < betweens.size(); i++)
    {
        const auto &curr = betweens[i];
        on_between(get<1>(curr));
        if (Numerical::close_enough(get<0>(curr), 0.5))
        {
            auto base = get<1>(curr);
            on_midpoint(Midp(base.b(), base.a(), base.c()));
        }
    }

    vector<item_type> bucket;
    bucket.push_back(betweens[0]);

    for (size_t i = 1; i < betweens.size(); i++)
    {
        const auto &prev = bucket.back();
        const auto &curr = betweens[i];
        if (Numerical::close_enough(get<0>(prev), get<0>(curr)))
        {
            bucket.push_back(curr);
        }
        else
        {
            if (bucket.size() > 1)
            {
                for (size_t left = 0; left < bucket.size(); left++)
                {
                    for (size_t right = left + 1; right < bucket.size(); right++)
                    {
                        on_eqratio(get<1>(bucket[left]), get<1>(bucket[right]));
                    }
                }
            }
            bucket.clear();
            bucket.push_back(curr);
        }
    }

    if (bucket.size() > 1)
    {
        for (size_t left = 0; left < bucket.size(); left++)
        {
            for (size_t right = left + 1; right < bucket.size(); right++)
            {
                on_eqratio(get<1>(bucket[left]), get<1>(bucket[right]));
            }
        }
    }
}

void Matcher::match_between_incremental(const BaseMatcherCache &base_cache)
{
    const auto &points = _problem->points();
    const size_t num_pts = points.size();
    const size_t B = base_cache.base_num_pts;
    if (num_pts != B + 1 || base_cache.has_base_eqpoints)
    {
        match_between(nullptr);
        return;
    }
    const Point &pt_new = points[B];
    for (size_t i = 0; i < B; ++i)
    {
        if (points[i].is_close(pt_new))
        {
            match_between(nullptr);
            return;
        }
    }

    using item_type = tuple<double, Coll>;
    vector<item_type> new_betweens;
    new_betweens.reserve(B * B);

    const auto try_add = [&](const Point &left, const Point &middle, const Point &right)
    {
        if (left.is_close(middle) || middle.is_close(right))
            return;
        Coll const pred(left, middle, right);
        if (!pred.is_between())
            return;
        double const dist_left = Dist(left, middle).to_double();
        double const dist_right = Dist(middle, right).to_double();
        if (dist_left <= (1 + REL_TOL) * dist_right)
        {
            new_betweens.emplace_back(dist_left / (dist_left + dist_right), pred);
        }
    };

    for (size_t i = 0; i < B; ++i)
    {
        for (size_t j = 0; j < B; ++j)
        {
            if (i == j)
                continue;
            try_add(pt_new, points[i], points[j]);
            try_add(points[i], pt_new, points[j]);
            try_add(points[i], points[j], pt_new);
        }
    }

    if (new_betweens.empty())
        return;

    sort(new_betweens.begin(), new_betweens.end(),
         [](const item_type &a, const item_type &b)
         { return get<0>(a) < get<0>(b); });

    for (const auto &curr : new_betweens)
    {
        on_between(get<1>(curr));
        if (Numerical::close_enough(get<0>(curr), 0.5))
        {
            auto base = get<1>(curr);
            on_midpoint(Midp(base.b(), base.a(), base.c()));
        }
    }

    // Match (new, new) buckets
    size_t begin = 0;
    for (size_t i = 1; i < new_betweens.size(); ++i)
    {
        if (!Numerical::close_enough(get<0>(new_betweens[i - 1]), get<0>(new_betweens[i])))
        {
            for (size_t l = begin; l < i; ++l)
                for (size_t r = l + 1; r < i; ++r)
                    on_eqratio(get<1>(new_betweens[l]), get<1>(new_betweens[r]));
            begin = i;
        }
    }
    for (size_t l = begin; l < new_betweens.size(); ++l)
        for (size_t r = l + 1; r < new_betweens.size(); ++r)
            on_eqratio(get<1>(new_betweens[l]), get<1>(new_betweens[r]));

    // Two-pointer merge scan (new, base)
    const auto &base_betweens = base_cache.base_betweens;
    size_t lo = 0;
    for (const auto &nb : new_betweens)
    {
        const double nv = get<0>(nb);
        while (lo < base_betweens.size() &&
               get<0>(base_betweens[lo]) < nv &&
               !Numerical::close_enough(get<0>(base_betweens[lo]), nv))
        {
            ++lo;
        }
        for (size_t k = lo; k < base_betweens.size(); ++k)
        {
            const double bv = get<0>(base_betweens[k]);
            if (bv > nv && !Numerical::close_enough(bv, nv))
                break;
            on_eqratio(get<1>(base_betweens[k]), get<1>(nb));
        }
    }
}

vector<tuple<double, Angle>> Matcher::all_angles()
{
    vector<tuple<double, Angle>> res;
    const size_t num_pts = _problem->num_points();
    res.reserve(num_pts * (num_pts - 1) * (num_pts - 2));
    for (const auto &left : _problem->points())
    {
        for (const auto &vertex : _problem->points())
        {
            for (const auto &right : _problem->points())
            {
                Angle const ang(left, vertex, right);
                if (ang.check_nondegen())
                {
                    res.emplace_back(ang.angle(), ang);
                }
            }
        }
    }
    return res;
}

void Matcher::on_cyclic(const Cyclic &cyclic)
{
    const auto permutations = cyclic.permutation();
    std::optional<Theorem> properties;
    for (size_t i = 0; i < permutations.size(); ++i)
    {
        insert_theorem(Theorem::cyclic_of_equal_angles(permutations[i]));
        if (i == 0)
        {
            auto candidate = Theorem::cyclic_properties(cyclic);
            if (candidate.check_numerically() && get_config(candidate.rule(), false))
            {
                properties.emplace(std::move(candidate).normalize());
            }
        }
        // Keep applications in their original order, including repeated instances.
        if (properties)
        {
            if (i + 1 == permutations.size())
            {
                _theorems.push_back(std::move(*properties));
            }
            else
            {
                _theorems.push_back(properties->clone());
            }
        }
    }
}

void Matcher::on_bisector(const Point &pt, const Angle &ang)
{
    insert_theorem(Theorem::triangle_bisector_of_eqratio(pt, ang));
    insert_theorem(Theorem::triangle_bisector_of_equal_angles(pt, ang));
    insert_theorem(Theorem::incenter(pt, ang));
}

void Matcher::on_eqangle(const Angle &left, const Angle &right)
{
    // _stmts.push_back(make_unique<EqAngle>(left, right));
    // ∠ABD = ∠ACD
    if (left.left() == right.left() && left.right() == right.right() && left.left() < left.right())
    {
        on_cyclic({left.vertex(), right.vertex(), left.left(), left.right()});
    }

    // ∠ABC = ∠CBD, A ≠ D
    if (left.vertex() == right.vertex())
    {
        if (left.right() == right.left() && left.left() < right.right())
        {
            on_bisector(left.right(), {left.left(), left.vertex(), right.right()});
        }
        else if (left.left() == right.right() && right.left() < left.right())
        {
            on_bisector(left.left(), {right.left(), left.vertex(), left.right()});
        }
    }
}

void Matcher::match_equal_angles(BaseMatcherCache *save_cache)
{
    using item_type = tuple<double, Angle>;
    vector<item_type> angles = all_angles();

    if (angles.empty())
    {
        return;
    }

    sort(angles.begin(), angles.end(),
         [](const item_type &a, const item_type &b)
         {
             return get<0>(a) < get<0>(b);
         });

    // --- 新增：打印排序后的所有角度 ---
    // cout << "排序后的角度: ";
    // for (const auto& item : angles) {
    //     cout << get<1>(item) << ": " << get<0>(item) << endl;
    // }
    // cout << endl;
    // ----------------------------

    if (save_cache != nullptr)
    {
        save_cache->base_angles = angles;
    }

    size_t hi = 0;
    for (size_t i = 0; i < angles.size(); i++)
    {
        if (hi < i + 1)
        {
            hi = i + 1;
        }
        while (hi < angles.size() &&
               Numerical::close_enough(get<0>(angles[i]), get<0>(angles[hi])))
        {
            hi++;
        }
        for (size_t j = i + 1; j < hi; j++)
        {
            on_eqangle(get<1>(angles[i]), get<1>(angles[j]));
        }
    }
}

void Matcher::match_equal_angles_incremental(const BaseMatcherCache &base_cache)
{
    const auto &points = _problem->points();
    const size_t num_pts = points.size();
    const size_t B = base_cache.base_num_pts;
    if (num_pts != B + 1)
    {
        match_equal_angles(nullptr);
        return;
    }
    const Point &pt_new = points[B];
    using item_type = tuple<double, Angle>;
    vector<item_type> new_angles;
    new_angles.reserve(3 * B * B);

    const auto try_add = [&](const Point &l, const Point &v, const Point &r)
    {
        Angle const ang(l, v, r);
        if (ang.check_nondegen())
            new_angles.emplace_back(ang.angle(), ang);
    };
    for (size_t i = 0; i < B; ++i)
    {
        for (size_t j = 0; j < B; ++j)
        {
            try_add(pt_new, points[i], points[j]);
            try_add(points[i], pt_new, points[j]);
            try_add(points[i], points[j], pt_new);
        }
    }
    if (new_angles.empty())
        return;

    sort(new_angles.begin(), new_angles.end(),
         [](const item_type &a, const item_type &b)
         { return get<0>(a) < get<0>(b); });

    // 1. (new, new)
    size_t hi = 0;
    for (size_t i = 0; i < new_angles.size(); ++i)
    {
        if (hi < i + 1)
            hi = i + 1;
        while (hi < new_angles.size() &&
               Numerical::close_enough(get<0>(new_angles[i]), get<0>(new_angles[hi])))
            ++hi;
        for (size_t j = i + 1; j < hi; ++j)
            on_eqangle(get<1>(new_angles[i]), get<1>(new_angles[j]));
    }

    // 2. (new, base)
    const auto &base_angles = base_cache.base_angles;
    size_t lo = 0;
    for (const auto &na : new_angles)
    {
        const double nv = get<0>(na);
        while (lo < base_angles.size() &&
               get<0>(base_angles[lo]) < nv &&
               !Numerical::close_enough(get<0>(base_angles[lo]), nv))
        {
            ++lo;
        }
        for (size_t k = lo; k < base_angles.size(); ++k)
        {
            const double bv = get<0>(base_angles[k]);
            if (bv > nv && !Numerical::close_enough(bv, nv))
                break;
            on_eqangle(get<1>(base_angles[k]), get<1>(na));
            on_eqangle(get<1>(na), get<1>(base_angles[k]));
        }
    }
}

void Matcher::on_circumcenter(const CircumCenter &circumcenter)
{
    insert_theorem(Theorem::cong_of_circumcenter(circumcenter));
    insert_theorem(Theorem::circumcenter_of_cong(circumcenter));
}

void Matcher::on_quadrangle_circumcenter(const Point &center, const Cyclic &cyc)
{
    insert_theorem(Theorem::cong_of_circumcenter_of_cyclic({center, Triangle(cyc.a(), cyc.b(), cyc.c())}, cyc.d()));
    insert_theorem(Theorem::cong_of_circumcenter_of_cyclic({center, Triangle(cyc.b(), cyc.c(), cyc.d())}, cyc.a()));
    insert_theorem(Theorem::cong_of_circumcenter_of_cyclic({center, Triangle(cyc.c(), cyc.d(), cyc.a())}, cyc.b()));
    insert_theorem(Theorem::cong_of_circumcenter_of_cyclic({center, Triangle(cyc.d(), cyc.a(), cyc.b())}, cyc.c()));
    insert_theorem(Theorem::center_of_cyclic_of_cong_of_cong(cyc, center));
    insert_theorem(Theorem::center_of_cyclic_of_cong_of_cong(Cyclic(cyc.a(), cyc.c(), cyc.b(), cyc.d()), center));
    insert_theorem(Theorem::center_of_cyclic_of_cong_of_cong(Cyclic(cyc.a(), cyc.d(), cyc.b(), cyc.c()), center));
}

void Matcher::on_circle(const Point &center, const vector<pair<double, Point>> &points)
{
    size_t const size = points.size();
    for (size_t pt_a = 0; pt_a < size; pt_a++)
    {
        for (size_t pt_b = pt_a + 1; pt_b < size; pt_b++)
        {
            if (Coll(points[pt_a].second, points[pt_b].second, center).check_numerically())
            {
                for (size_t pt_c = 0; pt_c < size; pt_c++)
                {
                    if (pt_c != pt_a && pt_c != pt_b)
                    {
                        insert_theorem(Theorem::hypotenuse_is_diameter(Midp(center, points[pt_a].second, points[pt_b].second), points[pt_c].second));
                    }
                }
            }
            else if (!points[pt_a].second.is_close(points[pt_b].second))
            {
                // 等腰三角形底角相等
                insert_theorem(Theorem::cong_of_eqangle(center, points[pt_a].second, points[pt_b].second));
                insert_theorem(Theorem::eqangle_of_cong(center, points[pt_a].second, points[pt_b].second));
            }

            for (size_t pt_c = pt_b + 1; pt_c < size; pt_c++)
            {
                on_circumcenter(CircumCenter(center, Triangle(points[pt_a].second, points[pt_b].second, points[pt_c].second)));
                for (size_t pt_d = pt_c + 1; pt_d < size; pt_d++)
                {
                    on_quadrangle_circumcenter(center, {points[pt_a].second, points[pt_b].second, points[pt_c].second, points[pt_d].second});
                }
            }
            if (points[pt_a].second.is_close(points[pt_b].second))
            {
                continue;
            }
            for (auto const &pt : _problem->points())
            {
                auto sec = Secant(center, points[pt_a].second, points[pt_b].second, pt);
                if (sec.check_numerically())
                {
                    insert_theorem(Theorem::definition_of_secant(sec));
                }
            }
        }
    }
}

void Matcher::match_circles(int min_new_point)
{
    using item_type = pair<double, Point>;
    const auto &all_pts = _problem->points();
    const size_t num_pts = all_pts.size();
    const bool incremental = (min_new_point >= 0 && static_cast<size_t>(min_new_point) < num_pts);
    const Point *new_pt_ptr = incremental ? &all_pts[static_cast<size_t>(min_new_point)] : nullptr;

    for (size_t c_idx = 0; c_idx < num_pts; ++c_idx)
    {
        const Point &center = all_pts[c_idx];
        const bool center_is_new = incremental && (static_cast<int>(c_idx) >= min_new_point);
        vector<item_type> pts;
        pts.reserve(num_pts - 1);
        for (const Point &pt : all_pts)
        {
            if (!center.is_close(pt))
            {
                pts.emplace_back(Dist(center, pt).to_double(), pt);
            }
        }
        if (pts.empty())
            continue;

        sort(pts.begin(), pts.end(), [](const item_type &a, const item_type &b)
             { return a.first < b.first; });

        auto flush_bucket = [&](const vector<item_type> &bucket)
        {
            if (bucket.size() <= 1)
                return;
            if (incremental && !center_is_new)
            {
                bool has_new = false;
                for (const auto &item : bucket)
                {
                    if (item.second == *new_pt_ptr)
                    {
                        has_new = true;
                        break;
                    }
                }
                if (!has_new)
                    return;
            }
            on_circle(center, bucket);
        };

        vector<item_type> bucket;
        bucket.push_back(pts[0]);
        for (size_t i = 1; i < pts.size(); i++)
        {
            const auto &prev = bucket.back();
            const auto &curr = pts[i];
            if (Numerical::close_enough(prev.first, curr.first))
            {
                bucket.push_back(curr);
            }
            else
            {
                flush_bucket(bucket);
                bucket.clear();
                bucket.push_back(curr);
            }
        }

        flush_bucket(bucket);
    }
}

void Matcher::match_orthocenters(int min_new_point)
{
    const auto &all_pts = _problem->points();
    const size_t n = all_pts.size();
    const size_t start_d = (min_new_point >= 0) ? static_cast<size_t>(min_new_point) : 0;

    // 使用索引遍历，避免重复组合：只考虑 a < b < c < d
    for (size_t idx_d = start_d; idx_d < n; idx_d++)
    {
        for (size_t idx_c = 0; idx_c < idx_d; idx_c++)
        {
            for (size_t idx_b = 0; idx_b < idx_c; idx_b++)
            {
                for (size_t idx_a = 0; idx_a < idx_b; idx_a++)
                {
                    const auto &pt_a = all_pts[idx_a];
                    const auto &pt_b = all_pts[idx_b];
                    const auto &pt_c = all_pts[idx_c];
                    const auto &pt_d = all_pts[idx_d];

                    OrthoCenter const ortho(pt_d, Triangle(pt_a, pt_b, pt_c));
                    if (ortho.check_numerically())
                    {
                        for (const auto &rotated : ortho.cyclic_rotations())
                        {
                            insert_theorem(Theorem::orthocenter(rotated));
                        }
                    }
                }
            }
        }
    }
}

void Matcher::match_perps_paras()
{
    using item_type = pair<double, Slope>;
    vector<item_type> slopes;
    const size_t num_pt = _problem->num_points();
    slopes.reserve(num_pt * (num_pt - 1) / 2);

    for (size_t pt_a = 0; pt_a < num_pt; pt_a++)
    {
        for (size_t pt_b = pt_a + 1; pt_b < num_pt; pt_b++)
        {
            Slope slope(_problem->point(pt_a), _problem->point(pt_b));
            slopes.emplace_back(slope.angle(), slope);
        }
    }

    sort(slopes.begin(), slopes.end(), [](const item_type &a, const item_type &b)
         { return a.first < b.first; });

    for (size_t i = 0; i < slopes.size(); ++i)
    {
        for (size_t j = i + 1; j < slopes.size(); ++j)
        {
            const auto &l = slopes[i];
            const auto &r = slopes[j];

            if (Numerical::close_enough(l.first, r.first))
            {
                _stmts.push_back(std::make_unique<Para>(l.second, r.second));
            }

            if (Numerical::close_enough(r.first - l.first, M_PI / 2.0))
            {
                _stmts.push_back(std::make_unique<Perp>(l.second, r.second));
            }
        }
    }
}

vector<tuple<double, Dist>> Matcher::all_dists()
{
    vector<tuple<double, Dist>> res;
    const size_t num_pt = _problem->num_points();
    res.reserve(num_pt * (num_pt - 1) / 2);
    for (size_t pt_a = 0; pt_a < num_pt; pt_a++)
    {
        for (size_t pt_b = pt_a + 1; pt_b < num_pt; pt_b++)
        {
            Dist dist(_problem->point(pt_a), _problem->point(pt_b));
            if (!dist.check_nondegen())
            {
                continue;
            }
            res.emplace_back(dist.to_double(), dist);
        }
    }
    return res;
}

// 把"所有比值相等的线段对"作为已验证的 EqRatio 送进 _stmts，供 AR 直接使用。
// 与 match_equal_angles 对角度做的事完全对称：按数值分桶，桶内两两配对。
// 桶内组合数是 O(n^4)（n 为点数），比 all_triangles/all_angles 的 O(n^3) 更贵，
// 但和 match_perps_paras 一样只在 Matcher 构造时算一次。
void Matcher::match_dist_ratios()
{
    using item_type = tuple<double, Dist>;
    vector<item_type> dists = all_dists();

    if (dists.size() < 2)
    {
        return;
    }

    // 按 dist(a,b) / dist(c,d) 的比值分桶：先取所有二元组合 (i<j)，
    // 用 dists[i]/dists[j] 作为比值 key。
    vector<tuple<double, size_t, size_t>> ratios;
    ratios.reserve(dists.size() * (dists.size() - 1) / 2);
    for (size_t i = 0; i < dists.size(); i++)
    {
        for (size_t j = i + 1; j < dists.size(); j++)
        {
            double const a = get<0>(dists[i]);
            double const b = get<0>(dists[j]);
            if (a <= (1 + REL_TOL) * b)
            {
                ratios.emplace_back(a / b, i, j);
            }
            if (b <= (1 + REL_TOL) * a)
            {
                ratios.emplace_back(b / a, j, i);
            }
        }
    }

    sort(ratios.begin(), ratios.end(),
         [](const auto &a, const auto &b)
         { return get<0>(a) < get<0>(b); });

    size_t hi = 0;
    for (size_t i = 0; i < ratios.size(); i++)
    {
        if (hi < i + 1)
        {
            hi = i + 1;
        }
        while (hi < ratios.size() &&
               Numerical::close_enough(get<0>(ratios[i]), get<0>(ratios[hi])))
        {
            hi++;
        }
        for (size_t j = i + 1; j < hi; j++)
        {
            const Dist &up1 = get<1>(dists[get<1>(ratios[i])]);
            const Dist &down1 = get<1>(dists[get<2>(ratios[i])]);
            const Dist &up2 = get<1>(dists[get<1>(ratios[j])]);
            const Dist &down2 = get<1>(dists[get<2>(ratios[j])]);
            _stmts.push_back(make_unique<EqRatio>(up1, down1, up2, down2));
        }
    }
}

void Matcher::insert_theorem(const Theorem &thm)
{
    if (!thm.check_numerically())
    {
        // cout << "定理未通过数值检测: " << thm.name() << endl;
        // cout << "前提: " << endl;
        // for (const auto &stmt : thm.hypotheses())
        // {
        //     cout << "  " << *stmt << endl;
        // }
        // cout << "结论: " << endl;
        // for (const auto &stmt : thm.conclusions())
        // {
        //     cout << "  " << *stmt << endl;
        // }
        return;
    }
    if (!get_config(thm.rule(), false))
    {
        return;
    }
    _theorems.push_back(thm.normalize());
}

