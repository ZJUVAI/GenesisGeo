#ifndef MATCHER_INTERNAL_HPP
#define MATCHER_INTERNAL_HPP

#include "predicate/cong.hpp"
#include "predicate/sameclock.hpp"
#include <array>
#include <bit>
#include <limits>
#include "matcher.hpp"
#include "solver/ddar.hpp"
#include "numerical.hpp"
#include "theorem.hpp"
#include "problem.hpp"
#include "type/dist.hpp"
#include "type/angle.hpp"
#include "predicate/circumcenter.hpp"
#include "predicate/coll.hpp"
#include "predicate/congruent_triangles.hpp"
#include "predicate/cyclic.hpp"
#include "predicate/eqangle.hpp"
#include "predicate/eqpoint.hpp"
#include "predicate/eqratio.hpp"
#include "predicate/midpoint.hpp"
#include "predicate/ncoll.hpp"
#include "predicate/npara.hpp"
#include "predicate/nperp.hpp"
#include "predicate/nsameside.hpp"
#include "predicate/para.hpp"
#include "predicate/perp.hpp"
#include "predicate/sameside.hpp"
#include "predicate/secant.hpp"
#include "predicate/similar_triangles.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <tuple>
#include <vector>
#include <set>
#include <string_view>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <iomanip>
#include <cmath>

using namespace std;


namespace ddar_matcher_internal
{
    // 内部工具：判断谓词是否包含尾部常量参数
    inline bool HasTrailingConstant(const string &pred)
    {
        return pred == "rconst" || pred == "aconst";
    }

    // 内部工具：获取谓词中“点”参数的数量
    inline size_t GetPointArgsCount(const Stmt &stmt)
    {
        size_t n = stmt.second.size();
        return (HasTrailingConstant(stmt.first) && n > 0) ? n - 1 : n;
    }

    constexpr size_t kIndexedPredicateCount = 11;
    constexpr uint16_t kAllIndexedPredicatesMask =
        static_cast<uint16_t>((1u << kIndexedPredicateCount) - 1);
    constexpr uint16_t kSimpleIndexedPredicatesMask = 0x7Fu;

    inline int IndexedPredicateBit(const string &pred)
    {
        if (pred == "midp") return 0;
        if (pred == "coll") return 1;
        if (pred == "cong") return 2;
        if (pred == "para") return 3;
        if (pred == "perp") return 4;
        if (pred == "cyclic") return 5;
        if (pred == "circle") return 6;
        if (pred == "simtri") return 7;
        if (pred == "simtrir") return 8;
        if (pred == "contri") return 9;
        if (pred == "contrir") return 10;
        return -1;
    }

    inline bool PremiseRequiresIndex(const Stmt &premise, int bit)
    {
        const auto &args = premise.second;
        if (bit == 0 || bit == 1)
        {
            return args.size() == 3 &&
                   args[0] != args[1] && args[1] != args[2] && args[0] != args[2];
        }
        if (bit == 5 || bit == 6)
        {
            if (args.size() != 4)
                return false;
            for (size_t i = 0; i < 4; ++i)
                for (size_t j = i + 1; j < 4; ++j)
                    if (args[i] == args[j])
                        return false;
            return true;
        }
        if (bit == 2 || bit == 3 || bit == 4)
        {
            return args.size() == 4 && args[0] != args[1] && args[2] != args[3];
        }
        if (bit >= 7 && bit <= 10)
        {
            if (args.size() != 6)
                return false;
            const bool left_distinct =
                args[0] != args[1] && args[1] != args[2] && args[0] != args[2];
            const bool right_distinct =
                args[3] != args[4] && args[4] != args[5] && args[3] != args[5];
            const bool same_ordered =
                args[0] == args[3] && args[1] == args[4] && args[2] == args[5];
            return left_distinct && right_distinct && !same_ordered;
        }
        return false;
    }

    // Bind points with smaller indexed predicates before checking angles or ratios.
    inline set<string> DeferredPredicates(const vector<Stmt> &premises)
    {
        set<string> bound;
        for (const auto &premise : premises)
        {
            const auto &pred = premise.first;
            if (pred == "midp" || pred == "coll" || pred == "cong" ||
                pred == "para" || pred == "perp" ||
                pred == "cyclic" || pred == "circle")
                bound.insert(premise.second.begin(), premise.second.end());
        }
        set<string> deferred{"eqangle", "eqratio"};
        for (const auto &premise : premises)
        {
            if (!deferred.contains(premise.first))
                continue;
            set<string> unbound;
            for (const auto &point : premise.second)
                if (!bound.contains(point))
                    unbound.insert(point);
            // Scanning one free point avoids building a whole-diagram index.
            if (unbound.size() > 1)
                deferred.erase(premise.first);
        }
        return deferred;
    }

    inline FastPred ClassifyFastPred(string_view pred, bool as_guard = false)
    {
        if (as_guard)
        {
            if (pred == "diff" || pred == "__guard_diff") return FastPred::GUARD_DIFF;
            if (pred == "angle_defined" || pred == "__guard_angle_defined") return FastPred::GUARD_ANGLE_DEFINED;
            if (pred == "neqangle" || pred == "__guard_neqangle") return FastPred::GUARD_NEQANGLE;
            if (pred == "ncyclic" || pred == "__guard_ncyclic") return FastPred::GUARD_NCYCLIC;
        }
        if (pred == "midp") return FastPred::MIDP;
        if (pred == "coll") return FastPred::COLL;
        if (pred == "cong") return FastPred::CONG;
        if (pred == "para") return FastPred::PARA;
        if (pred == "perp") return FastPred::PERP;
        if (pred == "cyclic") return FastPred::CYCLIC;
        if (pred == "circle") return FastPred::CIRCLE;
        if (pred == "simtri") return FastPred::SIMTRI;
        if (pred == "simtrir") return FastPred::SIMTRIR;
        if (pred == "contri") return FastPred::CONTRI;
        if (pred == "contrir") return FastPred::CONTRIR;
        if (pred == "eqangle") return FastPred::EQANGLE;
        if (pred == "eqratio") return FastPred::EQRATIO;
        if (pred == "eqpoint") return FastPred::EQPOINT;
        if (pred == "ncoll") return FastPred::NCOLL;
        if (pred == "npara") return FastPred::NPARA;
        if (pred == "nperp") return FastPred::NPERP;
        if (pred == "sameclock") return FastPred::SAMECLOCK;
        if (pred == "sameside") return FastPred::SAMESIDE;
        if (pred == "nsameside") return FastPred::NSAMESIDE;
        if (pred == "__guard_diff") return FastPred::GUARD_DIFF;
        if (pred == "__guard_angle_defined") return FastPred::GUARD_ANGLE_DEFINED;
        if (pred == "__guard_neqangle") return FastPred::GUARD_NEQANGLE;
        if (pred == "__guard_ncyclic") return FastPred::GUARD_NCYCLIC;
        if (pred == "__guard_ne_idx") return FastPred::GUARD_NE_IDX;
        return FastPred::OTHER;
    }

    inline const string &FastPredName(FastPred pred)
    {
        static const array<string, kNumFastPreds> names{
            "midp",
            "coll",
            "cong",
            "para",
            "perp",
            "cyclic",
            "circle",
            "simtri",
            "simtrir",
            "contri",
            "contrir",
            "eqangle",
            "eqratio",
            "eqpoint",
            "ncoll",
            "npara",
            "nperp",
            "sameclock",
            "sameside",
            "nsameside",
            "__guard_diff",
            "__guard_angle_defined",
            "__guard_neqangle",
            "__guard_ncyclic",
            "__guard_ne_idx",
            "",
        };
        return names[static_cast<size_t>(pred)];
    }

    inline int8_t IndexedBitFromFastPred(FastPred pred)
    {
        const uint8_t idx = static_cast<uint8_t>(pred);
        return idx <= 10 ? static_cast<int8_t>(idx) : -1;
    }

    inline bool IsEarlyGuardFastPred(FastPred pred)
    {
        switch (pred)
        {
        case FastPred::NPARA:
        case FastPred::NCOLL:
        case FastPred::NPERP:
        case FastPred::GUARD_DIFF:
        case FastPred::GUARD_ANGLE_DEFINED:
        case FastPred::GUARD_NEQANGLE:
        case FastPred::GUARD_NCYCLIC:
        case FastPred::SAMECLOCK:
        case FastPred::SAMESIDE:
        case FastPred::NSAMESIDE:
            return true;
        default:
            return false;
        }
    }

    inline uint16_t PackVarPair(uint8_t a, uint8_t b)
    {
        if (a > b)
            std::swap(a, b);
        return static_cast<uint16_t>((uint16_t(a) << 8) | uint16_t(b));
    }

    inline void CanonicalizePointsFast(FastPred pred, span<int> pts)
    {
        const size_t arity = pts.size();
        if (arity == 2 && pred == FastPred::EQPOINT)
        {
            if (pts[0] > pts[1])
                std::swap(pts[0], pts[1]);
        }
        else if (arity == 3 && pred == FastPred::COLL)
        {
            std::sort(pts.begin(), pts.end());
        }
        else if (arity == 3 && pred == FastPred::MIDP)
        {
            if (pts[1] > pts[2])
                std::swap(pts[1], pts[2]);
        }
        else if (arity == 4 && pred == FastPred::CYCLIC)
        {
            std::sort(pts.begin(), pts.end());
        }
        else if (arity == 4 && pred == FastPred::CIRCLE)
        {
            std::sort(pts.begin() + 1, pts.end());
        }
        else if (arity == 4 && (pred == FastPred::CONG || pred == FastPred::PARA || pred == FastPred::PERP))
        {
            if (pts[0] > pts[1])
                std::swap(pts[0], pts[1]);
            if (pts[2] > pts[3])
                std::swap(pts[2], pts[3]);
            if (pts[0] > pts[2] || (pts[0] == pts[2] && pts[1] > pts[3]))
            {
                std::swap(pts[0], pts[2]);
                std::swap(pts[1], pts[3]);
            }
        }
        else if (arity == 8 && (pred == FastPred::EQANGLE || pred == FastPred::EQRATIO))
        {
            array<uint32_t, 4> s{};
            for (size_t k = 0; k < 4; ++k)
            {
                int a = pts[2 * k];
                int b = pts[2 * k + 1];
                if (a > b)
                    std::swap(a, b);
                s[k] = (static_cast<uint32_t>(a) << 16) | static_cast<uint32_t>(b);
            }
            constexpr array<array<size_t, 4>, 8> perms{{
                {0, 1, 2, 3},
                {0, 2, 1, 3},
                {1, 0, 3, 2},
                {1, 3, 0, 2},
                {2, 0, 3, 1},
                {2, 3, 0, 1},
                {3, 1, 2, 0},
                {3, 2, 1, 0},
            }};
            const auto &best = *std::min_element(
                perms.begin(), perms.end(),
                [&s](const auto &left, const auto &right)
                {
                    for (size_t i = 0; i < 4; ++i)
                        if (s[left[i]] != s[right[i]])
                            return s[left[i]] < s[right[i]];
                    return false;
                });
            array<int, 8> out{};
            for (size_t k = 0; k < 4; ++k)
            {
                const uint32_t pair = s[best[k]];
                out[2 * k] = static_cast<int>(pair >> 16);
                out[2 * k + 1] = static_cast<int>(pair & 0xFFFFu);
            }
            for (size_t i = 0; i < 8; ++i)
                pts[i] = out[i];
        }
    }

    inline size_t compute_bf_cost(size_t n_pts, size_t new_count, bool allow_duplicates)
    {
        constexpr size_t bf_cap = size_t(1) << 40;
        size_t cost = 1;
        for (size_t k = 0; k < new_count; ++k)
        {
            const size_t choices = allow_duplicates ? n_pts : (n_pts > k ? n_pts - k : 0);
            if (choices == 0)
                return 0;
            if (cost > bf_cap / choices)
                return bf_cap;
            cost *= choices;
        }
        return cost;
    }

    inline void canonicalize_points(const string &pred, span<int> pts)
    {
        CanonicalizePointsFast(ClassifyFastPred(pred), pts);
    }

    inline bool try_bind_half(const Stmt &stmt, size_t offset, const array<int, 4> &pts,
                       const array<int, 8> &bound, const array<size_t, 8> &first,
                       array<int, 8> &vals, Mapping &current, vector<bool> &used,
                       bool allow_duplicate, size_t &added_count)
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
                        used[current.back().second] = false;
                        current.pop_back();
                    }
                    return false;
                }
                vals[col] = pt;
            }
            else if (first[col] < col)
            {
                if (pt != vals[first[col]])
                {
                    while (added_count--)
                    {
                        used[current.back().second] = false;
                        current.pop_back();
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
                        used[current.back().second] = false;
                        current.pop_back();
                    }
                    return false;
                }
                vals[col] = pt;
                current.push_back({stmt.second[col], pt});
                used[pt] = true;
                ++added_count;
            }
        }
        return true;
    }

    struct HalfFilter
    {
        bool impossible = false;
        bool needs_shared = false;
        bool needs_same_seg = false;
        int b0 = -1, b1 = -1, b2 = -1, b3 = -1;

        static HalfFilter prepare(const Stmt &stmt, size_t off, const array<int, 8> &bound)
        {
            HalfFilter filter;
            const string &s0 = stmt.second[off];
            const string &s1 = stmt.second[off + 1];
            const string &s2 = stmt.second[off + 2];
            const string &s3 = stmt.second[off + 3];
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
            filter.needs_shared = (s0 == s2 || s0 == s3 || s1 == s2 || s1 == s3);
            filter.needs_same_seg = ((s0 == s2 && s1 == s3) || (s0 == s3 && s1 == s2));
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

    inline int find_isolated_segment(const Stmt &stmt, const array<int, 8> &bound, const array<size_t, 8> &first)
    {
        for (size_t seg = 0; seg < 4; ++seg)
        {
            const size_t c0 = 2 * seg;
            const size_t c1 = c0 + 1;
            if (bound[c0] >= 0 || bound[c1] >= 0 || first[c0] != c0 || first[c1] != c1)
                continue;
            bool isolated = true;
            for (size_t j = 0; j < 8; ++j)
            {
                if (j == c0 || j == c1)
                    continue;
                if (stmt.second[j] == stmt.second[c0] || stmt.second[j] == stmt.second[c1])
                {
                    isolated = false;
                    break;
                }
            }
            if (isolated)
                return static_cast<int>(seg);
        }
        return -1;
    }

    inline bool PreferMatchStep(size_t unbound_a, bool deferred_a, size_t unbound_b,
                         bool deferred_b, bool bound_checks_first)
    {
        if (bound_checks_first && (unbound_a == 0) != (unbound_b == 0))
            return unbound_a == 0;
        if (deferred_a != deferred_b)
            return !deferred_a;
        return unbound_a < unbound_b;
    }

    // 内部工具：在 Mapping 中查找变量绑定的点索引
    inline int FindBinding(const Mapping &mapping, const string &var)
    {
        return mapping.find(var);
    }

    inline bool IsEarlyGuardPredicate(const string &pred)
    {
        return pred == "npara" || pred == "ncoll" || pred == "nperp" ||
               pred == "diff" || pred == "angle_defined" || pred == "neqangle" ||
               pred == "ncyclic" || pred == "sameclock" || pred == "sameside" ||
               pred == "nsameside";
    }

    inline bool SameUnorderedPair(int a0, int a1, int b0, int b1)
    {
        return (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
    }

    inline bool HasDuplicatePoint(span<const int> pts)
    {
        for (size_t i = 0; i < pts.size(); ++i)
            for (size_t j = i + 1; j < pts.size(); ++j)
                if (pts[i] == pts[j])
                    return true;
        return false;
    }

    inline bool IsTrivialFast(FastPred pred, span<const int> pts)
    {
        const size_t n = pts.size();
        if (n == 4 && (pred == FastPred::CONG || pred == FastPred::PARA))
            return SameUnorderedPair(pts[0], pts[1], pts[2], pts[3]);
        if (n == 8 && (pred == FastPred::EQANGLE || pred == FastPred::EQRATIO))
        {
            return (SameUnorderedPair(pts[0], pts[1], pts[4], pts[5]) &&
                    SameUnorderedPair(pts[2], pts[3], pts[6], pts[7])) ||
                   (SameUnorderedPair(pts[0], pts[1], pts[2], pts[3]) &&
                    SameUnorderedPair(pts[4], pts[5], pts[6], pts[7]));
        }
        if (n == 6 && pred == FastPred::EQANGLE)
        {
            return (SameUnorderedPair(pts[1], pts[0], pts[4], pts[3]) &&
                    SameUnorderedPair(pts[1], pts[2], pts[4], pts[5])) ||
                   (SameUnorderedPair(pts[1], pts[0], pts[1], pts[2]) &&
                    SameUnorderedPair(pts[4], pts[3], pts[4], pts[5]));
        }
        if (n == 6 && (pred == FastPred::SIMTRI || pred == FastPred::SIMTRIR ||
                       pred == FastPred::CONTRI || pred == FastPred::CONTRIR))
        {
            return pts[0] == pts[3] && pts[1] == pts[4] && pts[2] == pts[5];
        }
        return false;
    }

    inline bool IsTrivialPredicate(const string &pred, span<const int> pts)
    {
        return IsTrivialFast(ClassifyFastPred(pred), pts);
    }

    inline bool IsTrivialConclusion(const Stmt &stmt, span<const int> pts)
    {
        return IsTrivialPredicate(stmt.first, pts);
    }

    inline bool IsSyntacticallyDegenOrTrivial(const string &pred, span<const int> pts)
    {
        if (IsTrivialPredicate(pred, pts))
            return true;
        const size_t n = pts.size();
        if (n == 2 && pred == "eqpoint")
            return pts[0] == pts[1];
        if (n == 3 && (pred == "coll" || pred == "midp"))
            return HasDuplicatePoint(pts);
        if (n == 4 && (pred == "cyclic" || pred == "circle"))
            return HasDuplicatePoint(pts);
        if (n == 4 && (pred == "cong" || pred == "para" || pred == "perp"))
            return pts[0] == pts[1] || pts[2] == pts[3];
        if (n == 8 && (pred == "eqangle" || pred == "eqratio"))
        {
            return pts[0] == pts[1] || pts[2] == pts[3] ||
                   pts[4] == pts[5] || pts[6] == pts[7];
        }
        if (n == 6 && pred == "eqangle")
        {
            return pts[0] == pts[1] || pts[1] == pts[2] ||
                   pts[3] == pts[4] || pts[4] == pts[5];
        }
        if (n == 6 && (pred == "simtri" || pred == "simtrir" ||
                       pred == "contri" || pred == "contrir"))
        {
            return HasDuplicatePoint(pts.subspan(0, 3)) ||
                   HasDuplicatePoint(pts.subspan(3, 3));
        }
        return false;
    }

    // Identify point-variable pairs (u, v) whose aliasing (u == v) makes every
    // conclusion either syntactically degenerate/trivial or identical to a premise.
    inline vector<pair<string, string>> ComputeImpliedNePairs(const CustomRule &rule)
    {
        if (rule.conclusions.empty())
            return {};
        for (const auto &c : rule.conclusions)
            if (HasTrailingConstant(c.first) || c.second.size() > 8)
                return {};

        vector<string_view> var_names;
        auto find_var = [&](string_view name) -> int
        {
            for (size_t i = 0; i < var_names.size(); ++i)
                if (var_names[i] == name)
                    return static_cast<int>(i);
            return -1;
        };
        auto intern_var = [&](string_view name) -> int
        {
            if (const int existing = find_var(name); existing >= 0)
                return existing;
            var_names.push_back(name);
            return static_cast<int>(var_names.size() - 1);
        };

        struct EncStmt
        {
            const string *pred = nullptr;
            uint8_t arity = 0;
            array<int, 8> args{};
        };
        vector<EncStmt> enc_premises;
        enc_premises.reserve(rule.premises.size());
        for (const auto &p : rule.premises)
        {
            const size_t n_pts = GetPointArgsCount(p);
            for (size_t i = 0; i < n_pts; ++i)
                intern_var(p.second[i]);
            if (HasTrailingConstant(p.first) || p.second.size() > 8)
                continue;
            EncStmt es{&p.first, static_cast<uint8_t>(p.second.size()), {}};
            for (size_t i = 0; i < p.second.size(); ++i)
                es.args[i] = find_var(p.second[i]);
            enc_premises.push_back(es);
        }
        if (var_names.size() > 65535)
            return {};

        vector<EncStmt> enc_conclusions;
        enc_conclusions.reserve(rule.conclusions.size());
        for (const auto &c : rule.conclusions)
        {
            EncStmt es{&c.first, static_cast<uint8_t>(c.second.size()), {}};
            for (size_t i = 0; i < c.second.size(); ++i)
            {
                const int vid = find_var(c.second[i]);
                if (vid < 0)
                    return {};
                es.args[i] = vid;
            }
            enc_conclusions.push_back(es);
        }

        auto pack_pair = [](int a, int b) -> uint32_t
        {
            if (a > b)
                std::swap(a, b);
            return (static_cast<uint32_t>(a) << 16) | static_cast<uint32_t>(b);
        };

        vector<uint32_t> explicit_diffs;
        for (const auto &g : rule.guards)
        {
            if (g.first == "diff" && g.second.size() == 2)
            {
                const int u = find_var(g.second[0]);
                const int v = find_var(g.second[1]);
                if (u >= 0 && v >= 0 && u != v)
                    explicit_diffs.push_back(pack_pair(u, v));
            }
        }
        std::sort(explicit_diffs.begin(), explicit_diffs.end());
        explicit_diffs.erase(std::unique(explicit_diffs.begin(), explicit_diffs.end()),
                             explicit_diffs.end());

        auto unique_ids = [](const EncStmt &stmt, array<int, 8> &out) -> size_t
        {
            size_t len = 0;
            for (size_t i = 0; i < stmt.arity; ++i)
                out[len++] = stmt.args[i];
            std::sort(out.begin(), out.begin() + len);
            return static_cast<size_t>(std::unique(out.begin(), out.begin() + len) - out.begin());
        };

        const auto &c0 = enc_conclusions[0];
        array<int, 8> c0_vars{};
        const size_t c0_len = unique_ids(c0, c0_vars);

        vector<uint32_t> candidates;
        for (size_t i = 0; i < c0_len; ++i)
            for (size_t j = i + 1; j < c0_len; ++j)
                candidates.push_back(pack_pair(c0_vars[i], c0_vars[j]));

        for (const auto &p : enc_premises)
        {
            if (*p.pred != *c0.pred || p.arity != c0.arity)
                continue;
            array<int, 8> p_vars{};
            const size_t p_len = unique_ids(p, p_vars);
            size_t d1 = 0, d2 = 0;
            int only_c = -1, only_p = -1;
            size_t ic = 0, ip = 0;
            while (ic < c0_len && ip < p_len)
            {
                if (c0_vars[ic] == p_vars[ip])
                {
                    ++ic;
                    ++ip;
                }
                else if (c0_vars[ic] < p_vars[ip])
                {
                    only_c = c0_vars[ic++];
                    ++d1;
                }
                else
                {
                    only_p = p_vars[ip++];
                    ++d2;
                }
            }
            while (ic < c0_len)
            {
                only_c = c0_vars[ic++];
                ++d1;
            }
            while (ip < p_len)
            {
                only_p = p_vars[ip++];
                ++d2;
            }
            if (d1 == 1 && d2 == 1)
            {
                candidates.push_back(pack_pair(only_c, only_p));
            }
            else if (d1 == 0 && d2 == 1)
            {
                for (size_t i = 0; i < c0_len; ++i)
                    candidates.push_back(pack_pair(c0_vars[i], only_p));
            }
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        vector<pair<string, string>> result;
        for (uint32_t key : candidates)
        {
            if (std::binary_search(explicit_diffs.begin(), explicit_diffs.end(), key))
                continue;
            const int u = static_cast<int>(key >> 16);
            const int v = static_cast<int>(key & 0xFFFFu);
            bool all_killed = true;
            for (const auto &c : enc_conclusions)
            {
                array<int, 8> c_sub{};
                for (size_t k = 0; k < c.arity; ++k)
                    c_sub[k] = (c.args[k] == v) ? u : c.args[k];
                if (IsSyntacticallyDegenOrTrivial(*c.pred, {c_sub.data(), c.arity}))
                    continue;
                canonicalize_points(*c.pred, {c_sub.data(), c.arity});
                bool matched_premise = false;
                for (const auto &p : enc_premises)
                {
                    if (*p.pred != *c.pred || p.arity != c.arity)
                        continue;
                    array<int, 8> p_sub{};
                    for (size_t k = 0; k < p.arity; ++k)
                        p_sub[k] = (p.args[k] == v) ? u : p.args[k];
                    canonicalize_points(*p.pred, {p_sub.data(), p.arity});
                    if (std::equal(c_sub.begin(), c_sub.begin() + c.arity, p_sub.begin()))
                    {
                        matched_premise = true;
                        break;
                    }
                }
                if (!matched_premise)
                {
                    all_killed = false;
                    break;
                }
            }
            if (all_killed)
                result.emplace_back(string(var_names[static_cast<size_t>(u)]),
                                    string(var_names[static_cast<size_t>(v)]));
        }
        return result;
    }

    size_t insert_plan_additions(vector<Stmt> &plan, vector<pair<size_t, Stmt>> &additions);
    size_t add_implied_distance_checks(vector<Stmt> &plan);
    size_t add_implied_nontrivial_checks(vector<Stmt> &plan, const CustomRule &rule);
} // namespace ddar_matcher_internal

#endif // MATCHER_INTERNAL_HPP
