#ifndef FAST_DDAR_PROTO_HPP
#define FAST_DDAR_PROTO_HPP

// Isolated Data-Oriented C++ DDAR Fast-Kernel Prototype (verdict_only aux-branch evaluation).
// Zero edits to existing DDARSolver / Matcher; Go/No-Go gated on strict parity + 0 FP + >=3-5x speedup.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fast_ddar
{

static constexpr int MAX_PTS = 64;
static constexpr double FAST_REL_TOL = 1e-3;
static constexpr double ATOM = 1e-8;
static constexpr double AR_EPS = 1e-9;

enum PredKind : uint8_t
{
    P_COLL = 1,
    P_PARA = 2,
    P_PERP = 3,
    P_CONG = 4,
    P_MIDP = 5,
    P_CYCLIC = 6,
    P_CIRCLE = 7,
    P_SIMTRI = 8,
    P_SIMTRIR = 9,
    P_CONTRI = 10,
    P_CONTRIR = 11,
    P_EQANGLE = 12,
    P_EQRATIO = 13,
    P_EQPOINT = 14,
};

inline bool close_enough(double a, double b) noexcept
{
    const double d = std::fabs(a - b);
    return d < 4.0 * ATOM || d < FAST_REL_TOL * std::max(std::fabs(a), std::fabs(b));
}

// Pack up to 8 point indices (6 bits each = 48 bits) + 4-bit PredKind into uint64_t.
inline uint64_t pack_key(PredKind k, uint8_t p0, uint8_t p1 = 0, uint8_t p2 = 0, uint8_t p3 = 0,
                         uint8_t p4 = 0, uint8_t p5 = 0, uint8_t p6 = 0, uint8_t p7 = 0) noexcept
{
    return (uint64_t(k) << 48) |
           (uint64_t(p0 & 63) << 42) | (uint64_t(p1 & 63) << 36) |
           (uint64_t(p2 & 63) << 30) | (uint64_t(p3 & 63) << 24) |
           (uint64_t(p4 & 63) << 18) | (uint64_t(p5 & 63) << 12) |
           (uint64_t(p6 & 63) << 6)  | uint64_t(p7 & 63);
}

inline PredKind key_kind(uint64_t key) noexcept { return static_cast<PredKind>(key >> 48); }
inline uint8_t key_pt(uint64_t key, int idx) noexcept { return static_cast<uint8_t>((key >> (42 - 6 * idx)) & 63); }

inline void sort2(uint8_t &a, uint8_t &b) noexcept { if (a > b) std::swap(a, b); }
inline void sort3(uint8_t &a, uint8_t &b, uint8_t &c) noexcept
{
    sort2(a, b); sort2(b, c); sort2(a, b);
}
inline void sort4(uint8_t &a, uint8_t &b, uint8_t &c, uint8_t &d) noexcept
{
    sort2(a, b); sort2(c, d); sort2(a, c); sort2(b, d); sort2(b, c);
}

// Canonical fact key constructors
inline uint64_t k_eqpoint(uint8_t a, uint8_t b) noexcept { sort2(a, b); return pack_key(P_EQPOINT, a, b); }
inline uint64_t k_coll(uint8_t a, uint8_t b, uint8_t c) noexcept { sort3(a, b, c); return pack_key(P_COLL, a, b, c); }
inline uint64_t k_midp(uint8_t m, uint8_t a, uint8_t b) noexcept { sort2(a, b); return pack_key(P_MIDP, m, a, b); }
inline uint64_t k_cyclic(uint8_t a, uint8_t b, uint8_t c, uint8_t d) noexcept { sort4(a, b, c, d); return pack_key(P_CYCLIC, a, b, c, d); }
inline uint64_t k_circle(uint8_t o, uint8_t a, uint8_t b, uint8_t c) noexcept { sort3(a, b, c); return pack_key(P_CIRCLE, o, a, b, c); }

inline uint64_t k_pair2(PredKind k, uint8_t a, uint8_t b, uint8_t c, uint8_t d) noexcept
{
    sort2(a, b); sort2(c, d);
    if (c < a || (c == a && d < b)) { std::swap(a, c); std::swap(b, d); }
    return pack_key(k, a, b, c, d);
}
inline uint64_t k_para(uint8_t a, uint8_t b, uint8_t c, uint8_t d) noexcept { return k_pair2(P_PARA, a, b, c, d); }
inline uint64_t k_perp(uint8_t a, uint8_t b, uint8_t c, uint8_t d) noexcept { return k_pair2(P_PERP, a, b, c, d); }
inline uint64_t k_cong(uint8_t a, uint8_t b, uint8_t c, uint8_t d) noexcept { return k_pair2(P_CONG, a, b, c, d); }

inline uint64_t k_tri2(PredKind k, uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint8_t e, uint8_t f) noexcept
{
    // Canonicalize paired vertices by sorting (a,d), (b,e), (c,f), then choosing smaller triangle first.
    auto cmp_pair = [](uint8_t x1, uint8_t y1, uint8_t x2, uint8_t y2) {
        return (x1 != x2) ? (x1 < x2) : (y1 < y2);
    };
    auto canon = [&](uint8_t x0, uint8_t x1, uint8_t x2, uint8_t y0, uint8_t y1, uint8_t y2) -> uint64_t {
        if (!cmp_pair(x0, y0, x1, y1)) { std::swap(x0, x1); std::swap(y0, y1); }
        if (!cmp_pair(x1, y1, x2, y2)) { std::swap(x1, x2); std::swap(y1, y2); }
        if (!cmp_pair(x0, y0, x1, y1)) { std::swap(x0, x1); std::swap(y0, y1); }
        return pack_key(k, x0, x1, x2, y0, y1, y2);
    };
    const uint64_t k1 = canon(a, b, c, d, e, f);
    const uint64_t k2 = canon(d, e, f, a, b, c);
    return std::min(k1, k2);
}

inline uint64_t k_eqangle(uint8_t a, uint8_t b, uint8_t c, uint8_t d,
                          uint8_t e, uint8_t f, uint8_t g, uint8_t h) noexcept
{
    sort2(a, b); sort2(c, d); sort2(e, f); sort2(g, h);
    auto seg = [](uint8_t x, uint8_t y) -> uint16_t { return (uint16_t(x) << 6) | y; };
    const uint16_t s0 = seg(a, b), s1 = seg(c, d), s2 = seg(e, f), s3 = seg(g, h);
    // 4 equivalent forms: (s0,s1,s2,s3), (s2,s3,s0,s1), (s1,s0,s3,s2), (s3,s2,s1,s0)
    // plus swap middle: (s0,s2,s1,s3), (s1,s3,s0,s2), (s2,s0,s3,s1), (s3,s1,s2,s0)
    auto mk = [](uint16_t u0, uint16_t u1, uint16_t u2, uint16_t u3) -> uint64_t {
        return pack_key(P_EQANGLE, u0 >> 6, u0 & 63, u1 >> 6, u1 & 63, u2 >> 6, u2 & 63, u3 >> 6, u3 & 63);
    };
    uint64_t best = mk(s0, s1, s2, s3);
    best = std::min(best, mk(s2, s3, s0, s1));
    best = std::min(best, mk(s1, s0, s3, s2));
    best = std::min(best, mk(s3, s2, s1, s0));
    best = std::min(best, mk(s0, s2, s1, s3));
    best = std::min(best, mk(s1, s3, s0, s2));
    best = std::min(best, mk(s2, s0, s3, s1));
    best = std::min(best, mk(s3, s1, s2, s0));
    return best;
}

inline uint64_t k_eqratio(uint8_t a, uint8_t b, uint8_t c, uint8_t d,
                          uint8_t e, uint8_t f, uint8_t g, uint8_t h) noexcept
{
    sort2(a, b); sort2(c, d); sort2(e, f); sort2(g, h);
    auto seg = [](uint8_t x, uint8_t y) -> uint16_t { return (uint16_t(x) << 6) | y; };
    const uint16_t s0 = seg(a, b), s1 = seg(c, d), s2 = seg(e, f), s3 = seg(g, h);
    auto mk = [](uint16_t u0, uint16_t u1, uint16_t u2, uint16_t u3) -> uint64_t {
        return pack_key(P_EQRATIO, u0 >> 6, u0 & 63, u1 >> 6, u1 & 63, u2 >> 6, u2 & 63, u3 >> 6, u3 & 63);
    };
    uint64_t best = mk(s0, s1, s2, s3);
    best = std::min(best, mk(s2, s3, s0, s1));
    best = std::min(best, mk(s1, s0, s3, s2));
    best = std::min(best, mk(s3, s2, s1, s0));
    best = std::min(best, mk(s0, s2, s1, s3));
    best = std::min(best, mk(s1, s3, s0, s2));
    best = std::min(best, mk(s2, s0, s3, s1));
    best = std::min(best, mk(s3, s1, s2, s0));
    return best;
}

// Flat open-addressing hash map: uint64_t -> uint32_t (fast value-copyable!)
struct FlatMap64
{
    static constexpr uint64_t EMPTY = 0;
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals;
    size_t count{0};

    FlatMap64() { init(256); }
    void init(size_t cap)
    {
        keys.assign(cap, EMPTY);
        vals.assign(cap, 0);
        count = 0;
    }
    static inline size_t hash64(uint64_t x) noexcept
    {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
    void grow()
    {
        std::vector<uint64_t> old_k = std::move(keys);
        std::vector<uint32_t> old_v = std::move(vals);
        const size_t new_cap = old_k.size() * 2;
        keys.assign(new_cap, EMPTY);
        vals.assign(new_cap, 0);
        const size_t mask = new_cap - 1;
        for (size_t i = 0; i < old_k.size(); ++i)
        {
            if (old_k[i] != EMPTY)
            {
                size_t idx = hash64(old_k[i]) & mask;
                while (keys[idx] != EMPTY) idx = (idx + 1) & mask;
                keys[idx] = old_k[i];
                vals[idx] = old_v[i];
            }
        }
    }
    uint32_t find_or_insert(uint64_t k, uint32_t new_val, bool &inserted)
    {
        if ((count + 1) * 10 >= keys.size() * 7) grow();
        const size_t mask = keys.size() - 1;
        size_t idx = hash64(k) & mask;
        while (true)
        {
            if (keys[idx] == EMPTY)
            {
                keys[idx] = k;
                vals[idx] = new_val;
                ++count;
                inserted = true;
                return new_val;
            }
            if (keys[idx] == k)
            {
                inserted = false;
                return vals[idx];
            }
            idx = (idx + 1) & mask;
        }
    }
    int64_t find(uint64_t k) const noexcept
    {
        const size_t mask = keys.size() - 1;
        size_t idx = hash64(k) & mask;
        while (keys[idx] != EMPTY)
        {
            if (keys[idx] == k) return static_cast<int64_t>(vals[idx]);
            idx = (idx + 1) & mask;
        }
        return -1;
    }
};

// Compact sparse Gaussian-elimination linear system over integer variable IDs (0..4095).
// Pure value-type: copying base AR state to each aux branch is a fast vector copy!
struct FastLinSys
{
    struct Row
    {
        uint16_t pivot{0};
        double rhs{0.0};
        std::vector<std::pair<uint16_t, double>> terms; // sorted by var id, pivot coeff == 1.0
    };

    bool mod_one{false};
    uint32_t revision{0};
    std::vector<int32_t> col_to_row; // var_id -> index in rows (-1 if none)
    std::vector<Row> rows;

    explicit FastLinSys(bool is_mod_one = false) : mod_one(is_mod_one) {}

    inline double norm_rhs(double v) const noexcept
    {
        return v;
    }

    static inline void combine_terms(std::vector<std::pair<uint16_t, double>> &a,
                                     const std::vector<std::pair<uint16_t, double>> &b,
                                     double scale)
    {
        std::vector<std::pair<uint16_t, double>> out;
        out.reserve(a.size() + b.size());
        size_t i = 0, j = 0;
        while (i < a.size() && j < b.size())
        {
            if (a[i].first < b[j].first) { out.push_back(a[i++]); }
            else if (b[j].first < a[i].first) { out.emplace_back(b[j].first, b[j].second * scale); ++j; }
            else
            {
                const double c = a[i].second + b[j].second * scale;
                if (std::fabs(c) > AR_EPS) out.emplace_back(a[i].first, c);
                ++i; ++j;
            }
        }
        while (i < a.size()) out.push_back(a[i++]);
        while (j < b.size()) { out.emplace_back(b[j].first, b[j].second * scale); ++j; }
        a.swap(out);
    }

    void reduce(std::vector<std::pair<uint16_t, double>> &terms, double &rhs) const
    {
        // Sort & merge duplicates
        std::sort(terms.begin(), terms.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
        size_t w = 0;
        for (size_t i = 0; i < terms.size(); ++i)
        {
            if (w > 0 && terms[w - 1].first == terms[i].first)
                terms[w - 1].second += terms[i].second;
            else
                terms[w++] = terms[i];
        }
        size_t w2 = 0;
        for (size_t i = 0; i < w; ++i)
            if (std::fabs(terms[i].second) > AR_EPS) terms[w2++] = terms[i];
        terms.resize(w2);

        // Eliminate against existing pivots
        for (size_t idx = 0; idx < terms.size(); )
        {
            const uint16_t v = terms[idx].first;
            if (v < col_to_row.size() && col_to_row[v] >= 0)
            {
                const Row &piv = rows[col_to_row[v]];
                const double factor = -terms[idx].second;
                rhs = norm_rhs(rhs + factor * piv.rhs);
                combine_terms(terms, piv.terms, factor);
                // Re-scan from start (terms is tiny, usually 2-6 elements)
                idx = 0;
            }
            else
            {
                ++idx;
            }
        }
        rhs = norm_rhs(rhs);
    }

    bool is_implied(std::vector<std::pair<uint16_t, double>> terms, double rhs) const
    {
        reduce(terms, rhs);
        return terms.empty() && std::fabs(rhs) < 1e-7;
    }

    bool add_equation(std::vector<std::pair<uint16_t, double>> terms, double rhs)
    {
        reduce(terms, rhs);
        if (terms.empty()) return false;
        const uint16_t piv_col = terms[0].first;
        const double inv = 1.0 / terms[0].second;
        for (auto &t : terms) t.second *= inv;
        rhs = norm_rhs(rhs * inv);

        // Back-substitute into existing rows to keep reduced row-echelon form!
        for (auto &r : rows)
        {
            for (const auto &t : r.terms)
            {
                if (t.first == piv_col)
                {
                    const double factor = -t.second;
                    r.rhs = norm_rhs(r.rhs + factor * rhs);
                    combine_terms(r.terms, terms, factor);
                    break;
                }
                if (t.first > piv_col) break;
            }
        }

        if (piv_col >= col_to_row.size()) col_to_row.resize(piv_col + 1, -1);
        col_to_row[piv_col] = static_cast<int32_t>(rows.size());
        rows.push_back(Row{piv_col, rhs, std::move(terms)});
        ++revision;
        return true;
    }
};

struct FastGeom
{
    int n{0};
    double px[MAX_PTS]{};
    double py[MAX_PTS]{};
    double dist[MAX_PTS][MAX_PTS]{};
    double slope[MAX_PTS][MAX_PTS]{};

    static inline double calc_slope(double dx, double dy) noexcept
    {
        if (dy < 0.0 || (dy == 0.0 && dx < 0.0)) { dx = -dx; dy = -dy; }
        double s = std::atan2(dy, dx) / M_PI;
        if (s < 0.0) s += 1.0;
        if (s >= 1.0) s -= 1.0;
        return s;
    }

    void init(int n_pts, const double *xs, const double *ys) noexcept
    {
        n = n_pts;
        for (int i = 0; i < n; ++i) { px[i] = xs[i]; py[i] = ys[i]; }
        for (int i = 0; i < n; ++i)
        {
            dist[i][i] = 0.0;
            slope[i][i] = 0.0;
            for (int j = i + 1; j < n; ++j)
            {
                const double dx = px[j] - px[i], dy = py[j] - py[i];
                const double d = std::hypot(dx, dy);
                dist[i][j] = dist[j][i] = d;
                slope[i][j] = slope[j][i] = (d > 1e-12) ? calc_slope(dx, dy) : 0.0;
            }
        }
    }

    void add_point(int idx, double x, double y) noexcept
    {
        n = idx + 1;
        px[idx] = x; py[idx] = y;
        dist[idx][idx] = 0.0;
        slope[idx][idx] = 0.0;
        for (int i = 0; i < idx; ++i)
        {
            const double dx = x - px[i], dy = y - py[i];
            const double d = std::hypot(dx, dy);
            dist[i][idx] = dist[idx][i] = d;
            slope[i][idx] = slope[idx][i] = (d > 1e-12) ? calc_slope(dx, dy) : 0.0;
        }
    }

    inline bool is_close(int a, int b) const noexcept { return dist[a][b] < 1e-6; }
    inline double area2(int a, int b, int c) const noexcept
    {
        return (px[b] - px[a]) * (py[c] - py[a]) - (py[b] - py[a]) * (px[c] - px[a]);
    }
    inline bool is_coll(int a, int b, int c) const noexcept
    {
        const double scale = std::max({1.0, dist[a][b], dist[b][c], dist[a][c]});
        return std::fabs(area2(a, b, c)) < 1e-5 * scale * scale;
    }
    inline bool is_between(int a, int b, int c) const noexcept
    {
        if (is_close(a, b) || is_close(b, c) || is_close(a, c)) return false;
        if (!is_coll(a, b, c)) return false;
        const double dot = (px[a] - px[b]) * (px[c] - px[b]) + (py[a] - py[b]) * (py[c] - py[b]);
        return dot < 0.0;
    }
    inline double angle_rad(int l, int v, int r) const noexcept
    {
        const double ux = px[l] - px[v], uy = py[l] - py[v];
        const double vx = px[r] - px[v], vy = py[r] - py[v];
        double ang = std::atan2(ux * vy - uy * vx, ux * vx + uy * vy);
        if (ang < 0.0) ang += M_PI;
        if (ang >= M_PI) ang -= M_PI;
        return ang;
    }
    inline bool check_eqangle_num(int a, int b, int c, int d, int e, int f, int g, int h) const noexcept
    {
        if (is_close(a, b) || is_close(c, d) || is_close(e, f) || is_close(g, h)) return false;
        const double u0 = px[b] - px[a], u1 = py[b] - py[a];
        const double v0 = px[d] - px[c], v1 = py[d] - py[c];
        const double w0 = px[f] - px[e], w1 = py[f] - py[e];
        const double z0 = px[h] - px[g], z1 = py[h] - py[g];
        const double c1 = u0 * v1 - u1 * v0, d1 = u0 * v0 + u1 * v1;
        const double c2 = w0 * z1 - w1 * z0, d2 = w0 * z0 + w1 * z1;
        const double lhs = c1 * d2 - d1 * c2;
        const double scale = dist[a][b] * dist[c][d] * dist[e][f] * dist[g][h];
        return std::fabs(lhs) < 1e-4 * std::max(1.0, scale);
    }
    inline bool check_para_num(int a, int b, int c, int d) const noexcept
    {
        if (is_close(a, b) || is_close(c, d)) return false;
        const double cross = (px[b] - px[a]) * (py[d] - py[c]) - (py[b] - py[a]) * (px[d] - px[c]);
        return std::fabs(cross) < 1e-5 * std::max(1.0, dist[a][b] * dist[c][d]);
    }
    inline bool check_perp_num(int a, int b, int c, int d) const noexcept
    {
        if (is_close(a, b) || is_close(c, d)) return false;
        const double dot = (px[b] - px[a]) * (px[d] - px[c]) + (py[b] - py[a]) * (py[d] - py[c]);
        return std::fabs(dot) < 1e-5 * std::max(1.0, dist[a][b] * dist[c][d]);
    }
    inline bool check_cong_num(int a, int b, int c, int d) const noexcept
    {
        return close_enough(dist[a][b], dist[c][d]);
    }
    inline bool check_cyclic_num(int a, int b, int c, int d) const noexcept
    {
        if (is_close(a, b) || is_close(a, c) || is_close(a, d) || is_close(b, c) || is_close(b, d) || is_close(c, d))
            return false;
        if (is_coll(a, b, c) || is_coll(a, b, d) || is_coll(a, c, d) || is_coll(b, c, d))
            return false;
        return check_eqangle_num(a, c, a, d, b, c, b, d);
    }
};

struct FastApp
{
    uint32_t hyp_off{0};
    uint32_t conc_off{0};
    uint32_t rule_idx{UINT32_MAX}; // UINT32_MAX for builtin, else index into CompiledRuleBank
    uint8_t n_hyp{0};
    uint8_t n_conc{0};
    uint8_t unproved{0};
    uint8_t state{0}; // 0=PENDING, 1=PROVED, 2=DISCARDED
};

struct FastState
{
    FlatMap64 key_to_id;
    std::vector<uint64_t> fact_keys;
    std::vector<uint8_t> fact_proved;
    std::vector<std::vector<uint32_t>> fact_watchers;

    std::vector<uint32_t> app_pool;
    std::vector<FastApp> apps;
    std::vector<uint32_t> ar_check_apps; // pending apps whose remaining unproved hyps are AR-provable
    std::vector<uint32_t> fired_custom_rules; // rule_idx values of custom apps that fired
    std::vector<std::pair<uint8_t, uint8_t>> eq_pairs; // proved eqpoint(p, q) pairs

    struct RuleFlags
    {
        bool r27{true}, r34{true}, r35{true}, r41{true};
        bool r52{true}, r53{true}, r60{true}, r61{true}, r62{true}, r63{true};
        bool r105{true}, r107{true}, r108{true}, r109{true};
        bool r110{true}, r111{true}, r112{true}, r113{true};
    };
    RuleFlags flags;

    FastLinSys sys_slope{true};
    FastLinSys sys_dist{false};
    FastLinSys sys_distlog{false};

    // Cached base geometric buckets for incremental matching
    std::vector<std::tuple<double, double, std::array<uint8_t, 3>>> base_tris;
    std::vector<std::tuple<double, std::array<uint8_t, 3>>> base_betweens;
    std::vector<std::tuple<double, std::array<uint8_t, 3>>> base_angles;

    static inline uint16_t seg_var(uint8_t a, uint8_t b) noexcept
    {
        sort2(a, b);
        return static_cast<uint16_t>((a << 6) | b);
    }

    uint32_t intern_fact(uint64_t key)
    {
        bool ins = false;
        const uint32_t id = key_to_id.find_or_insert(key, static_cast<uint32_t>(fact_keys.size()), ins);
        if (ins)
        {
            fact_keys.push_back(key);
            fact_proved.push_back(0);
            fact_watchers.emplace_back();
        }
        return id;
    }

    static inline bool is_ar_kind(PredKind k) noexcept
    {
        return k == P_PARA || k == P_PERP || k == P_CONG || k == P_EQANGLE || k == P_EQRATIO;
    }

    void add_ar_for_fact(uint64_t key, const FastGeom &g)
    {
        const PredKind k = key_kind(key);
        if (k == P_PARA)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3);
            if (v0 != v1 && g.check_para_num(p0, p1, p2, p3))
            {
                const double rhs = std::round(g.slope[p0][p1] - g.slope[p2][p3]);
                sys_slope.add_equation({{v0, 1.0}, {v1, -1.0}}, rhs);
            }
        }
        else if (k == P_PERP)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3);
            if (v0 != v1 && g.check_perp_num(p0, p1, p2, p3))
            {
                const double rhs = std::round(2.0 * (g.slope[p0][p1] - g.slope[p2][p3])) * 0.5;
                sys_slope.add_equation({{v0, 1.0}, {v1, -1.0}}, rhs);
            }
        }
        else if (k == P_EQANGLE)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint8_t p4 = key_pt(key, 4), p5 = key_pt(key, 5), p6 = key_pt(key, 6), p7 = key_pt(key, 7);
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3), v2 = seg_var(p4, p5), v3 = seg_var(p6, p7);
            if (g.check_eqangle_num(p0, p1, p2, p3, p4, p5, p6, p7))
            {
                const double rhs = std::round(g.slope[p0][p1] - g.slope[p2][p3] - g.slope[p4][p5] + g.slope[p6][p7]);
                sys_slope.add_equation({{v0, 1.0}, {v1, -1.0}, {v2, -1.0}, {v3, 1.0}}, rhs);
            }
        }
        else if (k == P_CONG)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3);
            if (v0 != v1 && g.check_cong_num(p0, p1, p2, p3))
            {
                sys_dist.add_equation({{v0, 1.0}, {v1, -1.0}}, 0.0);
                sys_distlog.add_equation({{v0, 1.0}, {v1, -1.0}}, 0.0);
            }
        }
        else if (k == P_EQRATIO)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint8_t p4 = key_pt(key, 4), p5 = key_pt(key, 5), p6 = key_pt(key, 6), p7 = key_pt(key, 7);
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3), v2 = seg_var(p4, p5), v3 = seg_var(p6, p7);
            if (close_enough(g.dist[p0][p1] * g.dist[p6][p7], g.dist[p2][p3] * g.dist[p4][p5]))
                sys_distlog.add_equation({{v0, 1.0}, {v1, -1.0}, {v2, -1.0}, {v3, 1.0}}, 0.0);
        }
        else if (k == P_MIDP)
        {
            const uint8_t m = key_pt(key, 0), a = key_pt(key, 1), b = key_pt(key, 2);
            const uint16_t vam = seg_var(a, m), vmb = seg_var(m, b), vab = seg_var(a, b);
            sys_dist.add_equation({{vam, 1.0}, {vmb, -1.0}}, 0.0);
            sys_dist.add_equation({{vam, 2.0}, {vab, -1.0}}, 0.0);
            sys_distlog.add_equation({{vam, 1.0}, {vmb, -1.0}}, 0.0);
            sys_distlog.add_equation({{vam, 1.0}, {vab, -1.0}}, -std::log(2.0));
            const uint16_t sam = seg_var(a, m), smb = seg_var(m, b), sab = seg_var(a, b);
            sys_slope.add_equation({{sam, 1.0}, {sab, -1.0}}, std::round(g.slope[a][m] - g.slope[a][b]));
            sys_slope.add_equation({{smb, 1.0}, {sab, -1.0}}, std::round(g.slope[m][b] - g.slope[a][b]));
        }
        else if (k == P_COLL)
        {
            const uint8_t a = key_pt(key, 0), b = key_pt(key, 1), c = key_pt(key, 2);
            const uint16_t sab = seg_var(a, b), sbc = seg_var(b, c), sac = seg_var(a, c);
            sys_slope.add_equation({{sab, 1.0}, {sac, -1.0}}, std::round(g.slope[a][b] - g.slope[a][c]));
            sys_slope.add_equation({{sbc, 1.0}, {sac, -1.0}}, std::round(g.slope[b][c] - g.slope[a][c]));
            if (g.is_between(a, b, c))
                sys_dist.add_equation({{sab, 1.0}, {sbc, 1.0}, {sac, -1.0}}, 0.0);
            else if (g.is_between(b, a, c))
                sys_dist.add_equation({{sab, 1.0}, {sac, 1.0}, {sbc, -1.0}}, 0.0);
            else if (g.is_between(a, c, b))
                sys_dist.add_equation({{sac, 1.0}, {sbc, 1.0}, {sab, -1.0}}, 0.0);
        }
    }

    bool check_ar_fact(uint64_t key, const FastGeom &g) const
    {
        const PredKind k = key_kind(key);
        if (k == P_PARA)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            if (!g.check_para_num(p0, p1, p2, p3)) return false;
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3);
            const double rhs = std::round(g.slope[p0][p1] - g.slope[p2][p3]);
            return v0 == v1 || sys_slope.is_implied({{v0, 1.0}, {v1, -1.0}}, rhs);
        }
        if (k == P_PERP)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            if (!g.check_perp_num(p0, p1, p2, p3)) return false;
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3);
            const double rhs = std::round(2.0 * (g.slope[p0][p1] - g.slope[p2][p3])) * 0.5;
            return v0 != v1 && sys_slope.is_implied({{v0, 1.0}, {v1, -1.0}}, rhs);
        }
        if (k == P_EQANGLE)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint8_t p4 = key_pt(key, 4), p5 = key_pt(key, 5), p6 = key_pt(key, 6), p7 = key_pt(key, 7);
            if (!g.check_eqangle_num(p0, p1, p2, p3, p4, p5, p6, p7)) return false;
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3), v2 = seg_var(p4, p5), v3 = seg_var(p6, p7);
            const double rhs = std::round(g.slope[p0][p1] - g.slope[p2][p3] - g.slope[p4][p5] + g.slope[p6][p7]);
            return sys_slope.is_implied({{v0, 1.0}, {v1, -1.0}, {v2, -1.0}, {v3, 1.0}}, rhs);
        }
        if (k == P_CONG)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            if (!g.check_cong_num(p0, p1, p2, p3)) return false;
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3);
            if (v0 == v1) return true;
            return sys_dist.is_implied({{v0, 1.0}, {v1, -1.0}}, 0.0) ||
                   sys_distlog.is_implied({{v0, 1.0}, {v1, -1.0}}, 0.0);
        }
        if (k == P_EQRATIO)
        {
            const uint8_t p0 = key_pt(key, 0), p1 = key_pt(key, 1), p2 = key_pt(key, 2), p3 = key_pt(key, 3);
            const uint8_t p4 = key_pt(key, 4), p5 = key_pt(key, 5), p6 = key_pt(key, 6), p7 = key_pt(key, 7);
            if (!close_enough(g.dist[p0][p1] * g.dist[p6][p7], g.dist[p2][p3] * g.dist[p4][p5])) return false;
            const uint16_t v0 = seg_var(p0, p1), v1 = seg_var(p2, p3), v2 = seg_var(p4, p5), v3 = seg_var(p6, p7);
            return sys_distlog.is_implied({{v0, 1.0}, {v1, -1.0}, {v2, -1.0}, {v3, 1.0}}, 0.0);
        }
        return false;
    }

    void add_app_vec(const uint64_t *hyps, uint8_t n_hyps,
                     const uint64_t *concs, uint8_t n_concs,
                     uint32_t rule_idx = UINT32_MAX)
    {
        if (n_concs == 0 || n_concs > 16 || n_hyps > 32) return;
        uint32_t conc_ids[16];
        uint8_t nc = 0;
        bool all_conc_proved = true;
        for (uint8_t i = 0; i < n_concs; ++i)
        {
            const uint32_t cid = intern_fact(concs[i]);
            conc_ids[nc++] = cid;
            if (!fact_proved[cid]) all_conc_proved = false;
        }
        if (all_conc_proved) return;

        uint32_t hyp_ids[32];
        uint8_t nh = 0;
        uint8_t unp = 0;
        bool has_ar_hyp = false;
        for (uint8_t i = 0; i < n_hyps; ++i)
        {
            const uint64_t hk = hyps[i];
            const uint32_t hid = intern_fact(hk);
            // Deduplicate identical hypotheses so unproved count stays exact
            bool dup = false;
            for (uint8_t j = 0; j < nh; ++j)
                if (hyp_ids[j] == hid) { dup = true; break; }
            if (dup) continue;
            hyp_ids[nh++] = hid;
            if (!fact_proved[hid])
            {
                ++unp;
                if (is_ar_kind(key_kind(hk))) has_ar_hyp = true;
            }
        }
        const uint32_t app_id = static_cast<uint32_t>(apps.size());
        const uint32_t h_off = static_cast<uint32_t>(app_pool.size());
        for (uint8_t i = 0; i < nh; ++i) app_pool.push_back(hyp_ids[i]);
        const uint32_t c_off = static_cast<uint32_t>(app_pool.size());
        for (uint8_t i = 0; i < nc; ++i) app_pool.push_back(conc_ids[i]);
        apps.push_back(FastApp{h_off, c_off, rule_idx, nh, nc, unp, 0});
        for (uint8_t i = 0; i < nh; ++i)
        {
            if (!fact_proved[hyp_ids[i]])
                fact_watchers[hyp_ids[i]].push_back(app_id);
        }
        if (unp == 0 || has_ar_hyp)
        {
            ar_check_apps.push_back(app_id);
        }
    }

    void add_app(std::initializer_list<uint64_t> hyps, std::initializer_list<uint64_t> concs)
    {
        add_app_vec(hyps.begin(), static_cast<uint8_t>(hyps.size()),
                    concs.begin(), static_cast<uint8_t>(concs.size()), UINT32_MAX);
    }

    static inline uint64_t replace_pt_in_key(uint64_t key, uint8_t from, uint8_t to, bool &changed) noexcept
    {
        changed = false;
        const PredKind k = key_kind(key);
        uint8_t p[8];
        int arity = 0;
        switch (k)
        {
        case P_EQPOINT: arity = 2; break;
        case P_COLL: case P_MIDP: arity = 3; break;
        case P_PARA: case P_PERP: case P_CONG: case P_CYCLIC: case P_CIRCLE: arity = 4; break;
        case P_SIMTRI: case P_SIMTRIR: case P_CONTRI: case P_CONTRIR: arity = 6; break;
        case P_EQANGLE: case P_EQRATIO: arity = 8; break;
        default: return key;
        }
        for (int i = 0; i < arity; ++i)
        {
            p[i] = key_pt(key, i);
            if (p[i] == from) { p[i] = to; changed = true; }
        }
        if (!changed) return key;
        switch (k)
        {
        case P_EQPOINT: return p[0] == p[1] ? 0 : k_eqpoint(p[0], p[1]);
        case P_COLL: return (p[0] == p[1] || p[1] == p[2] || p[0] == p[2]) ? 0 : k_coll(p[0], p[1], p[2]);
        case P_MIDP: return (p[0] == p[1] || p[1] == p[2] || p[0] == p[2]) ? 0 : k_midp(p[0], p[1], p[2]);
        case P_PARA: return (p[0] == p[1] || p[2] == p[3]) ? 0 : k_para(p[0], p[1], p[2], p[3]);
        case P_PERP: return (p[0] == p[1] || p[2] == p[3]) ? 0 : k_perp(p[0], p[1], p[2], p[3]);
        case P_CONG: return (p[0] == p[1] || p[2] == p[3]) ? 0 : k_cong(p[0], p[1], p[2], p[3]);
        case P_CYCLIC:
            if (p[0] == p[1] || p[0] == p[2] || p[0] == p[3] || p[1] == p[2] || p[1] == p[3] || p[2] == p[3]) return 0;
            return k_cyclic(p[0], p[1], p[2], p[3]);
        case P_CIRCLE:
            if (p[0] == p[1] || p[0] == p[2] || p[0] == p[3] || p[1] == p[2] || p[1] == p[3] || p[2] == p[3]) return 0;
            return k_circle(p[0], p[1], p[2], p[3]);
        case P_SIMTRI: case P_SIMTRIR: case P_CONTRI: case P_CONTRIR:
            return k_tri2(k, p[0], p[1], p[2], p[3], p[4], p[5]);
        case P_EQANGLE:
            if (p[0] == p[1] || p[2] == p[3] || p[4] == p[5] || p[6] == p[7]) return 0;
            return k_eqangle(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        case P_EQRATIO:
            if (p[0] == p[1] || p[2] == p[3] || p[4] == p[5] || p[6] == p[7]) return 0;
            return k_eqratio(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        default: return 0;
        }
    }

    void prove_fact(uint32_t fid, const FastGeom &g, std::vector<uint32_t> &queue)
    {
        if (fact_proved[fid]) return;
        fact_proved[fid] = 1;
        const uint64_t key = fact_keys[fid];
        add_ar_for_fact(key, g);
        queue.push_back(fid);
        if (key_kind(key) == P_EQPOINT)
        {
            const uint8_t p = key_pt(key, 0), q = key_pt(key, 1);
            if (p != q && g.is_close(p, q))
            {
                bool seen = false;
                for (const auto &ep : eq_pairs)
                    if (ep.first == p && ep.second == q) { seen = true; break; }
                if (!seen)
                {
                    eq_pairs.emplace_back(p, q);
                    const size_t n_existing = fact_keys.size();
                    for (size_t i = 0; i < n_existing; ++i)
                    {
                        if (!fact_proved[i]) continue;
                        const uint64_t ek = fact_keys[i];
                        bool ch = false;
                        uint64_t nk1 = replace_pt_in_key(ek, p, q, ch);
                        if (ch && nk1 != 0) prove_fact(intern_fact(nk1), g, queue);
                        uint64_t nk2 = replace_pt_in_key(ek, q, p, ch);
                        if (ch && nk2 != 0) prove_fact(intern_fact(nk2), g, queue);
                    }
                }
            }
        }
        else if (!eq_pairs.empty())
        {
            const size_t n_eq = eq_pairs.size();
            for (size_t ei = 0; ei < n_eq; ++ei)
            {
                const uint8_t p = eq_pairs[ei].first, q = eq_pairs[ei].second;
                bool ch = false;
                uint64_t nk1 = replace_pt_in_key(key, p, q, ch);
                if (ch && nk1 != 0) prove_fact(intern_fact(nk1), g, queue);
                uint64_t nk2 = replace_pt_in_key(key, q, p, ch);
                if (ch && nk2 != 0) prove_fact(intern_fact(nk2), g, queue);
            }
        }
    }

    bool goals_solved(const std::vector<uint32_t> &goal_ids, const FastGeom &g) const
    {
        if (goal_ids.empty()) return false;
        for (uint32_t gid : goal_ids)
        {
            if (!fact_proved[gid] && !check_ar_fact(fact_keys[gid], g))
                return false;
        }
        return true;
    }

    bool run_closure(const FastGeom &g, const std::vector<uint32_t> &goal_ids,
                     std::vector<uint32_t> &queue, int max_rounds,
                     const std::chrono::steady_clock::time_point &deadline, bool has_deadline)
    {
        // Fire any 0-unproved apps immediately
        for (uint32_t aid : ar_check_apps)
        {
            auto &app = apps[aid];
            if (app.state == 0 && app.unproved == 0)
            {
                app.state = 1;
                if (app.rule_idx != UINT32_MAX) fired_custom_rules.push_back(app.rule_idx);
                for (uint8_t c = 0; c < app.n_conc; ++c)
                    prove_fact(app_pool[app.conc_off + c], g, queue);
            }
        }

        uint32_t last_rev_s = UINT32_MAX, last_rev_d = UINT32_MAX, last_rev_l = UINT32_MAX;
        for (int round = 0; round < max_rounds; ++round)
        {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) return false;
            // 1. Event-driven DD propagation
            size_t q_head = 0;
            while (q_head < queue.size())
            {
                const uint32_t fid = queue[q_head++];
                for (uint32_t aid : fact_watchers[fid])
                {
                    auto &app = apps[aid];
                    if (app.state != 0) continue;
                    if (app.unproved > 0) --app.unproved;
                    if (app.unproved == 0)
                    {
                        app.state = 1;
                        if (app.rule_idx != UINT32_MAX) fired_custom_rules.push_back(app.rule_idx);
                        for (uint8_t c = 0; c < app.n_conc; ++c)
                            prove_fact(app_pool[app.conc_off + c], g, queue);
                    }
                }
            }
            queue.clear();
            if (goals_solved(goal_ids, g)) return true;

            // 2. AR check on apps with unproved AR hypotheses (only if AR revisions changed)
            const uint32_t rs = sys_slope.revision, rd = sys_dist.revision, rl = sys_distlog.revision;
            if (rs == last_rev_s && rd == last_rev_d && rl == last_rev_l) break;
            last_rev_s = rs; last_rev_d = rd; last_rev_l = rl;

            size_t w = 0;
            bool any_new = false;
            for (size_t idx = 0; idx < ar_check_apps.size(); ++idx)
            {
                if ((idx & 255u) == 0u && has_deadline && std::chrono::steady_clock::now() >= deadline)
                    return false;
                const uint32_t aid = ar_check_apps[idx];
                auto &app = apps[aid];
                if (app.state != 0) continue;
                bool all_conc = true;
                for (uint8_t c = 0; c < app.n_conc; ++c)
                    if (!fact_proved[app_pool[app.conc_off + c]]) { all_conc = false; break; }
                if (all_conc) { app.state = 2; continue; }

                // Skip AR check if any non-AR hyp is still unproved!
                bool blocked_non_ar = false;
                for (uint8_t h = 0; h < app.n_hyp; ++h)
                {
                    const uint32_t hid = app_pool[app.hyp_off + h];
                    if (!fact_proved[hid] && !is_ar_kind(key_kind(fact_keys[hid])))
                    {
                        blocked_non_ar = true;
                        break;
                    }
                }
                if (blocked_non_ar)
                {
                    ar_check_apps[w++] = aid;
                    continue;
                }

                bool still_has_ar = false;
                for (uint8_t h = 0; h < app.n_hyp; ++h)
                {
                    const uint32_t hid = app_pool[app.hyp_off + h];
                    if (fact_proved[hid]) continue;
                    if (check_ar_fact(fact_keys[hid], g))
                    {
                        prove_fact(hid, g, queue);
                        any_new = true;
                    }
                    else
                    {
                        still_has_ar = true;
                        break; // cannot fire this round
                    }
                }
                if (app.state == 0 && still_has_ar) ar_check_apps[w++] = aid;
            }
            ar_check_apps.resize(w);
            if (!any_new) break;
        }
        return goals_solved(goal_ids, g);
    }
};

// Emit builtin rules for a pair of similar/congruent triangles
inline void emit_simtri_pair(FastState &st, const FastGeom &g,
                             uint8_t a, uint8_t b, uint8_t c,
                             uint8_t d, uint8_t e, uint8_t f, bool sameclock,
                             bool allow_simtri = true, bool allow_contri = true)
{
    const PredKind sk = sameclock ? P_SIMTRI : P_SIMTRIR;
    const uint64_t rel = k_tri2(sk, a, b, c, d, e, f);
    const uint64_t r_abbc = k_eqratio(a, b, b, c, d, e, e, f);
    const uint64_t r_abac = k_eqratio(a, b, a, c, d, e, d, f);
    const uint64_t r_bcac = k_eqratio(b, c, a, c, e, f, d, f);
    const uint64_t ang_abc = sameclock ? k_eqangle(b, a, b, c, e, d, e, f) : k_eqangle(b, a, b, c, e, f, e, d);
    const uint64_t ang_bca = sameclock ? k_eqangle(c, b, c, a, f, e, f, d) : k_eqangle(c, b, c, a, f, d, f, e);
    const uint64_t ang_cab = sameclock ? k_eqangle(a, c, a, b, d, f, d, e) : k_eqangle(a, c, a, b, d, e, d, f);

    if (allow_simtri)
    {
        if (sameclock ? st.flags.r52 : st.flags.r53)
            st.add_app({rel}, {r_abbc, r_abac, r_bcac, ang_abc, ang_bca}); // r52/r53
        if (sameclock ? st.flags.r34 : st.flags.r35)
            st.add_app({ang_abc, ang_bca}, {rel}); // r34/r35
        if (sameclock ? st.flags.r60 : st.flags.r61)
            st.add_app({r_abbc, r_abac}, {rel}); // r60/r61
        if (sameclock ? st.flags.r62 : st.flags.r63)
        {
            st.add_app({r_abbc, ang_abc}, {rel}); // r62/r63
            st.add_app({r_abac, ang_cab}, {rel});
            st.add_app({r_bcac, ang_bca}, {rel});
        }
    }

    if (allow_contri &&
        close_enough(g.dist[a][b], g.dist[d][e]) &&
        close_enough(g.dist[b][c], g.dist[e][f]) &&
        close_enough(g.dist[a][c], g.dist[d][f]))
    {
        const PredKind ck = sameclock ? P_CONTRI : P_CONTRIR;
        const uint64_t cong_rel = k_tri2(ck, a, b, c, d, e, f);
        const uint64_t c_ab = k_cong(a, b, d, e);
        const uint64_t c_bc = k_cong(b, c, e, f);
        const uint64_t c_ac = k_cong(a, c, d, f);
        st.add_app({cong_rel}, {c_ab, c_bc, c_ac, ang_abc, ang_bca, ang_cab}); // r103/r104
        st.add_app({rel, c_ab}, {cong_rel}); // r101/r102
        st.add_app({rel, c_bc}, {cong_rel});
        st.add_app({rel, c_ac}, {cong_rel});
        if (sameclock ? st.flags.r110 : st.flags.r111)
            st.add_app({c_ab, c_bc, c_ac}, {cong_rel}); // r110/r111
        if (sameclock ? st.flags.r112 : st.flags.r113)
        {
            st.add_app({c_ab, c_bc, ang_abc}, {cong_rel}); // r112/r113
            st.add_app({c_ab, c_ac, ang_cab}, {cong_rel});
            st.add_app({c_bc, c_ac, ang_bca}, {cong_rel});
        }
    }
}

inline void emit_between(FastState &st, const FastGeom &g, uint8_t a, uint8_t m, uint8_t b, double ratio)
{
    const uint64_t col = k_coll(a, m, b);
    st.add_app({k_para(a, m, m, b)}, {col}); // r28
    st.add_app({k_para(a, m, a, b)}, {col});
    st.add_app({k_para(m, b, a, b)}, {col});
    st.add_app({col}, {k_para(a, m, m, b), k_para(a, m, a, b), k_para(m, b, a, b)}); // r82
    if (close_enough(ratio, 0.5))
    {
        const uint64_t mp = k_midp(m, a, b);
        const uint64_t cg = k_cong(a, m, m, b);
        st.add_app({mp}, {col, cg}); // r56
        st.add_app({col, cg}, {mp}); // r54
    }
}

inline void emit_eqratio_colls(FastState &st, const FastGeom &g,
                               const std::array<uint8_t, 3> &l, const std::array<uint8_t, 3> &r)
{
    const uint64_t cl = k_coll(l[0], l[1], l[2]);
    const uint64_t cr = k_coll(r[0], r[1], r[2]);
    const uint64_t er0 = k_eqratio(l[0], l[1], l[1], l[2], r[0], r[1], r[1], r[2]);
    const uint64_t er1 = k_eqratio(l[0], l[1], l[0], l[2], r[0], r[1], r[0], r[2]);
    const uint64_t er2 = k_eqratio(l[1], l[2], l[0], l[2], r[1], r[2], r[0], r[2]);
    if (st.flags.r105)
    {
        st.add_app({cl, cr, er0}, {er1, er2}); // r105 / r29
        st.add_app({cl, cr, er1}, {er0, er2});
        st.add_app({cl, cr, er2}, {er0, er1});
    }
    // Thales with common vertex
    auto thales_common = [&](uint8_t o, uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
        if (g.is_coll(o, a, c)) return;
        if (!g.check_para_num(a, c, b, d)) return;
        const uint64_t pa = k_para(a, c, b, d);
        const uint64_t er = k_eqratio(o, a, o, b, o, c, o, d);
        st.add_app({k_coll(o, a, b), k_coll(o, c, d), pa}, {er}); // r07
        if (st.flags.r27)
            st.add_app({k_coll(o, a, b), k_coll(o, c, d), er}, {pa}); // r27
    };
    if (l[0] == r[0]) thales_common(l[0], l[1], l[2], r[1], r[2]);
    else if (l[1] == r[1]) thales_common(l[1], l[0], l[2], r[0], r[2]);
    else if (l[2] == r[2]) thales_common(l[2], l[0], l[1], r[0], r[1]);
    // r41 & r42: Thales III & IV (3 parallel lines cutting two transversals)
    auto thales_para3 = [&](uint8_t a0, uint8_t a1, uint8_t a2, uint8_t b0, uint8_t b1, uint8_t b2) {
        if (a0 == b0 || a1 == b1 || a2 == b2) return;
        if (g.is_coll(a0, b0, a1)) return;
        if (!g.check_para_num(a0, b0, a1, b1) || !g.check_para_num(a1, b1, a2, b2)) return;
        const uint64_t p01 = k_para(a0, b0, a1, b1);
        const uint64_t p12 = k_para(a1, b1, a2, b2);
        const uint64_t p02 = k_para(a0, b0, a2, b2);
        const uint64_t e0 = k_eqratio(a0, a1, a1, a2, b0, b1, b1, b2);
        const uint64_t e1 = k_eqratio(a0, a1, a0, a2, b0, b1, b0, b2);
        if (st.flags.r41)
        {
            st.add_app({cl, cr, p12, e1}, {p01}); // r41
            st.add_app({cl, cr, p01, e1}, {p12});
            st.add_app({cl, cr, p02, e1}, {p01, p12});
        }
        st.add_app({cl, cr, p01, p12}, {e0, e1}); // r42
        st.add_app({cl, cr, p01, p02}, {e0, e1});
        st.add_app({cl, cr, p12, p02}, {e0, e1});
    };
    thales_para3(l[0], l[1], l[2], r[0], r[1], r[2]);
    if (close_enough(g.dist[l[0]][l[1]], g.dist[l[1]][l[2]]))
        thales_para3(l[0], l[1], l[2], r[2], r[1], r[0]);
}

inline void emit_bisector_check(FastState &st, const FastGeom &g, uint8_t v, uint8_t a, uint8_t d, uint8_t c)
{
    if (v == a || v == d || v == c || g.is_coll(v, a, c)) return;
    if (!g.check_eqangle_num(v, a, v, d, v, d, v, c)) return;
    if (!close_enough(g.dist[d][a] * g.dist[v][c], g.dist[d][c] * g.dist[v][a])) return;
    const uint64_t col = k_coll(a, d, c);
    const uint64_t ea = k_eqangle(v, a, v, d, v, d, v, c);
    const uint64_t er = k_eqratio(d, a, d, c, v, a, v, c);
    st.add_app({col, er}, {ea}); // r11
    st.add_app({col, ea}, {er}); // r12
}

inline void emit_incenter_check(FastState &st, const FastGeom &g, uint8_t i, uint8_t a, uint8_t b, uint8_t c)
{
    const double abc = g.area2(a, b, c);
    const double scale = std::max({1.0, g.dist[a][b], g.dist[b][c], g.dist[a][c]});
    if (std::fabs(abc) < 1e-5 * scale * scale) return;
    // Fast pre-filter: incenter/excenter has equal perpendicular distances to all 3 sidelines!
    const double s1 = g.area2(a, b, i), s2 = g.area2(b, c, i), s3 = g.area2(c, a, i);
    if (std::fabs(s1) < 1e-6 || std::fabs(s2) < 1e-6 || std::fabs(s3) < 1e-6) return;
    const double d1 = std::fabs(s1) / g.dist[a][b];
    const double d2 = std::fabs(s2) / g.dist[b][c];
    if (!close_enough(d1, d2)) return;
    const double d3 = std::fabs(s3) / g.dist[c][a];
    if (!close_enough(d1, d3)) return;
    if (!g.check_eqangle_num(a, b, a, i, a, i, a, c)) return;
    if (!g.check_eqangle_num(b, a, b, i, b, i, b, c)) return;
    if (!g.check_eqangle_num(c, a, c, i, c, i, c, b)) return;
    const uint64_t ea = k_eqangle(a, b, a, i, a, i, a, c);
    const uint64_t eb = k_eqangle(b, a, b, i, b, i, b, c);
    const uint64_t ec = k_eqangle(c, a, c, i, c, i, c, b);
    st.add_app({ea, eb}, {ec}); // r46
    st.add_app({ea, ec}, {eb});
    st.add_app({eb, ec}, {ea});
}

inline void emit_cyclic(FastState &st, const FastGeom &g, uint8_t a, uint8_t b, uint8_t c, uint8_t d)
{
    if (!g.check_cyclic_num(a, b, c, d)) return;
    const uint64_t cyc = k_cyclic(a, b, c, d);
    const uint64_t e1 = k_eqangle(a, c, a, d, b, c, b, d);
    const uint64_t e2 = k_eqangle(a, b, a, d, c, b, c, d);
    const uint64_t e3 = k_eqangle(a, b, a, c, d, b, d, c);
    st.add_app({e1}, {cyc}); // r04
    st.add_app({e2}, {cyc});
    st.add_app({e3}, {cyc});
    st.add_app({cyc}, {e1, e2, e3}); // r03
}

inline void match_base(FastState &st, const FastGeom &g,
                       bool allow_simtri = true, bool allow_contri = true,
                       bool allow_circle_pred = false)
{
    const int n = g.n;
    // 1. Similar/Congruent triangles
    using TriItem = std::tuple<double, double, std::array<uint8_t, 3>>;
    st.base_tris.clear();
    if (allow_simtri || allow_contri)
    {
    st.base_tris.reserve(n * n * n / 4);
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b)
        {
            if (a == b || g.is_close(a, b)) continue;
            const double ab = g.dist[a][b];
            for (int c = 0; c < n; ++c)
            {
                if (c == a || c == b || g.is_close(a, c) || g.is_coll(a, b, c)) continue;
                const double ac = g.dist[a][c], bc = g.dist[b][c];
                if (ab > (1.0 + FAST_REL_TOL) * bc || bc > (1.0 + FAST_REL_TOL) * ac) continue;
                st.base_tris.emplace_back(ab / ac, ab / bc, std::array<uint8_t, 3>{(uint8_t)a, (uint8_t)b, (uint8_t)c});
            }
        }
    std::sort(st.base_tris.begin(), st.base_tris.end(), [](const TriItem &x, const TriItem &y) {
        return std::get<0>(x) < std::get<0>(y);
    });
    auto match_tri_bucket = [&](size_t beg, size_t end) {
        for (size_t i = beg; i + 1 < end; ++i)
        {
            const auto &ti = std::get<2>(st.base_tris[i]);
            const double ai = g.area2(ti[0], ti[1], ti[2]);
            for (size_t j = i + 1; j < end; ++j)
            {
                const auto &tj = std::get<2>(st.base_tris[j]);
                const bool sc = (ai > 0.0) == (g.area2(tj[0], tj[1], tj[2]) > 0.0);
                emit_simtri_pair(st, g, ti[0], ti[1], ti[2], tj[0], tj[1], tj[2], sc, allow_simtri, allow_contri);
            }
        }
    };
    if (!st.base_tris.empty())
    {
        size_t b0 = 0;
        for (size_t i = 1; i <= st.base_tris.size(); ++i)
        {
            if (i == st.base_tris.size() || !close_enough(std::get<0>(st.base_tris[i - 1]), std::get<0>(st.base_tris[i])))
            {
                if (i - b0 >= 2)
                {
                    std::sort(st.base_tris.begin() + b0, st.base_tris.begin() + i,
                              [](const TriItem &x, const TriItem &y) { return std::get<1>(x) < std::get<1>(y); });
                    size_t b1 = b0;
                    for (size_t j = b0 + 1; j <= i; ++j)
                    {
                        if (j == i || !close_enough(std::get<1>(st.base_tris[j - 1]), std::get<1>(st.base_tris[j])))
                        {
                            if (j - b1 >= 2) match_tri_bucket(b1, j);
                            b1 = j;
                        }
                    }
                }
                b0 = i;
            }
        }
    }
    }

    // 2. Betweens / midpoints / eqratio
    st.base_betweens.clear();
    for (int r = 0; r < n; ++r)
        for (int l = 0; l < n; ++l)
            for (int m = 0; m < n; ++m)
            {
                if (!g.is_between(l, m, r)) continue;
                const double dl = g.dist[l][m], dr = g.dist[m][r];
                if (dl <= (1.0 + FAST_REL_TOL) * dr)
                {
                    const double rat = dl / (dl + dr);
                    st.base_betweens.emplace_back(rat, std::array<uint8_t, 3>{(uint8_t)l, (uint8_t)m, (uint8_t)r});
                    emit_between(st, g, l, m, r, rat);
                }
            }
    std::sort(st.base_betweens.begin(), st.base_betweens.end(),
              [](const auto &x, const auto &y) { return std::get<0>(x) < std::get<0>(y); });
    if (!st.base_betweens.empty())
    {
        size_t beg = 0;
        for (size_t i = 1; i <= st.base_betweens.size(); ++i)
        {
            if (i == st.base_betweens.size() ||
                !close_enough(std::get<0>(st.base_betweens[i - 1]), std::get<0>(st.base_betweens[i])))
            {
                for (size_t u = beg; u < i; ++u)
                    for (size_t v = u + 1; v < i; ++v)
                        emit_eqratio_colls(st, g, std::get<1>(st.base_betweens[u]), std::get<1>(st.base_betweens[v]));
                beg = i;
            }
        }
    }

    // 3. Circles (isosceles r110/r111 + circumcenter r19/r49/r50/r72)
    for (int o = 0; o < n; ++o)
    {
        std::vector<std::pair<double, uint8_t>> pts;
        pts.reserve(n);
        for (int p = 0; p < n; ++p)
            if (p != o && !g.is_close(o, p)) pts.emplace_back(g.dist[o][p], (uint8_t)p);
        std::sort(pts.begin(), pts.end());
        size_t beg = 0;
        for (size_t i = 1; i <= pts.size(); ++i)
        {
            if (i == pts.size() || !close_enough(pts[i - 1].first, pts[i].first))
            {
                for (size_t u = beg; u < i; ++u)
                    for (size_t v = u + 1; v < i; ++v)
                    {
                        const uint8_t a = pts[u].second, b = pts[v].second;
                        if (!g.is_coll(o, a, b))
                        {
                            const uint64_t cg = k_cong(o, a, o, b);
                            const uint64_t ea = k_eqangle(a, o, a, b, b, a, b, o);
                            st.add_app({cg}, {ea}); // r111
                            st.add_app({ea}, {cg}); // r110
                        }
                        else if (g.is_between(a, o, b))
                        {
                            // Right triangle hypotenuse is diameter (r19)
                            for (size_t w = beg; w < i; ++w)
                            {
                                if (w == u || w == v) continue;
                                const uint8_t c = pts[w].second;
                                if (g.check_perp_num(a, c, b, c))
                                {
                                    st.add_app({k_perp(a, c, b, c), k_midp(o, a, b)}, {k_cong(o, a, o, c)});
                                    st.add_app({k_cong(o, a, o, c), k_midp(o, a, b)}, {k_perp(a, c, b, c)});
                                }
                            }
                        }
                    }
                if (allow_circle_pred && i - beg >= 3)
                {
                    for (size_t u = beg; u < i; ++u)
                        for (size_t v = u + 1; v < i; ++v)
                            for (size_t w = v + 1; w < i; ++w)
                            {
                                const uint8_t p0 = pts[u].second, p1 = pts[v].second, p2 = pts[w].second;
                                const uint64_t cir = k_circle(o, p0, p1, p2);
                                const uint64_t c01 = k_cong(o, p0, o, p1);
                                const uint64_t c02 = k_cong(o, p0, o, p2);
                                const uint64_t c12 = k_cong(o, p1, o, p2);
                                st.add_app({c01, c02}, {cir}); // r72
                                st.add_app({cir}, {c01, c02, c12}); // r73
                            }
                }
                if (i - beg >= 4)
                {
                    for (size_t u = beg; u < i; ++u)
                        for (size_t v = u + 1; v < i; ++v)
                            for (size_t w = v + 1; w < i; ++w)
                                for (size_t x = w + 1; x < i; ++x)
                                {
                                    const uint8_t p0 = pts[u].second, p1 = pts[v].second, p2 = pts[w].second, p3 = pts[x].second;
                                    const uint64_t cyc = k_cyclic(p0, p1, p2, p3);
                                    const uint64_t c01 = k_cong(o, p0, o, p1);
                                    const uint64_t c02 = k_cong(o, p0, o, p2);
                                    const uint64_t c03 = k_cong(o, p0, o, p3);
                                    const uint64_t c12 = k_cong(o, p1, o, p2);
                                    const uint64_t c13 = k_cong(o, p1, o, p3);
                                    const uint64_t c23 = k_cong(o, p2, o, p3);
                                    st.add_app({c01, c02, c03}, {cyc});
                                    // r49: circumcenter of cyclic quad
                                    st.add_app({cyc, c01, c02}, {c03});
                                    st.add_app({cyc, c01, c03}, {c02});
                                    st.add_app({cyc, c02, c03}, {c01});
                                    st.add_app({cyc, c12, c13}, {c01});
                                    // r50: center of cyclic from two non-parallel equal chords
                                    if (!g.check_para_num(p0, p1, p2, p3)) st.add_app({cyc, c01, c23}, {c02});
                                    if (!g.check_para_num(p0, p2, p1, p3)) st.add_app({cyc, c02, c13}, {c01});
                                    if (!g.check_para_num(p0, p3, p1, p2)) st.add_app({cyc, c03, c12}, {c01});
                                }
                }
                beg = i;
            }
        }
    }

    // 4. Cyclic quads (all 4-tuples)
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            for (int c = b + 1; c < n; ++c)
                for (int d = c + 1; d < n; ++d)
                    emit_cyclic(st, g, a, b, c, d);

    // 5. Orthocenters (r43) + Incenters (r46)
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            for (int c = b + 1; c < n; ++c)
                for (int d = c + 1; d < n; ++d)
                {
                    if (g.check_perp_num(a, b, c, d) && g.check_perp_num(a, c, b, d) && g.check_perp_num(a, d, b, c))
                    {
                        const uint64_t p1 = k_perp(a, b, c, d), p2 = k_perp(a, c, b, d), p3 = k_perp(a, d, b, c);
                        st.add_app({p1, p2}, {p3});
                        st.add_app({p1, p3}, {p2});
                        st.add_app({p2, p3}, {p1});
                    }
                    emit_incenter_check(st, g, a, b, c, d);
                    emit_incenter_check(st, g, b, a, c, d);
                    emit_incenter_check(st, g, c, a, b, d);
                    emit_incenter_check(st, g, d, a, b, c);
                }

    // 6. Angle bisectors (r11/r12) over collinear betweens
    for (const auto &bt : st.base_betweens)
    {
        const auto &t = std::get<1>(bt);
        for (int v = 0; v < n; ++v)
        {
            emit_bisector_check(st, g, v, t[0], t[1], t[2]);
            emit_bisector_check(st, g, v, t[1], t[0], t[2]);
            emit_bisector_check(st, g, v, t[0], t[2], t[1]);
        }
    }

    // 7. Coincident points (r107, r108, r109)
    if (st.flags.r107 || st.flags.r108 || st.flags.r109)
    for (int p = 0; p < n; ++p)
        for (int q = p + 1; q < n; ++q)
        {
            if (!g.is_close(p, q)) continue;
            const uint64_t eq = k_eqpoint(p, q);
            std::vector<uint8_t> others;
            for (int x = 0; x < n; ++x)
            {
                if (x == p || x == q || g.is_close(x, p)) continue;
                others.push_back(static_cast<uint8_t>(x));
                // r108: eqpoint(p, q) -> cong(x, p, x, q), para(x, p, x, q)
                if (st.flags.r108)
                    st.add_app({eq}, {k_cong(x, p, x, q), k_para(x, p, x, q)});
            }
            // Collect lines (a, b) passing through p & q
            std::vector<std::pair<uint8_t, uint8_t>> lines;
            for (size_t i = 0; i < others.size(); ++i)
                for (size_t j = i + 1; j < others.size(); ++j)
                {
                    const uint8_t a = others[i], b = others[j];
                    if (g.is_close(a, b) || !g.is_coll(p, a, b)) continue;
                    lines.emplace_back(a, b);
                    // r109: same ratio on line -> eqpoint
                    if (st.flags.r109)
                        st.add_app({k_coll(a, p, b), k_coll(a, q, b), k_cong(a, p, a, q), k_cong(b, p, b, q)}, {eq});
                }
            // r107: two non-parallel lines determine a unique point
            if (st.flags.r107)
            {
                for (size_t i = 0; i < lines.size(); ++i)
                    for (size_t j = i + 1; j < lines.size(); ++j)
                    {
                        const auto [a, b] = lines[i];
                        const auto [c, d] = lines[j];
                        if (g.check_para_num(a, b, c, d)) continue;
                        st.add_app({k_coll(p, a, b), k_coll(q, a, b), k_coll(p, c, d), k_coll(q, c, d)}, {eq});
                    }
                // r107 via para(x, p, x, q) from two non-collinear points x, y
                for (size_t i = 0; i < others.size(); ++i)
                    for (size_t j = i + 1; j < others.size(); ++j)
                    {
                        const uint8_t x = others[i], y = others[j];
                        if (g.is_coll(p, x, y)) continue;
                        st.add_app({k_para(x, p, x, q), k_para(y, p, y, q)}, {eq});
                        for (const auto &[a, b] : lines)
                        {
                            if (!g.is_coll(x, a, b))
                                st.add_app({k_para(x, p, x, q), k_coll(p, a, b), k_coll(q, a, b)}, {eq});
                        }
                    }
            }
        }
}

inline void match_incremental(FastState &st, const FastGeom &g, int B, bool allow_circle_pred = false)
{
    const int n = B + 1;
    // 1. Incremental similar/congruent triangles touching B
    using TriItem = std::tuple<double, double, std::array<uint8_t, 3>>;
    std::vector<TriItem> new_tris;
    new_tris.reserve(B * B);
    auto try_tri = [&](int a, int b, int c) {
        if (g.is_close(a, b) || g.is_close(a, c) || g.is_coll(a, b, c)) return;
        const double ab = g.dist[a][b], ac = g.dist[a][c], bc = g.dist[b][c];
        if (ab > (1.0 + FAST_REL_TOL) * bc || bc > (1.0 + FAST_REL_TOL) * ac) return;
        new_tris.emplace_back(ab / ac, ab / bc, std::array<uint8_t, 3>{(uint8_t)a, (uint8_t)b, (uint8_t)c});
    };
    for (int i = 0; i < B; ++i)
        for (int j = 0; j < B; ++j)
        {
            if (i == j) continue;
            try_tri(B, i, j);
            try_tri(i, B, j);
            try_tri(i, j, B);
        }
    std::sort(new_tris.begin(), new_tris.end(), [](const TriItem &x, const TriItem &y) {
        return std::get<0>(x) < std::get<0>(y);
    });
    if (!new_tris.empty())
    {
        size_t b0 = 0;
        for (size_t i = 1; i <= new_tris.size(); ++i)
        {
            if (i == new_tris.size() || !close_enough(std::get<0>(new_tris[i - 1]), std::get<0>(new_tris[i])))
            {
                if (i - b0 >= 2)
                {
                    std::sort(new_tris.begin() + b0, new_tris.begin() + i,
                              [](const TriItem &x, const TriItem &y) { return std::get<1>(x) < std::get<1>(y); });
                    size_t b1 = b0;
                    for (size_t j = b0 + 1; j <= i; ++j)
                    {
                        if (j == i || !close_enough(std::get<1>(new_tris[j - 1]), std::get<1>(new_tris[j])))
                        {
                            for (size_t u = b1; u + 1 < j; ++u)
                            {
                                const auto &tu = std::get<2>(new_tris[u]);
                                const double au = g.area2(tu[0], tu[1], tu[2]);
                                for (size_t v = u + 1; v < j; ++v)
                                {
                                    const auto &tv = std::get<2>(new_tris[v]);
                                    emit_simtri_pair(st, g, tu[0], tu[1], tu[2], tv[0], tv[1], tv[2], (au > 0.0) == (g.area2(tv[0], tv[1], tv[2]) > 0.0));
                                }
                            }
                            b1 = j;
                        }
                    }
                }
                b0 = i;
            }
        }
        size_t lo = 0;
        for (const auto &nt : new_tris)
        {
            const double nr0 = std::get<0>(nt), nr1 = std::get<1>(nt);
            const auto &tn = std::get<2>(nt);
            const double an = g.area2(tn[0], tn[1], tn[2]);
            while (lo < st.base_tris.size() && std::get<0>(st.base_tris[lo]) < nr0 && !close_enough(std::get<0>(st.base_tris[lo]), nr0))
                ++lo;
            for (size_t k = lo; k < st.base_tris.size(); ++k)
            {
                const double br0 = std::get<0>(st.base_tris[k]);
                if (br0 > nr0 && !close_enough(br0, nr0)) break;
                if (!close_enough(std::get<1>(st.base_tris[k]), nr1)) continue;
                const auto &tb = std::get<2>(st.base_tris[k]);
                emit_simtri_pair(st, g, tb[0], tb[1], tb[2], tn[0], tn[1], tn[2], (an > 0.0) == (g.area2(tb[0], tb[1], tb[2]) > 0.0));
            }
        }
    }

    // 2. Incremental betweens touching B
    std::vector<std::tuple<double, std::array<uint8_t, 3>>> new_betweens;
    auto try_bet = [&](int l, int m, int r) {
        if (!g.is_between(l, m, r)) return;
        const double dl = g.dist[l][m], dr = g.dist[m][r];
        if (dl <= (1.0 + FAST_REL_TOL) * dr)
        {
            const double rat = dl / (dl + dr);
            new_betweens.emplace_back(rat, std::array<uint8_t, 3>{(uint8_t)l, (uint8_t)m, (uint8_t)r});
            emit_between(st, g, l, m, r, rat);
        }
    };
    for (int i = 0; i < B; ++i)
        for (int j = 0; j < B; ++j)
        {
            if (i == j) continue;
            try_bet(B, i, j);
            try_bet(i, B, j);
            try_bet(i, j, B);
        }
    std::sort(new_betweens.begin(), new_betweens.end(),
              [](const auto &x, const auto &y) { return std::get<0>(x) < std::get<0>(y); });
    if (!new_betweens.empty())
    {
        size_t beg = 0;
        for (size_t i = 1; i <= new_betweens.size(); ++i)
        {
            if (i == new_betweens.size() || !close_enough(std::get<0>(new_betweens[i - 1]), std::get<0>(new_betweens[i])))
            {
                for (size_t u = beg; u < i; ++u)
                    for (size_t v = u + 1; v < i; ++v)
                        emit_eqratio_colls(st, g, std::get<1>(new_betweens[u]), std::get<1>(new_betweens[v]));
                beg = i;
            }
        }
        size_t lo = 0;
        for (const auto &nb : new_betweens)
        {
            const double nv = std::get<0>(nb);
            while (lo < st.base_betweens.size() && std::get<0>(st.base_betweens[lo]) < nv && !close_enough(std::get<0>(st.base_betweens[lo]), nv))
                ++lo;
            for (size_t k = lo; k < st.base_betweens.size(); ++k)
            {
                const double bv = std::get<0>(st.base_betweens[k]);
                if (bv > nv && !close_enough(bv, nv)) break;
                emit_eqratio_colls(st, g, std::get<1>(st.base_betweens[k]), std::get<1>(nb));
            }
        }
    }

    // 3. Incremental circles touching B
    for (int o = 0; o < n; ++o)
    {
        std::vector<std::pair<double, uint8_t>> pts;
        pts.reserve(n);
        for (int p = 0; p < n; ++p)
            if (p != o && !g.is_close(o, p)) pts.emplace_back(g.dist[o][p], (uint8_t)p);
        std::sort(pts.begin(), pts.end());
        size_t beg = 0;
        for (size_t i = 1; i <= pts.size(); ++i)
        {
            if (i == pts.size() || !close_enough(pts[i - 1].first, pts[i].first))
            {
                bool has_b = (o == B);
                if (!has_b)
                    for (size_t u = beg; u < i; ++u) if (pts[u].second == B) { has_b = true; break; }
                if (has_b)
                {
                    for (size_t u = beg; u < i; ++u)
                        for (size_t v = u + 1; v < i; ++v)
                        {
                            const uint8_t a = pts[u].second, b = pts[v].second;
                            if (o != B && a != B && b != B) continue;
                            if (!g.is_coll(o, a, b))
                            {
                                const uint64_t cg = k_cong(o, a, o, b);
                                const uint64_t ea = k_eqangle(a, o, a, b, b, a, b, o);
                                st.add_app({cg}, {ea});
                                st.add_app({ea}, {cg});
                            }
                            else if (g.is_between(a, o, b))
                            {
                                for (size_t w = beg; w < i; ++w)
                                {
                                    if (w == u || w == v) continue;
                                    const uint8_t c = pts[w].second;
                                    if (g.check_perp_num(a, c, b, c))
                                    {
                                        st.add_app({k_perp(a, c, b, c), k_midp(o, a, b)}, {k_cong(o, a, o, c)});
                                        st.add_app({k_cong(o, a, o, c), k_midp(o, a, b)}, {k_perp(a, c, b, c)});
                                    }
                                }
                            }
                        }
                    if (allow_circle_pred && i - beg >= 3)
                    {
                        for (size_t u = beg; u < i; ++u)
                            for (size_t v = u + 1; v < i; ++v)
                                for (size_t w = v + 1; w < i; ++w)
                                {
                                    const uint8_t p0 = pts[u].second, p1 = pts[v].second, p2 = pts[w].second;
                                    if (o != B && p0 != B && p1 != B && p2 != B) continue;
                                    const uint64_t cir = k_circle(o, p0, p1, p2);
                                    const uint64_t c01 = k_cong(o, p0, o, p1);
                                    const uint64_t c02 = k_cong(o, p0, o, p2);
                                    const uint64_t c12 = k_cong(o, p1, o, p2);
                                    st.add_app({c01, c02}, {cir});
                                    st.add_app({cir}, {c01, c02, c12});
                                }
                    }
                    if (i - beg >= 4)
                    {
                        for (size_t u = beg; u < i; ++u)
                            for (size_t v = u + 1; v < i; ++v)
                                for (size_t w = v + 1; w < i; ++w)
                                    for (size_t x = w + 1; x < i; ++x)
                                    {
                                        const uint8_t p0 = pts[u].second, p1 = pts[v].second, p2 = pts[w].second, p3 = pts[x].second;
                                        if (o != B && p0 != B && p1 != B && p2 != B && p3 != B) continue;
                                        const uint64_t cyc = k_cyclic(p0, p1, p2, p3);
                                        const uint64_t c01 = k_cong(o, p0, o, p1);
                                        const uint64_t c02 = k_cong(o, p0, o, p2);
                                        const uint64_t c03 = k_cong(o, p0, o, p3);
                                        const uint64_t c12 = k_cong(o, p1, o, p2);
                                        const uint64_t c13 = k_cong(o, p1, o, p3);
                                        const uint64_t c23 = k_cong(o, p2, o, p3);
                                        st.add_app({c01, c02, c03}, {cyc});
                                        st.add_app({cyc, c01, c02}, {c03});
                                        st.add_app({cyc, c01, c03}, {c02});
                                        st.add_app({cyc, c02, c03}, {c01});
                                        st.add_app({cyc, c12, c13}, {c01});
                                        if (!g.check_para_num(p0, p1, p2, p3)) st.add_app({cyc, c01, c23}, {c02});
                                        if (!g.check_para_num(p0, p2, p1, p3)) st.add_app({cyc, c02, c13}, {c01});
                                        if (!g.check_para_num(p0, p3, p1, p2)) st.add_app({cyc, c03, c12}, {c01});
                                    }
                    }
                }
                beg = i;
            }
        }
    }

    // 4. Incremental cyclic, orthocenters & incenters touching B (O(B^3))
    for (int a = 0; a < B; ++a)
        for (int b = a + 1; b < B; ++b)
            for (int c = b + 1; c < B; ++c)
            {
                emit_cyclic(st, g, a, b, c, B);
                if (g.check_perp_num(a, b, c, B) && g.check_perp_num(a, c, b, B) && g.check_perp_num(a, B, b, c))
                {
                    const uint64_t p1 = k_perp(a, b, c, B), p2 = k_perp(a, c, b, B), p3 = k_perp(a, B, b, c);
                    st.add_app({p1, p2}, {p3});
                    st.add_app({p1, p3}, {p2});
                    st.add_app({p2, p3}, {p1});
                }
                emit_incenter_check(st, g, B, a, b, c);
                emit_incenter_check(st, g, a, b, c, B);
                emit_incenter_check(st, g, b, a, c, B);
                emit_incenter_check(st, g, c, a, b, B);
            }

    // 5. Incremental angle bisectors touching B
    for (const auto &bt : st.base_betweens)
    {
        const auto &t = std::get<1>(bt);
        emit_bisector_check(st, g, B, t[0], t[1], t[2]);
        emit_bisector_check(st, g, B, t[1], t[0], t[2]);
        emit_bisector_check(st, g, B, t[0], t[2], t[1]);
    }
    for (const auto &bt : new_betweens)
    {
        const auto &t = std::get<1>(bt);
        for (int v = 0; v < n; ++v)
        {
            emit_bisector_check(st, g, v, t[0], t[1], t[2]);
            emit_bisector_check(st, g, v, t[1], t[0], t[2]);
            emit_bisector_check(st, g, v, t[0], t[2], t[1]);
        }
    }
}

inline bool parse_fact_key(const std::string &kind, const std::vector<std::string> &args,
                           const std::unordered_map<std::string, uint8_t> &pt_id, uint64_t &out_key)
{
    uint8_t p[8]{};
    if (args.size() > 8) return false;
    for (size_t i = 0; i < args.size(); ++i)
    {
        auto it = pt_id.find(args[i]);
        if (it == pt_id.end()) return false;
        p[i] = it->second;
    }
    if (kind == "coll" && args.size() == 3) { out_key = k_coll(p[0], p[1], p[2]); return true; }
    if (kind == "para" && args.size() == 4) { out_key = k_para(p[0], p[1], p[2], p[3]); return true; }
    if (kind == "perp" && args.size() == 4) { out_key = k_perp(p[0], p[1], p[2], p[3]); return true; }
    if (kind == "cong" && args.size() == 4) { out_key = k_cong(p[0], p[1], p[2], p[3]); return true; }
    if (kind == "midp" && args.size() == 3) { out_key = k_midp(p[0], p[1], p[2]); return true; }
    if (kind == "cyclic" && args.size() == 4) { out_key = k_cyclic(p[0], p[1], p[2], p[3]); return true; }
    if (kind == "circle" && args.size() == 4) { out_key = k_circle(p[0], p[1], p[2], p[3]); return true; }
    if (kind == "simtri" && args.size() == 6) { out_key = k_tri2(P_SIMTRI, p[0], p[1], p[2], p[3], p[4], p[5]); return true; }
    if (kind == "simtrir" && args.size() == 6) { out_key = k_tri2(P_SIMTRIR, p[0], p[1], p[2], p[3], p[4], p[5]); return true; }
    if (kind == "contri" && args.size() == 6) { out_key = k_tri2(P_CONTRI, p[0], p[1], p[2], p[3], p[4], p[5]); return true; }
    if (kind == "contrir" && args.size() == 6) { out_key = k_tri2(P_CONTRIR, p[0], p[1], p[2], p[3], p[4], p[5]); return true; }
    if (kind == "eqangle" && args.size() == 8) { out_key = k_eqangle(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]); return true; }
    if (kind == "eqratio" && args.size() == 8) { out_key = k_eqratio(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]); return true; }
    if (kind == "eqpoint" && args.size() == 2) { out_key = k_eqpoint(p[0], p[1]); return true; }
    return false;
}

// Returns {status, win_idx}: status=1 solved (win_idx=-1 if base solved), 0 unsolved, -1 unsupported (fallback).
inline std::pair<int, int> run_aux_branches_proto_checked(
    const std::vector<std::tuple<std::string, double, double>> &base_points,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &base_premises,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &goals,
    const std::vector<std::tuple<std::tuple<std::string, double, double>,
                                 std::vector<std::pair<std::string, std::vector<std::string>>>>> &branches,
    int max_rounds,
    double timeout_seconds)
{
    const int B = static_cast<int>(base_points.size());
    if (B == 0 || B + 1 >= MAX_PTS || goals.empty()) return {-1, -1};

    std::unordered_map<std::string, uint8_t> pt_id;
    pt_id.reserve(B + 2);
    double xs[MAX_PTS], ys[MAX_PTS];
    for (int i = 0; i < B; ++i)
    {
        pt_id[std::get<0>(base_points[i])] = static_cast<uint8_t>(i);
        xs[i] = std::get<1>(base_points[i]);
        ys[i] = std::get<2>(base_points[i]);
    }
    FastGeom base_g;
    base_g.init(B, xs, ys);

    FastState base_st;
    std::vector<uint32_t> goal_ids;
    bool has_circle_goal = false;
    for (const auto &[k, args] : goals)
    {
        if (k == "circle") has_circle_goal = true;
        uint64_t fk = 0;
        if (!parse_fact_key(k, args, pt_id, fk)) return {-1, -1};
        goal_ids.push_back(base_st.intern_fact(fk));
    }
    match_base(base_st, base_g, true, true, has_circle_goal);

    std::vector<uint32_t> queue;
    queue.reserve(512);
    for (const auto &[k, args] : base_premises)
    {
        if (k == "circle" && args.size() >= 3)
        {
            auto it0 = pt_id.find(args[0]);
            auto it1 = pt_id.find(args[1]);
            if (it0 != pt_id.end() && it1 != pt_id.end())
            {
                for (size_t pos = 2; pos < args.size(); ++pos)
                {
                    auto it2 = pt_id.find(args[pos]);
                    if (it2 != pt_id.end())
                        base_st.prove_fact(base_st.intern_fact(k_cong(it0->second, it1->second, it0->second, it2->second)), base_g, queue);
                }
            }
            continue;
        }
        uint64_t fk = 0;
        if (parse_fact_key(k, args, pt_id, fk))
            base_st.prove_fact(base_st.intern_fact(fk), base_g, queue);
    }

    const bool has_dl = timeout_seconds > 0.0;
    const auto base_dl = std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(std::max(timeout_seconds * 4.0, 0.2)));
    if (base_st.run_closure(base_g, goal_ids, queue, std::max(max_rounds, 12), base_dl, has_dl))
    {
        return {1, -1};
    }

    // Evaluate all aux branches via O(1) value-copy of base_st + incremental match!
    for (size_t idx = 0; idx < branches.size(); ++idx)
    {
        const auto &npt = std::get<0>(branches[idx]);
        const auto &extra = std::get<1>(branches[idx]);
        FastGeom g = base_g;
        g.add_point(B, std::get<1>(npt), std::get<2>(npt));

        FastState st = base_st;
        pt_id[std::get<0>(npt)] = static_cast<uint8_t>(B);
        match_incremental(st, g, B);

        queue.clear();
        for (const auto &[k, args] : extra)
        {
            if (k == "circle" && args.size() >= 3)
            {
                auto it0 = pt_id.find(args[0]);
                auto it1 = pt_id.find(args[1]);
                if (it0 != pt_id.end() && it1 != pt_id.end())
                {
                    for (size_t pos = 2; pos < args.size(); ++pos)
                    {
                        auto it2 = pt_id.find(args[pos]);
                        if (it2 != pt_id.end())
                            st.prove_fact(st.intern_fact(k_cong(it0->second, it1->second, it0->second, it2->second)), g, queue);
                    }
                }
                continue;
            }
            uint64_t fk = 0;
            if (parse_fact_key(k, args, pt_id, fk))
                st.prove_fact(st.intern_fact(fk), g, queue);
        }
        pt_id.erase(std::get<0>(npt));

        const auto dl = std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(timeout_seconds));
        if (st.run_closure(g, goal_ids, queue, std::max(max_rounds, 12), dl, has_dl))
        {
            return {1, static_cast<int>(idx)};
        }
    }
    return {0, -1};
}

inline std::pair<bool, int> run_aux_branches_proto(
    const std::vector<std::tuple<std::string, double, double>> &base_points,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &base_premises,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &goals,
    const std::vector<std::tuple<std::tuple<std::string, double, double>,
                                 std::vector<std::pair<std::string, std::vector<std::string>>>>> &branches,
    int max_rounds,
    double timeout_seconds)
{
    auto [st, idx] = run_aux_branches_proto_checked(
        base_points, base_premises, goals, branches, max_rounds, timeout_seconds);
    return {st == 1, st == 1 ? idx : -1};
}

inline int pred_arity(PredKind k) noexcept
{
    switch (k)
    {
    case P_EQPOINT:
        return 2;
    case P_COLL:
    case P_MIDP:
        return 3;
    case P_PARA:
    case P_PERP:
    case P_CONG:
    case P_CYCLIC:
    case P_CIRCLE:
        return 4;
    case P_SIMTRI:
    case P_SIMTRIR:
    case P_CONTRI:
    case P_CONTRIR:
        return 6;
    case P_EQANGLE:
    case P_EQRATIO:
        return 8;
    default:
        return 0;
    }
}

using MultiBranch = std::pair<
    std::vector<std::tuple<std::string, double, double>>,
    std::vector<std::pair<std::string, std::vector<std::string>>>>;

struct MultiBranchScoreResult
{
    int status{0}; // 1=solved (win_idx=-1 if base solved), 0=unsolved, -1=unsupported
    int win_idx{-1};
    std::vector<std::tuple<int, int, int, int>> scores; // (nov_goal_hi, nov_goal, nov_base_hi, nov_base)
    std::vector<std::vector<uint64_t>> delta_keys;
};

// Batch evaluate and optionally score multi-point auxiliary branches via O(1) FastState value copy.
inline MultiBranchScoreResult score_multi_branches_proto(
    const std::vector<std::tuple<std::string, double, double>> &base_points,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &base_premises,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &goals,
    const std::vector<MultiBranch> &branches,
    int max_rounds,
    double timeout_seconds,
    bool compute_scores,
    bool return_keys)
{
    MultiBranchScoreResult out;
    const int B = static_cast<int>(base_points.size());
    if (B == 0 || B + 1 >= MAX_PTS || goals.empty())
    {
        out.status = -1;
        return out;
    }

    std::unordered_map<std::string, uint8_t> pt_id;
    pt_id.reserve(MAX_PTS);
    double xs[MAX_PTS], ys[MAX_PTS];
    for (int i = 0; i < B; ++i)
    {
        pt_id[std::get<0>(base_points[i])] = static_cast<uint8_t>(i);
        xs[i] = std::get<1>(base_points[i]);
        ys[i] = std::get<2>(base_points[i]);
    }
    FastGeom base_g;
    base_g.init(B, xs, ys);

    FastState base_st;
    std::vector<uint32_t> goal_ids;
    uint64_t goal_mask = 0;
    bool has_circle_goal = false;
    for (const auto &[k, args] : goals)
    {
        if (k == "circle") has_circle_goal = true;
        for (const auto &a : args)
        {
            auto it = pt_id.find(a);
            if (it != pt_id.end() && it->second < 64)
                goal_mask |= (1ULL << it->second);
        }
        uint64_t fk = 0;
        if (!parse_fact_key(k, args, pt_id, fk))
        {
            out.status = -1;
            return out;
        }
        goal_ids.push_back(base_st.intern_fact(fk));
    }
    match_base(base_st, base_g, true, true, has_circle_goal);

    std::vector<uint32_t> queue;
    queue.reserve(512);
    for (const auto &[k, args] : base_premises)
    {
        if (k == "circle" && args.size() >= 3)
        {
            auto it0 = pt_id.find(args[0]);
            auto it1 = pt_id.find(args[1]);
            if (it0 != pt_id.end() && it1 != pt_id.end())
            {
                for (size_t pos = 2; pos < args.size(); ++pos)
                {
                    auto it2 = pt_id.find(args[pos]);
                    if (it2 != pt_id.end())
                        base_st.prove_fact(base_st.intern_fact(k_cong(it0->second, it1->second, it0->second, it2->second)), base_g, queue);
                }
            }
            continue;
        }
        uint64_t fk = 0;
        if (parse_fact_key(k, args, pt_id, fk))
            base_st.prove_fact(base_st.intern_fact(fk), base_g, queue);
    }

    const bool has_dl = timeout_seconds > 0.0;
    const auto base_dl = std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(std::max(timeout_seconds * 4.0, 0.2)));
    const int eff_rounds = std::max(max_rounds, 12);
    if (base_st.run_closure(base_g, goal_ids, queue, eff_rounds, base_dl, has_dl))
    {
        out.status = 1;
        out.win_idx = -1;
        return out;
    }

    if (compute_scores)
    {
        out.scores.resize(branches.size(), {0, 0, 0, 0});
        if (return_keys)
            out.delta_keys.resize(branches.size());
    }
    const size_t base_n = base_st.fact_keys.size();

    for (size_t idx = 0; idx < branches.size(); ++idx)
    {
        const auto &extra_pts = branches[idx].first;
        const auto &extra_prems = branches[idx].second;
        const int K = static_cast<int>(extra_pts.size());
        if (K == 0 || B + K >= MAX_PTS) continue;

        FastGeom g = base_g;
        FastState st = base_st;
        for (int p = 0; p < K; ++p)
        {
            const int pid = B + p;
            g.add_point(pid, std::get<1>(extra_pts[p]), std::get<2>(extra_pts[p]));
            pt_id[std::get<0>(extra_pts[p])] = static_cast<uint8_t>(pid);
            match_incremental(st, g, pid);
        }

        queue.clear();
        for (const auto &[k, args] : extra_prems)
        {
            if (k == "circle" && args.size() >= 3)
            {
                auto it0 = pt_id.find(args[0]);
                auto it1 = pt_id.find(args[1]);
                if (it0 != pt_id.end() && it1 != pt_id.end())
                {
                    for (size_t pos = 2; pos < args.size(); ++pos)
                    {
                        auto it2 = pt_id.find(args[pos]);
                        if (it2 != pt_id.end())
                            st.prove_fact(st.intern_fact(k_cong(it0->second, it1->second, it0->second, it2->second)), g, queue);
                    }
                }
                continue;
            }
            uint64_t fk = 0;
            if (parse_fact_key(k, args, pt_id, fk))
                st.prove_fact(st.intern_fact(fk), g, queue);
        }
        for (int p = 0; p < K; ++p)
            pt_id.erase(std::get<0>(extra_pts[p]));

        const auto dl = std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(timeout_seconds));
        if (st.run_closure(g, goal_ids, queue, eff_rounds, dl, has_dl))
        {
            out.status = 1;
            out.win_idx = static_cast<int>(idx);
            return out;
        }

        if (compute_scores)
        {
            int nov_goal_hi = 0, nov_goal = 0, nov_base_hi = 0, nov_base = 0;
            std::vector<uint64_t> *keys_ptr = return_keys ? &out.delta_keys[idx] : nullptr;
            const size_t cur_n = st.fact_keys.size();
            for (size_t fid = 0; fid < cur_n; ++fid)
            {
                if (!st.fact_proved[fid]) continue;
                if (fid < base_n && base_st.fact_proved[fid]) continue;
                const uint64_t fk = st.fact_keys[fid];
                const PredKind pk = key_kind(fk);
                const int ar = pred_arity(pk);
                if (ar <= 0) continue;
                bool all_base = true;
                bool has_goal = false;
                for (int a = 0; a < ar; ++a)
                {
                    const uint8_t pt = key_pt(fk, a);
                    if (pt >= B)
                    {
                        all_base = false;
                        break;
                    }
                    if ((goal_mask >> pt) & 1ULL)
                        has_goal = true;
                }
                if (!all_base) continue;
                ++nov_base;
                const bool is_hi = (pk != P_COLL);
                if (is_hi) ++nov_base_hi;
                if (has_goal)
                {
                    ++nov_goal;
                    if (is_hi) ++nov_goal_hi;
                }
                if (keys_ptr != nullptr)
                    keys_ptr->push_back(fk);
            }
            out.scores[idx] = {nov_goal_hi, nov_goal, nov_base_hi, nov_base};
        }
    }
    out.status = 0;
    return out;
}

} // namespace fast_ddar

#endif // FAST_DDAR_PROTO_HPP
