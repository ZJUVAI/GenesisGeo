#include "short_matcher.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
constexpr uint8_t kUnbound = 255;

void canonicalize_short_fact(uint8_t sym_code, uint8_t arity, std::array<uint8_t, 8> &pts)
{
    if (sym_code == 0 || arity <= 1)
        return;

    if (sym_code == 1)
    {
        // coll, ncoll, cyclic, diff
        std::sort(pts.begin(), pts.begin() + arity);
        return;
    }

    if (sym_code == 2 && arity == 4)
    {
        // cong, perp, para, nperp, npara
        if (pts[0] > pts[1])
            std::swap(pts[0], pts[1]);
        if (pts[2] > pts[3])
            std::swap(pts[2], pts[3]);
        if (pts[0] > pts[2] || (pts[0] == pts[2] && pts[1] > pts[3]))
        {
            std::swap(pts[0], pts[2]);
            std::swap(pts[1], pts[3]);
        }
        return;
    }

    if (sym_code == 3 && arity == 8)
    {
        // eqangle, eqratio
        std::array<uint16_t, 4> seg{};
        for (size_t k = 0; k < 4; ++k)
        {
            uint8_t u = pts[2 * k];
            uint8_t v = pts[2 * k + 1];
            if (u > v)
                std::swap(u, v);
            seg[k] = (static_cast<uint16_t>(u) << 8) | static_cast<uint16_t>(v);
        }
        uint16_t left = seg[0], right = seg[3];
        if (left > right)
            std::swap(left, right);
        uint16_t first = seg[1], second = seg[2];
        if (first > second)
            std::swap(first, second);
        const std::array<uint16_t, 4> cand1{left, first, second, right};
        const std::array<uint16_t, 4> cand2{first, left, right, second};
        const auto &best = (cand2 < cand1) ? cand2 : cand1;
        for (size_t k = 0; k < 4; ++k)
        {
            pts[2 * k] = static_cast<uint8_t>(best[k] >> 8);
            pts[2 * k + 1] = static_cast<uint8_t>(best[k] & 0xFFu);
        }
        return;
    }

    if (sym_code == 4 && arity == 3)
    {
        // midp
        if (pts[1] > pts[2])
            std::swap(pts[1], pts[2]);
        return;
    }

    if (sym_code == 5 && arity == 4)
    {
        // circle
        std::sort(pts.begin() + 1, pts.begin() + 4);
        return;
    }

    if (sym_code == 6 && arity == 6)
    {
        // simtri, simtrir, contri, contrir
        constexpr std::array<std::array<uint8_t, 3>, 6> perms{{
            {0, 1, 2},
            {0, 2, 1},
            {1, 0, 2},
            {1, 2, 0},
            {2, 0, 1},
            {2, 1, 0},
        }};
        std::array<uint8_t, 6> best{pts[0], pts[1], pts[2], pts[3], pts[4], pts[5]};
        for (const auto &p : perms)
        {
            const std::array<uint8_t, 6> a{
                pts[p[0]], pts[p[1]], pts[p[2]], pts[3 + p[0]], pts[3 + p[1]], pts[3 + p[2]]};
            if (a < best)
                best = a;
            const std::array<uint8_t, 6> b{a[3], a[4], a[5], a[0], a[1], a[2]};
            if (b < best)
                best = b;
        }
        std::copy(best.begin(), best.end(), pts.begin());
        return;
    }

    if (sym_code == 7 && arity == 6)
    {
        // sameclock
        constexpr std::array<std::array<uint8_t, 3>, 3> rots{{
            {0, 1, 2},
            {1, 2, 0},
            {2, 0, 1},
        }};
        std::array<uint8_t, 6> best{pts[0], pts[1], pts[2], pts[3], pts[4], pts[5]};
        for (const auto &r1 : rots)
        {
            for (const auto &r2 : rots)
            {
                const std::array<uint8_t, 6> a{
                    pts[r1[0]], pts[r1[1]], pts[r1[2]], pts[3 + r2[0]], pts[3 + r2[1]], pts[3 + r2[2]]};
                if (a < best)
                    best = a;
                const std::array<uint8_t, 6> b{a[3], a[4], a[5], a[0], a[1], a[2]};
                if (b < best)
                    best = b;
            }
        }
        std::copy(best.begin(), best.end(), pts.begin());
    }
}

uint64_t pack_canon_key(uint8_t pred_id, uint8_t arity, const std::array<uint8_t, 8> &pts)
{
    uint64_t key = (static_cast<uint64_t>(pred_id) << 56) | (static_cast<uint64_t>(arity) << 48);
    for (uint8_t i = 0; i < arity; ++i)
        key |= static_cast<uint64_t>(pts[i] & 0x3Fu) << (i * 6);
    return key;
}

inline uint8_t unpack_tuple_col(uint64_t packed, size_t col)
{
    return static_cast<uint8_t>((packed >> (56 - 8 * col)) & 0xFFu);
}

uint64_t pack_tuple_from_array(const std::array<uint8_t, 8> &pts, uint8_t arity)
{
    uint64_t packed = 0;
    for (uint8_t i = 0; i < arity; ++i)
        packed |= static_cast<uint64_t>(pts[i]) << (56 - 8 * i);
    return packed;
}
} // namespace

uint64_t pack_short_fact_key(uint8_t pred_id, uint8_t sym_code, const std::vector<uint8_t> &pts)
{
    if (pts.size() > 8)
        throw std::invalid_argument("pack_short_fact_key requires arity <= 8");
    for (uint8_t pt : pts)
    {
        if (pt >= ShortTargetOptions::kMaxPoints)
            throw std::invalid_argument("pack_short_fact_key requires point id < 64");
    }
    const uint8_t arity = static_cast<uint8_t>(pts.size());
    std::array<uint8_t, 8> buf{};
    for (uint8_t i = 0; i < arity; ++i)
        buf[i] = pts[i];
    canonicalize_short_fact(sym_code, arity, buf);
    return pack_canon_key(pred_id, arity, buf);
}

ShortTargetOptions::ShortTargetOptions(int num_shapes, int num_points)
    : _num_shapes(num_shapes),
      _num_points(num_points),
      _arity_by_shape(static_cast<size_t>(num_shapes), 0),
      _shape_counts(static_cast<size_t>(num_shapes), 0),
      _variants(static_cast<size_t>(num_shapes)),
      _point_masks(static_cast<size_t>(num_shapes)),
      _point_mask_ready(static_cast<size_t>(num_shapes)),
      _pos1(static_cast<size_t>(num_shapes) * 8),
      _pos2(static_cast<size_t>(num_shapes))
{
    if (num_shapes < 0 || static_cast<size_t>(num_shapes) > kMaxShapes)
        throw std::invalid_argument("num_shapes exceeds BitMask512 capacity");
    if (num_points < 0 || static_cast<size_t>(num_points) > kMaxPoints)
        throw std::invalid_argument("num_points exceeds uint64 domain capacity");
}

uint64_t ShortTargetOptions::pack_tuple(const uint8_t *data, uint8_t arity)
{
    uint64_t packed = 0;
    for (uint8_t i = 0; i < arity; ++i)
        packed |= static_cast<uint64_t>(data[i]) << (56 - 8 * i);
    return packed;
}

void ShortTargetOptions::set_shape_variants(
    uint16_t shape_id,
    uint8_t arity,
    const std::vector<std::vector<uint8_t>> &variants,
    uint8_t distinct_count)
{
    if (shape_id >= _num_shapes || arity > 8)
        throw std::invalid_argument("Invalid shape_id or arity in set_shape_variants");
    _arity_by_shape[shape_id] = arity;
    _shape_counts[shape_id] = distinct_count;
    auto &dest = _variants[shape_id];
    dest.clear();
    dest.reserve(variants.size());
    for (const auto &row : variants)
    {
        if (row.size() != arity)
            throw std::invalid_argument("Variant arity mismatch");
        dest.push_back(pack_tuple(row.data(), arity));
    }
    std::sort(dest.begin(), dest.end());
    dest.erase(std::unique(dest.begin(), dest.end()), dest.end());
    if (!dest.empty())
        _present_mask.set(shape_id);
    _point_mask_ready[shape_id].fill(0);
    for (size_t pos = 0; pos < 8; ++pos)
        _pos1[static_cast<size_t>(shape_id) * 8 + pos].clear();
    _pos2[shape_id].clear();
}

bool ShortTargetOptions::add_shape_variants(
    uint16_t shape_id,
    uint8_t arity,
    const std::vector<std::vector<uint8_t>> &new_variants,
    uint8_t new_distinct_count)
{
    if (shape_id >= _num_shapes || arity > 8)
        throw std::invalid_argument("Invalid shape_id or arity in add_shape_variants");
    auto &dest = _variants[shape_id];
    const size_t before = dest.size();
    _arity_by_shape[shape_id] = arity;
    _shape_counts[shape_id] = new_distinct_count;
    if (new_variants.empty())
        return false;
    std::vector<uint64_t> packed;
    packed.reserve(new_variants.size());
    for (const auto &row : new_variants)
    {
        if (row.size() != arity)
            throw std::invalid_argument("Variant arity mismatch");
        packed.push_back(pack_tuple(row.data(), arity));
    }
    dest.insert(dest.end(), packed.begin(), packed.end());
    std::sort(dest.begin(), dest.end());
    dest.erase(std::unique(dest.begin(), dest.end()), dest.end());
    if (dest.size() == before)
        return false;
    _present_mask.set(shape_id);
    _point_mask_ready[shape_id].fill(0);
    for (size_t pos = 0; pos < 8; ++pos)
        _pos1[static_cast<size_t>(shape_id) * 8 + pos].clear();
    _pos2[shape_id].clear();
    return true;
}

void ShortTargetOptions::set_known_keys(const std::vector<uint64_t> &keys)
{
    _known_fact_keys = keys;
    std::sort(_known_fact_keys.begin(), _known_fact_keys.end());
    _known_fact_keys.erase(
        std::unique(_known_fact_keys.begin(), _known_fact_keys.end()),
        _known_fact_keys.end());
}

void ShortTargetOptions::add_known_key(uint64_t key)
{
    auto it = std::lower_bound(_known_fact_keys.begin(), _known_fact_keys.end(), key);
    if (it == _known_fact_keys.end() || *it != key)
        _known_fact_keys.insert(it, key);
}

bool ShortTargetOptions::has_known_key(uint64_t key) const
{
    return std::binary_search(_known_fact_keys.begin(), _known_fact_keys.end(), key);
}

uint64_t ShortTargetOptions::position_point_mask(uint16_t shape_id, uint8_t pos) const
{
    if (pos >= 8)
        return 0;
    if (_point_mask_ready[shape_id][pos])
        return _point_masks[shape_id][pos];
    uint64_t mask = 0;
    for (uint64_t packed : _variants[shape_id])
        mask |= (uint64_t(1) << unpack_tuple_col(packed, pos));
    _point_masks[shape_id][pos] = mask;
    _point_mask_ready[shape_id][pos] = 1;
    return mask;
}

const std::vector<ShortTargetOptions::PosEntry> &ShortTargetOptions::lookup_pos1(
    uint16_t shape_id, uint8_t pos, uint8_t pt) const
{
    static const std::vector<PosEntry> kEmpty;
    const size_t slot = static_cast<size_t>(shape_id) * 8 + pos;
    auto &table = _pos1[slot];
    if (table.empty())
    {
        if (_num_points == 0)
            return kEmpty;
        table.resize(static_cast<size_t>(_num_points));
        const auto &rows = _variants[shape_id];
        for (uint32_t i = 0; i < rows.size(); ++i)
        {
            const uint8_t p = unpack_tuple_col(rows[i], pos);
            table[p].push_back({i, rows[i]});
        }
    }
    return pt < table.size() ? table[pt] : kEmpty;
}

const std::vector<ShortTargetOptions::PosEntry> &ShortTargetOptions::lookup_pos2(
    uint16_t shape_id, uint8_t pos1, uint8_t pos2, uint8_t pt1, uint8_t pt2) const
{
    static const std::vector<PosEntry> kEmpty;
    const uint16_t col_key = static_cast<uint16_t>((pos1 << 3) | pos2);
    auto &shape_map = _pos2[shape_id];
    auto it = shape_map.find(col_key);
    if (it == shape_map.end())
    {
        it = shape_map.emplace(col_key, std::unordered_map<uint16_t, std::vector<PosEntry>>{}).first;
        const auto &rows = _variants[shape_id];
        auto &buckets = it->second;
        for (uint32_t i = 0; i < rows.size(); ++i)
        {
            const uint8_t a = unpack_tuple_col(rows[i], pos1);
            const uint8_t b = unpack_tuple_col(rows[i], pos2);
            const uint16_t val_key = static_cast<uint16_t>((static_cast<uint16_t>(a) << 8) | b);
            buckets[val_key].push_back({i, rows[i]});
        }
    }
    const uint16_t val_key = static_cast<uint16_t>((static_cast<uint16_t>(pt1) << 8) | pt2);
    auto found = it->second.find(val_key);
    return found != it->second.end() ? found->second : kEmpty;
}

ShortRuleIndex::ShortRuleIndex(int num_shapes, std::vector<uint8_t> is_premise_shape)
    : _num_shapes(num_shapes),
      _is_premise_shape(std::move(is_premise_shape)),
      _by_shape(static_cast<size_t>(num_shapes)),
      _by_head(static_cast<size_t>(num_shapes))
{
    if (num_shapes < 0 || static_cast<size_t>(num_shapes) > ShortTargetOptions::kMaxShapes)
        throw std::invalid_argument("num_shapes exceeds BitMask512 capacity");
    if (_is_premise_shape.size() != static_cast<size_t>(num_shapes))
        throw std::invalid_argument("is_premise_shape size mismatch");
}

void ShortRuleIndex::add_rule(
    uint32_t rank,
    uint16_t point_count,
    uint8_t num_vars,
    const std::vector<std::pair<uint16_t, uint8_t>> &body_counts,
    const std::vector<std::pair<uint16_t, std::vector<uint8_t>>> &body_lits,
    const std::vector<std::pair<uint16_t, std::vector<uint8_t>>> &head_lits,
    const std::vector<std::tuple<uint8_t, uint8_t, std::vector<uint8_t>>> &conclusions)
{
    if (_finalized)
        throw std::logic_error("Cannot add_rule after finalize()");
    if (num_vars > 64)
        throw std::invalid_argument("Rule exceeds 64 variables");

    ShortRule rule;
    rule.rank = rank;
    rule.point_count = point_count;
    rule.num_vars = num_vars;
    rule.body_lit_off = static_cast<uint32_t>(_body_lits.size());
    rule.body_lit_cnt = static_cast<uint16_t>(body_lits.size());
    rule.body_cnt_off = static_cast<uint32_t>(_body_counts.size());
    rule.body_cnt_cnt = static_cast<uint16_t>(body_counts.size());
    rule.role_off = static_cast<uint32_t>(_var_roles.size());
    rule.conc_off = static_cast<uint32_t>(_concs.size());
    rule.conc_cnt = static_cast<uint16_t>(conclusions.size());

    for (const auto &bc : body_counts)
        _body_counts.push_back(bc);

    std::array<std::vector<std::pair<uint16_t, uint8_t>>, 64> roles_by_var;
    for (const auto &[shape_id, vars] : body_lits)
    {
        if (shape_id >= _num_shapes || vars.size() > 8)
            throw std::invalid_argument("Invalid body literal shape_id or arity");
        CompactLit lit;
        lit.shape_id = shape_id;
        lit.arity = static_cast<uint8_t>(vars.size());
        for (uint8_t pos = 0; pos < lit.arity; ++pos)
        {
            const uint8_t v = vars[pos];
            if (v >= num_vars)
                throw std::invalid_argument("Variable id out of range");
            lit.vars[pos] = v;
            roles_by_var[v].emplace_back(shape_id, pos);
        }
        rule.body_mask.set(shape_id);
        _body_lits.push_back(lit);
    }

    std::vector<std::pair<uint8_t, uint16_t>> active_vars;
    for (uint8_t v = 0; v < num_vars; ++v)
    {
        auto &entries = roles_by_var[v];
        if (entries.empty())
            continue;
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        active_vars.emplace_back(v, static_cast<uint16_t>(entries.size()));
    }
    // Sort most-constrained variables first (matches matching.binding_roles).
    std::sort(active_vars.begin(), active_vars.end(), [](const auto &a, const auto &b) {
        if (a.second != b.second)
            return a.second > b.second;
        return a.first < b.first;
    });
    for (const auto &[v, cnt] : active_vars)
    {
        VarRole vr;
        vr.var_id = v;
        vr.role_off = static_cast<uint32_t>(_role_entries.size());
        vr.role_cnt = cnt;
        const auto &entries = roles_by_var[v];
        _role_entries.insert(_role_entries.end(), entries.begin(), entries.end());
        _var_roles.push_back(vr);
    }
    rule.role_cnt = static_cast<uint16_t>(active_vars.size());

    for (const auto &[pred_id, sym_code, vars] : conclusions)
    {
        if (vars.size() > 8)
            throw std::invalid_argument("Invalid conclusion arity");
        ConcSpec cs;
        cs.pred_id = pred_id;
        cs.sym_code = sym_code;
        cs.arity = static_cast<uint8_t>(vars.size());
        for (uint8_t i = 0; i < cs.arity; ++i)
        {
            if (vars[i] >= num_vars)
                throw std::invalid_argument("Conclusion var id out of range");
            cs.vars[i] = vars[i];
        }
        _concs.push_back(cs);
    }

    const uint32_t rule_idx = static_cast<uint32_t>(_rules.size());
    _rules.push_back(rule);

    for (const auto &[shape_id, vars] : head_lits)
    {
        if (shape_id >= _num_shapes || vars.size() > 8)
            throw std::invalid_argument("Invalid head literal shape_id or arity");
        HeadEntry he;
        he.rule_idx = rule_idx;
        he.head_lit.shape_id = shape_id;
        he.head_lit.arity = static_cast<uint8_t>(vars.size());
        for (uint8_t pos = 0; pos < he.head_lit.arity; ++pos)
        {
            if (vars[pos] >= num_vars)
                throw std::invalid_argument("Head var id out of range");
            he.head_lit.vars[pos] = vars[pos];
        }
        _pending_heads.push_back(he);
    }
}

void ShortRuleIndex::finalize()
{
    if (_finalized)
        return;

    std::vector<uint32_t> freq(static_cast<size_t>(_num_shapes), 0);
    std::vector<uint16_t> seen_shapes;
    for (const auto &rule : _rules)
    {
        seen_shapes.clear();
        for (uint16_t i = 0; i < rule.body_lit_cnt; ++i)
            seen_shapes.push_back(_body_lits[rule.body_lit_off + i].shape_id);
        std::sort(seen_shapes.begin(), seen_shapes.end());
        seen_shapes.erase(std::unique(seen_shapes.begin(), seen_shapes.end()), seen_shapes.end());
        for (uint16_t sid : seen_shapes)
            ++freq[sid];
    }

    for (uint32_t rule_idx = 0; rule_idx < _rules.size(); ++rule_idx)
    {
        const auto &rule = _rules[rule_idx];
        if (rule.body_lit_cnt == 0)
            continue;
        bool best_is_prem = false;
        uint32_t best_freq = std::numeric_limits<uint32_t>::max();
        uint16_t best_shape = 0;
        for (uint16_t i = 0; i < rule.body_lit_cnt; ++i)
        {
            const uint16_t sid = _body_lits[rule.body_lit_off + i].shape_id;
            const bool is_prem = _is_premise_shape[sid] != 0;
            const uint32_t f = freq[sid];
            if (is_prem != best_is_prem)
            {
                if (is_prem)
                {
                    best_is_prem = true;
                    best_freq = f;
                    best_shape = sid;
                }
            }
            else if (f < best_freq || (f == best_freq && sid < best_shape))
            {
                best_freq = f;
                best_shape = sid;
            }
        }
        _by_shape[best_shape].push_back(rule_idx);
    }

    for (auto &bucket : _by_shape)
    {
        std::sort(bucket.begin(), bucket.end(), [this](uint32_t a, uint32_t b) {
            return _rules[a].rank < _rules[b].rank;
        });
    }

    for (const auto &he : _pending_heads)
        _by_head[he.head_lit.shape_id].push_back(he);
    std::vector<HeadEntry>().swap(_pending_heads);
    for (auto &bucket : _by_head)
    {
        std::sort(bucket.begin(), bucket.end(), [this](const HeadEntry &a, const HeadEntry &b) {
            return _rules[a.rule_idx].rank < _rules[b.rule_idx].rank;
        });
    }
    _finalized = true;
}

bool ShortRuleIndex::rank_excluded(uint32_t rank, const std::vector<uint32_t> &sorted_excluded)
{
    if (sorted_excluded.empty())
        return false;
    return std::binary_search(sorted_excluded.begin(), sorted_excluded.end(), rank);
}

bool ShortRuleIndex::compute_binding_domains(
    uint32_t rule_idx,
    const ShortTargetOptions &opts,
    const CompactLit *extra_head,
    std::array<uint64_t, 64> &domains_out) const
{
    const auto &rule = _rules[rule_idx];
    for (uint8_t i = 0; i < rule.num_vars; ++i)
        domains_out[i] = UINT64_MAX;

    uint64_t active_mask = 0;
    uint64_t forced = 0;
    uint64_t available = 0;

    if (extra_head != nullptr)
    {
        for (uint8_t pos = 0; pos < extra_head->arity; ++pos)
        {
            const uint8_t v = extra_head->vars[pos];
            const uint64_t mask = opts.position_point_mask(extra_head->shape_id, pos);
            domains_out[v] &= mask;
            if (!domains_out[v])
                return false;
            active_mask |= (uint64_t(1) << v);
        }
    }

    for (uint16_t r = 0; r < rule.role_cnt; ++r)
    {
        const auto &vr = _var_roles[rule.role_off + r];
        uint64_t dom = domains_out[vr.var_id];
        for (uint16_t k = 0; k < vr.role_cnt; ++k)
        {
            const auto &[sid, pos] = _role_entries[vr.role_off + k];
            dom &= opts.position_point_mask(sid, pos);
            if (!dom)
                return false;
        }
        domains_out[vr.var_id] = dom;
        active_mask |= (uint64_t(1) << vr.var_id);
        if (extra_head == nullptr)
        {
            if ((dom & (dom - 1)) == 0)
            {
                if (forced & dom)
                    return false;
                forced |= dom;
            }
            available |= dom;
        }
    }

    if (extra_head != nullptr)
    {
        uint64_t m = active_mask;
        while (m)
        {
            const int v = std::countr_zero(m);
            m &= (m - 1);
            const uint64_t dom = domains_out[v];
            if ((dom & (dom - 1)) == 0)
            {
                if (forced & dom)
                    return false;
                forced |= dom;
            }
            available |= dom;
        }
    }

    return std::popcount(available) >= std::popcount(active_mask);
}

bool ShortRuleIndex::find_match_rule(
    const ShortTargetOptions &opts,
    const CompactLit *head_lit,
    const ShortRule &rule,
    const std::array<uint64_t, 64> &domains,
    uint32_t match_budget,
    bool check_adds_fact,
    std::vector<uint8_t> &mapping_out) const
{
    struct Task
    {
        const CompactLit *lit;
        uint32_t size;
        bool is_head;
    };
    std::array<Task, 128> small_tasks;
    std::vector<Task> wide_tasks;
    const size_t total_lits = static_cast<size_t>(rule.body_lit_cnt) + (head_lit ? 1 : 0);
    Task *tasks = small_tasks.data();
    if (total_lits > small_tasks.size())
    {
        wide_tasks.resize(total_lits);
        tasks = wide_tasks.data();
    }

    size_t t_idx = 0;
    if (head_lit != nullptr)
    {
        const size_t sz = opts.variants(head_lit->shape_id).size();
        if (sz == 0)
            return false;
        tasks[t_idx++] = {head_lit, static_cast<uint32_t>(sz), true};
    }
    for (uint16_t i = 0; i < rule.body_lit_cnt; ++i)
    {
        const CompactLit *bl = &_body_lits[rule.body_lit_off + i];
        const size_t sz = opts.variants(bl->shape_id).size();
        if (sz == 0)
            return false;
        tasks[t_idx++] = {bl, static_cast<uint32_t>(sz), false};
    }

    std::stable_sort(tasks, tasks + total_lits, [](const Task &a, const Task &b) {
        if (a.is_head != b.is_head)
            return a.is_head;
        return a.size < b.size;
    });

    std::array<uint8_t, 64> bound{};
    bound.fill(kUnbound);
    uint64_t used_mask = 0;
    std::array<uint8_t, 64> added{};
    size_t added_len = 0;
    uint32_t remaining = match_budget;

    auto leaf_accepts = [&]() -> bool {
        if (!check_adds_fact)
            return true;
        for (uint16_t i = 0; i < rule.conc_cnt; ++i)
        {
            const auto &cs = _concs[rule.conc_off + i];
            std::array<uint8_t, 8> pts{};
            bool ok = true;
            for (uint8_t k = 0; k < cs.arity; ++k)
            {
                const uint8_t pt = bound[cs.vars[k]];
                if (pt == kUnbound)
                {
                    ok = false;
                    break;
                }
                pts[k] = pt;
            }
            if (!ok)
                continue;
            canonicalize_short_fact(cs.sym_code, cs.arity, pts);
            const uint64_t key = pack_canon_key(cs.pred_id, cs.arity, pts);
            if (!opts.has_known_key(key))
                return true;
        }
        return false;
    };

    auto search = [&](auto &&self, size_t index) -> bool {
        if (index == total_lits)
            return leaf_accepts();

        const CompactLit &lit = *tasks[index].lit;
        const uint8_t arity = lit.arity;
        const auto &candidates = opts.variants(lit.shape_id);
        if (candidates.size() > 8)
        {
            bool all_bound = true;
            for (uint8_t p = 0; p < arity; ++p)
            {
                if (bound[lit.vars[p]] == kUnbound)
                {
                    all_bound = false;
                    break;
                }
            }
            if (all_bound)
            {
                std::array<uint8_t, 8> pts{};
                for (uint8_t p = 0; p < arity; ++p)
                    pts[p] = bound[lit.vars[p]];
                const uint64_t packed = pack_tuple_from_array(pts, arity);
                if (!std::binary_search(candidates.begin(), candidates.end(), packed))
                    return false;
                if (remaining == 0)
                    return false;
                --remaining;
                return self(self, index + 1);
            }
        }

        const auto try_packed = [&](uint64_t packed) -> bool {
            const size_t checkpoint = added_len;
            bool ok = true;
            for (uint8_t p = 0; p < arity; ++p)
            {
                const uint8_t var = lit.vars[p];
                const uint8_t pt = unpack_tuple_col(packed, p);
                if (bound[var] != kUnbound)
                {
                    if (bound[var] != pt)
                    {
                        ok = false;
                        break;
                    }
                }
                else
                {
                    const uint64_t pt_bit = uint64_t(1) << pt;
                    if ((used_mask & pt_bit) != 0 || (domains[var] & pt_bit) == 0)
                    {
                        ok = false;
                        break;
                    }
                    bound[var] = pt;
                    used_mask |= pt_bit;
                    added[added_len++] = var;
                }
            }
            if (ok && self(self, index + 1))
                return true;
            while (added_len > checkpoint)
            {
                const uint8_t v = added[--added_len];
                used_mask &= ~(uint64_t(1) << bound[v]);
                bound[v] = kUnbound;
            }
            return false;
        };

        if (candidates.size() > 8)
        {
            uint8_t first_pos = 255;
            uint8_t second_pos = 255;
            for (uint8_t p = 0; p < arity; ++p)
            {
                if (bound[lit.vars[p]] != kUnbound)
                {
                    first_pos = p;
                    for (uint8_t q = p + 1; q < arity; ++q)
                    {
                        if (bound[lit.vars[q]] != kUnbound)
                        {
                            second_pos = q;
                            break;
                        }
                    }
                    break;
                }
            }
            if (second_pos != 255)
            {
                const auto &entries = opts.lookup_pos2(
                    lit.shape_id, first_pos, second_pos, bound[lit.vars[first_pos]], bound[lit.vars[second_pos]]);
                for (const auto &entry : entries)
                {
                    if (remaining == 0)
                        return false;
                    --remaining;
                    if (try_packed(entry.packed))
                        return true;
                }
                return false;
            }
            if (first_pos != 255)
            {
                const auto &entries = opts.lookup_pos1(lit.shape_id, first_pos, bound[lit.vars[first_pos]]);
                for (const auto &entry : entries)
                {
                    if (remaining == 0)
                        return false;
                    --remaining;
                    if (try_packed(entry.packed))
                        return true;
                }
                return false;
            }
        }

        for (uint64_t packed : candidates)
        {
            if (remaining == 0)
                return false;
            --remaining;
            if (try_packed(packed))
                return true;
        }
        return false;
    };

    if (!search(search, 0))
        return false;

    mapping_out.assign(bound.begin(), bound.begin() + rule.num_vars);
    return true;
}

std::vector<uint32_t> ShortRuleIndex::select_body_candidates(
    const ShortTargetOptions &opts,
    uint32_t target_rank,
    const std::vector<uint32_t> &excluded_ranks,
    size_t candidate_limit) const
{
    std::vector<uint32_t> sorted_excl = excluded_ranks;
    std::sort(sorted_excl.begin(), sorted_excl.end());

    struct QueueState
    {
        uint16_t shape_id;
        size_t pos;
    };
    std::vector<uint16_t> active_shapes;
    for (int sid = 0; sid < _num_shapes; ++sid)
    {
        if (opts._present_mask.test(static_cast<uint16_t>(sid)) && !_by_shape[sid].empty())
            active_shapes.push_back(static_cast<uint16_t>(sid));
    }
    // Explore rarest-predicate buckets first in round-robin.
    std::sort(active_shapes.begin(), active_shapes.end(), [this](uint16_t a, uint16_t b) {
        if (_by_shape[a].size() != _by_shape[b].size())
            return _by_shape[a].size() < _by_shape[b].size();
        return a < b;
    });

    std::deque<QueueState> queues;
    for (uint16_t sid : active_shapes)
        queues.push_back({sid, 0});

    std::vector<uint32_t> selected;
    selected.reserve(std::min(candidate_limit, size_t(4096)));
    std::array<uint64_t, 64> domains{};
    const int n_pts = opts.num_points();

    while (!queues.empty() && selected.size() < candidate_limit)
    {
        QueueState q = queues.front();
        queues.pop_front();
        const auto &bucket = _by_shape[q.shape_id];
        bool picked = false;
        while (q.pos < bucket.size())
        {
            const uint32_t rule_idx = bucket[q.pos++];
            const auto &rule = _rules[rule_idx];
            if (rule.rank == target_rank || rank_excluded(rule.rank, sorted_excl))
                continue;
            if (rule.point_count > n_pts)
                continue;
            if (!opts._present_mask.contains_all(rule.body_mask))
                continue;
            bool counts_ok = true;
            for (uint16_t k = 0; k < rule.body_cnt_cnt; ++k)
            {
                const auto &[sid, need] = _body_counts[rule.body_cnt_off + k];
                if (opts._shape_counts[sid] < need)
                {
                    counts_ok = false;
                    break;
                }
            }
            if (!counts_ok)
                continue;
            if (!compute_binding_domains(rule_idx, opts, nullptr, domains))
                continue;
            selected.push_back(rule_idx);
            picked = true;
            break;
        }
        if (picked && q.pos < bucket.size())
            queues.push_back(q);
    }
    return selected;
}

std::tuple<int64_t, size_t, std::vector<uint8_t>, std::vector<uint32_t>>
ShortRuleIndex::run_body_candidates(
    const ShortTargetOptions &opts,
    const std::vector<uint32_t> &candidates,
    size_t start_idx,
    bool options_changed,
    const std::unordered_map<uint32_t, uint32_t> &failed_at,
    const std::unordered_map<uint16_t, uint32_t> &changed_at,
    uint32_t match_budget) const
{
    std::vector<uint32_t> newly_failed;
    std::vector<uint8_t> mapping;
    std::array<uint64_t, 64> domains{};

    for (size_t idx = start_idx; idx < candidates.size(); ++idx)
    {
        const uint32_t rule_idx = candidates[idx];
        const auto &rule = _rules[rule_idx];
        auto f_it = failed_at.find(rule_idx);
        if (f_it != failed_at.end())
        {
            const uint32_t failed_rev = f_it->second;
            bool changed_since = false;
            for (uint16_t i = 0; i < rule.body_lit_cnt; ++i)
            {
                const uint16_t sid = _body_lits[rule.body_lit_off + i].shape_id;
                auto c_it = changed_at.find(sid);
                if (c_it != changed_at.end() && c_it->second > failed_rev)
                {
                    changed_since = true;
                    break;
                }
            }
            if (!changed_since)
                continue;
        }

        if (!compute_binding_domains(rule_idx, opts, nullptr, domains))
        {
            newly_failed.push_back(rule_idx);
            continue;
        }
        (void)options_changed;
        if (find_match_rule(opts, nullptr, rule, domains, match_budget, true, mapping))
        {
            return {static_cast<int64_t>(rule.rank), idx + 1, std::move(mapping), std::move(newly_failed)};
        }
        newly_failed.push_back(rule_idx);
    }
    return {-1, candidates.size(), {}, std::move(newly_failed)};
}

std::tuple<std::vector<std::pair<uint32_t, std::vector<uint8_t>>>, size_t, size_t>
ShortRuleIndex::find_head_matches(
    const ShortTargetOptions &opts,
    uint16_t head_shape_id,
    uint32_t target_rank,
    const std::vector<uint32_t> &excluded_ranks,
    size_t start_pos,
    size_t candidate_limit,
    uint32_t match_budget,
    size_t max_results) const
{
    std::vector<std::pair<uint32_t, std::vector<uint8_t>>> matches;
    if (head_shape_id >= _num_shapes)
        return {std::move(matches), start_pos, 0};

    std::vector<uint32_t> sorted_excl = excluded_ranks;
    std::sort(sorted_excl.begin(), sorted_excl.end());

    const auto &bucket = _by_head[head_shape_id];
    const int n_pts = opts.num_points();
    size_t tested = 0;
    size_t pos = start_pos;
    std::array<uint64_t, 64> domains{};
    std::vector<uint8_t> mapping;

    while (pos < bucket.size() && tested < candidate_limit && matches.size() < max_results)
    {
        const auto &he = bucket[pos++];
        const uint32_t rule_idx = he.rule_idx;
        const auto &rule = _rules[rule_idx];
        if (rule.rank == target_rank || rank_excluded(rule.rank, sorted_excl))
            continue;
        if (rule.point_count > n_pts)
            continue;
        if (!opts._present_mask.contains_all(rule.body_mask))
            continue;
        bool counts_ok = true;
        for (uint16_t k = 0; k < rule.body_cnt_cnt; ++k)
        {
            const auto &[sid, need] = _body_counts[rule.body_cnt_off + k];
            if (opts._shape_counts[sid] < need)
            {
                counts_ok = false;
                break;
            }
        }
        if (!counts_ok)
            continue;
        if (!compute_binding_domains(rule_idx, opts, &he.head_lit, domains))
            continue;
        ++tested;
        if (find_match_rule(opts, &he.head_lit, rule, domains, match_budget, false, mapping))
            matches.emplace_back(rule.rank, std::move(mapping));
    }
    return {std::move(matches), pos, tested};
}

namespace
{
struct CovLit
{
    uint16_t shape_id = 0;
    uint8_t arity = 0;
    bool is_head = false;
    std::array<uint8_t, 8> vars{};
};

struct CovRoleEntry
{
    uint16_t shape_id = 0;
    uint8_t pos = 0;
};

struct CovVarRole
{
    uint8_t var_id = 0;
    uint32_t role_off = 0;
    uint16_t role_cnt = 0;
};

struct CovRule
{
    uint8_t num_vars = 0;
    uint32_t lit_off = 0;
    uint16_t lit_cnt = 0;
    uint32_t role_off = 0;
    uint16_t role_cnt = 0;
};

struct CovBucket
{
    BitMask512 mask{};
    std::vector<std::pair<uint16_t, uint8_t>> counts;
    std::vector<uint32_t> sources;
};

std::string encode_counts_key(const std::vector<std::pair<uint16_t, uint8_t>> &counts)
{
    std::string key;
    key.resize(counts.size() * 3);
    for (size_t i = 0; i < counts.size(); ++i)
    {
        key[3 * i] = static_cast<char>(counts[i].first & 0xFFu);
        key[3 * i + 1] = static_cast<char>((counts[i].first >> 8) & 0xFFu);
        key[3 * i + 2] = static_cast<char>(counts[i].second);
    }
    return key;
}

bool cov_supports_bindings(
    const CovRule &rule,
    const std::vector<CovVarRole> &var_roles,
    const std::vector<CovRoleEntry> &role_entries,
    const ShortTargetOptions &opts)
{
    uint64_t available = 0;
    uint64_t forced = 0;
    for (uint16_t r = 0; r < rule.role_cnt; ++r)
    {
        const auto &vr = var_roles[rule.role_off + r];
        uint64_t dom = UINT64_MAX;
        for (uint16_t k = 0; k < vr.role_cnt; ++k)
        {
            const auto &entry = role_entries[vr.role_off + k];
            dom &= opts.position_point_mask(entry.shape_id, entry.pos);
            if (!dom)
                return false;
        }
        if ((dom & (dom - 1)) == 0)
        {
            if (forced & dom)
                return false;
            forced |= dom;
        }
        available |= dom;
    }
    return std::popcount(available) >= rule.role_cnt;
}

bool cov_find_match(
    const CovRule &rule,
    const std::vector<CovLit> &all_lits,
    const ShortTargetOptions &opts,
    uint32_t match_budget)
{
    struct Task
    {
        const CovLit *lit;
        uint32_t size;
    };
    std::array<Task, 128> small_tasks;
    std::vector<Task> wide_tasks;
    const size_t total_lits = rule.lit_cnt;
    Task *tasks = small_tasks.data();
    if (total_lits > small_tasks.size())
    {
        wide_tasks.resize(total_lits);
        tasks = wide_tasks.data();
    }

    for (size_t i = 0; i < total_lits; ++i)
    {
        const CovLit *lit = &all_lits[rule.lit_off + i];
        const size_t sz = opts.variants(lit->shape_id).size();
        if (sz == 0)
            return false;
        tasks[i] = {lit, static_cast<uint32_t>(sz)};
    }

    std::stable_sort(tasks, tasks + total_lits, [](const Task &a, const Task &b) {
        if (a.lit->is_head != b.lit->is_head)
            return a.lit->is_head;
        return a.size < b.size;
    });

    std::array<uint8_t, 64> bound{};
    bound.fill(kUnbound);
    uint64_t used_mask = 0;
    std::array<uint8_t, 64> added{};
    size_t added_len = 0;
    uint32_t remaining = match_budget;

    auto search = [&](auto &&self, size_t index) -> bool {
        if (index == total_lits)
            return true;

        const CovLit &lit = *tasks[index].lit;
        const uint8_t arity = lit.arity;
        const auto &candidates = opts.variants(lit.shape_id);
        const auto try_packed = [&](uint64_t packed) -> bool {
            const size_t checkpoint = added_len;
            bool ok = true;
            for (uint8_t p = 0; p < arity; ++p)
            {
                const uint8_t var = lit.vars[p];
                const uint8_t pt = unpack_tuple_col(packed, p);
                if (bound[var] != kUnbound)
                {
                    if (bound[var] != pt)
                    {
                        ok = false;
                        break;
                    }
                }
                else
                {
                    const uint64_t pt_bit = uint64_t(1) << pt;
                    if ((used_mask & pt_bit) != 0)
                    {
                        ok = false;
                        break;
                    }
                    bound[var] = pt;
                    used_mask |= pt_bit;
                    added[added_len++] = var;
                }
            }
            if (ok && self(self, index + 1))
                return true;
            while (added_len > checkpoint)
            {
                const uint8_t v = added[--added_len];
                used_mask &= ~(uint64_t(1) << bound[v]);
                bound[v] = kUnbound;
            }
            return false;
        };

        uint32_t next_offset = 0;
        if (candidates.size() > 8)
        {
            uint8_t first_pos = 255;
            for (uint8_t p = 0; p < arity; ++p)
            {
                if (bound[lit.vars[p]] != kUnbound)
                {
                    first_pos = p;
                    break;
                }
            }
            if (first_pos != 255)
            {
                const auto &entries = opts.lookup_pos1(lit.shape_id, first_pos, bound[lit.vars[first_pos]]);
                for (const auto &entry : entries)
                {
                    if (match_budget > 0)
                    {
                        const uint32_t cost = (entry.offset - next_offset) + 1;
                        if (remaining < cost)
                        {
                            remaining = 0;
                            return false;
                        }
                        remaining -= cost;
                        next_offset = entry.offset + 1;
                    }
                    if (try_packed(entry.packed))
                        return true;
                }
                if (match_budget > 0)
                {
                    const uint32_t tail = static_cast<uint32_t>(candidates.size()) > next_offset
                        ? static_cast<uint32_t>(candidates.size()) - next_offset
                        : 0;
                    remaining = remaining > tail ? remaining - tail : 0;
                }
                return false;
            }
        }

        for (uint32_t offset = 0; offset < candidates.size(); ++offset)
        {
            if (match_budget > 0)
            {
                const uint32_t cost = (offset - next_offset) + 1;
                if (remaining < cost)
                {
                    remaining = 0;
                    return false;
                }
                remaining -= cost;
                next_offset = offset + 1;
            }
            if (try_packed(candidates[offset]))
                return true;
        }
        return false;
    };

    return search(search, 0);
}
} // namespace

std::vector<uint32_t> find_renamed_covered_indices(
    int num_shapes,
    const std::vector<std::vector<std::vector<uint8_t>>> &perms_by_shape,
    const std::vector<std::pair<uint8_t, std::vector<std::pair<uint16_t, std::vector<uint8_t>>>>> &rules,
    size_t candidate_limit,
    uint32_t match_budget)
{
    if (num_shapes < 0 || static_cast<size_t>(num_shapes) > ShortTargetOptions::kMaxShapes)
        throw std::invalid_argument("num_shapes exceeds BitMask512 capacity");
    if (perms_by_shape.size() != static_cast<size_t>(num_shapes))
        throw std::invalid_argument("perms_by_shape size mismatch");

    std::vector<uint32_t> covered;
    std::vector<CovBucket> buckets;
    std::vector<std::vector<size_t>> buckets_by_head(static_cast<size_t>(num_shapes));
    std::unordered_map<std::string, size_t> bucket_index_by_key;
    std::vector<CovRule> stored_rules;
    std::vector<CovLit> all_lits;
    std::vector<CovVarRole> all_roles;
    std::vector<CovRoleEntry> all_role_entries;

    std::vector<uint8_t> target_counts(static_cast<size_t>(num_shapes), 0);
    std::vector<uint16_t> used_sids;
    std::vector<std::pair<uint16_t, uint8_t>> rule_counts;
    std::vector<uint8_t> shape_arity(static_cast<size_t>(num_shapes), 0);

    for (uint32_t rule_i = 0; rule_i < rules.size(); ++rule_i)
    {
        const uint8_t num_vars = rules[rule_i].first;
        const auto &lits_in = rules[rule_i].second;
        if (num_vars > ShortTargetOptions::kMaxPoints)
            throw std::invalid_argument("num_vars exceeds kMaxPoints");

        BitMask512 target_mask{};
        used_sids.clear();
        for (const auto &[sid, vars] : lits_in)
        {
            if (sid >= num_shapes || vars.size() > 8)
                throw std::invalid_argument("Invalid literal shape_id or arity");
            if (target_counts[sid] == 0)
            {
                used_sids.push_back(sid);
                shape_arity[sid] = static_cast<uint8_t>(vars.size());
            }
            ++target_counts[sid];
            target_mask.set(sid);
        }

        std::unique_ptr<ShortTargetOptions> opts;
        size_t examined = 0;
        bool is_covered = false;
        const uint16_t head_sid = lits_in.empty() ? 0 : lits_in[0].first;
        const auto &head_buckets = buckets_by_head[head_sid];

        for (size_t b_idx : head_buckets)
        {
            const auto &bucket = buckets[b_idx];
            if (!target_mask.contains_all(bucket.mask))
                continue;
            bool counts_ok = true;
            for (const auto &[sid, need] : bucket.counts)
            {
                if (target_counts[sid] < need)
                {
                    counts_ok = false;
                    break;
                }
            }
            if (!counts_ok)
                continue;

            if (!opts)
            {
                opts = std::make_unique<ShortTargetOptions>(num_shapes, num_vars);
                std::vector<std::vector<std::vector<uint8_t>>> by_shape(static_cast<size_t>(num_shapes));
                for (const auto &[sid, vars] : lits_in)
                {
                    const auto &perms = perms_by_shape[sid];
                    auto &dest = by_shape[sid];
                    if (perms.empty())
                    {
                        dest.push_back(vars);
                    }
                    else
                    {
                        for (const auto &perm : perms)
                        {
                            std::vector<uint8_t> row(vars.size());
                            for (size_t p = 0; p < vars.size(); ++p)
                                row[p] = vars[perm[p]];
                            dest.push_back(std::move(row));
                        }
                    }
                }
                for (uint16_t sid : used_sids)
                    opts->set_shape_variants(sid, shape_arity[sid], by_shape[sid], target_counts[sid]);
            }

            for (uint32_t src_idx : bucket.sources)
            {
                ++examined;
                const auto &src_rule = stored_rules[src_idx];
                if (cov_supports_bindings(src_rule, all_roles, all_role_entries, *opts) &&
                    cov_find_match(src_rule, all_lits, *opts, match_budget))
                {
                    is_covered = true;
                    break;
                }
                if (candidate_limit > 0 && examined == candidate_limit)
                    break;
            }
            if (is_covered || (candidate_limit > 0 && examined == candidate_limit))
                break;
        }

        if (is_covered)
        {
            covered.push_back(rule_i);
            for (uint16_t sid : used_sids)
                target_counts[sid] = 0;
            continue;
        }

        std::sort(used_sids.begin(), used_sids.end());
        rule_counts.clear();
        rule_counts.reserve(used_sids.size());
        for (uint16_t sid : used_sids)
        {
            rule_counts.emplace_back(sid, target_counts[sid]);
            target_counts[sid] = 0;
        }

        CovRule cr;
        cr.num_vars = num_vars;
        cr.lit_off = static_cast<uint32_t>(all_lits.size());
        cr.lit_cnt = static_cast<uint16_t>(lits_in.size());
        cr.role_off = static_cast<uint32_t>(all_roles.size());

        std::array<std::vector<CovRoleEntry>, 64> roles_by_var;
        for (size_t idx = 0; idx < lits_in.size(); ++idx)
        {
            const auto &[sid, vars] = lits_in[idx];
            CovLit cl;
            cl.shape_id = sid;
            cl.arity = static_cast<uint8_t>(vars.size());
            cl.is_head = (idx == 0);
            for (uint8_t pos = 0; pos < cl.arity; ++pos)
            {
                const uint8_t v = vars[pos];
                if (v >= num_vars)
                    throw std::invalid_argument("Variable id out of range");
                cl.vars[pos] = v;
                roles_by_var[v].push_back({sid, pos});
            }
            all_lits.push_back(cl);
        }

        std::vector<std::pair<uint8_t, uint16_t>> active_vars;
        for (uint8_t v = 0; v < num_vars; ++v)
        {
            auto &entries = roles_by_var[v];
            if (entries.empty())
                continue;
            std::sort(entries.begin(), entries.end(), [](const CovRoleEntry &a, const CovRoleEntry &b) {
                if (a.shape_id != b.shape_id)
                    return a.shape_id < b.shape_id;
                return a.pos < b.pos;
            });
            entries.erase(
                std::unique(entries.begin(), entries.end(), [](const CovRoleEntry &a, const CovRoleEntry &b) {
                    return a.shape_id == b.shape_id && a.pos == b.pos;
                }),
                entries.end());
            active_vars.emplace_back(v, static_cast<uint16_t>(entries.size()));
        }
        std::sort(active_vars.begin(), active_vars.end(), [](const auto &a, const auto &b) {
            if (a.second != b.second)
                return a.second > b.second;
            return a.first < b.first;
        });
        for (const auto &[v, cnt] : active_vars)
        {
            CovVarRole vr;
            vr.var_id = v;
            vr.role_off = static_cast<uint32_t>(all_role_entries.size());
            vr.role_cnt = cnt;
            const auto &entries = roles_by_var[v];
            all_role_entries.insert(all_role_entries.end(), entries.begin(), entries.end());
            all_roles.push_back(vr);
        }
        cr.role_cnt = static_cast<uint16_t>(active_vars.size());

        const uint32_t src_idx = static_cast<uint32_t>(stored_rules.size());
        stored_rules.push_back(cr);

        const std::string key = encode_counts_key(rule_counts);
        auto [it, inserted] = bucket_index_by_key.emplace(key, buckets.size());
        if (inserted)
        {
            const size_t new_b_idx = buckets.size();
            CovBucket b;
            b.mask = target_mask;
            b.counts = rule_counts;
            b.sources.push_back(src_idx);
            buckets.push_back(std::move(b));
            buckets_by_head[head_sid].push_back(new_b_idx);
        }
        else
        {
            buckets[it->second].sources.push_back(src_idx);
        }
    }

    return covered;
}
