#include "matcher_internal.hpp"

using namespace std;
using namespace ddar_matcher_internal;

void CustomRule::prepare_static()
{
    const auto deferred = DeferredPredicates(premises);
    std::unordered_map<std::string,uint64_t> bits;
    static_fits = true;
    for (const auto &s : premises)
        for (size_t i=0; i<GetPointArgsCount(s); ++i)
            if (!bits.contains(s.second[i]))
            {
                if (bits.size()==64) { static_fits=false; break; }
                bits.emplace(s.second[i],uint64_t(1)<<bits.size());
            }
    // The bitset stops tracking names after 64, so this is a lower bound.
    min_required_points = bits.size() + !static_fits;
    indexed_present_mask = 0;
    required_index_mask = 0;
    static_pred_bits.clear();
    static_pred_bits.reserve(premises.size());
    static_masks.clear(); static_deferred.clear();
    for (const auto &s : premises)
    {
        uint64_t mask=0;
        if (static_fits)
            for (size_t i=0;i<GetPointArgsCount(s);++i) mask |= bits.at(s.second[i]);
        const int bit = IndexedPredicateBit(s.first);
        const bool is_deferred = deferred.contains(s.first);
        static_pred_bits.push_back(static_cast<int8_t>(bit));
        static_masks.push_back(mask); static_deferred.push_back(is_deferred);
        if (!is_deferred && bit >= 0)
        {
            const uint16_t flag = static_cast<uint16_t>(1u << bit);
            indexed_present_mask |= flag;
            if (PremiseRequiresIndex(s, bit))
                required_index_mask |= flag;
        }
    }
    early_guard_indices.clear(); early_masks.clear(); early_valid.clear();
    for (size_t idx = 0; idx < guards.size(); ++idx)
    {
        const auto &guard = guards[idx];
        if (!IsEarlyGuardPredicate(guard.first)) continue;
        if (idx > std::numeric_limits<uint16_t>::max()) continue;
        uint64_t mask=0; bool valid=static_fits;
        for (const auto &arg : guard.second)
        {
            auto found=bits.find(arg);
            if (found==bits.end()) valid=false;
            else mask |= found->second;
        }
        early_guard_indices.push_back(static_cast<uint16_t>(idx));
        early_masks.push_back(mask);
        early_valid.push_back(valid);
    }
    implied_ne_pairs = ComputeImpliedNePairs(*this);
    conclusion_all_in_premises.clear();
    conclusion_all_in_premises.reserve(conclusions.size());
    std::unordered_set<std::string> premise_points_fallback;
    if (!static_fits)
    {
        for (const auto &premise : premises)
            for (size_t i = 0; i < GetPointArgsCount(premise); ++i)
                premise_points_fallback.insert(premise.second[i]);
    }
    for (const auto &head : conclusions)
    {
        bool ok = (GetPointArgsCount(head) == head.second.size());
        if (ok)
        {
            if (static_fits)
            {
                for (const auto &point : head.second)
                    if (!bits.contains(point))
                    {
                        ok = false;
                        break;
                    }
            }
            else
            {
                for (const auto &point : head.second)
                    if (!premise_points_fallback.contains(point))
                    {
                        ok = false;
                        break;
                    }
            }
        }
        conclusion_all_in_premises.push_back(ok ? 1 : 0);
    }

    num_vars = static_cast<uint8_t>(bits.size());
    var_names.assign(num_vars, string());
    for (const auto &[var_name, mask_bit] : bits)
        var_names[static_cast<size_t>(std::countr_zero(mask_bit))] = var_name;

    fast_ready = static_fits && num_vars > 0 && !premises.empty() && !conclusions.empty();
    static_premises.clear();
    static_early_guards.clear();
    static_late_guards.clear();
    static_all_guards.clear();
    static_conclusions.clear();
    static_explicit_diff_pairs.clear();
    static_implied_ne_pairs.clear();

    auto compile_atom = [&](const Stmt &stmt, bool as_guard, StaticAtom &out) -> bool
    {
        if (stmt.second.empty() || stmt.second.size() > 8 ||
            GetPointArgsCount(stmt) != stmt.second.size())
            return false;
        const FastPred fp = ClassifyFastPred(stmt.first, as_guard);
        if (fp == FastPred::OTHER)
            return false;
        out.pred = fp;
        out.arity = static_cast<uint8_t>(stmt.second.size());
        out.pred_bit = IndexedBitFromFastPred(fp);
        out.deferred = deferred.contains(stmt.first) ? 1 : 0;
        out.var_mask = 0;
        for (size_t i = 0; i < stmt.second.size(); ++i)
        {
            const auto found = bits.find(stmt.second[i]);
            if (found == bits.end())
                return false;
            const uint8_t vid = static_cast<uint8_t>(std::countr_zero(found->second));
            out.vars[i] = vid;
            out.var_mask |= found->second;
        }
        out.eq8_flags = 0;
        if (out.arity == 8 && (fp == FastPred::EQANGLE || fp == FastPred::EQRATIO))
        {
            if (out.vars[0] == out.vars[2] || out.vars[0] == out.vars[3] ||
                out.vars[1] == out.vars[2] || out.vars[1] == out.vars[3])
                out.eq8_flags |= 1u;
            if ((out.vars[0] == out.vars[2] && out.vars[1] == out.vars[3]) ||
                (out.vars[0] == out.vars[3] && out.vars[1] == out.vars[2]))
                out.eq8_flags |= 2u;
            if (out.vars[4] == out.vars[6] || out.vars[4] == out.vars[7] ||
                out.vars[5] == out.vars[6] || out.vars[5] == out.vars[7])
                out.eq8_flags |= 4u;
            if ((out.vars[4] == out.vars[6] && out.vars[5] == out.vars[7]) ||
                (out.vars[4] == out.vars[7] && out.vars[5] == out.vars[6]))
                out.eq8_flags |= 8u;
        }
        return true;
    };

    if (fast_ready)
    {
        static_premises.reserve(premises.size());
        for (const auto &p : premises)
        {
            StaticAtom atom;
            if (!compile_atom(p, false, atom))
            {
                fast_ready = false;
                break;
            }
            static_premises.push_back(atom);
        }
    }
    if (fast_ready)
    {
        static_all_guards.reserve(guards.size());
        for (const auto &g : guards)
        {
            StaticAtom atom;
            if (!compile_atom(g, true, atom))
            {
                fast_ready = false;
                break;
            }
            static_all_guards.push_back(atom);
            if (IsEarlyGuardFastPred(atom.pred))
            {
                static_early_guards.push_back(atom);
                if (atom.pred == FastPred::GUARD_DIFF && atom.arity == 2 &&
                    atom.vars[0] != atom.vars[1])
                {
                    static_explicit_diff_pairs.push_back(
                        PackVarPair(atom.vars[0], atom.vars[1]));
                }
            }
            else
                static_late_guards.push_back(atom);
        }
        std::sort(static_explicit_diff_pairs.begin(), static_explicit_diff_pairs.end());
        static_explicit_diff_pairs.erase(
            std::unique(static_explicit_diff_pairs.begin(), static_explicit_diff_pairs.end()),
            static_explicit_diff_pairs.end());
    }
    if (fast_ready)
    {
        static_conclusions.reserve(conclusions.size());
        for (const auto &c : conclusions)
        {
            StaticAtom atom;
            if (!compile_atom(c, false, atom))
            {
                fast_ready = false;
                break;
            }
            static_conclusions.push_back(atom);
        }
    }
    if (fast_ready && !implied_ne_pairs.empty())
    {
        static_implied_ne_pairs.reserve(implied_ne_pairs.size());
        for (const auto &[u, v] : implied_ne_pairs)
        {
            const auto fu = bits.find(u);
            const auto fv = bits.find(v);
            if (fu == bits.end() || fv == bits.end())
            {
                fast_ready = false;
                break;
            }
            const uint8_t uid = static_cast<uint8_t>(std::countr_zero(fu->second));
            const uint8_t vid = static_cast<uint8_t>(std::countr_zero(fv->second));
            static_implied_ne_pairs.push_back(PackVarPair(uid, vid));
        }
    }
    requires_eqpoint = false;
    has_cong_or_eqratio = false;
    var_indexed_mask.fill(0);
    if (fast_ready)
    {
        for (const auto &p : static_premises)
        {
            if ((p.pred == FastPred::CONG && p.arity == 4) ||
                (p.pred == FastPred::EQRATIO && p.arity == 8))
                has_cong_or_eqratio = true;
            if (p.pred == FastPred::EQPOINT && p.arity == 2 && p.vars[0] != p.vars[1])
                requires_eqpoint = true;
            if (p.pred_bit >= 0 && !p.deferred &&
                static_cast<uint8_t>(std::popcount(p.var_mask)) == p.arity)
            {
                const uint16_t bit_mask = static_cast<uint16_t>(1u << p.pred_bit);
                uint64_t vm = p.var_mask;
                while (vm)
                {
                    const int v = std::countr_zero(vm);
                    if (v < 64)
                        var_indexed_mask[v] |= bit_mask;
                    vm &= vm - 1;
                }
            }
        }
        if (!requires_eqpoint && !static_conclusions.empty())
        {
            requires_eqpoint = std::all_of(
                static_conclusions.begin(), static_conclusions.end(),
                [](const StaticAtom &c) {
                    return c.pred == FastPred::EQPOINT && c.arity == 2;
                });
        }
    }
    static_prepared=true;
}

// ----------------------------------------------------------------------------
// 辅助成员函数

vector<Stmt> CustomTheoremMatcher::legacy_plan(const CustomRule &rule) const
{
    // 1. 准备并排序前提 (约束强的优先)
    // 注意：只用前提参与 backtrack 匹配；结论不加入 sorted_stmts。
    // 原来把结论也塞进来一起 sort+backtrack，会导致 backtrack 把结论当"已知事实"
    // 去 index 里查，而未被证明的结论自然不在 index 中，mapping 找不到 → raw_results
    // 为空 → 规则永远不会被应用。结论的验证在第 3 步逐条数值校验中完成。
    vector<Stmt> sorted_stmts = rule.premises;

    const auto deferred = DeferredPredicates(rule.premises);
    const bool bound_checks_first = get_config("custom_bound_checks_first", true);
    std::sort(sorted_stmts.begin(), sorted_stmts.end(), [this, &deferred](const Stmt &a, const Stmt &b)
              {
        if (deferred.contains(a.first) != deferred.contains(b.first))
            return deferred.contains(b.first);
        auto it_a = _index.find(a.first), it_b = _index.find(b.first);
        size_t size_a = (it_a != _index.end()) ? it_a->second.size() : 999999;
        size_t size_b = (it_b != _index.end()) ? it_b->second.size() : 999999;
        return size_a < size_b; });

    // Prefer checks whose points were bound by earlier premises. Preserve the
    // original order for ties so independent checks still use index estimates.
    unordered_map<string, uint64_t> variable_bits;
    bool fits_bits = true;
    for (const auto &stmt : sorted_stmts)
        for (size_t i = 0; i < GetPointArgsCount(stmt); ++i)
            if (!variable_bits.contains(stmt.second[i]))
            {
                if (variable_bits.size() == 64) { fits_bits = false; break; }
                variable_bits.emplace(stmt.second[i], uint64_t(1) << variable_bits.size());
            }
    if (fits_bits && get_config("custom_bitset_plan", true))
    {
        vector<uint64_t> masks;
        for (const auto &stmt : sorted_stmts)
        {
            uint64_t mask = 0;
            for (size_t j = 0; j < GetPointArgsCount(stmt); ++j)
                mask |= variable_bits.at(stmt.second[j]);
            masks.push_back(mask);
        }
        uint64_t bound_mask = 0;
        for (size_t first = 0; first < sorted_stmts.size(); ++first)
        {
            size_t best = first;
            for (size_t candidate = first + 1; candidate < sorted_stmts.size(); ++candidate)
            {
                bool candidate_deferred = deferred.contains(sorted_stmts[candidate].first);
                bool best_deferred = deferred.contains(sorted_stmts[best].first);
                if (PreferMatchStep(std::popcount(masks[candidate] & ~bound_mask), candidate_deferred,
                                    std::popcount(masks[best] & ~bound_mask), best_deferred,
                                    bound_checks_first))
                    best = candidate;
            }
            std::rotate(sorted_stmts.begin()+first, sorted_stmts.begin()+best, sorted_stmts.begin()+best+1);
            std::rotate(masks.begin()+first, masks.begin()+best, masks.begin()+best+1);
            bound_mask |= masks[first];
        }
    }
    else
    {
        set<string> bound;
        for (auto first = sorted_stmts.begin(); first != sorted_stmts.end(); ++first)
        {
            auto unbound_count = [&](const Stmt &stmt) {
                set<string> new_points;
                for (size_t i = 0; i < GetPointArgsCount(stmt); ++i)
                    if (!bound.contains(stmt.second[i]))
                        new_points.insert(stmt.second[i]);
                return new_points.size();
            };
            auto best = std::min_element(first, sorted_stmts.end(), [&](const Stmt &a, const Stmt &b) {
                return PreferMatchStep(unbound_count(a), deferred.contains(a.first),
                                       unbound_count(b), deferred.contains(b.first), bound_checks_first);
            });
            std::rotate(first, best, best + 1);
            for (size_t i = 0; i < GetPointArgsCount(*first); ++i)
                bound.insert(first->second[i]);
        }
    }

    // Schedule numerical inequality guards immediately after their last variable
    // is bound. They remain guards, never logical hypotheses. Original premise
    // order and candidate traversal are preserved.
    if (get_config("custom_early_guards", true))
    {
        vector<Stmt> plan;
        set<string> available;
        vector<bool> scheduled(rule.guards.size(), false);
        for (const auto &premise : sorted_stmts)
        {
            plan.push_back(premise);
            for (size_t i = 0; i < GetPointArgsCount(premise); ++i)
                available.insert(premise.second[i]);
            for (size_t i = 0; i < rule.guards.size(); ++i)
            {
                const auto &guard = rule.guards[i];
                if (scheduled[i] || !IsEarlyGuardPredicate(guard.first))
                    continue;
                if (std::all_of(guard.second.begin(), guard.second.end(),
                                [&](const string &arg) { return available.contains(arg); }))
                {
                    Stmt check = guard;
                    if (guard.first == "diff" || guard.first == "angle_defined" ||
                        guard.first == "neqangle" || guard.first == "ncyclic")
                        check.first = "__guard_" + guard.first;
                    plan.push_back(std::move(check));
                    scheduled[i] = true;
                }
            }
        }
        sorted_stmts = std::move(plan);
    }

    return sorted_stmts;
}

vector<Stmt> CustomTheoremMatcher::static_plan(const CustomRule &rule) const
{
    if (!rule.static_prepared || !rule.static_fits || !_bitset_plan || !_early_guards)
        return legacy_plan(rule);
    const size_t n=rule.premises.size();
    vector<size_t> order(n), sizes(n);
    for (size_t i=0;i<n;++i)
    {
        order[i]=i;
        const int8_t bit = rule.static_pred_bits[i];
        sizes[i] = bit >= 0 ? _indexed_sizes[static_cast<size_t>(bit)] : 999999;
    }
    std::sort(order.begin(),order.end(),[&](size_t a,size_t b) {
        if (rule.static_deferred[a]!=rule.static_deferred[b]) return bool(rule.static_deferred[b]);
        return sizes[a]<sizes[b];
    });
    const bool bound_checks_first = _bound_checks_first;
    uint64_t bound=0;
    for (size_t first=0;first<n;++first)
    {
        size_t best=first;
        for (size_t candidate=first+1;candidate<n;++candidate)
        {
            size_t a=order[candidate], b=order[best];
            if (PreferMatchStep(std::popcount(rule.static_masks[a]&~bound), rule.static_deferred[a],
                                std::popcount(rule.static_masks[b]&~bound), rule.static_deferred[b],
                                bound_checks_first)) best=candidate;
        }
        std::rotate(order.begin()+first,order.begin()+best,order.begin()+best+1);
        bound |= rule.static_masks[order[first]];
    }
    vector<Stmt> plan; plan.reserve(n+rule.early_guard_indices.size());
    vector<uint8_t> scheduled(rule.early_guard_indices.size(),0);
    bound=0;
    for (size_t i : order)
    {
        plan.push_back(rule.premises[i]); bound |= rule.static_masks[i];
        for (size_t g=0;g<scheduled.size();++g)
            if (!scheduled[g] && rule.early_valid[g] && (rule.early_masks[g]&~bound)==0)
            {
                auto check = rule.guards[rule.early_guard_indices[g]];
                if (check.first == "diff" || check.first == "angle_defined" ||
                    check.first == "neqangle" || check.first == "ncyclic")
                    check.first = "__guard_" + check.first;
                plan.push_back(std::move(check));
                scheduled[g]=1;
            }
    }
    return plan;
}

namespace ddar_matcher_internal {
size_t insert_plan_additions(vector<Stmt> &plan, vector<pair<size_t, Stmt>> &additions)
{
    if (additions.empty())
        return 0;

    stable_sort(additions.begin(), additions.end(), [](const auto &a, const auto &b) {
        return a.first < b.first;
    });
    vector<Stmt> filtered;
    filtered.reserve(plan.size() + additions.size());
    auto guard = additions.begin();
    for (size_t i = 0; i < plan.size(); ++i)
    {
        while (guard != additions.end() && guard->first == i)
        {
            filtered.push_back(std::move(guard->second));
            ++guard;
        }
        filtered.push_back(std::move(plan[i]));
    }
    plan = std::move(filtered);
    return additions.size();
}

size_t add_implied_distance_checks(vector<Stmt> &plan)
{
    const auto checks_distances = [](const Stmt &stmt) {
        return (stmt.first == "cong" && stmt.second.size() == 4) ||
               (stmt.first == "eqratio" && stmt.second.size() == 8);
    };
    if (std::none_of(plan.begin(), plan.end(), checks_distances))
        return 0;

    using Pair = pair<string_view, string_view>;
    const auto ordered_pair = [](string_view a, string_view b) -> Pair {
        return a < b ? Pair{a, b} : Pair{b, a};
    };
    vector<Pair> checked;
    const auto has_checked = [&](const Pair &p) {
        return std::find(checked.begin(), checked.end(), p) != checked.end();
    };
    for (const auto &stmt : plan)
        if (stmt.first == "__guard_diff" && stmt.second.size() == 2)
        {
            const auto p = ordered_pair(stmt.second[0], stmt.second[1]);
            if (!has_checked(p))
                checked.push_back(p);
        }

    const auto has_missing_check = [&](const Stmt &stmt) {
        if (!checks_distances(stmt))
            return false;
        const auto &args = stmt.second;
        for (size_t j = 0; j < args.size(); j += 2)
            if (!has_checked(ordered_pair(args[j], args[j + 1])))
                return true;
        return false;
    };
    if (std::none_of(plan.begin(), plan.end(), has_missing_check))
        return 0;

    vector<pair<string_view, size_t>> bound_at;
    const auto find_bound = [&](string_view point) -> const size_t * {
        for (const auto &entry : bound_at)
            if (entry.first == point)
                return &entry.second;
        return nullptr;
    };
    vector<pair<size_t, Stmt>> additions;
    for (size_t i = 0; i < plan.size(); ++i)
    {
        const auto &stmt = plan[i];
        const auto &args = stmt.second;
        // These predicates only succeed for distinct endpoints and finite
        // lengths. Test the same condition sooner if both points are bound.
        if (checks_distances(stmt))
        {
            for (size_t j = 0; j < args.size(); j += 2)
            {
                const auto segment = ordered_pair(args[j], args[j + 1]);
                if (has_checked(segment))
                    continue;
                checked.push_back(segment);
                const size_t *first = find_bound(segment.first);
                const size_t *second = find_bound(segment.second);
                if (first != nullptr && second != nullptr)
                {
                    const auto prefix = std::max(*first, *second) + 1;
                    if (prefix < i)
                        additions.push_back({prefix, {"__guard_diff",
                            {string(segment.first), string(segment.second)}}});
                }
            }
        }
        for (size_t j = 0; j < GetPointArgsCount(stmt); ++j)
            if (find_bound(args[j]) == nullptr)
                bound_at.emplace_back(args[j], i);
    }
    return insert_plan_additions(plan, additions);
}

size_t add_implied_nontrivial_checks(vector<Stmt> &plan, const CustomRule &rule)
{
    vector<pair<string, string>> computed;
    if (!rule.static_prepared)
        computed = ComputeImpliedNePairs(rule);
    const auto &pairs = rule.static_prepared ? rule.implied_ne_pairs : computed;
    if (pairs.empty())
        return 0;

    auto ordered_pair = [](string_view a, string_view b) -> pair<string_view, string_view> {
        return a < b ? pair<string_view, string_view>{a, b} : pair<string_view, string_view>{b, a};
    };

    vector<pair<string_view, size_t>> bound_at;
    auto find_bound = [&](string_view point) -> const size_t * {
        for (const auto &entry : bound_at)
            if (entry.first == point)
                return &entry.second;
        return nullptr;
    };

    vector<pair<pair<string_view, string_view>, size_t>> pred_distinct_at;
    vector<pair<pair<string_view, string_view>, size_t>> diff_guard_at;
    auto record_min_step = [](auto &vec, const pair<string_view, string_view> &key, size_t step) {
        if (key.first == key.second)
            return;
        for (auto &entry : vec)
        {
            if (entry.first == key)
            {
                entry.second = std::min(entry.second, step);
                return;
            }
        }
        vec.emplace_back(key, step);
    };
    auto find_step = [](const auto &vec, const pair<string_view, string_view> &key) -> const size_t * {
        for (const auto &entry : vec)
            if (entry.first == key)
                return &entry.second;
        return nullptr;
    };

    for (size_t i = 0; i < plan.size(); ++i)
    {
        const auto &stmt = plan[i];
        const auto &args = stmt.second;
        const size_t n_pts = GetPointArgsCount(stmt);
        for (size_t j = 0; j < n_pts; ++j)
            if (find_bound(args[j]) == nullptr)
                bound_at.emplace_back(args[j], i);

        if (stmt.first == "__guard_diff" && args.size() == 2)
        {
            record_min_step(diff_guard_at, ordered_pair(args[0], args[1]), i);
            continue;
        }
        if (n_pts != args.size())
            continue;
        auto record_pair = [&](size_t a, size_t b) {
            record_min_step(pred_distinct_at, ordered_pair(args[a], args[b]), i);
        };
        if ((stmt.first == "coll" || stmt.first == "midp") && n_pts == 3)
        {
            record_pair(0, 1);
            record_pair(0, 2);
            record_pair(1, 2);
        }
        else if ((stmt.first == "cyclic" || stmt.first == "circle") && n_pts == 4)
        {
            for (size_t a = 0; a < 4; ++a)
                for (size_t b = a + 1; b < 4; ++b)
                    record_pair(a, b);
        }
        else if ((stmt.first == "cong" || stmt.first == "para" || stmt.first == "perp") && n_pts == 4)
        {
            record_pair(0, 1);
            record_pair(2, 3);
        }
        else if ((stmt.first == "eqangle" || stmt.first == "eqratio") && n_pts == 8)
        {
            record_pair(0, 1);
            record_pair(2, 3);
            record_pair(4, 5);
            record_pair(6, 7);
        }
        else if (stmt.first == "eqangle" && n_pts == 6)
        {
            record_pair(0, 1);
            record_pair(1, 2);
            record_pair(3, 4);
            record_pair(4, 5);
        }
        else if ((stmt.first == "simtri" || stmt.first == "simtrir" ||
                  stmt.first == "contri" || stmt.first == "contrir") && n_pts == 6)
        {
            record_pair(0, 1);
            record_pair(1, 2);
            record_pair(0, 2);
            record_pair(3, 4);
            record_pair(4, 5);
            record_pair(3, 5);
        }
    }

    vector<pair<string_view, string_view>> seen;
    vector<pair<size_t, Stmt>> additions;
    for (const auto &[u, v] : pairs)
    {
        const auto seg = ordered_pair(u, v);
        if (seg.first == seg.second)
            continue;
        if (std::find(seen.begin(), seen.end(), seg) != seen.end())
            continue;
        const size_t *first = find_bound(seg.first);
        const size_t *second = find_bound(seg.second);
        if (first == nullptr || second == nullptr)
            continue;
        const size_t last_bind = std::max(*first, *second);
        const size_t prefix = last_bind + 1;
        if (prefix >= plan.size())
            continue;
        if (const size_t *pred_step = find_step(pred_distinct_at, seg);
            pred_step != nullptr && *pred_step <= last_bind)
            continue;
        if (const size_t *diff_step = find_step(diff_guard_at, seg);
            diff_step != nullptr && *diff_step <= prefix)
            continue;
        seen.push_back(seg);
        additions.push_back({prefix, {"__guard_ne_idx", {string(seg.first), string(seg.second)}}});
    }

    return insert_plan_additions(plan, additions);
}

} // namespace ddar_matcher_internal
