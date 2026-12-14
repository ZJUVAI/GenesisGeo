#include "solver/ddar.hpp"
#include "problem.hpp"
#include "solver/application.hpp"
#include "solver/proof.hpp"
#include "solver/simplify.hpp"
#include "matcher.hpp"
#include "profiler.hpp"
#include <vector>
#include <map>
#include <string>
#include <iostream>
#include <type_traits>
#include <cmath>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

using namespace std;

DDARSolver::DDARSolver(Problem *problem, const std::map<std::string, bool> &config)
    : _problem(problem), _config(config)
{
    if (g_ddar_profile.enabled) g_ddar_profile.calls++;
    Matcher matcher(problem, config);
    {
        ScopedDDARTimer _t(g_ddar_profile.insert_app_ms);
        for (auto &thm : std::move(matcher).take_theorems())
        {
            insert_application(std::move(thm));
        }
        if (g_ddar_profile.enabled) g_ddar_profile.total_apps += _applications.size();
        for (const auto &hyp : problem->hypotheses())
        {
            this->insert_statement(hyp->normalize())->prove_by_assumption();
        }
        for (const auto &goal : problem->goals())
        {
            _goals.push_back(this->insert_statement(goal->normalize()));
        }
    }
    // 旧 AR 候选队列填充。
    // std::map<Point, std::vector<size_t>> by_max_point;
    // for (const auto &stmt : matcher.stmts())
    // {
    //     if (stmt->check_numerically())
    //     {
    //         auto *proof = this->insert_statement(stmt->normalize());
    //         by_max_point[proof->max_point()].push_back(_ars.size());
    //         _ars.push_back({proof, 0});
    //     }
    // }
    // _ar_point_limits.reserve(by_max_point.size());
    // for (const auto &[point, candidates] : by_max_point)
    // {
    //     for (const auto index : candidates)
    //     {
    //         _ars[index].rank = _ar_point_limits.size();
    //     }
    //     _ar_point_limits.push_back(point);
    // }
}

DDARSolver::DDARSolver(Problem *problem, const std::map<std::string, bool> &config, std::vector<Theorem> &&theorems)
    : _problem(problem), _config(config)
{
    if (g_ddar_profile.enabled) g_ddar_profile.calls++;
    ScopedDDARTimer _t(g_ddar_profile.insert_app_ms);
    _applications.reserve(theorems.size());
    for (auto &thm : theorems)
    {
        insert_application(std::move(thm));
    }
    if (g_ddar_profile.enabled) g_ddar_profile.total_apps += _applications.size();
    for (const auto &hyp : problem->hypotheses())
    {
        this->insert_statement(hyp->normalize())->prove_by_assumption();
    }
    for (const auto &goal : problem->goals())
    {
        _goals.push_back(this->insert_statement(goal->normalize()));
    }
}

BaseSolverSnapshot DDARSolver::capture_snapshot() const
{
    BaseSolverSnapshot snap;
    snap.rule_names = _rule_names;

    std::unordered_map<const Proof *, uint32_t> proof_to_id;
    proof_to_id.reserve(_statement_proofs.size());

    auto intern_proof = [&](const Proof *pf) -> uint32_t
    {
        auto [it, inserted] = proof_to_id.emplace(pf, static_cast<uint32_t>(snap.stmts.size()));
        if (inserted)
        {
            BaseSolverSnapshot::SnapStmt ss;
            ss.key = pf->statement()->to_string();
            ss.stmt = pf->statement()->clone();
            ss.proved = pf->is_proved();
            ss.needs_ar = pf->contributed_ar();
            ss.max_pt_idx = pf->max_point_idx();
            snap.stmts.push_back(std::move(ss));
        }
        return it->second;
    };

    for (const Proof *pf : _checked_statements)
    {
        intern_proof(pf);
    }

    snap.pending_apps.reserve(_applications.size());
    for (const auto &app : _applications)
    {
        if (app.state() != ApplicationState::PENDING)
            continue;
        BaseSolverSnapshot::SnapApp sa;
        sa.rule_id = app.rule_id();
        sa.max_pt_idx = app.max_point_idx();
        sa.hyp_ids.reserve(app.hypotheses().size());
        for (const Proof *h : app.hypotheses())
            sa.hyp_ids.push_back(intern_proof(h));
        sa.conc_ids.reserve(app.conclusions().size());
        for (const Proof *c : app.conclusions())
            sa.conc_ids.push_back(intern_proof(c));
        snap.pending_apps.push_back(std::move(sa));
    }
    return snap;
}

DDARSolver::DDARSolver(Problem *problem, const std::map<std::string, bool> &config,
                       const BaseSolverSnapshot &snap, std::vector<Theorem> &&extra_theorems,
                       size_t extra_hyp_start)
    : _problem(problem), _config(config)
{
    if (g_ddar_profile.enabled) g_ddar_profile.calls++;
    ScopedDDARTimer _t(g_ddar_profile.insert_app_ms);

    _rule_names = snap.rule_names;
    _rule_name_ids.reserve(_rule_names.size() + 16);
    for (uint32_t i = 0; i < static_cast<uint32_t>(_rule_names.size()); ++i)
    {
        _rule_name_ids.emplace(_rule_names[i], i);
    }

    _statement_proofs.reserve(snap.stmts.size() + extra_theorems.size() * 2 + 32);
    std::vector<Proof *> base_proofs(snap.stmts.size(), nullptr);
    for (size_t i = 0; i < snap.stmts.size(); ++i)
    {
        const auto &ss = snap.stmts[i];
        auto pf = std::make_unique<Proof>(this, ss.stmt->clone(), ss.max_pt_idx);
        Proof *raw = pf.get();
        _statement_proofs.emplace(ss.key, std::move(pf));
        base_proofs[i] = raw;
    }
    for (size_t i = 0; i < snap.stmts.size(); ++i)
    {
        const auto &ss = snap.stmts[i];
        if (!ss.proved)
            continue;
        Proof *raw = base_proofs[i];
        if (raw->is_proved())
            continue;
        if (ss.needs_ar)
        {
            raw->prove_by_assumption();
        }
        else
        {
            raw->set_proved_no_ar(ProofState::PROVED_BY_ASSUMPTION);
        }
    }

    _applications.reserve(snap.pending_apps.size() + extra_theorems.size());
    // Insert z_0 incremental theorems FIRST so run_targeted_ar prioritizes new aux applications
    for (auto &thm : extra_theorems)
    {
        insert_application(std::move(thm));
    }

    std::vector<Proof *> hyps;
    std::vector<Proof *> concs;
    for (const auto &sa : snap.pending_apps)
    {
        hyps.clear();
        for (uint32_t id : sa.hyp_ids)
            hyps.push_back(base_proofs[id]);
        concs.clear();
        for (uint32_t id : sa.conc_ids)
            concs.push_back(base_proofs[id]);
        const size_t proof_offset = _app_proofs.size();
        _app_proofs.insert(_app_proofs.end(), hyps.begin(), hyps.end());
        _app_proofs.insert(_app_proofs.end(), concs.begin(), concs.end());
        const uint32_t app_idx = static_cast<uint32_t>(_applications.size());
        _applications.emplace_back(
            this, sa.rule_id, proof_offset,
            static_cast<uint16_t>(hyps.size()),
            static_cast<uint16_t>(concs.size()),
            sa.max_pt_idx);
        register_pending_application(app_idx, sa.max_pt_idx);
    }
    if (g_ddar_profile.enabled) g_ddar_profile.total_apps += _applications.size();

    const auto &all_hyps = problem->hypotheses();
    for (size_t i = extra_hyp_start; i < all_hyps.size(); ++i)
    {
        this->insert_statement(all_hyps[i]->normalize())->prove_by_assumption();
    }
    for (const auto &goal : problem->goals())
    {
        _goals.push_back(this->insert_statement(goal->normalize()));
    }
}

bool DDARSolver::run_level(const Point &max_pt)
{
    ScopedDDARTimer _t(g_ddar_profile.run_level_ms);
    if (g_ddar_profile.enabled) g_ddar_profile.run_level_calls++;
    size_t num_stmts = _checked_statements.size();
    _level++;

    // 旧 AR 候选队列遍历。
    // if (!_ars.empty())
    // {
    //     const auto available = std::upper_bound(_ar_point_limits.begin(), _ar_point_limits.end(), max_pt)
    //         - _ar_point_limits.begin();
    //     const auto limit = static_cast<size_t>(available);
    //     bool removed = true;
    //     while (removed && !_ars.empty())
    //     {
    //         removed = false;
    //         size_t remaining = 0;
    //         for (const auto candidate : _ars)
    //         {
    //             if (candidate.rank < limit)
    //             {
    //                 candidate.proof->ar(_level);
    //                 if (candidate.proof->is_proved())
    //                 {
    //                     removed = true;
    //                     continue;
    //                 }
    //             }
    //             _ars[remaining++] = candidate;
    //         }
    //         _ars.resize(remaining);
    //     }
    // }

    const int32_t max_pt_idx = _problem->point_index(max_pt);
    if (max_pt_idx > _activated_pt_idx)
    {
        const int32_t limit = std::min(max_pt_idx, static_cast<int32_t>(_pending_by_point.size()) - 1);
        for (int32_t p = _activated_pt_idx + 1; p <= limit; ++p)
        {
            auto &bucket = _pending_by_point[static_cast<size_t>(p)];
            if (!bucket.empty())
            {
                _active_pending.insert(_active_pending.end(), bucket.begin(), bucket.end());
                bucket.clear();
            }
        }
        _activated_pt_idx = max_pt_idx;
    }

    size_t write_idx = 0;
    const size_t active_n = _active_pending.size();
    for (size_t k = 0; k < active_n; ++k)
    {
        if ((k & 255u) == 0u && deadline_exceeded())
        {
            for (size_t r = k; r < active_n; ++r)
            {
                _active_pending[write_idx++] = _active_pending[r];
            }
            _active_pending.resize(write_idx);
            return false;
        }
        const uint32_t idx = _active_pending[k];
        auto &app = _applications[idx];
        if (app.state() != ApplicationState::PENDING)
        {
            continue;
        }
        if (max_pt_idx >= 0 ? app.max_point_idx() <= max_pt_idx : app.max_point() <= max_pt)
        {
            advance_theorem(idx);
        }
        if (app.state() == ApplicationState::PENDING)
        {
            _active_pending[write_idx++] = idx;
        }
    }
    _active_pending.resize(write_idx);

    if (deadline_exceeded())
    {
        return false;
    }

    if (!_problem->goals().empty())
    {
        bool res = true;
        for (auto &goal : _goals)
        {
            if (!goal->is_proved())
            {
                goal->ar(_level);
                if (!goal->is_proved())
                {
                    res = false;
                }
            }
        }
        _solved = res;
    }

    return num_stmts < _checked_statements.size();
}

bool DDARSolver::run(size_t max_levels)
{
    bool has_goal = !_problem->goals().empty();

    if (get_config("skip_point_prefixes", false) && !_problem->points().empty())
    {
        const Point &last_pt = _problem->points().back();
        for (size_t i = 0; i < max_levels; ++i)
        {
            if (deadline_exceeded())
            {
                return false;
            }
            const bool progressed = run_level(last_pt);
            if (_solved)
            {
                return true;
            }
            if (!progressed)
            {
                break;
            }
        }
    }
    else
    {
        for (Point const &pt : _problem->points())
        {
            if (deadline_exceeded())
            {
                return false;
            }
            for (size_t i = 0; i < max_levels; ++i)
            {
                if (deadline_exceeded())
                {
                    return false;
                }
                const bool progressed = run_level(pt);
                if (_solved)
                {
                    return true;
                }
                if (!progressed)
                {
                    break;
                }
            }
            if (_solved || deadline_exceeded())
            {
                return _solved;
            }
        }
    }
    if (deadline_exceeded())
    {
        return false;
    }
    if (!has_goal)
    {
        _solved = true;
    }
    else if (max_levels > 0 && get_config("targeted_ar", true))
    {
        ScopedDDARTimer _t(g_ddar_profile.targeted_ar_ms);
        run_targeted_ar(max_levels);
    }
    return _solved;
}

bool DDARSolver::run_from_point(size_t point_idx, size_t max_levels)
{
    const bool has_goal = !_problem->goals().empty();
    const auto &pts = _problem->points();
    for (size_t p = point_idx; p < pts.size(); ++p)
    {
        if (deadline_exceeded())
            return false;
        for (size_t i = 0; i < max_levels; ++i)
        {
            if (deadline_exceeded())
                return false;
            const bool progressed = run_level(pts[p]);
            if (_solved)
                return true;
            if (!progressed)
                break;
        }
        if (_solved || deadline_exceeded())
            return _solved;
    }
    if (deadline_exceeded())
        return false;
    if (!has_goal)
    {
        _solved = true;
    }
    else if (max_levels > 0 && get_config("targeted_ar", true))
    {
        ScopedDDARTimer _t(g_ddar_profile.targeted_ar_ms);
        run_targeted_ar(max_levels);
    }
    return _solved;
}

void DDARSolver::simplify_ar()
{
    if (deadline_exceeded())
    {
        return;
    }
    // 阈值：仅对依赖数 >= SIMPLIFY_PREMISE_THRESHOLD 的 AR 语句尝试简化。
    constexpr size_t SIMPLIFY_PREMISE_THRESHOLD = 4;

    // 先收集候选 Proof*（指针在 _statement_proofs 中由 unique_ptr 持有，稳定不失效）。
    // 简化过程中 ARSimplifier 可能 insert_statement 新中间语句、改动 _checked_statements，
    // 因此不能边遍历边处理；但候选以 Proof* 为身份，无需像扁平图那样按结论重定位。
    std::vector<Proof *> candidates;
    for (Proof *pf : _checked_statements)
    {
        const ProofState st = pf->state();
        const bool is_ar = (st == ProofState::PROVED_AR_DIST ||
                            st == ProofState::PROVED_AR_SLOPE ||
                            st == ProofState::PROVED_AR_DISTLOG);
        if (is_ar && pf->get_dependencies().size() > SIMPLIFY_PREMISE_THRESHOLD)
        {
            candidates.push_back(pf);
        }
    }

    std::unordered_map<const Proof *, std::string> normalized_keys;
    auto normalized_key = [&normalized_keys](const Proof *proof) -> const std::string &
    {
        auto [entry, inserted] = normalized_keys.try_emplace(proof);
        if (inserted)
        {
            entry->second = proof->statement()->normalize()->to_string();
        }
        return entry->second;
    };

    std::unordered_map<const Proof *, size_t> closure_visits;
    size_t closure_epoch = 0;

    for (Proof *target : candidates)
    {
        ARSimplifier simplifier(this, target);
        std::pair<bool, std::vector<ARSimplifier::SubProof>> result = simplifier.run_new();
        if (!result.first)
        {
            // 简化失败：打印原始前提与结论，便于排查哪些 AR 推理无法被 DD 重证。
            // cout << "[simplify_ar] FAILED to simplify: "
            //      << target->statement()->to_string()
            //      << " (reason: " << target->reason() << ")" << endl;
            // cout << "    premises (" << target->get_dependencies().size() << "):" << endl;
            // for (Proof *dep : target->get_dependencies())
            // {
            //     cout << "      " << dep->statement()->to_string() << endl;
            // }
            continue;
        }

        const std::vector<ARSimplifier::SubProof> &subgraph = result.second;

        // 简化成功：先记录简化前的原始前提，便于与简化后对比。
        // cout << "[simplify_ar] SIMPLIFIED: "
        //      << target->statement()->to_string()
        //      << " (reason: " << target->reason() << ")" << endl;
        // cout << "    before (" << target->get_dependencies().size()
        //      << " premises):" << endl;
        // for (Proof *dep : target->get_dependencies())
        // {
        //     cout << "      " << dep->statement()->to_string() << endl;
        // }

        // 计算 target 原始依赖的传递依赖闭包。子图中凡是落在闭包内的结论，
        // 都是 target 所依赖的既有事实 —— 不得改写（改写会破坏原推导并可能成环）。
        // 仅更新「不被 D1-Dn (传递)依赖」的结论：即 target 本身及新引入的中间语句。
        ++closure_epoch;
        {
            std::vector<Proof *> stack = target->get_dependencies();
            while (!stack.empty())
            {
                Proof *cur = stack.back();
                stack.pop_back();
                if (cur == nullptr)
                {
                    continue;
                }
                auto &visited_epoch = closure_visits[cur];
                if (visited_epoch == closure_epoch)
                {
                    continue;
                }
                visited_epoch = closure_epoch;
                for (Proof *dep : cur->get_dependencies())
                {
                    stack.push_back(dep);
                }
            }
        }

        // cout << "[simplify_ar] simplifying: " << target->statement()->to_string()
        //      << " (orig deps: " << target->get_dependencies().size()
        //      << ", subgraph steps: " << subgraph.size() << ")" << endl;

        // 打印简化后的完整证明子图（每一步结论及其依赖），不跳过任何步骤。
        // cout << "    after (" << subgraph.size() << " steps):" << endl;
        for (const ARSimplifier::SubProof &step : subgraph)
        {
            // cout << "      " << step.conclusion->statement()->to_string() << " <-";
            // for (Proof *d : step.deps)
            // {
            //     cout << " [" << d->statement()->to_string() << "]";
            // }
            // cout << endl;
        }

        // 定位 target 在 _checked_statements 中的位置，新中间语句插在它之前以维护拓扑序。
        auto target_it = std::find(_checked_statements.begin(), _checked_statements.end(), target);

        for (const ARSimplifier::SubProof &step : subgraph)
        {
            Proof *concl = step.conclusion;

            // 闭包内的既有事实：保持不变，跳过。
            const auto visited = closure_visits.find(concl);
            if (concl != target && visited != closure_visits.end() && visited->second == closure_epoch)
            {
                continue;
            }

            // 新引入的中间语句尚不在 _checked_statements 中，插到 target 之前。
            if (concl != target && !concl->is_proved())
            {
                target_it = _checked_statements.insert(target_it, concl);
                ++target_it; // 保持指向 target，后续中间语句继续插在其前
            }

            // 诊断：检测这一步 update 是否会把 concl 直接指回自身（自环），
            // 或指向本步之外某条与 concl 同规范式的依赖。node 身份以
            // normalize()->to_string() 为准，与依赖图/环检测一致。
            const auto &concl_key = normalized_key(concl);
            std::vector<Proof *> clean_deps;
            clean_deps.reserve(step.deps.size());
            for (Proof *dep : step.deps)
            {
                if (dep != nullptr &&
                    normalized_key(dep) == concl_key)
                {
                    // cout << "[simplify_ar][SELF-DEP] target=" << target->statement()->to_string()
                    //      << "  concl=" << concl->statement()->to_string()
                    //      << "  依赖里出现了与结论同式的项，已剔除以避免自环" << endl;
                    continue; // 剔除自依赖
                }
                clean_deps.push_back(dep);
            }

            concl->update(std::move(clean_deps));
        }
    }
}

void DDARSolver::advance_theorem(size_t index)
{
    auto &app = _applications[index];
    if (app.state() != ApplicationState::PENDING)
    {
        return;
    }

    // With explicit goals, AR checks only rule premises and the goals.
    app.advance_proof(_level, _goals.empty());
    if (app.state() == ApplicationState::PROVED)
    {
        for (auto *p : app.conclusions())
        {
            establish_statement(p, index);
        }
    }
}

uint32_t DDARSolver::intern_rule_name(const string &rule)
{
    auto [it, inserted] = _rule_name_ids.emplace(rule, static_cast<uint32_t>(_rule_names.size()));
    if (inserted)
    {
        _rule_names.push_back(it->first);
    }
    return it->second;
}

void DDARSolver::insert_application(Theorem thm)
{
    const uint32_t rule_id = intern_rule_name(thm.rule());
    vector<Proof *> hyps;
    hyps.reserve(thm.hypotheses().size());
    for (const auto &stmt : thm.hypotheses())
    {
        hyps.push_back(insert_statement(stmt));
    }
    vector<Proof *> concs;
    concs.reserve(thm.conclusions().size());
    for (const auto &stmt : thm.conclusions())
    {
        concs.push_back(insert_statement(stmt));
    }
    insert_application(rule_id, hyps, concs);
}

void DDARSolver::insert_application(uint32_t rule_id, std::span<Proof *const> hyps, std::span<Proof *const> concs)
{
    if (hyps.size() > std::numeric_limits<uint16_t>::max() ||
        concs.size() > std::numeric_limits<uint16_t>::max())
    {
        throw std::length_error("Application has too many hypotheses or conclusions");
    }
    int32_t max_point_idx = -1;
    for (Proof *pf : hyps)
    {
        max_point_idx = std::max(max_point_idx, pf->max_point_idx());
    }
    for (Proof *pf : concs)
    {
        max_point_idx = std::max(max_point_idx, pf->max_point_idx());
    }
    if (max_point_idx < 0)
    {
        max_point_idx = 0;
    }
    const size_t proof_offset = _app_proofs.size();
    _app_proofs.insert(_app_proofs.end(), hyps.begin(), hyps.end());
    _app_proofs.insert(_app_proofs.end(), concs.begin(), concs.end());
    const uint32_t app_idx = static_cast<uint32_t>(_applications.size());
    _applications.emplace_back(
        this, rule_id, proof_offset,
        static_cast<uint16_t>(hyps.size()),
        static_cast<uint16_t>(concs.size()),
        max_point_idx);
    register_pending_application(app_idx, max_point_idx);
}

DDARSolver::~DDARSolver() = default;

void DDARSolver::add_custom_theorems(std::span<const CustomRule> rules,
                                     const vector<Stmt> &anchor_facts, bool anchor_premises)
{
    ScopedDDARTimer _t(g_ddar_profile.custom_match_ms);
    if (!_custom_matcher)
        _custom_matcher = std::make_unique<CustomTheoremMatcher>(_problem, _config, this);
    _custom_matcher->set_require_point(_custom_require_point);
    _custom_matcher->match_rules(rules, anchor_facts, anchor_premises);
}

Proof *DDARSolver::insert_statement(const unique_ptr<Statement> &p)
{
    auto key = p->to_string();
    const auto existing = _statement_proofs.find(key);
    if (existing != _statement_proofs.end())
    {
        return existing->second.get();
    }

    auto proof = std::make_unique<Proof>(this, p->clone());
    Proof *result = proof.get();
    _statement_proofs.emplace(std::move(key), std::move(proof));
    result->initial();
    return result;
}

vector<tuple<vector<string>, vector<vector<string>>, string>> DDARSolver::dependency_graph() const
{
    vector<tuple<vector<string>, vector<vector<string>>, string>> res;

    for (const auto &pf : _checked_statements)
    {
        if (!pf->is_proved())
        {
            cout << "?????" << endl;
            continue;
        }
        // if (pf->state() == ProofState::PROVED_AR)
        // {
        //     pf->print_equations();
        // }
        vector<vector<string>> deps;
        // bool flag = false;
        for (const auto &dep : pf->get_dependencies())
        {
            deps.push_back(dep->statement()->normalize()->to_tokens());
        }
        res.push_back({pf->statement()->normalize()->to_tokens(), deps, pf->reason()});
    }

    return res;
}

size_t DDARSolver::num_applications() const
{
    return _applications.size();
}

size_t DDARSolver::push_established_statement(Proof *pf)
{
    size_t const index = _checked_statements.size();
    _checked_statements.push_back(pf);
    if (pf->name() == "eqpoint")
        _point_equalities.push_back(pf);
    return index;
}

void DDARSolver::print_equations() const
{
    cout << "Slope Equations:" << endl;
    for (const auto &[hash, red_eqn] : _equations_slope)
    {
        cout << "Equation: " << red_eqn.original_equation() << endl;
        cout << "Reduced Equation: " << red_eqn.remainder() << endl;
        cout << endl;
    }
    cout << "Dist Equations:" << endl;
    for (const auto &[hash, red_eqn] : _equations_dist)
    {
        cout << "Equation: " << red_eqn.original_equation() << endl;
        cout << "Reduced Equation: " << red_eqn.remainder() << endl;
        cout << endl;
    }
    cout << "DistLog Equations:" << endl;
    for (const auto &[hash, red_eqn] : _equations_distlog)
    {
        cout << "Equation: " << red_eqn.original_equation() << endl;
        cout << "Reduced Equation: " << red_eqn.remainder() << endl;
        cout << endl;
    }

    _system_dist.print_equations();

    _system_distlog.print_equations();

    _system_slope.print_equations();
}

bool DDARSolver::establish_statement(Proof *pf, size_t thm_id)
{
    if (pf->is_proved())
    {
        return false;
    }
    pf->set_theorem(thm_id, _level);
    return true;
}

vector<ReducedEquation *> DDARSolver::insert_equation(const unique_ptr<Statement> &pf, string type)
{
    const bool using_exp = get_config("using_exp");
    auto store = [](auto equations, LinearSystem &system, eqns_map_type &cache) {
        vector<ReducedEquation *> result;
        result.reserve(equations.size());
        for (const auto &equation : equations)
        {
            if (equation->empty())
            {
                continue;
            }
            equation->make_monic();
            const size_t hash = std::hash<Equation>{}(*equation);
            const auto [first, last] = cache.equal_range(hash);
            auto entry = find_if(first, last, [&](const auto &pair) {
                return pair.second.original_equation() == *equation;
            });
            if (entry == last)
            {
                entry = cache.emplace(piecewise_construct,
                    forward_as_tuple(hash), forward_as_tuple(std::move(*equation), &system));
            }
            result.push_back(&entry->second);
        }
        return result;
    };

    if (type == "dist")
    {
        return store(pf->as_equation_dist(using_exp), _system_dist, _equations_dist);
    }
    if (type == "slope")
    {
        return store(pf->as_equation_slope(using_exp), _system_slope, _equations_slope);
    }
    if (type == "distlog")
    {
        return store(pf->as_equation_distlog(using_exp), _system_distlog, _equations_distlog);
    }
    return {};
}

void DDARSolver::add_established_equations(Proof *pf)
{
    const size_t before_ar = ar_revision();
    _system_dist.add_reduced_equation(pf, "dist");
    _system_distlog.add_reduced_equation(pf, "distlog");
    _system_slope.add_reduced_equation(pf, "slope");
    if (ar_revision() != before_ar)
    {
        pf->mark_contributed_ar();
    }
    // Snapshot pairs before transferring: proving a replacement can append
    // further statements (and equalities) to _checked_statements recursively.
    vector<pair<Proof *, Proof *>> transfers;
    if (pf->name() == "eqpoint")
    {
        for (Proof *original : _checked_statements)
            if (original != pf)
                transfers.emplace_back(pf, original);
    }
    else
    {
        // Facts established after an equality must receive the same transfer
        // as facts established before it; premise order must not matter.
        for (Proof *equality : _point_equalities)
            transfers.emplace_back(equality, pf);
    }
    for (const auto &[equality, original] : transfers)
    {
        const auto points = equality->statement()->points();
        const Point p = points[0], q = points[1];
        const bool has_p = original->statement()->contain(p);
        const bool has_q = original->statement()->contain(q);
        if (has_p == has_q)
            continue;
        auto statement = original->statement()->replace(has_p ? p : q, has_p ? q : p);
        if (!statement->check_numerically())
            continue;
        Proof *replacement = insert_statement(statement->normalize());
        if (!replacement->is_proved())
            replacement->set_proved(equality, original);
    }
}
