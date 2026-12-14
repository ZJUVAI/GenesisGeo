#ifndef DDAR_HPP
#define DDAR_HPP

#include <vector>
#include <map>
#include <string>
#include <cstdint>
#include <memory>
#include <span>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include "problem.hpp"
#include "matcher.hpp"
#include "ar/linear_system.hpp"
#include "ar/reduced_equation.hpp"
#include "typedef.hpp"
#include "theorem.hpp"
#include "solver/application.hpp"
#include "solver/proof.hpp"
#include "solver/object_table.hpp"

class CustomTheoremMatcher;

struct BaseSolverSnapshot
{
    struct SnapStmt
    {
        std::string key;
        std::unique_ptr<Statement> stmt;
        bool proved{false};
        bool needs_ar{false};
        int32_t max_pt_idx{-1};
    };
    struct SnapApp
    {
        uint32_t rule_id{0};
        std::vector<uint32_t> hyp_ids;
        std::vector<uint32_t> conc_ids;
        int32_t max_pt_idx{0};
    };
    std::vector<std::string> rule_names;
    std::vector<SnapStmt> stmts;
    std::vector<SnapApp> pending_apps;
};

class DDARSolver
{
private:
    Problem *_problem;

    size_t _level{0};

    std::vector<std::string> _rule_names;
    std::unordered_map<std::string, uint32_t> _rule_name_ids;
    std::vector<Proof *> _app_proofs;
    std::vector<Application> _applications;
    std::vector<std::vector<uint32_t>> _pending_by_point;
    std::vector<uint32_t> _active_pending;
    int32_t _activated_pt_idx{-1};

    void register_pending_application(uint32_t app_idx, int32_t max_pt_idx)
    {
        if (max_pt_idx <= _activated_pt_idx)
        {
            _active_pending.push_back(app_idx);
            return;
        }
        const size_t bucket_idx = static_cast<size_t>(max_pt_idx);
        if (_pending_by_point.size() <= bucket_idx)
        {
            _pending_by_point.resize(bucket_idx + 1);
        }
        _pending_by_point[bucket_idx].push_back(app_idx);
    }

    std::unordered_map<std::string, std::unique_ptr<Proof>> _statement_proofs;

    std::vector<Proof *> _goals;

    // 旧 AR 候选队列。
    // struct ARCandidate
    // {
    //     Proof *proof;
    //     size_t rank;
    // };
    // std::vector<ARCandidate> _ars;
    // std::vector<Point> _ar_point_limits;

    void run_targeted_ar(size_t max_levels);
    void advance_targeted_ar(const Point &last_point, size_t max_levels);
    bool transfer_perpendicular_equations(const std::unordered_set<Proof *> &requested);
    bool transfer_equal_distance_products(const std::unordered_set<Proof *> &requested);

    std::vector<Proof *> _checked_statements;
    // Proven point equalities only; ordinary facts must not scan the full proof graph.
    std::vector<Proof *> _point_equalities;

    bool _solved{false};
    bool _has_deadline{false};
    std::chrono::steady_clock::time_point _deadline{};

    std::map<std::string, bool> _config;

    bool get_config(const std::string &key, bool default_val = false) const
    {
        auto it = _config.find(key);
        return it != _config.end() ? it->second : default_val;
    }

    LinearSystem _system_slope;
    LinearSystem _system_dist;
    LinearSystem _system_distlog;

    std::unique_ptr<CustomTheoremMatcher> _custom_matcher;
    int _custom_require_point{-1};

    using eqns_map_type = std::unordered_multimap<size_t, ReducedEquation>;

    eqns_map_type _equations_slope;
    eqns_map_type _equations_dist;
    eqns_map_type _equations_distlog;

public:
    bool run_level(const Point &max_pt);

    bool run(size_t max_levels);
    bool run_from_point(size_t point_idx, size_t max_levels);
    BaseSolverSnapshot capture_snapshot() const;

    // 对前提数量过多的 AR 推导语句尝试简化（用若干步 DD 推理替代单步 AR）。
    // 在 run() 收尾时调用；逐个候选交由 ARSimplifier 处理，成功则改写其依赖。
    void simplify_ar();

    size_t get_level() const { return _level; }

    bool is_solved() const { return _solved; }

    void set_deadline(double timeout_seconds)
    {
        if (timeout_seconds > 0.0)
        {
            _has_deadline = true;
            _deadline = std::chrono::steady_clock::now() +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(timeout_seconds));
        }
        else
        {
            _has_deadline = false;
        }
    }

    void copy_deadline_from(const DDARSolver &other)
    {
        _has_deadline = other._has_deadline;
        _deadline = other._deadline;
    }

    bool deadline_exceeded() const
    {
        return _has_deadline && std::chrono::steady_clock::now() >= _deadline;
    }

    const std::vector<Proof *> &goals() const { return _goals; }

    const std::vector<Proof *> &checked_statements() const { return _checked_statements; }

    const Problem &problem() const { return *_problem; }

    Proof *insert_statement(const std::unique_ptr<Statement> &p);

    const std::vector<Application> &applications() const { return _applications; }

    size_t num_applications() const;

    size_t push_established_statement(Proof *pf);

    DDARSolver(Problem *problem, const std::map<std::string, bool> &config = {});
    DDARSolver(Problem *problem, const std::map<std::string, bool> &config, std::vector<Theorem> &&theorems);
    DDARSolver(Problem *problem, const std::map<std::string, bool> &config, const BaseSolverSnapshot &snap, std::vector<Theorem> &&extra_theorems, size_t extra_hyp_start);
    ~DDARSolver();

    const std::map<std::string, bool> &config() const { return _config; }

    void advance_theorem(size_t index);

    uint32_t intern_rule_name(const std::string &rule);

    const std::string &rule_name(uint32_t id) const { return _rule_names[id]; }

    const std::vector<Proof *> &app_proofs() const { return _app_proofs; }

    void insert_application(Theorem thm);

    void insert_application(uint32_t rule_id, std::span<Proof *const> hyps, std::span<Proof *const> concs);

    void set_custom_require_point(int pt) { _custom_require_point = pt; }
    void add_custom_theorems(std::span<const CustomRule> rules,
                             const std::vector<Stmt> &anchor_facts = {},
                         bool anchor_premises = false);

    bool establish_statement(Proof *pf, size_t thm_id);

    void add_established_equations(Proof *pf);

    size_t ar_revision() const
    {
        return _system_dist.rule_version() + _system_slope.rule_version() + _system_distlog.rule_version();
    }
    size_t ar_revision_dist() const { return _system_dist.rule_version(); }
    size_t ar_revision_slope() const { return _system_slope.rule_version(); }
    size_t ar_revision_distlog() const { return _system_distlog.rule_version(); }

    void print_equations() const;

    std::vector<std::tuple<std::vector<std::string>, std::vector<std::vector<std::string>>, std::string>> dependency_graph() const;

    std::vector<ReducedEquation *> insert_equation(const std::unique_ptr<Statement> &pf, std::string type);
};

#endif // DDAR_HPP