#ifndef PROOF_HPP
#define PROOF_HPP

#include "predicate/statement.hpp"
#include "solver/ddar.hpp"
#include "type/rational.hpp"
#include "ar/reduced_equation.hpp"

#include <cstdint>
#include <set>
#include <optional>
#include <set>
#include <type_traits>

enum class ProofState : uint8_t
{
    NOT_PROVED,
    PROVED_BY_ASSUMPTION,
    PROVED_NUMERICALLY,
    PROVED_TRIVIAL,
    PROVED_AR_DIST,
    PROVED_AR_SLOPE,
    PROVED_AR_DISTLOG,
    PROVED_BY_THEOREM,
    PROVED_BY_DOUBLEPOINT,
    PROVED_AR_SIMPLIFIED,
};

class Proof
{
public:
    Proof(DDARSolver *solver, std::unique_ptr<Statement> &&p);
    Proof(DDARSolver *solver, std::unique_ptr<Statement> &&p, int32_t max_point_idx);

    void prove_by_assumption();
    void set_proved_no_ar(ProofState state) { _state = state; _depth = 0; }
    void mark_contributed_ar() { _contributed_ar = true; }
    bool contributed_ar() const { return _contributed_ar; }

    bool is_proved() const { return _state != ProofState::NOT_PROVED; }

    ProofState state() const { return _state; }

    void ar(long long depth = -1);
    void collect_residual_distances(std::set<TermArg> &distances);
    void collect_product_distances(std::set<TermArg> &distances);

    long long depth() const { return _depth; }

    void initial();

    const std::unique_ptr<Statement> &statement() const;

    std::vector<Proof *> get_dependencies() const;

    std::string reason() const;

    void set_theorem(size_t index, long long depth = -1);

    void set_proved(Proof *doublepoint, Proof *original);

    void set_proved(ProofState state);

    void update(std::vector<Proof *> deps);

    void print_equations() const;

    const size_t &theorem() const { return _theoremId; }

    const DDARSolver *solver() const { return _solver; }

    std::string name() const { return _statement->name(); }

    Point max_point() const { return _statement->max_point(); }

    int32_t max_point_idx() const { return _max_point_idx; }

    std::vector<ReducedEquation *> reduced_equations(std::string type)
    {
        ensure_equations_initialized();
        if (type == "dist")
        {
            return _eqn_dist;
        }
        if (type == "distlog")
        {
            return _eqn_distlog;
        }
        if (type == "slope")
        {
            return _eqn_slope;
        }
        return {};
    }

private:
    void ensure_equations_initialized();

    DDARSolver *_solver;
    std::unique_ptr<Statement> _statement;
    size_t _theoremId;
    ProofState _state{ProofState::NOT_PROVED};
    std::vector<ReducedEquation *> _eqn_dist;
    std::vector<ReducedEquation *> _eqn_slope;
    std::vector<ReducedEquation *> _eqn_distlog;
    ReducedEquation *_dep;
    std::vector<Proof *> _deps;
    int32_t _max_point_idx{-1};
    long long _depth{-1};
    bool _equations_initialized{false};
    bool _no_ar{false};
    bool _contributed_ar{false};
    size_t _last_rev_dist{static_cast<size_t>(-1)};
    size_t _last_rev_slope{static_cast<size_t>(-1)};
    size_t _last_rev_distlog{static_cast<size_t>(-1)};
};

#endif // PROOF_HPP