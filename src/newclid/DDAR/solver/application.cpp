#include "solver/application.hpp"
#include "solver/ddar.hpp"
#include "solver/proof.hpp"

using namespace std;

Application::Application(const DDARSolver *solver, uint32_t rule_id, size_t proof_offset,
                         uint16_t hyp_count, uint16_t conc_count, int32_t max_point_idx)
    : _solver(solver),
      _proof_offset(proof_offset),
      _rule_id(rule_id),
      _max_point_idx(max_point_idx),
      _hyp_count(hyp_count),
      _conc_count(conc_count)
{
}

std::span<Proof *const> Application::hypotheses() const
{
    return {_solver->app_proofs().data() + _proof_offset, _hyp_count};
}

std::span<Proof *const> Application::conclusions() const
{
    return {_solver->app_proofs().data() + _proof_offset + _hyp_count, _conc_count};
}

const Point &Application::max_point() const
{
    return _solver->problem().point(static_cast<size_t>(_max_point_idx));
}

const std::string &Application::rule() const
{
    return _solver->rule_name(_rule_id);
}

void Application::advance_proof(long long depth, bool check_conclusions_with_ar)
{
    if (_state != ApplicationState::PENDING)
    {
        return;
    }

    if (!check_conclusions_with_ar)
    {
        // Fast path (explicit goals): discard immediately if all conclusions are already proved
        // before running any expensive AR checks on hypotheses.
        bool conclusion_proved = true;
        for (auto *pf : conclusions())
        {
            if (!pf->is_proved())
            {
                conclusion_proved = false;
                break;
            }
        }
        if (conclusion_proved)
        {
            _state = ApplicationState::DISCARDED;
            return;
        }

        // Early-exit once >= 2 hypotheses remain unproved after AR:
        // the application cannot fire this level and cannot be a unique_missing_premise for targeted_ar.
        bool hypotheses_proved = true;
        int missing = 0;
        for (auto *pf : hypotheses())
        {
            if (!pf->is_proved())
            {
                pf->ar(depth);
            }
            if (!pf->is_proved())
            {
                hypotheses_proved = false;
                if (++missing >= 2)
                {
                    return;
                }
            }
            else if (pf->depth() >= depth)
            {
                hypotheses_proved = false;
            }
        }
        if (hypotheses_proved)
        {
            _state = ApplicationState::PROVED;
        }
        return;
    }

    bool hypotheses_proved = true;

    for (auto *pf : hypotheses())
    {
        pf->ar(depth);
        if (!pf->is_proved() || pf->depth() >= depth)
        {
            hypotheses_proved = false;
        }
    }

    if (hypotheses_proved)
    {
        _state = ApplicationState::PROVED;
        return;
    }

    bool conclusion_proved = true;

    for (auto *pf : conclusions())
    {
        pf->ar(depth);
        conclusion_proved &= pf->is_proved();
    }

    if (conclusion_proved)
    {
        _state = ApplicationState::DISCARDED;
        return;
    }
}

ostream &operator<<(ostream &out, const ApplicationState &state)
{
    switch (state)
    {
    case ApplicationState::PENDING:
        return out << "pending";
    case ApplicationState::PROVED:
        return out << "proved";
    case ApplicationState::DISCARDED:
        return out << "discarded";
    }
    return out;
}