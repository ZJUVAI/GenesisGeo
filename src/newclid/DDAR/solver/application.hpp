#ifndef APPLICATION_HPP
#define APPLICATION_HPP
#include <cstdint>
#include <span>
#include <string>
#include <vector>

class Point;
class Proof;
class DDARSolver;

enum class ApplicationState : uint8_t
{
    PENDING,
    PROVED,
    DISCARDED,
};

class Application
{
public:
    Application(const DDARSolver *solver, uint32_t rule_id, size_t proof_offset,
                uint16_t hyp_count, uint16_t conc_count, int32_t max_point_idx);

    void advance_proof(long long depth, bool check_conclusions_with_ar);

    ApplicationState state() const { return _state; }

    std::span<Proof *const> hypotheses() const;

    std::span<Proof *const> conclusions() const;

    const Point &max_point() const;

    uint32_t rule_id() const { return _rule_id; }

    int32_t max_point_idx() const { return _max_point_idx; }

    const std::string &rule() const;

private:
    const DDARSolver *_solver{nullptr};
    size_t _proof_offset{0};
    uint32_t _rule_id{0};
    int32_t _max_point_idx{-1};
    uint16_t _hyp_count{0};
    uint16_t _conc_count{0};
    ApplicationState _state{ApplicationState::PENDING};
};

std::ostream &operator<<(std::ostream &out, const ApplicationState &state);

#endif // APPLICATION_HPP