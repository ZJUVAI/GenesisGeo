#ifndef DDAR_PROFILER_HPP
#define DDAR_PROFILER_HPP

#include <chrono>
#include <cstdint>
#include <map>
#include <string>

struct DDARProfileStats
{
    bool enabled{false};
    uint64_t calls{0};
    double load_ms{0.0};
    double matcher_simtri_ms{0.0};
    double matcher_between_ms{0.0};
    double matcher_eqangle_ms{0.0};
    double matcher_circles_ms{0.0};
    double matcher_ortho_ms{0.0};
    double insert_app_ms{0.0};
    double run_level_ms{0.0};
    uint64_t run_level_calls{0};
    uint64_t total_apps{0};
    double targeted_ar_ms{0.0};
    double custom_match_ms{0.0};

    void reset()
    {
        calls = 0;
        load_ms = 0.0;
        matcher_simtri_ms = 0.0;
        matcher_between_ms = 0.0;
        matcher_eqangle_ms = 0.0;
        matcher_circles_ms = 0.0;
        matcher_ortho_ms = 0.0;
        insert_app_ms = 0.0;
        run_level_ms = 0.0;
        run_level_calls = 0;
        total_apps = 0;
        targeted_ar_ms = 0.0;
        custom_match_ms = 0.0;
    }

    std::map<std::string, double> to_map() const
    {
        return {
            {"calls", static_cast<double>(calls)},
            {"load_ms", load_ms},
            {"matcher_simtri_ms", matcher_simtri_ms},
            {"matcher_between_ms", matcher_between_ms},
            {"matcher_eqangle_ms", matcher_eqangle_ms},
            {"matcher_circles_ms", matcher_circles_ms},
            {"matcher_ortho_ms", matcher_ortho_ms},
            {"insert_app_ms", insert_app_ms},
            {"run_level_ms", run_level_ms},
            {"run_level_calls", static_cast<double>(run_level_calls)},
            {"total_apps", static_cast<double>(total_apps)},
            {"targeted_ar_ms", targeted_ar_ms},
            {"custom_match_ms", custom_match_ms},
        };
    }
};

inline thread_local DDARProfileStats g_ddar_profile;

struct ScopedDDARTimer
{
    double *target;
    std::chrono::steady_clock::time_point start;
    explicit ScopedDDARTimer(double &dst)
        : target(g_ddar_profile.enabled ? &dst : nullptr)
    {
        if (target)
            start = std::chrono::steady_clock::now();
    }
    ~ScopedDDARTimer()
    {
        if (target)
        {
            auto end = std::chrono::steady_clock::now();
            *target += std::chrono::duration<double, std::milli>(end - start).count();
        }
    }
};

#endif // DDAR_PROFILER_HPP
