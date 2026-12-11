#ifndef MATCHER_HPP
#define MATCHER_HPP

#include <vector>
#include <cstdint>
#include <array>
#include <limits>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>
#include <chrono>

namespace fast_ddar { struct FastState; }
#include <map>
#include <string>
#include <string_view>
#include <span>
#include "type/triangle.hpp"
#include "type/dist.hpp"
#include <memory>
#include "theorem.hpp"
#include "problem.hpp"

class DDARSolver;
class Proof;

#define REL_TOL 0.001
#define EPS 1E-12

struct BaseMatcherCache
{
    size_t base_num_pts{0};
    std::vector<double> base_distances;
    std::vector<std::tuple<double, double, std::array<size_t, 3>>> base_triangles;
    std::vector<std::tuple<double, Angle>> base_angles;
    std::vector<std::tuple<double, Coll>> base_betweens;
    bool has_base_eqpoints{false};
};

// 在构建对象时完成匹配，匹配结果存放在_theorems中
class Matcher
{
private:
    Problem *_problem;

    std::map<std::string, bool> _config;

    std::vector<Theorem> _theorems;

    std::vector<std::unique_ptr<Statement>> _stmts;

    bool get_config(const std::string &key, bool default_val = false) const
    {
        auto it = _config.find(key);
        return it != _config.end() ? it->second : default_val;
    }

    void match_similar_triangles(BaseMatcherCache *save_cache = nullptr);
    void match_similar_triangles_incremental(const BaseMatcherCache &base_cache);

    void match_between(BaseMatcherCache *save_cache = nullptr);
    void match_between_incremental(const BaseMatcherCache &base_cache);

    void match_equal_angles(BaseMatcherCache *save_cache = nullptr);
    void match_equal_angles_incremental(const BaseMatcherCache &base_cache);

    void match_circles(int min_new_point = -1);

    void match_orthocenters(int min_new_point = -1);

    void match_perps_paras();

    void match_dist_ratios();


    std::vector<std::tuple<double, Coll>> all_betweens();

    std::vector<std::pair<Point, Point>> all_eqpoints();

    std::vector<std::tuple<double, Angle>> all_angles();

    std::vector<std::tuple<double, Dist>> all_dists();

    void on_similar_triangles(const SimilarTriangles &simtri);

    void on_pappus(const Pappus &pappus);

    void on_between(const Coll &coll);

    void on_midpoint(const Midp &midp);

    void on_eqratio(const Coll &left, const Coll &right);

    void on_cyclic(const Cyclic &cyclic);

    void on_bisector(const Point &pt, const Angle &ang);

    void on_eqangle(const Angle &left, const Angle &right);

    void on_circle(const Point &center, const std::vector<std::pair<double, Point>> &points);

    void on_circumcenter(const CircumCenter &circumcenter);

    void on_quadrangle_circumcenter(const Point &center, const Cyclic &cyc);

    void insert_theorem(const Theorem &thm);

public:
    Matcher(Problem *prob, const std::map<std::string, bool> &config = {}, BaseMatcherCache *save_cache = nullptr);
    Matcher(Problem *prob, const std::map<std::string, bool> &config, const BaseMatcherCache &base_cache);

    std::vector<Theorem> take_theorems() && { return std::move(_theorems); }

    // 旧 AR 候选访问接口。
    // const std::vector<std::unique_ptr<Statement>> &stmts() const { return _stmts; }
};

// 自定义定理匹配器 - 独立功能，不影响原有Matcher

// Stmt: (谓词类型, [点代号列表])，例如 ("coll", ["A","B","C"])
using Stmt = std::pair<std::string, std::vector<std::string>>;

// Mapping: 定理点代号 -> Problem中点的索引
class Mapping
{
    std::vector<std::pair<std::string, int>> _values;
    // One-based indices in _values. Point indices themselves remain full ints.
    std::array<uint8_t, 26 + 64> _slots{};

    static int slot(const std::string &name)
    {
        if (name.size() == 1 && name[0] >= 'A' && name[0] <= 'Z')
            return name[0] - 'A';
        if ((name.size() != 2 && name.size() != 3) || name[0] != 'p' ||
            name[1] < '0' || name[1] > '9')
            return -1;
        int index = name[1] - '0';
        if (name.size() == 3)
        {
            if (index == 0 || name[2] < '0' || name[2] > '9')
                return -1;
            index = 10 * index + name[2] - '0';
        }
        return index < 64 ? 26 + index : -1;
    }

public:
    void push_back(std::pair<std::string, int> value)
    {
        const int index = slot(value.first);
        if (index >= 0 && _values.size() < UINT8_MAX)
            _slots[index] = static_cast<uint8_t>(_values.size() + 1);
        _values.push_back(std::move(value));
    }

    void pop_back()
    {
        const int index = slot(_values.back().first);
        if (index >= 0)
            _slots[index] = 0;
        _values.pop_back();
    }

    int find(const std::string &name) const
    {
        const int index = slot(name);
        if (index >= 0)
        {
            if (const auto position = _slots[index])
                return _values[position - 1].second;
            if (_values.size() < UINT8_MAX)
                return -1;
        }
        for (const auto &[key, value] : _values)
            if (key == name) return value;
        return -1;
    }

    void clear()
    {
        _values.clear();
        _slots.fill(0);
    }

    size_t size() const { return _values.size(); }
    auto begin() const { return _values.begin(); }
    auto end() const { return _values.end(); }
    const auto &back() const { return _values.back(); }
};

enum class FastPred : uint8_t
{
    MIDP = 0,
    COLL,
    CONG,
    PARA,
    PERP,
    CYCLIC,
    CIRCLE,
    SIMTRI,
    SIMTRIR,
    CONTRI,
    CONTRIR,
    EQANGLE,
    EQRATIO,
    EQPOINT,
    NCOLL,
    NPARA,
    NPERP,
    SAMECLOCK,
    SAMESIDE,
    NSAMESIDE,
    GUARD_DIFF,
    GUARD_ANGLE_DEFINED,
    GUARD_NEQANGLE,
    GUARD_NCYCLIC,
    GUARD_NE_IDX,
    OTHER
};
constexpr size_t kNumFastPreds = static_cast<size_t>(FastPred::OTHER) + 1;

bool eval_ncyclic_guard(const Point &a, const Point &b, const Point &c, const Point &d);

struct StaticAtom
{
    FastPred pred = FastPred::OTHER;
    uint8_t arity = 0;
    std::array<uint8_t, 8> vars{};
    int8_t pred_bit = -1;
    uint8_t deferred = 0;
    uint8_t eq8_flags = 0;
    uint64_t var_mask = 0;
};

// Rule: (前提列表, 结论列表, 定理名, 规则名)
struct CustomRule
{
    std::vector<Stmt> premises;
    std::vector<Stmt> conclusions;
    std::vector<Stmt> guards; // 数值守卫谓词：只 check_numerically，不参与推理链
    std::string name;
    std::string rule;
    bool static_prepared = false, static_fits = false, fast_ready = false;
    bool requires_eqpoint = false;
    bool has_cong_or_eqratio = false;
    uint8_t num_vars = 0;
    size_t min_required_points = 0;
    uint16_t indexed_present_mask = 0;
    uint16_t required_index_mask = 0;
    std::array<uint16_t, 64> var_indexed_mask{};
    std::vector<int8_t> static_pred_bits;
    std::vector<uint64_t> static_masks;
    std::vector<uint8_t> static_deferred;
    std::vector<uint16_t> early_guard_indices;
    std::vector<uint64_t> early_masks;
    std::vector<uint8_t> early_valid;
    std::vector<std::pair<std::string, std::string>> implied_ne_pairs;
    std::vector<uint8_t> conclusion_all_in_premises;
    std::vector<std::string> var_names;
    std::vector<StaticAtom> static_premises;
    std::vector<StaticAtom> static_early_guards;
    std::vector<StaticAtom> static_late_guards;
    std::vector<StaticAtom> static_all_guards;
    std::vector<StaticAtom> static_conclusions;
    std::vector<uint16_t> static_explicit_diff_pairs;
    std::vector<uint16_t> static_implied_ne_pairs;
    void prepare_static();
};

class CustomTheoremMatcher
{
private:
    Problem *_problem;
    DDARSolver *_solver = nullptr;
    std::vector<Theorem> _theorems;
    size_t _emitted_count = 0;
    int _require_point = -1;
    mutable bool _enforce_require_point = false;
    mutable std::array<uint8_t, 64> _rem_new_vars{};
    fast_ddar::FastState *_fast_state = nullptr;
    uint32_t _current_rule_idx = UINT32_MAX;
    uint32_t _rule_idx_offset = 0;
    bool _has_deadline = false;
    std::chrono::steady_clock::time_point _deadline{};

    bool matcher_deadline_exceeded() const;
    std::map<std::string, bool> _config;

    // 预计算索引：谓词名 -> 所有满足的点索引组合（包含所有排列）
    // 例如 _index["coll"] = [[0,1,2], [1,0,2], [2,1,0], ...]
    struct PredicateRows
    {
        struct Row
        {
            const uint8_t *small;
            const int *wide;
            size_t permutation;
            int operator[](size_t column) const
            {
                // The low bit swaps the two angles or ratios. The other four
                // bits reverse individual segments in the stored row.
                column ^= (permutation & 1) * 4;
                column ^= (permutation >> (4 - column / 2)) & 1;
                return small ? small[column] : wide[column];
            }
        };

        // Each index is built for one fixed-arity predicate, in match order.
        std::vector<uint8_t> small_values;
        std::vector<int> values;
        size_t arity = 0;
        bool compact;
        bool expand_segments;

        PredicateRows(bool compact, bool expand_segments)
            : compact(compact), expand_segments(expand_segments) {}

        void push_back(std::initializer_list<int> row)
        {
            if (arity == 0)
                arity = row.size();
            if (compact)
                small_values.insert(small_values.end(), row.begin(), row.end());
            else
                values.insert(values.end(), row.begin(), row.end());
        }

        bool empty() const { return arity == 0; }
        bool contains_point(int pt) const
        {
            if (compact)
                return std::find(small_values.begin(), small_values.end(), static_cast<uint8_t>(pt)) != small_values.end();
            return std::find(values.begin(), values.end(), pt) != values.end();
        }
        size_t permutations_per_row() const { return expand_segments ? 32 : 1; }
        size_t size() const
        {
            if (empty())
                return 0;
            const size_t stored = (compact ? small_values.size() : values.size()) / arity;
            return stored * permutations_per_row();
        }
        Row operator[](size_t row) const
        {
            const size_t permutation = expand_segments ? row % 32 : 0;
            const size_t offset = (expand_segments ? row / 32 : row) * arity;
            return compact ? Row{small_values.data() + offset, nullptr, permutation}
                           : Row{nullptr, values.data() + offset, permutation};
        }
    };
    std::unordered_map<std::string, PredicateRows> _index;
    PredicateRows &predicate_rows(const std::string &name, bool expand_segments = false);

    // Share bound-column lookup tables across all rules in this problem.
    // The numerical predicate index is immutable during custom matching.
    // Reuse exact premise prefixes across rules; bindings retain traversal order.
    struct PrefixBindings
    {
        std::vector<Mapping> full;
        std::vector<std::array<int, 8>> compact;
    };
    std::map<std::vector<Stmt>, PrefixBindings> _prefix_matches;
    bool _compact_prefix = false;
    bool _alpha_prefix = false;
    size_t _prefix_hits = 0;
    size_t _prefix_binding_count = 0;
    double _planning_seconds = 0, _backtrack_seconds = 0, _emitting_seconds = 0;
    // Exact numerical results on immutable coordinates, keyed by ordered points.
    struct NumericMemo
    {
        std::unordered_map<uint64_t, bool> sparse;
        std::vector<uint8_t> dense;
        bool initialized = false;
    };
    mutable std::unordered_map<std::string, std::array<NumericMemo, 9>> _numeric_memo;
    mutable size_t _dense_memo_bytes = 0;
    bool _dense_memo_enabled = true;
    mutable size_t _numeric_memo_size = 0;
    mutable size_t _sparse8_memo_size = 0;
    mutable size_t _numeric_hits = 0, _numeric_misses = 0;
    bool _memo_enabled = true, _projection_enabled = true, _allow_duplicates = false;
    bool _static_plans = true;
    bool _use_cache = true;
    size_t _result_limit = size_t(-1);

    struct ProjectionIndex
    {
        std::vector<uint64_t> keys;
        std::vector<uint32_t> offsets;
        std::vector<uint32_t> rows;
        bool skipped = false;
    };
    mutable std::map<std::pair<std::string, unsigned>, ProjectionIndex> _projections;
    mutable size_t _projection_bytes = 0;

    struct AngleInfo
    {
        double value;
        double len_prod;
        double dot;
        double cross;
        int p1, p2, p3, p4;
    };
    struct AngleBucket
    {
        std::vector<AngleInfo> angles;
        double min_prod = std::numeric_limits<double>::infinity();
    };
    struct RatioInfo
    {
        double value;
        double up, down;
        int a, b, c, d;
    };
    mutable std::array<AngleBucket, 3> _angle_buckets;
    mutable bool _angles_built = false;
    struct DistInfo
    {
        double len;
        int p1, p2;
    };
    struct SlopeInfo
    {
        double angle;
        double len;
        int p1, p2;
    };
    mutable std::vector<RatioInfo> _ratios;
    mutable bool _ratios_built = false;
    mutable double _ratio_min_denom = std::numeric_limits<double>::infinity();
    mutable std::vector<DistInfo> _dists;
    mutable bool _dists_built = false;
    mutable std::vector<SlopeInfo> _slopes;
    mutable bool _slopes_built = false;
    mutable double _slope_min_len = std::numeric_limits<double>::infinity();

    std::unordered_set<std::string> _grounded_theorem_keys;
    size_t _grounded_key_bytes = 0;
    bool _deduplicate_grounded = false;
    bool _deduplicate_grounded_early = false;
    bool _bitset_plan = true;
    bool _early_guards = true;
    bool _bound_checks_first = true;
    bool _validate_plan = false;
    bool _implied_distance_checks = true;
    bool _implied_nontrivial_checks = true;
    bool _filter_trivial_conclusions = true;
    bool _shared_prefix = true;
    bool _profile_custom_match = false;
    bool _debug_custom_match = false;
    bool _para_no_collinear = true;
    std::array<size_t, 11> _indexed_sizes{};
    std::array<const PredicateRows *, 11> _indexed_rows{};
    uint16_t _non_empty_index_mask = 0;
    uint16_t _built_index_mask = 0;
    uint16_t _req_point_index_mask = 0;
    std::unordered_map<std::string, uint32_t> _grounded_statement_ids;
    std::unordered_map<std::string, std::array<std::unordered_map<uint64_t, uint32_t>, 9>>
        _grounded_argument_ids;
    std::array<std::array<std::unordered_map<uint64_t, uint32_t>, 9>, kNumFastPreds>
        _fast_grounded_arg_ids;
    size_t _grounded_argument_count = 0;
    std::vector<Proof *> _id_to_proof;
    std::vector<std::unique_ptr<Statement>> _id_to_pending_stmt;
    std::map<std::string, int> _debug_by_rule;

    mutable std::array<std::array<ProjectionIndex, 64>, 11> _fast_projections{};
    mutable std::array<std::array<uint8_t, 64>, 11> _fast_proj_built{};
    mutable std::array<std::array<NumericMemo, 9>, kNumFastPreds> _fast_memo{};
    std::vector<uint8_t> _diff_table;
    std::vector<double> _dist_mat;
    std::vector<double> _slope_mat;
    bool _has_eqpoint = true;

    struct FastStep
    {
        FastPred pred = FastPred::OTHER;
        uint8_t arity = 0;
        int8_t pred_bit = -1;
        uint8_t deferred = 0;
        std::array<uint8_t, 8> vars{};
        uint8_t new_count = 0;
        std::array<uint8_t, 8> new_cols{};
        std::array<uint8_t, 8> new_vars{};
        std::array<uint8_t, 8> first_cols{};
        uint64_t var_mask = 0;
        uint8_t arg_bound_mask = 0;
        uint8_t bound_var_cnt = 0;
        uint8_t left_free = 0;
        uint8_t right_free = 0;
        const PredicateRows *rows = nullptr;
        mutable const ProjectionIndex *proj = nullptr;
        mutable uint8_t proj_state = 0;
        NumericMemo *memo = nullptr;
        bool left_bound = false;
        bool right_bound = false;
        int8_t isolated_seg = -1;
        bool left_shared = false;
        bool left_same_seg = false;
        bool right_shared = false;
        bool right_same_seg = false;
        FastStep() = default;
        explicit FastStep(const StaticAtom &atom)
            : pred(atom.pred),
              arity(atom.arity),
              pred_bit(atom.pred_bit),
              deferred(atom.deferred),
              vars(atom.vars),
              var_mask(atom.var_mask),
              left_shared((atom.eq8_flags & 1u) != 0),
              left_same_seg((atom.eq8_flags & 2u) != 0),
              right_shared((atom.eq8_flags & 4u) != 0),
              right_same_seg((atom.eq8_flags & 8u) != 0)
        {
        }
    };

    struct FastPrefixKey
    {
        uint8_t len = 0;
        std::array<uint64_t, 12> codes{};
        bool operator==(const FastPrefixKey &other) const
        {
            if (len != other.len)
                return false;
            for (uint8_t i = 0; i < len; ++i)
                if (codes[i] != other.codes[i])
                    return false;
            return true;
        }
    };
    struct FastPrefixKeyHash
    {
        size_t operator()(const FastPrefixKey &k) const noexcept
        {
            size_t h = static_cast<size_t>(k.len) * 0x9e3779b97f4a7c15ULL;
            for (uint8_t i = 0; i < k.len; ++i)
            {
                uint64_t x = k.codes[i];
                x ^= x >> 30;
                x *= 0xbf58476d1ce4e5b9ULL;
                x ^= x >> 27;
                x *= 0x94d049bb133111ebULL;
                x ^= x >> 31;
                h ^= static_cast<size_t>(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            return h;
        }
    };
    struct FastPrefixEntry
    {
        uint8_t n_vars = 0;
        std::vector<uint8_t> bindings;
    };
    std::unordered_map<FastPrefixKey, FastPrefixEntry, FastPrefixKeyHash> _fast_prefix_cache;
    std::unordered_set<FastPrefixKey, FastPrefixKeyHash> _fast_empty_prefixes;
    size_t _fast_prefix_bytes = 0;
    mutable std::vector<FastStep> _plan_scratch;
    mutable std::vector<std::pair<size_t, FastStep>> _plan_additions_scratch;
    mutable std::vector<FastStep> _plan_filtered_scratch;
    mutable std::vector<uint32_t> _hyp_ids_scratch;
    mutable std::vector<uint32_t> _conc_ids_scratch;
    mutable std::vector<uint32_t> _key_hyps_scratch;
    mutable std::vector<uint32_t> _key_concs_scratch;
    mutable std::vector<Proof *> _hyp_ptrs_scratch;
    mutable std::vector<Proof *> _conc_ptrs_scratch;
    mutable std::string _grounded_key_scratch;
    mutable std::vector<uint8_t> _fast_results_buf;
    mutable std::vector<uint8_t> _fast_prefix_buf;
    void emit_theorem(Theorem theorem);

    // 预计算常见谓词的所有满足实例
    void build_predicate_index(std::span<const CustomRule> rules);

    // 递归匹配 stmts[idx..] 在当前 mapping 下的所有合法扩展
    void backtrack(
        const std::vector<Stmt> &stmts,
        size_t idx,
        Mapping &current,
        std::vector<bool> &used,
        std::vector<Mapping> &out) const;

    // 对一条 rule 的所有前提匹配，生成 Theorem 并插入 _theorems
    void match_rule(const CustomRule &rule, std::span<const Mapping> anchors = {});
    std::vector<Stmt> legacy_plan(const CustomRule &rule) const;
    std::vector<Stmt> static_plan(const CustomRule &rule) const;
    bool has_empty_indexed_premise(const CustomRule &rule) const;

    bool get_config(const std::string &key, bool default_val = false) const
    {
        auto it = _config.find(key);
        return it != _config.end() ? it->second : default_val;
    }

    void DebugLog(const std::string &msg) const;

    bool verify_stmt(const Stmt &stmt, const Mapping &mapping, bool as_guard = false) const;
    bool verify_bound_stmt(const Stmt &stmt, std::span<const int> points, bool as_guard = false) const;

    // custom 规则专用：para 实例的退化判据（由 config "custom_para_no_collinear" 控制，
    // 默认开启）。返回 true 表示该实例可用。拒绝两种情形：
    //   1) 四点中存在重合点 —— 两条"直线"共享端点，此时平行成立 ⟺ 三点共线；
    //   2) 四点互异但全部共线 —— 两条"直线"实为同一条直线。
    // 注意：只作用于 CustomTheoremMatcher，内置 Matcher 与 AR/简化路径不受影响
    // （内置 r82 正是刻意从共线推出平行，阻断它会使 jgex_231 从 160/231 掉到 21/231）。
    bool para_instance_ok(std::span<const int> pts) const;

    bool evaluate_bound_direct(const std::string &name, std::span<const int> points, bool &handled) const;

    // Apply the same degeneracy check to a bound statement.
    bool stmt_instance_ok(const Stmt &stmt, const Mapping &mapping) const;

    void enumerate_brute_force(const std::vector<Stmt> &stmts, size_t stmt_idx,
                               std::span<const size_t> new_columns,
                               std::span<const size_t> first_columns, std::span<int> points,
                               Mapping &current, std::vector<bool> &used,
                               std::vector<Mapping> &results) const;

    void build_triangle_indices(size_t n, bool want_sim, bool want_con);

    void ensure_angles() const;

    void ensure_ratios() const;

    void ensure_dists() const;

    void ensure_slopes() const;

    void match_eqangle_lazy(const std::vector<Stmt> &stmts, size_t stmt_idx,
                            const std::array<int, 8> &bound, const std::array<size_t, 8> &first,
                            Mapping &current, std::vector<bool> &used,
                            std::vector<Mapping> &results) const;

    void match_eqratio_lazy(const std::vector<Stmt> &stmts, size_t stmt_idx,
                            const std::array<int, 8> &bound, const std::array<size_t, 8> &first,
                            Mapping &current, std::vector<bool> &used,
                            std::vector<Mapping> &results) const;

    void match_eqratio_by_segment(const std::vector<Stmt> &stmts, size_t stmt_idx,
                                  size_t target_seg,
                                  const std::array<int, 8> &bound, const std::array<size_t, 8> &first,
                                  Mapping &current, std::vector<bool> &used,
                                  std::vector<Mapping> &results) const;

    void match_eqangle_by_slope(const std::vector<Stmt> &stmts, size_t stmt_idx,
                                size_t target_seg,
                                const std::array<int, 8> &bound, const std::array<size_t, 8> &first,
                                Mapping &current, std::vector<bool> &used,
                                std::vector<Mapping> &results) const;

    const ProjectionIndex *get_fast_projection(int pred_bit, unsigned mask) const;
    struct HalfFilterFast;
    static bool try_bind_half_fast(const FastStep &step, size_t offset,
                                   const std::array<int, 4> &pts, const std::array<int, 8> &bound,
                                   std::array<int, 8> &vals, std::array<int, 64> &binding,
                                   uint8_t *used, bool allow_duplicate,
                                   std::array<uint8_t, 4> &added_vars, size_t &added_count);
    bool evaluate_bound_direct_fast(FastPred pred, std::span<const int> pts) const;
    bool verify_bound_fast(FastPred pred, std::span<const int> pts, NumericMemo *memo) const;
    struct FastAnchor
    {
        std::array<uint8_t, 8> vars{};
        std::array<int, 8> pts{};
        uint8_t count = 0;
        uint64_t var_mask = 0;
    };

    void match_rule_fast(const CustomRule &rule, std::span<const FastAnchor> fast_anchors = {});
    void backtrack_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                        std::array<int, 64> &binding, uint8_t *used,
                        std::vector<uint8_t> &out_buf, size_t stride,
                        const std::array<uint8_t, 64> *slot_map,
                        size_t &max_depth_reached) const;
    void match_eqangle_bound_half_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                                       size_t free_off, const std::array<int, 8> &bound,
                                       std::array<int, 64> &binding, uint8_t *used,
                                       std::vector<uint8_t> &out_buf, size_t stride,
                                       const std::array<uint8_t, 64> *slot_map,
                                       size_t &max_depth_reached) const;
    void match_eqratio_bound_half_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                                       size_t free_off, const std::array<int, 8> &bound,
                                       std::array<int, 64> &binding, uint8_t *used,
                                       std::vector<uint8_t> &out_buf, size_t stride,
                                       const std::array<uint8_t, 64> *slot_map,
                                       size_t &max_depth_reached) const;
    void match_eqangle_lazy_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                                 const std::array<int, 8> &bound,
                                 std::array<int, 64> &binding, uint8_t *used,
                                 std::vector<uint8_t> &out_buf, size_t stride,
                                 const std::array<uint8_t, 64> *slot_map,
                                 size_t &max_depth_reached) const;
    void match_eqratio_lazy_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                                 const std::array<int, 8> &bound,
                                 std::array<int, 64> &binding, uint8_t *used,
                                 std::vector<uint8_t> &out_buf, size_t stride,
                                 const std::array<uint8_t, 64> *slot_map,
                                 size_t &max_depth_reached) const;
    void match_eqangle_by_slope_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                                     size_t target_seg, const std::array<int, 8> &bound,
                                     std::array<int, 64> &binding, uint8_t *used,
                                     std::vector<uint8_t> &out_buf, size_t stride,
                                     const std::array<uint8_t, 64> *slot_map,
                                     size_t &max_depth_reached) const;
    void match_eqratio_by_segment_fast(std::span<const FastStep> steps, size_t step_idx, size_t step_limit,
                                       size_t target_seg, const std::array<int, 8> &bound,
                                       std::array<int, 64> &binding, uint8_t *used,
                                       std::vector<uint8_t> &out_buf, size_t stride,
                                       const std::array<uint8_t, 64> *slot_map,
                                       size_t &max_depth_reached) const;

public:
    // rules: 每条规则包含前提、结论、名称、规则id
    // config: 配置选项，支持 "use_predicate_cache" (默认true) 控制是否启用预计算索引
    CustomTheoremMatcher(Problem *prob, const std::map<std::string, bool> &config = {},
                         DDARSolver *solver = nullptr);
    CustomTheoremMatcher(Problem *prob, std::span<const CustomRule> rules,
                         const std::map<std::string, bool> &config = {},
                         const std::vector<Stmt> &anchor_facts = {},
                         bool anchor_premises = false,
                         DDARSolver *solver = nullptr);

    void set_require_point(int pt)
    {
        if (_require_point != pt)
        {
            _require_point = pt;
            _req_point_index_mask = 0;
            if (_require_point >= 0 && _built_index_mask != 0)
            {
                for (size_t bit = 0; bit < _indexed_rows.size(); ++bit)
                {
                    const auto *rows = _indexed_rows[bit];
                    if (rows && !rows->empty() && rows->contains_point(_require_point))
                        _req_point_index_mask |= static_cast<uint16_t>(1u << bit);
                }
            }
        }
    }
    void set_fast_state(fast_ddar::FastState *fs, uint32_t rule_idx_offset = 0)
    {
        _fast_state = fs;
        _rule_idx_offset = rule_idx_offset;
    }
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
    void match_rules(std::span<const CustomRule> rules,
                     const std::vector<Stmt> &anchor_facts = {},
                     bool anchor_premises = false);

    std::vector<Theorem> take_theorems() && { return std::move(_theorems); }
};

#endif // MATCHER_HPP
