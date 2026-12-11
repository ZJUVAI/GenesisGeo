#ifndef DDAR_SHORT_MATCHER_HPP
#define DDAR_SHORT_MATCHER_HPP

#include <array>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

struct BitMask512
{
    std::array<uint64_t, 8> words{};

    void set(uint16_t bit)
    {
        words[bit >> 6] |= (uint64_t(1) << (bit & 63u));
    }

    bool test(uint16_t bit) const
    {
        return (words[bit >> 6] & (uint64_t(1) << (bit & 63u))) != 0;
    }

    bool contains_all(const BitMask512 &other) const
    {
        for (size_t i = 0; i < 8; ++i)
        {
            if ((words[i] & other.words[i]) != other.words[i])
                return false;
        }
        return true;
    }
};

// Sym codes matching newclid.discovery_experimental.rules.canonical():
//   0: verbatim, 1: sort-all (coll/ncoll/cyclic/diff), 2: seg-pair (cong/perp/para/nperp/npara),
//   3: four-seg min (eqangle/eqratio arity 8), 4: midp (arity 3), 5: circle (arity 4),
//   6: simtri/contri family (arity 6), 7: sameclock (arity 6)
uint64_t pack_short_fact_key(uint8_t pred_id, uint8_t sym_code, const std::vector<uint8_t> &pts);

class ShortTargetOptions
{
public:
    static constexpr size_t kMaxShapes = 512;
    static constexpr size_t kMaxPoints = 64;

    ShortTargetOptions(int num_shapes, int num_points);

    int num_shapes() const { return _num_shapes; }
    int num_points() const { return _num_points; }
    const BitMask512 &present_mask() const { return _present_mask; }

    void set_shape_variants(
        uint16_t shape_id,
        uint8_t arity,
        const std::vector<std::vector<uint8_t>> &variants,
        uint8_t distinct_count);

    bool add_shape_variants(
        uint16_t shape_id,
        uint8_t arity,
        const std::vector<std::vector<uint8_t>> &new_variants,
        uint8_t new_distinct_count);

    void set_known_keys(const std::vector<uint64_t> &keys);
    void add_known_key(uint64_t key);
    bool has_known_key(uint64_t key) const;

    uint8_t shape_count(uint16_t shape_id) const { return _shape_counts[shape_id]; }
    const std::vector<uint64_t> &variants(uint16_t shape_id) const { return _variants[shape_id]; }
    uint64_t position_point_mask(uint16_t shape_id, uint8_t pos) const;

    struct PosEntry
    {
        uint32_t offset;
        uint64_t packed;
    };

    const std::vector<PosEntry> &lookup_pos1(uint16_t shape_id, uint8_t pos, uint8_t pt) const;
    const std::vector<PosEntry> &lookup_pos2(
        uint16_t shape_id, uint8_t pos1, uint8_t pos2, uint8_t pt1, uint8_t pt2) const;

private:
    friend class ShortRuleIndex;

    static uint64_t pack_tuple(const uint8_t *data, uint8_t arity);

    int _num_shapes = 0;
    int _num_points = 0;
    BitMask512 _present_mask{};
    std::vector<uint8_t> _arity_by_shape;
    std::vector<uint8_t> _shape_counts;
    std::vector<std::vector<uint64_t>> _variants;
    mutable std::vector<std::array<uint64_t, 8>> _point_masks;
    mutable std::vector<std::array<uint8_t, 8>> _point_mask_ready;
    mutable std::vector<std::vector<std::vector<PosEntry>>> _pos1;
    mutable std::vector<std::unordered_map<uint16_t, std::unordered_map<uint16_t, std::vector<PosEntry>>>> _pos2;
    std::vector<uint64_t> _known_fact_keys;
};

class ShortRuleIndex
{
public:
    struct CompactLit
    {
        uint16_t shape_id = 0;
        uint8_t arity = 0;
        std::array<uint8_t, 8> vars{};
    };

    struct ConcSpec
    {
        uint8_t pred_id = 0;
        uint8_t sym_code = 0;
        uint8_t arity = 0;
        std::array<uint8_t, 8> vars{};
    };

    struct VarRole
    {
        uint8_t var_id = 0;
        uint32_t role_off = 0;
        uint16_t role_cnt = 0;
    };

    struct ShortRule
    {
        uint32_t rank = 0;
        uint16_t point_count = 0;
        uint8_t num_vars = 0;
        BitMask512 body_mask{};
        uint32_t body_lit_off = 0;
        uint16_t body_lit_cnt = 0;
        uint32_t body_cnt_off = 0;
        uint16_t body_cnt_cnt = 0;
        uint32_t role_off = 0;
        uint16_t role_cnt = 0;
        uint32_t conc_off = 0;
        uint16_t conc_cnt = 0;
    };

    ShortRuleIndex(int num_shapes, std::vector<uint8_t> is_premise_shape);

    void add_rule(
        uint32_t rank,
        uint16_t point_count,
        uint8_t num_vars,
        const std::vector<std::pair<uint16_t, uint8_t>> &body_counts,
        const std::vector<std::pair<uint16_t, std::vector<uint8_t>>> &body_lits,
        const std::vector<std::pair<uint16_t, std::vector<uint8_t>>> &head_lits,
        const std::vector<std::tuple<uint8_t, uint8_t, std::vector<uint8_t>>> &conclusions);

    void finalize();

    bool finalized() const { return _finalized; }
    size_t size() const { return _rules.size(); }

    // Collect up to candidate_limit rule indices for one _find round in round-robin order.
    std::vector<uint32_t> select_body_candidates(
        const ShortTargetOptions &opts,
        uint32_t target_rank,
        const std::vector<uint32_t> &excluded_ranks,
        size_t candidate_limit) const;

    // Test candidates[start_idx..] stopping at the first rule matching + adding a new conclusion.
    // Returns (matched_rank_or_-1, next_idx, var_to_pt, newly_failed_rule_indices).
    std::tuple<int64_t, size_t, std::vector<uint8_t>, std::vector<uint32_t>> run_body_candidates(
        const ShortTargetOptions &opts,
        const std::vector<uint32_t> &candidates,
        size_t start_idx,
        bool options_changed,
        const std::unordered_map<uint32_t, uint32_t> &failed_at,
        const std::unordered_map<uint16_t, uint32_t> &changed_at,
        uint32_t match_budget) const;

    // Scan by_head[head_shape_id] from start_pos up to tested < candidate_limit.
    // Returns (matches[(rule_rank, var_to_pt)], next_pos, tested_used).
    std::tuple<std::vector<std::pair<uint32_t, std::vector<uint8_t>>>, size_t, size_t> find_head_matches(
        const ShortTargetOptions &opts,
        uint16_t head_shape_id,
        uint32_t target_rank,
        const std::vector<uint32_t> &excluded_ranks,
        size_t start_pos,
        size_t candidate_limit,
        uint32_t match_budget,
        size_t max_results) const;

private:
    bool compute_binding_domains(
        uint32_t rule_idx,
        const ShortTargetOptions &opts,
        const CompactLit *extra_head,
        std::array<uint64_t, 64> &domains_out) const;

    bool find_match_rule(
        const ShortTargetOptions &opts,
        const CompactLit *head_lit,
        const ShortRule &rule,
        const std::array<uint64_t, 64> &domains,
        uint32_t match_budget,
        bool check_adds_fact,
        std::vector<uint8_t> &mapping_out) const;

    static bool rank_excluded(uint32_t rank, const std::vector<uint32_t> &sorted_excluded);

    int _num_shapes = 0;
    bool _finalized = false;
    std::vector<uint8_t> _is_premise_shape;
    std::vector<ShortRule> _rules;
    std::vector<CompactLit> _body_lits;
    std::vector<std::pair<uint16_t, uint8_t>> _body_counts;
    std::vector<VarRole> _var_roles;
    std::vector<std::pair<uint16_t, uint8_t>> _role_entries;
    std::vector<ConcSpec> _concs;

    struct HeadEntry
    {
        uint32_t rule_idx = 0;
        CompactLit head_lit{};
    };
    std::vector<HeadEntry> _pending_heads;
    std::vector<std::vector<uint32_t>> _by_shape;
    std::vector<std::vector<HeadEntry>> _by_head;
};

std::vector<uint32_t> find_renamed_covered_indices(
    int num_shapes,
    const std::vector<std::vector<std::vector<uint8_t>>> &perms_by_shape,
    const std::vector<std::pair<uint8_t, std::vector<std::pair<uint16_t, std::vector<uint8_t>>>>> &rules,
    size_t candidate_limit,
    uint32_t match_budget = 2048);

#endif // DDAR_SHORT_MATCHER_HPP
