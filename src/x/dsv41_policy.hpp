#pragma once
// src/x/dsv41_policy.hpp - Pure policy helpers for DeepSeek-V4.1 cache and spec filtering.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::x::dsv41_policy {

/// Long-prompt eviction guard for ssd_victim: when `long_below >= 0`, protect slots belonging to the current or later
/// pass layers (`v_il >= long_below`) unless they lie in the preferred eviction band (`prefer_ge >= 0 && v_il >= prefer_ge`).
/// In Strong-SLRU mode (`is_prob == true`), probation slots remain eligible for eviction.
inline bool long_below_skip(int64_t long_below, bool is_prob, int64_t v_il, int64_t prefer_ge) {
    if (long_below < 0 || is_prob) return false;
    return v_il >= long_below && (prefer_ge < 0 || v_il < prefer_ge);
}

struct SpecPick {
    int32_t key;
    uint8_t row;
    uint8_t miss;
    uint8_t strong;
};

struct SpecSsdMark {
    int32_t key;
    uint8_t was_miss;
};

struct SpecAcceptedKeys {
    std::vector<int32_t> strong;   ///< sorted unique keys routed strongly in an accepted row (`row < accepted_rows`)
    std::vector<int32_t> any;      ///< sorted unique keys routed (strong or weak) in an accepted row (`row < accepted_rows`)
};

/// Build sorted unique accepted-strong and accepted-any key sets for `row < accepted_rows`.
inline SpecAcceptedKeys spec_accepted_keys(const std::vector<SpecPick>& picks, int accepted_rows) {
    SpecAcceptedKeys out;
    out.strong.reserve(picks.size());
    out.any.reserve(picks.size());
    for (const SpecPick& p : picks) {
        if ((int) p.row >= accepted_rows) continue;
        out.any.push_back(p.key);
        if (p.strong) out.strong.push_back(p.key);
    }
    std::sort(out.strong.begin(), out.strong.end());
    out.strong.erase(std::unique(out.strong.begin(), out.strong.end()), out.strong.end());
    std::sort(out.any.begin(), out.any.end());
    out.any.erase(std::unique(out.any.begin(), out.any.end()), out.any.end());
    return out;
}

/// Apply accepted speculative picks to per-expert heat, routed counts, and token_misses.
inline void spec_apply_accepted_tier(const std::vector<SpecPick>& picks, int accepted_rows, std::vector<float>& heat,
                                     std::vector<uint64_t>& routed, std::vector<int32_t>& token_misses) {
    for (const SpecPick& p : picks) {
        if ((int) p.row >= accepted_rows) continue;
        const size_t key = (size_t) p.key;
        heat[key] += 1.0f;
        routed[key]++;
        if (p.miss) token_misses.push_back(p.key);
    }
}

/// Demote SSD cache marks whose strong promotion came only from rejected speculative rows back to probation.
/// Calls `demote_fn(key, evict_first)` for each mark not present in `accepted.strong`; `evict_first` is true only when
/// `was_miss` is set AND no accepted row routed `key` at all (so an accepted-weak + rejected-strong miss stays normal probation).
template <class DemoteFn>
inline void spec_demote_rejected_ssd(const std::vector<SpecSsdMark>& marks, const SpecAcceptedKeys& accepted,
                                     DemoteFn&& demote_fn) {
    for (const SpecSsdMark& mk : marks) {
        if (std::binary_search(accepted.strong.begin(), accepted.strong.end(), mk.key)) continue;
        const bool used_accepted = std::binary_search(accepted.any.begin(), accepted.any.end(), mk.key);
        demote_fn(mk.key, mk.was_miss != 0 && !used_accepted);
    }
}

}  // namespace strata::x::dsv41_policy
