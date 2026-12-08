#pragma once
// src/x/ssd_policy.hpp - Model-agnostic SSD-tier policy helpers and env lookup.
//
// `ssd_env(suffix)` checks `STRATA_SSD_<suffix>` first and falls back to `STRATA_DSV41_<suffix>`, so
// every existing DeepSeek-V4.1 configuration keeps working unchanged while newer SSD-streamed models
// can use the model-agnostic `STRATA_SSD_*` names.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::x::ssd_policy {

/// Look up an SSD-tier environment switch: `STRATA_SSD_<suffix>` first, then `STRATA_DSV41_<suffix>`.
inline const char* ssd_env(const char* suffix) {
    if (!suffix || !suffix[0]) return nullptr;
    std::string key = "STRATA_SSD_";
    key += suffix;
    if (const char* v = std::getenv(key.c_str()); v && v[0]) return v;
    key = "STRATA_DSV41_";
    key += suffix;
    if (const char* v = std::getenv(key.c_str()); v && v[0]) return v;
    return nullptr;
}

/// Convenience boolean env lookup for `ssd_env(suffix)`: returns `default_on` when unset,
/// false when value starts with '0', true when value starts with '1' (or non-'0' if default_on).
inline bool ssd_env_flag(const char* suffix, bool default_on = false) {
    const char* v = ssd_env(suffix);
    if (!v) return default_on;
    return default_on ? (v[0] != '0') : (v[0] == '1');
}

/// Long-prompt eviction guard for ssd_victim: when `long_below >= 0`, protect slots belonging to the current or later
/// pass layers (`v_il >= long_below`) unless they lie in the preferred eviction band (`prefer_ge >= 0 && v_il >= prefer_ge`).
/// In Strong-SLRU mode (`is_prob == true`), probation slots remain eligible for eviction.
inline bool long_below_skip(int64_t long_below, bool is_prob, int64_t v_il, int64_t prefer_ge) {
    if (long_below < 0 || is_prob) return false;
    return v_il >= long_below && (prefer_ge < 0 || v_il < prefer_ge);
}

/// Turn boundaries scanned for ROOT_AT_SYSTEM root-checkpoint placement.
struct RootTurnBounds {
    int64_t first_after_root = -1;
    int64_t last_turn = -1;
    int64_t first_turns[2] = {-1, -1};
    int64_t sys_end = -1;   ///< >0: first turn after consecutive leading system turns (multi_sys_preamble)
};

/// Scan prompt turn boundaries (`i >= 1`) for ROOT_AT_SYSTEM. When `multi_sys_preamble` is true (Inkling 2, where
/// tool declarations, system messages, and the thinking-effort header are emitted as consecutive leading
/// `<|message_system|>` turns), `sys_end` records the first turn token whose ID differs from `prompt[0]`.
inline RootTurnBounds scan_root_turn_bounds(const std::vector<int32_t>& prompt, const std::vector<int32_t>& turn_tokens,
                                            int64_t ck_root, bool multi_sys_preamble) {
    RootTurnBounds b;
    const int64_t n = (int64_t) prompt.size();
    auto is_turn = [&](int32_t tok) {
        return std::find(turn_tokens.begin(), turn_tokens.end(), tok) != turn_tokens.end();
    };
    const bool lead_turn = multi_sys_preamble && n > 0 && is_turn(prompt[0]);
    for (int64_t i = 1; i < n; ++i) {
        if (!is_turn(prompt[(size_t) i])) continue;
        if (b.first_after_root < 0 && i >= ck_root) b.first_after_root = i;
        if (b.first_turns[0] < 0) b.first_turns[0] = i;
        else if (b.first_turns[1] < 0) b.first_turns[1] = i;
        if (lead_turn && b.sys_end < 0 && prompt[(size_t) i] != prompt[0]) b.sys_end = i;
        b.last_turn = i;
    }
    return b;
}

/// Whether ROOT_AT_SYSTEM permits placing the root checkpoint at `b.first_after_root`.
inline bool root_at_system_allows(const RootTurnBounds& b) {
    if (b.first_after_root <= 0) return false;
    if (b.first_after_root == b.last_turn) return true;
    if (b.sys_end > 0) return b.first_after_root <= b.sys_end;
    return b.first_after_root == b.first_turns[0] || b.first_after_root == b.first_turns[1];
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

/// Exact renewal-reward early-stop check for sequential block drafting (Inkling 2 DSpark Markov loop):
/// after step `i` (`0 <= i < max_nd`), given cumulative acceptance `P`, expected tokens `E`, best objective `best`,
/// best draft count `bn`, rate `lam`, total window cost `cost_fn(T) = c(T) + d`, and whether the next choose() is an
/// exploration window (`explore_next`). Returns true iff no remaining draft k in [i+2..max_nd] can exceed `best` even
/// with q = 1.0, and exploration does not need another draft — so stopping at `i + 1` yields the exact same choose().
template <class CostFn>
inline bool dspark_markov_can_stop(int i, int max_nd, double P, double E, double best, int bn, double lam,
                                   bool explore_next, CostFn&& cost_fn) {
    if (i + 1 >= max_nd) return true;
    if (explore_next && i + 1 <= bn) return false;
    double E_up = E;
    for (int j = i + 1; j < max_nd; ++j) {
        E_up += P;   // upper bound: q(j, p_j) <= 1.0 for every remaining step
        if (E_up - lam * cost_fn(j + 2) > best) return false;
    }
    return true;
}

}  // namespace strata::x::ssd_policy
