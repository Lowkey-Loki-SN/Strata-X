// src/x/dsv41_policy_test.cpp - Unit tests for DeepSeek-V4.1 / shared SSD-tier cache, spec filter, and root-turn policies (no GPU).
#include "dsv41_policy.hpp"
#include "../../moex/tools/dsv41/drive_guard.hpp"

#include <cstdio>
#include <vector>

using namespace strata::x::dsv41_policy;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("%-78s %s\n", what, ok ? "PASS" : "FAIL");
    g_fail += ok ? 0 : 1;
}

static void test_spec_filter() {
    std::vector<SpecPick> picks = {
        {10, 0, 0, 1},   // accepted hit, strong
        {11, 0, 1, 1},   // accepted miss, strong
        {12, 1, 0, 0},   // accepted hit, weak
        {12, 2, 0, 1},   // rejected hit, strong (must demote strong_tick, NOT evict-first)
        {15, 1, 1, 0},   // accepted miss, weak
        {15, 2, 1, 1},   // rejected miss, strong (must demote strong_tick, keep normal probation tick -> evict_first=false)
        {13, 2, 1, 1},   // rejected-only miss, strong (must demote strong_tick AND evict_first=true)
        {14, 3, 0, 1},   // rejected-only hit, strong (must demote strong_tick, evict_first=false)
    };
    std::vector<float> heat(20, 0.0f);
    std::vector<uint64_t> routed(20, 0);
    std::vector<int32_t> misses;

    spec_apply_accepted_tier(picks, 2, heat, routed, misses);
    check(heat[10] == 1.0f && heat[11] == 1.0f && heat[12] == 1.0f && heat[15] == 1.0f,
          "spec_filter: applies heat for accepted rows (< 2)");
    check(heat[13] == 0.0f && heat[14] == 0.0f, "spec_filter: ignores heat for rejected rows (>= 2)");
    check(routed[10] == 1 && routed[11] == 1 && routed[12] == 1 && routed[15] == 1 && routed[13] == 0,
          "spec_filter: counts routed only for accepted rows");
    check(misses.size() == 2 && misses[0] == 11 && misses[1] == 15, "spec_filter: records token_misses only for accepted rows");

    const SpecAcceptedKeys acc = spec_accepted_keys(picks, 2);
    check(acc.strong.size() == 2 && acc.strong[0] == 10 && acc.strong[1] == 11,
          "spec_filter: accepted strong keys exclude weak/rejected");
    check(acc.any.size() == 4 && acc.any[0] == 10 && acc.any[1] == 11 && acc.any[2] == 12 && acc.any[3] == 15,
          "spec_filter: accepted any keys include accepted weak and strong");

    std::vector<SpecSsdMark> marks = {
        {11, 1},   // strong in accepted row -> keep protected
        {12, 0},   // weak hit in accepted row, promoted in rejected row -> demote, evict_first=false
        {15, 1},   // weak miss in accepted row, strong in rejected row -> demote, evict_first=false
        {13, 1},   // rejected-only miss -> demote, evict_first=true
        {14, 0},   // rejected-only hit promotion -> demote, evict_first=false
    };
    struct Ev { int32_t key; bool evict_first; };
    std::vector<Ev> demoted;
    spec_demote_rejected_ssd(marks, acc, [&](int32_t k, bool ef) { demoted.push_back({k, ef}); });
    check(demoted.size() == 4, "spec_filter: demotes exactly non-accepted-strong marks");
    check(demoted[0].key == 12 && !demoted[0].evict_first, "spec_filter: weak-accepted hit + strong-rejected demotes without evict-first");
    check(demoted[1].key == 15 && !demoted[1].evict_first, "spec_filter: weak-accepted miss + strong-rejected keeps normal probation tick");
    check(demoted[2].key == 13 && demoted[2].evict_first, "spec_filter: rejected-only miss sets evict-first");
    check(demoted[3].key == 14 && !demoted[3].evict_first, "spec_filter: rejected-only hit promotion does not set evict-first");

    // Non-finite rollback case: accepted_rows = 0 demotes everything, all misses become evict-first
    const SpecAcceptedKeys acc0 = spec_accepted_keys(picks, 0);
    int dem0 = 0, ef0 = 0;
    spec_demote_rejected_ssd(marks, acc0, [&](int32_t, bool ef) {
        ++dem0;
        ef0 += ef ? 1 : 0;
    });
    check(acc0.strong.empty() && acc0.any.empty() && dem0 == 5 && ef0 == 3,
          "spec_filter: accepted_rows=0 demotes all marks and flags all misses evict-first");
}

static void test_long_below() {
    check(!long_below_skip(-1, false, 10, 21), "long_below: disabled when long_below < 0");
    check(!long_below_skip(5, true, 10, 21), "long_below: probation slots remain evictable in SLRU mode");
    check(!long_below_skip(5, false, 4, 21), "long_below: finished layers (< long_below) remain evictable");
    check(long_below_skip(5, false, 5, 21), "long_below: current layer (== long_below) is protected");
    check(long_below_skip(5, false, 19, 21), "long_below: later layer (< prefer_ge) is protected");
    check(!long_below_skip(5, false, 21, 21), "long_below: prefer_ge boundary layer remains evictable");
    check(!long_below_skip(5, false, 35, 21), "long_below: replayed layers (>= prefer_ge) remain evictable");
    check(long_below_skip(5, false, 35, -1), "long_below: without prefer_ge, all layers >= long_below are protected");
}

static void test_ssd_env() {
    unsetenv("STRATA_SSD_TEST_FLAG");
    unsetenv("STRATA_DSV41_TEST_FLAG");
    check(ssd_env("TEST_FLAG") == nullptr, "ssd_env: unset returns nullptr");
    check(!ssd_env_flag("TEST_FLAG", false) && ssd_env_flag("TEST_FLAG", true), "ssd_env_flag: unset uses default");

    setenv("STRATA_DSV41_TEST_FLAG", "1", 1);
    check(ssd_env("TEST_FLAG") && std::string(ssd_env("TEST_FLAG")) == "1", "ssd_env: falls back to STRATA_DSV41_*");
    check(ssd_env_flag("TEST_FLAG", false), "ssd_env_flag: reads fallback 1");

    setenv("STRATA_SSD_TEST_FLAG", "0", 1);
    check(ssd_env("TEST_FLAG") && std::string(ssd_env("TEST_FLAG")) == "0", "ssd_env: STRATA_SSD_* wins over STRATA_DSV41_*");
    check(!ssd_env_flag("TEST_FLAG", true), "ssd_env_flag: reads primary 0 over fallback 1");

    unsetenv("STRATA_SSD_TEST_FLAG");
    unsetenv("STRATA_DSV41_TEST_FLAG");
}

static void test_guard_floor_env() {
    unsetenv("STRATA_SSD_GUARD_FLOOR");
    unsetenv("STRATA_DSV41_GUARD_FLOOR");
    check(dsv41::DriveGuard::read_slow_level() == 0, "guard_floor: unset defaults to 0");

    setenv("STRATA_DSV41_GUARD_FLOOR", "2", 1);
    check(dsv41::DriveGuard::read_slow_level() == 2, "guard_floor: falls back to STRATA_DSV41_GUARD_FLOOR");

    setenv("STRATA_SSD_GUARD_FLOOR", "3", 1);
    check(dsv41::DriveGuard::read_slow_level() == 3, "guard_floor: STRATA_SSD_GUARD_FLOOR wins over fallback");

    setenv("STRATA_SSD_GUARD_FLOOR", "99", 1);
    check(dsv41::DriveGuard::read_slow_level() == dsv41::DriveGuard::kTop - 1,
          "guard_floor: clamps high value to kTop - 1");

    setenv("STRATA_SSD_GUARD_FLOOR", "", 1);
    check(dsv41::DriveGuard::read_slow_level() == 2, "guard_floor: empty primary falls back to STRATA_DSV41_GUARD_FLOOR");

    unsetenv("STRATA_SSD_GUARD_FLOOR");
    unsetenv("STRATA_DSV41_GUARD_FLOOR");
}

static void test_root_at_system() {
    const std::vector<int32_t> tt = {200000, 200001, 200002, 200003};   // user, model, system, tool
    auto mk = [](int64_t len, std::initializer_list<std::pair<int64_t, int32_t>> marks) {
        std::vector<int32_t> p((size_t) len, 42);
        for (auto [idx, tok] : marks) p[(size_t) idx] = tok;
        return p;
    };

    // Inkling 2: no tools, no system message -> 1 leading system turn (effort at 0), user at 11, long user -> model at 2500, user at 3000.
    // Must REJECT root at 2500 even though 2500 == first_turns[1].
    {
        auto p = mk(3100, {{0, 200002}, {11, 200000}, {2500, 200001}, {3000, 200000}});
        auto b = scan_root_turn_bounds(p, tt, 2048, true);
        check(b.sys_end == 11 && b.first_after_root == 2500 && !root_at_system_allows(b),
              "root_at_system (inkling2): 1-turn system preamble rejects long first user turn");
    }

    // Inkling 2: tools + system + effort (3 leading system turns) crossing ck_root at user turn (2060) -> ALLOW.
    {
        auto p = mk(3100, {{0, 200002}, {800, 200002}, {2040, 200002}, {2060, 200000}, {2600, 200001}});
        auto b = scan_root_turn_bounds(p, tt, 2048, true);
        check(b.sys_end == 2060 && b.first_after_root == 2060 && root_at_system_allows(b),
              "root_at_system (inkling2): 3-turn system preamble allows root at user turn");
    }

    // Inkling 2: tools + system + developer + effort (4 leading system turns) crossing ck_root at user turn (2100) -> ALLOW.
    {
        auto p = mk(3100, {{0, 200002}, {600, 200002}, {1200, 200002}, {2040, 200002}, {2100, 200000}, {2600, 200001}});
        auto b = scan_root_turn_bounds(p, tt, 2048, true);
        check(b.sys_end == 2100 && b.first_after_root == 2100 && root_at_system_allows(b),
              "root_at_system (inkling2): 4-turn system preamble allows root at user turn");
    }

    // Inkling 2: 3-turn system preamble ends before ck_root, first turn after ck_root is model (2600 != last_turn 3000) -> REJECT.
    {
        auto p = mk(3100, {{0, 200002}, {500, 200002}, {1000, 200002}, {1020, 200000}, {2600, 200001}, {3000, 200000}});
        auto b = scan_root_turn_bounds(p, tt, 2048, true);
        check(b.sys_end == 1020 && b.first_after_root == 2600 && !root_at_system_allows(b),
              "root_at_system (inkling2): rejects mid-conversation turn past 3-turn preamble");
    }

    // Inkling 2: single-turn prompt where first_after_root == last_turn -> ALLOW (read is cut there anyway).
    {
        auto p = mk(2600, {{0, 200002}, {11, 200000}, {2500, 200001}});
        auto b = scan_root_turn_bounds(p, tt, 2048, true);
        check(b.first_after_root == b.last_turn && root_at_system_allows(b),
              "root_at_system (inkling2): allows root when first_after_root == last_turn");
    }

    // Non-Inkling2 (multi_sys_preamble=false): preserves legacy 2-turn rule (first_turns[1] allowed, 3rd turn rejected).
    {
        auto p = mk(3100, {{0, 200002}, {11, 200000}, {2500, 200001}, {3000, 200000}});
        auto b = scan_root_turn_bounds(p, tt, 2048, false);
        check(b.sys_end == -1 && root_at_system_allows(b),
              "root_at_system (non-inkling2): preserves first_turns[1] acceptance");
        auto p3 = mk(3100, {{0, 200002}, {11, 200000}, {500, 200001}, {2500, 200000}, {3000, 200001}});
        auto b3 = scan_root_turn_bounds(p3, tt, 2048, false);
        check(!root_at_system_allows(b3), "root_at_system (non-inkling2): rejects 3rd turn != last_turn");
    }
}

static void test_dspark_early_stop() {
    // Affine verify + draft cost: c(T) + d = 40 + 12*(T - 1) + 8 = 48 + 12*(T - 1) ms, lam = 0.025 tok/ms
    // Marginal cost per extra draft = 0.025 * 12 = 0.30 tokens.
    auto cost = [](int T) { return 48.0 + 12.0 * (double) (T - 1); };
    const double lam = 0.025;
    // Case 1: step 0 has q=0.20 < 0.30 -> even with q=1.0 for steps 1..6, no k can beat bn=0
    {
        const double best = 1.0 - lam * cost(1);
        const double P = 0.20, E = 1.20;
        check(dspark_markov_can_stop(0, 7, P, E, best, 0, lam, false, cost),
              "dspark_early: stops at i=0 when P=0.20 < marginal cost 0.30");
        check(dspark_markov_can_stop(0, 7, P, E, best, 0, lam, true, cost),
              "dspark_early: explore_next=true still stops at i=0 when bn=0 (step 0 already covers bn+1=1)");
    }
    // Case 2: step 0 has q=0.90 > 0.30 -> bn=1, can still improve on step 1
    {
        const double P = 0.90, E = 1.90, best = E - lam * cost(2);
        check(!dspark_markov_can_stop(0, 7, P, E, best, 1, lam, false, cost),
              "dspark_early: continues at i=0 when P=0.90 > marginal cost 0.30");
    }
    // Case 3: step 0 q=0.90 (bn=1), step 1 q=0.25 -> P=0.225 < 0.30 -> stops at i=1
    {
        const double best = 1.90 - lam * cost(2);
        const double P = 0.225, E = 2.125;
        check(dspark_markov_can_stop(1, 7, P, E, best, 1, lam, false, cost),
              "dspark_early: stops at i=1 when cumulative P=0.225 < 0.30");
        check(dspark_markov_can_stop(1, 7, P, E, best, 1, lam, true, cost),
              "dspark_early: stops at i=1 with explore_next=true since i+1=2 > bn=1");
    }
    // Case 4: step 0 q=0.90, step 1 q=0.35 -> P=0.315 > 0.30 (bn=2), step 2 q=0.90 -> wait: what if bn=i+1 and P=0.29 < 0.30?
    // Simulate step 0 q=0.90 (v1 = 1.90 - 0.025*60 = 0.40, bn=1), step 1 q=0.34 (P=0.306 > 0.30, bn=2),
    // with non-linear cost where step 2 costs more (say 0.35), so can_beat=false at i=1, bn=2:
    // explore_next=true must NOT stop at i=1 because i+1 == bn == 2 needs step 2 for exploration!
    {
        auto steep = [](int T) { return T <= 3 ? (48.0 + 12.0 * (T - 1)) : (48.0 + 12.0 * 2 + 20.0 * (T - 3)); };
        const double P = 0.306, E = 1.0 + 0.90 + 0.306, best = E - lam * steep(3);
        check(dspark_markov_can_stop(1, 7, P, E, best, 2, lam, false, steep),
              "dspark_early: stops at i=1 when steep future cost cannot be beaten");
        check(!dspark_markov_can_stop(1, 7, P, E, best, 2, lam, true, steep),
              "dspark_early: explore_next=true keeps going when i+1 == bn (needs bn+1 draft)");
    }
}

int main() {
    test_spec_filter();
    test_long_below();
    test_ssd_env();
    test_guard_floor_env();
    test_root_at_system();
    test_dspark_early_stop();
    std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
