// src/x/dsv41_policy_test.cpp - Unit tests for DeepSeek-V4.1 cache and spec filter policies (no GPU).
#include "dsv41_policy.hpp"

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

int main() {
    test_spec_filter();
    test_long_below();
    std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
