// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)),
      capacity_tokens_(std::max<size_t>(64, capacity_tokens)) {
    size_t cap = 1;
    while (cap < capacity_tokens_ * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens_);
}

void SuffixDrafter::reset() {
    hist_.clear();
    prev_turn_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
    pool_mode_ = false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::index_at(size_t end) {
    if (end < 2) return;
    if (hist_[end - 2] == kSep || hist_[end - 1] == kSep || hist_[end] == kSep) return;
    Slot* s = find_slot(key_at(end), true);
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

void SuffixDrafter::compact(size_t reserve_extra) {
    const size_t target_keep = reserve_extra >= capacity_tokens_ ? 0 : std::min(capacity_tokens_ / 2, capacity_tokens_ - reserve_extra);
    if (target_keep == 0) {
        hist_.clear();
    } else if (hist_.size() > target_keep) {
        const size_t drop = hist_.size() - target_keep;
        hist_.erase(hist_.begin(), hist_.begin() + (std::ptrdiff_t) drop);
    }
    std::fill(table_.begin(), table_.end(), Slot{});
    for (size_t end = 2; end < hist_.size(); ++end) index_at(end);
}

void SuffixDrafter::append_hist(const int32_t* tokens, size_t n) {
    if (pool_mode_ && hist_.size() + n > capacity_tokens_) {
        const size_t take = std::min(n, capacity_tokens_);
        compact(take);
        tokens += (n - take);
        n = take;
    }
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        index_at(hist_.size() - 1);
    }
}

void SuffixDrafter::sync_context(const int32_t* tokens, size_t n) {
    pool_mode_ = true;
    last_match_ = 0;
    if (tokens == nullptr || n == 0) return;
    const size_t prev_len = prev_turn_.size();
    size_t lcp = 0;
    if (prev_len > 0 && !hist_.empty()) {
        const size_t lim = std::min(prev_len, n);
        while (lcp < lim && prev_turn_[lcp] == tokens[lcp]) ++lcp;
    }
    if (prev_len > 0 && !hist_.empty() && lcp == prev_len) {
        // Exact multi-turn continuation: append only the new delta tokens.
        const size_t delta = n - prev_len;
        if (delta == 0) return;
        prev_turn_.insert(prev_turn_.end(), tokens + prev_len, tokens + n);
        append_hist(tokens + prev_len, delta);
        return;
    }
    prev_turn_.assign(tokens, tokens + n);
    if (lcp >= 64) {
        // Shared long prefix (e.g. system prompt / prior turns with stripped thinking tokens or retry):
        // append only a max_match_ bridge + the new suffix behind kSep so multi-turn indexing stays O(delta).
        const size_t bridge = std::min(lcp, (size_t) max_match_);
        const size_t start = lcp - bridge;
        const size_t seg = n - start;
        const size_t take = std::min(seg, capacity_tokens_ > 1 ? capacity_tokens_ - 1 : capacity_tokens_);
        if (hist_.size() + take + 1 > capacity_tokens_) compact(take + 1);
        if (!hist_.empty() && hist_.back() != kSep) hist_.push_back(kSep);
        append_hist(tokens + (n - take), take);
        return;
    }
    const size_t take = std::min(n, capacity_tokens_ > 1 ? capacity_tokens_ - 1 : capacity_tokens_);
    if (hist_.size() + take + 1 > capacity_tokens_) compact(take + 1);
    if (!hist_.empty() && hist_.back() != kSep) hist_.push_back(kSep);
    append_hist(tokens + (n - take), take);
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    if (pool_mode_) prev_turn_.insert(prev_turn_.end(), tokens, tokens + n);
    append_hist(tokens, n);
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    if (hist_[cur] == kSep || hist_[cur - 1] == kSep || hist_[cur - 2] == kSep) return 0;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] != kSep && hist_[cur - len] != kSep &&
               hist_[p - len] == hist_[cur - len])
            ++len;
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); stop at any turn boundary sentinel.
    for (size_t q = best_end + 1; q <= cur && k < max_k && hist_[q] != kSep; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
