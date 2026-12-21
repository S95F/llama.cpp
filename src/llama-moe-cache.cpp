#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

namespace {

// fork: upstream's ClassLRU, kept verbatim so that the dead in-graph code compiles and later upstream edits merge; on the host it plans the groups with one token's experts or more, moe_cache_slru below plans the others (see LLAMA_MOE_CACHE_POLICY)
// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// SLRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
struct moe_cache_slru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty
    int32_t n_filled = 0;            // slots that hold an expert

    // probation and protected LRU lists; hits promote slots to the protected half
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head[2] = { -1, -1 };
    int32_t tail[2] = { -1, -1 };
    std::vector<bool> is_protected;
    int32_t n_protected = 0;
    int32_t max_protected = 0; // zero for plain LRU

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens
    // only picks the misses left to the CPU, eviction does not read it
    static constexpr float crf_half_life = 128.0f; // tokens
    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    int32_t n_sample = 0;     // slots to sample for the least used victim, zero to evict the least recently used
    std::vector<uint32_t> use; // [n_layer*n_expert] times each expert was selected, empty if n_sample is zero
    uint32_t rng = 1;
    int64_t n_fills   = 0;
    int64_t age_every = 0;     // halve the use counters after this many fills, so old popularity is forgotten

    // generation sweeps the layers of a group in order, so the next use of a layer is known, not predicted
    int32_t n_group_layers = 0;
    int64_t n_calls = 0;
    std::vector<int64_t> last_call; // [n_layer] call this layer was last planned at, -1 if never

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t max_protected, int32_t n_sample, int32_t n_group_layers) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        this->max_protected = max_protected;
        this->n_sample = n_sample;
        this->n_group_layers = n_group_layers;
        if (n_sample > 0) {
            use.assign((size_t) n_layer*n_expert, 0);
            last_call.assign(n_layer, -1);
            age_every = 8*(int64_t) n_slots;
        }
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        is_protected.assign(n_slots, false);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use_crf(int32_t il, int32_t key) {
        crf[key]      = crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life) + 1.0f;
        last_use[key] = clock[il];
    }

    // move slot s to the most recently used end of a segment
    void move(int32_t s, bool protect) {
        const bool from = is_protected[s];
        if (from == protect && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[protect];
        next[s] = -1;
        if (tail[protect] >= 0) {
            next[tail[protect]] = s;
        } else {
            head[protect] = s;
        }
        tail[protect] = s;
        is_protected[s] = protect;
        n_protected += int(protect) - int(from);
    }

    void touch(int32_t s) {
        move(s, max_protected > 0);
        if (n_protected > max_protected) {
            move(head[1], false);
        }
    }

    // calls until the sweep comes back to layer il
    // the layer the sweep just passed is the furthest from its next use, the one just ahead of it the nearest
    int64_t dist(int32_t il) const {
        if (n_group_layers <= 1) {
            return 1; // a single layer, or the term is off: the victim is scored by use count only
        }
        if (last_call[il] < 0) {
            return n_group_layers;
        }
        return std::max<int64_t>(1, n_group_layers - (n_calls - last_call[il]));
    }

    // of n_sample random slots, the one whose expert is furthest from its next use, -1 if none of them can be evicted
    // a cache below one token's experts thrashes under LRU: the sweep over the layers evicts every expert before the next token reads it again
    int32_t victim_sampled(int32_t il) {
        if (++n_fills % age_every == 0) {
            for (uint32_t & u : use) {
                u >>= 1;
            }
        }

        int32_t best   = -1;
        int64_t best_d = 0;
        int64_t best_u = 0;
        for (int32_t i = 0, n = 0; i < 4*n_sample && n < n_sample; ++i) {
            rng = rng*1664525u + 1013904223u;
            const int32_t s   = (int32_t) (rng % (uint32_t) n_slots);
            const int32_t key = key_of[s];
            if (key >= 0 && key / n_expert == il && seen[key % n_expert] == seen_gen) {
                continue;
            }
            if (key < 0) {
                return s;
            }
            // time to the next use of this expert is about dist(layer) / how often the layer picks it,
            // so take the largest dist/use, compared as a ratio to keep it in integers
            const int64_t d = dist(key / n_expert);
            const int64_t u = (int64_t) use[key] + 1;
            if (best < 0 || d*best_u > best_d*u) {
                best   = s;
                best_d = d;
                best_u = u;
            }
            n++;
        }
        return best;
    }

    int32_t victim(int32_t il) {
        if (n_sample > 0) {
            const int32_t s = victim_sampled(il);
            if (s >= 0) {
                return s;
            }
        }
        for (int segment = 0; segment < 2; ++segment) {
            for (int32_t s = head[segment]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                // keep every expert selected by this request, including earlier fills
                if (key < 0 || key / n_expert != il || seen[key % n_expert] != seen_gen) {
                    return s;
                }
            }
        }
        GGML_ABORT("no SLRU victim");
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il, evicting from probation first
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
                if (!use.empty()) {
                    use[(size_t) il*n_expert + ids[i]]++;
                }
            }
        }
        if (!last_call.empty()) {
            last_call[il] = ++n_calls;
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            use_crf(il, il*n_expert + e);
            if (slots[e] < n_slots) {
                touch(slots[e]);
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[il*n_expert + a];
                const float crf_b = crf[il*n_expert + b];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = empty;
            } else {
                n_filled++;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            move(s, false);
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the CPU extra buffer types hold a repacked layout that cannot be read back
static bool llama_moe_cache_is_cpu_extra_buft(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(cpu_dev) : nullptr; it && *it; ++it) {
        if (*it == buft) {
            return true;
        }
    }
    return false;
}

static size_t llama_moe_cache_page_size() {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (size_t) si.dwPageSize;
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (size_t) page : 4096;
#endif
}

// sort page-aligned ranges and merge the ones that overlap or touch
static std::vector<std::pair<uintptr_t, uintptr_t>> llama_moe_cache_merge_ranges(std::vector<std::pair<uintptr_t, uintptr_t>> ranges) {
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto & r : ranges) {
        if (!merged.empty() && r.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}

// the host expert ranges pinned by all the MoE caches of the process, sorted
static std::mutex llama_moe_cache_pinned_mutex;
static std::vector<std::pair<uintptr_t, uintptr_t>> llama_moe_cache_pinned;

// bytes of [data, data + size) in pinned ranges
static size_t llama_moe_cache_pinned_bytes(const void * data, size_t size) {
    std::lock_guard<std::mutex> lock(llama_moe_cache_pinned_mutex);
    const auto & pinned = llama_moe_cache_pinned;
    const uintptr_t lo = (uintptr_t) data;
    const uintptr_t hi = lo + size;
    size_t res = 0;
    auto it = std::upper_bound(pinned.begin(), pinned.end(), lo, [](uintptr_t v, const std::pair<uintptr_t, uintptr_t> & r) { return v < r.second; });
    for (; it != pinned.end() && it->first < hi; ++it) {
        res += std::min(hi, it->second) - std::max(lo, it->first);
    }
    return res;
}

// drop the ranges whose middle page is in the working set of the process, where a prefetch only costs time
// Windows only, elsewhere every range is kept
static void llama_moe_cache_drop_resident(llama_memory_ranges & mr) {
#if defined(_WIN32)
    const size_t page = llama_moe_cache_page_size();
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(mr.size());
    for (size_t i = 0; i < mr.size(); ++i) {
        info[i].VirtualAddress = (PVOID) (((uintptr_t) mr[i].addr + mr[i].size/2) & ~(page - 1));
    }
    if (info.empty() || !QueryWorkingSetEx(GetCurrentProcess(), info.data(), (DWORD) (info.size()*sizeof(info[0])))) {
        return;
    }
    size_t n = 0;
    for (size_t i = 0; i < mr.size(); ++i) {
        if (!info[i].VirtualAttributes.Valid) {
            mr[n++] = mr[i];
        }
    }
    mr.resize(n);
#else
    GGML_UNUSED(mr);
#endif
}

// weights in CPU memory: host weights are uploaded from their data, the others are read with ggml_backend_tensor_get
static bool llama_moe_cache_is_cpu_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !llama_moe_cache_is_cpu_extra_buft(buft);
}

// the scheduler only reads host weights, so the experts of other CPU buffers can only be read from the cache
static bool llama_moe_cache_needs_cache(const ggml_tensor * t) {
    return t != nullptr && llama_moe_cache_is_cpu_weight(t) && !ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                llama_moe_cache_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                llama_moe_cache_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                llama_moe_cache_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// fork: not instantiated: pin_host_experts registers the host experts (see the constructor), so the fork's range table knows every pinned byte
// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_slru slru; // fork: in place of upstream's lru member, the lookup within the graph is off (see in_graph in the constructor)
        moe_cache_lru classlru; // fork: plans instead of slru if use_classlru, on the host only
        bool use_classlru = false;
        int32_t n_expert_token = 0; // fork: experts that one token selects in the layers of the group
        int32_t n_sample = 0;      // fork: the slru parameters, for the log
        int32_t max_protected = 0;
        bool use_dist = false;
        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small;  // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;   // experts copied from the cache for large batches
    stats stats_upload; // uncached experts uploaded from host memory for large batches

    // telemetry: LLAMA_MOE_CACHE_LOG=N logs the stats every N slot-map copies (0 = teardown only),
    // LLAMA_MOE_CACHE_TRACE=path writes a CSV of the expert ids selected at each slot-map copy
    size_t n_copy_calls = 0;
    int    log_every    = 0;
    FILE * trace_file   = nullptr;

    // LLAMA_MOE_COPY_LOG=path writes, at teardown, a CSV of the host time of each upload and prefetch of the slot-map copies
    // for a prefetch: ip = -1, expert = candidate ranges, n = ranges prefetched, bytes = bytes prefetched, pinned = candidate bytes
    // uploads of large batches (upload()) have call 0, n is the number of whole experts (a padding-only upload has n = 0)
    struct copy_rec {
        uint32_t call;   // as in the trace
        int16_t  layer;
        int16_t  ip;     // index of the expert tensor, -1 for a prefetch
        int32_t  expert; // first expert uploaded
        int32_t  n;      // number of experts
        uint32_t bytes;
        uint32_t pinned; // bytes in pinned ranges
        uint32_t us;
    };
    std::string copy_log_path;
    std::vector<copy_rec> copy_log;

    // LLAMA_MOE_PREFETCH: prefetch the pageable pages of a layer's missed experts in one call before uploading them.
    // 1 = all of them; 2 = only those whose middle page is not in the working set (Windows; elsewhere the same as 1)
    int prefetch = 0;

    // host expert ranges this cache registered with the device driver (pinned), sorted, released in the dtor
    std::vector<std::pair<uintptr_t, uintptr_t>> pinned_ranges;
    bool (*reg_host)(void *, size_t) = nullptr;
    void (*unreg_host)(void *) = nullptr;
    std::vector<ggml_backend_buffer_type_t> pin_host_bufts; // experts in these buffers are pinned already
    size_t pin_cap   = 0;
    size_t pin_total = 0; // host expert bytes that could be pinned

    // LLAMA_MOE_PIN_ONLINE: selections per layer and expert in the first online_n small batches, pinned by count after them
    int64_t online_n      = 0;
    int64_t online_passes = 0;
    int32_t online_layer  = -1; // first cached layer, starts a pass
    std::vector<std::vector<int64_t>> online_use;

    // LLAMA_MOE_PIN_COUNTS=path: selections per layer and expert of the small batches, summed over the runs that used the file
    // the experts are pinned by the counts read at load; the file is written every counts_every small batches, as a server may be killed
    static constexpr int64_t counts_every = 1024;
    std::string counts_path;
    int64_t counts_passes = 0;
    int32_t counts_layer  = -1; // first cached layer, starts a pass
    std::vector<std::vector<int64_t>> counts_use;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_slru::fill> fills;
    std::vector<moe_cache_slru::fill> cpu;
    std::vector<moe_cache_lru::fill>  lru_fills; // fork: the plan of the groups with use_classlru, copied into fills and cpu
    std::vector<moe_cache_lru::fill>  lru_cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    std::vector<uint8_t> staging; // see read_upload

    // LLAMA_MOE_CACHE_TRACE_BIN: the selected experts of each slot lookup, in the binary format of scripts/moe-cache-tune.py
    // (LLAMA_MOE_CACHE_TRACE is the CSV trace above); the script simulates ClassLRU eviction in every group, this branch evicts with moe_cache_slru in the groups below one token's experts
    FILE * trace_bin = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        if (const char * env = getenv("LLAMA_MOE_CACHE_LOG")) {
            log_every = atoi(env);
        }
        if (const char * env = getenv("LLAMA_MOE_CACHE_TRACE")) {
            trace_file = fopen(env, "w");
            if (trace_file != nullptr) {
                fprintf(trace_file, "call,layer,n_ids,n_hit,n_miss,ids\n");
            } else {
                LLAMA_LOG_WARN("%s: failed to open the MoE cache trace file '%s'\n", __func__, env);
            }
        }
        if (const char * env = getenv("LLAMA_MOE_COPY_LOG")) {
            copy_log_path = env;
        }
        if (const char * env = getenv("LLAMA_MOE_PREFETCH")) {
            prefetch = std::clamp(atoi(env), 0, 2);
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
            return;
        }

        // the CPU share reads the data of the host experts, n_zero is the same for all groups
        if (!std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            if (this->cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: some experts are not in host memory, the CPU share of the misses is disabled\n", __func__);
            }
            this->cpu_share = 0.0f;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE_BIN"); path != nullptr && *path != '\0') {
            trace_bin = fopen(path, "wb");
            if (trace_bin == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // fork: the lookup within the graph (ggml_internal_cache_assign/book, upstream ade310008) is off: the groups below one token's experts plan with moe_cache_slru,
        // and the fill paths of this branch (pinned ranges, prefetch, copy log) run on the host, so the host plans every ubatch in copy() and no group gets state on the device
        const bool in_graph = false;
        if (const char * env = getenv("LLAMA_MOE_CACHE_IN_GRAPH"); env != nullptr && atoi(env) != 0) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_IN_GRAPH is ignored, this branch looks up the MoE cache on the host\n", __func__);
        }

        // fork: a group with one token's experts or more evicts with upstream's ClassLRU (#31233), a smaller group with moe_cache_slru and its sampled victim (EXP-0008)
        // LLAMA_MOE_CACHE_POLICY=slru or classlru uses one of them for all groups
        enum { POLICY_HYBRID, POLICY_SLRU, POLICY_CLASSLRU } policy = POLICY_HYBRID;
        if (const char * env = getenv("LLAMA_MOE_CACHE_POLICY"); env != nullptr && *env != '\0') {
            if (strcmp(env, "slru") == 0) {
                policy = POLICY_SLRU;
            } else if (strcmp(env, "classlru") == 0) {
                policy = POLICY_CLASSLRU;
            } else if (strcmp(env, "hybrid") != 0) {
                LLAMA_LOG_WARN("%s: unknown LLAMA_MOE_CACHE_POLICY=%s, using hybrid\n", __func__, env);
            }
            if (policy == POLICY_CLASSLRU && (getenv("LLAMA_MOE_CACHE_SAMPLE") || getenv("LLAMA_MOE_CACHE_DIST") || getenv("LLAMA_MOE_CACHE_SLRU_RAMP"))) {
                LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_SAMPLE, _DIST and _SLRU_RAMP do not apply to LLAMA_MOE_CACHE_POLICY=classlru\n", __func__);
            }
        }

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                if (!g.host) {
                    throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
                }
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            int64_t n_expert_token = 0;
            for (int32_t il : g.layers) {
                n_expert_token += model.hparams.n_expert_used(il);
            }
            if (n_expert_token == 0) {
                g.n_slots = 0;
                continue;
            }
            // under one token's experts LRU thrashes, so evict the least used of a few random slots
            int32_t n_sample = 0;
            if (g.n_slots < n_expert_token) {
                LLAMA_LOG_WARN("%s: MoE cache is too small to hold the experts of one token for %zu layers, performance may suffer\n", __func__, g.layers.size());
                n_sample = 32;
            }
            // LLAMA_MOE_CACHE_SAMPLE sets the number of slots sampled, 0 restores plain LRU eviction
            if (const char * env = getenv("LLAMA_MOE_CACHE_SAMPLE")) {
                n_sample = std::clamp(atoi(env), 0, g.n_slots);
            }
            // LLAMA_MOE_CACHE_DIST=0 scores the victim by use count only, for A/B measurement
            bool use_dist = true;
            if (const char * env = getenv("LLAMA_MOE_CACHE_DIST")) {
                use_dist = atoi(env) != 0;
            }
            // grow the protected fraction from zero at 1x to one half at 1.8x the experts used by one token
            const double cache_ratio = (double) g.n_slots/n_expert_token;
            const double ramp_progress = std::clamp((cache_ratio - 1.0)/0.8, 0.0, 1.0);
            int32_t max_protected = (int32_t) (g.n_slots*ramp_progress*0.5);
            // LLAMA_MOE_CACHE_SLRU_RAMP=0 restores the previous fixed 50/50 SLRU split
            if (const char * env = getenv("LLAMA_MOE_CACHE_SLRU_RAMP")) {
                if (atoi(env) == 0) {
                    max_protected = g.n_slots/2;
                }
            }
            g.slru.init(model.layers.size(), n_expert, g.n_slots, max_protected, n_sample, use_dist ? g.layers.size() : 0);
            g.n_expert_token = (int32_t) n_expert_token;
            g.n_sample      = n_sample;
            g.max_protected = max_protected;
            g.use_dist      = use_dist;
            if (policy == POLICY_CLASSLRU || (policy == POLICY_HYBRID && g.n_slots >= n_expert_token)) {
                // slru keeps its state too: its slot maps and empty slot are the ones the large batches read (see copy_experts)
                g.classlru.init(model.layers.size(), n_expert, g.n_slots);
                g.use_classlru = true;
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }
        if (policy == POLICY_HYBRID && (getenv("LLAMA_MOE_CACHE_SAMPLE") || getenv("LLAMA_MOE_CACHE_DIST") || getenv("LLAMA_MOE_CACHE_SLRU_RAMP")) &&
                std::none_of(groups.begin(), groups.end(), [](const group & g) { return g.n_slots > 0 && !g.use_classlru; })) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_SAMPLE, _DIST and _SLRU_RAMP apply only to the groups below one token's experts, and there are none (LLAMA_MOE_CACHE_POLICY=slru applies them to all groups)\n", __func__);
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.slru.empty);
                        g.slru.slot_map[il] = slots;
                        if (g.use_classlru) {
                            GGML_ASSERT(g.classlru.empty == g.slru.empty);
                            g.classlru.slot_map[il] = slots;
                        }
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            // the fill within the graph reads the data of the host experts
            if (!in_graph || !g.host || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                    if (g.n_slots > 0) {
                        if (g.use_classlru) {
                            LLAMA_LOG_INFO("%s: %2zu layers, policy classlru (%d slots, %d experts per token)\n", __func__,
                                g.layers.size(), g.n_slots, g.n_expert_token);
                        } else {
                            LLAMA_LOG_INFO("%s: %2zu layers, policy slru (%d slots, %d experts per token): %d sampled, %d protected, distance %s\n", __func__,
                                g.layers.size(), g.n_slots, g.n_expert_token, g.n_sample, g.max_protected, g.use_dist ? "on" : "off");
                        }
                    }
                }
            }
        }

        // fork: the variables that change what this cache does, so that every log records the configuration that ran
        {
            static const char * names[] = {
                "LLAMA_MOE_CACHE_POLICY", "LLAMA_MOE_CACHE_SAMPLE", "LLAMA_MOE_CACHE_DIST", "LLAMA_MOE_CACHE_SLRU_RAMP",
                "LLAMA_MOE_CACHE_DIRECT_IO", "LLAMA_MOE_CACHE_IN_GRAPH", "LLAMA_MOE_PREFETCH",
                "LLAMA_MOE_PIN_MIB", "LLAMA_MOE_PIN_PROFILE", "LLAMA_MOE_PIN_ONLINE", "LLAMA_MOE_PIN_COUNTS", "LLAMA_MOE_CACHE_LOG", "LLAMA_MOE_CACHE_TRACE",
                "LLAMA_MOE_CACHE_TRACE_BIN", "LLAMA_MOE_COPY_LOG", "LLAMA_MOE_RANDOM_ROUTING", "LLAMA_MOE_AMAX_SKIP",
                "GGML_CUDA_REGISTER_HOST", "GGML_CUDA_NO_PINNED", "GGML_OP_OFFLOAD_MIN_BATCH",
            };
            std::string line;
            for (const char * name : names) {
                const char * value = getenv(name);
                line += std::string(line.empty() ? "" : " ") + name + "=" + (value != nullptr ? value : "-");
            }
            LLAMA_LOG_INFO("%s: env %s\n", __func__, line.c_str());
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();
            const size_t mem_before = llama_moe_cache_mem_available();

            // fork: this cache pins its host experts itself (pin_host_experts: GGML_CUDA_REGISTER_HOST opt-in, LLAMA_MOE_PIN_MIB,
            // LLAMA_MOE_PIN_PROFILE, LLAMA_MOE_PIN_ONLINE, LLAMA_MOE_PIN_COUNTS); upstream's moe_cache_pins is not used, so one table knows every pinned byte
            pin_host_experts();
            size_t newly_pinned = 0;
            for (const auto & r : pinned_ranges) {
                newly_pinned += r.second - r.first;
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // fork: only with LLAMA_MOE_CACHE_DIRECT_IO=1 until it is measured on this branch, the log says what upstream's rule would do
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (!ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            // fork: the bytes in pinned ranges upload by DMA from RAM, not through the page cache
                            mapped += ggml_nbytes(t) - llama_moe_cache_pinned_bytes(data, ggml_nbytes(t));
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const bool   env_set       = env_direct_io != nullptr && *env_direct_io != '\0';
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                const bool auto_on   = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                const bool direct_io = env_set && atoi(env_direct_io) != 0;
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, llama_moe_cache_has_pinned() ? "unpinned " : "", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_set ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : auto_on ? " (upstream's rule would turn it on, LLAMA_MOE_CACHE_DIRECT_IO=1)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // register the host expert pages of the cached layers with the device driver, so the
    // cache fills and the large-batch uploads DMA at full bus bandwidth instead of going
    // through pageable staging copies. mmap keeps the pages file-backed; registration just
    // locks them. opt-in via GGML_CUDA_REGISTER_HOST, checked here: since upstream 90a6562cd
    // the CUDA backend allows registration by default on Windows, so this check keeps the
    // default unpinned, and any range the driver refuses simply stays pageable.
    void pin_host_experts() {
        // the backend allows registration by default on Windows since upstream 90a6562cd;
        // checking the env here keeps the default configuration unpinned, free of the
        // range bookkeeping and of misleading logs
        const char * opt_in = getenv("GGML_CUDA_REGISTER_HOST");
        if (opt_in == nullptr || atoi(opt_in) == 0) {
            return;
        }

        // the first backend registry that exports the proc serves all its devices
        // (registration is portable); mixed-backend device sets are not handled
        for (const device & d : devices) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
            reg_host   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
            unreg_host = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
            if (reg_host != nullptr) {
                break;
            }
        }
        if (reg_host == nullptr) {
            return;
        }

        // experts already in a pinned host buffer (e.g. --load-mode none) must not be
        // registered again
        std::vector<ggml_backend_buffer_type_t> & host_bufts = pin_host_bufts;
        for (const device & d : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            if (buft != nullptr) {
                host_bufts.push_back(buft);
            }
        }

        // page-align the ranges and merge the overlapping ones: the expert tensors of a layer
        // are adjacent in the mapping, and registering the same page twice fails
        const uintptr_t page = llama_moe_cache_page_size();
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        for (const layer & l : layers) {
            if (l.ig < 0 || !groups[l.ig].host) {
                continue;
            }
            for (const ggml_tensor * t : l.experts) {
                if (std::find(host_bufts.begin(), host_bufts.end(), ggml_backend_buffer_get_type(t->buffer)) != host_bufts.end()) {
                    continue;
                }
                const uintptr_t base = (uintptr_t) t->data & ~(page - 1);
                const uintptr_t end  = ((uintptr_t) t->data + ggml_nbytes(t) + page - 1) & ~(page - 1);
                ranges.push_back({ base, end });
            }
        }
        std::vector<std::pair<uintptr_t, uintptr_t>> merged = llama_moe_cache_merge_ranges(std::move(ranges));

        // pinned pages are charged to a shared budget of about half the system RAM on
        // Windows and compete with the OS everywhere; registering everything can starve
        // later device allocations, so by default pin at most a quarter of the physical
        // RAM (8 GiB when it cannot be determined). LLAMA_MOE_PIN_MIB overrides the cap,
        // and a value <= 0 disables pinning entirely.
        size_t free_ram  = 0;
        size_t total_ram = 0;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev != nullptr) {
            ggml_backend_dev_memory(cpu_dev, &free_ram, &total_ram);
        }
        size_t cap = total_ram > 0 ? total_ram/4 : (size_t) std::min<uint64_t>(8192ull*1024*1024, SIZE_MAX);
        if (const char * env = getenv("LLAMA_MOE_PIN_MIB")) {
            const long long mib = atoll(env);
            if (mib <= 0) {
                return;
            }
            cap = (size_t) std::min<uint64_t>((uint64_t) mib*1024*1024, SIZE_MAX);
        }

        pin_cap   = cap;
        pin_total = 0;
        for (const auto & r : merged) {
            pin_total += r.second - r.first;
        }
        if (pin_total == 0) {
            return; // every expert is in a pinned host buffer already
        }

        // LLAMA_MOE_PIN_ONLINE=N: pin nothing yet, count the experts selected by the first N small batches, then pin the most selected (no trace file needed)
        if (const char * env = getenv("LLAMA_MOE_PIN_ONLINE")) {
            online_n = std::max<long long>(0, atoll(env));
        }
        if (online_n > 0) {
            if (getenv("LLAMA_MOE_PIN_PROFILE") != nullptr || getenv("LLAMA_MOE_PIN_COUNTS") != nullptr) {
                LLAMA_LOG_WARN("%s: LLAMA_MOE_PIN_ONLINE is set, LLAMA_MOE_PIN_PROFILE and LLAMA_MOE_PIN_COUNTS are ignored\n", __func__);
            }
            online_use   = empty_use();
            online_layer = first_host_layer();
            LLAMA_LOG_INFO("%s: pinning nothing until %lld small batches have run, then the experts they selected most\n", __func__, (long long) online_n);
            return;
        }

        // LLAMA_MOE_PIN_COUNTS=<file>: pin the experts that the earlier runs selected most, and add the selections of this run to the file
        std::vector<std::pair<uintptr_t, uintptr_t>> by_use;
        if (const char * env = getenv("LLAMA_MOE_PIN_COUNTS")) {
            counts_path  = env;
            counts_layer = first_host_layer();
            if (read_counts()) {
                by_use = ranges_by_count(counts_use);
            }
        }

        // LLAMA_MOE_PIN_PROFILE=<trace in the LLAMA_MOE_CACHE_TRACE format>: pin the experts it selects most instead of whole tensors in address order
        if (const char * env = getenv("LLAMA_MOE_PIN_PROFILE"); env != nullptr && by_use.empty()) {
            by_use = ranges_by_use(env);
        }
        if (!by_use.empty()) {
            merged = std::move(by_use);
        }

        register_ranges(merged);
    }

    // register ranges in order, skipping those that do not fit under the cap or that the driver refuses, and log the result
    void register_ranges(const std::vector<std::pair<uintptr_t, uintptr_t>> & ranges) {
        // other contexts must not upload across a range between its registration and its entry in the table
        std::lock_guard<std::mutex> lock(llama_moe_cache_pinned_mutex);
        size_t pinned = 0;
        for (const auto & r : pinned_ranges) {
            pinned += r.second - r.first;
        }
        const size_t n_before = pinned_ranges.size();
        size_t refused = 0;
        for (const auto & r : ranges) {
            const size_t n = r.second - r.first;
            if (pinned + n > pin_cap) {
                continue;
            }
            if (reg_host((void *) r.first, n)) {
                pinned_ranges.push_back(r);
                pinned += n;
            } else {
                refused += n;
            }
        }
        llama_moe_cache_pinned.insert(llama_moe_cache_pinned.end(), pinned_ranges.begin() + n_before, pinned_ranges.end());
        std::sort(llama_moe_cache_pinned.begin(), llama_moe_cache_pinned.end());
        std::sort(pinned_ranges.begin(), pinned_ranges.end());
        LLAMA_LOG_INFO("%s: registered %.2f MiB of host experts as pinned memory (%.2f MiB left pageable) in %zu ranges, %.2f MiB refused\n",
            __func__, pinned/1024.0/1024.0, (pin_total - std::min(pin_total, pinned))/1024.0/1024.0, pinned_ranges.size(), refused/1024.0/1024.0);
    }

    // LLAMA_MOE_PIN_ONLINE: count the selections of a small batch, or pin by count once online_n batches are counted
    // called between the read-back of the ids and the uploads, when the backend is idle
    void pin_online(int32_t il, const std::vector<int32_t> & sel) {
        if (il == online_layer && ++online_passes > online_n) {
            const int64_t t0 = ggml_time_us();
            register_ranges(ranges_by_count(online_use));
            LLAMA_LOG_INFO("%s: pinned the experts most selected in %lld small batches in %.1f ms\n", __func__,
                (long long) online_n, (ggml_time_us() - t0)/1000.0);
            online_n = 0;
            online_use.clear();
            return;
        }
        auto & use = online_use[il];
        for (int32_t e : sel) {
            if (e >= 0 && e < (int32_t) use.size()) {
                use[e]++;
            }
        }
    }

    // LLAMA_MOE_PIN_COUNTS: count the selections of a small batch; a pass is one small batch through all the layers
    void count_selections(int32_t il, const std::vector<int32_t> & sel) {
        if (il == counts_layer) {
            if (counts_passes > 0 && counts_passes % counts_every == 0) {
                write_counts();
            }
            counts_passes++;
        }
        auto & use = counts_use[il];
        for (int32_t e : sel) {
            if (e >= 0 && e < (int32_t) use.size()) {
                use[e]++;
            }
        }
    }

    // bytes of one expert of a layer in all its tensors: a counts file of another model or quantization does not match
    size_t expert_bytes(size_t il) const {
        size_t n = 0;
        for (const ggml_tensor * t : layers[il].experts) {
            n += t->nb[2];
        }
        return n;
    }

    // read counts_use from counts_path; false, with zero counts, if there is no file, no selection in it, or a layer that this model does not have
    // one line per layer: layer, experts, bytes per expert, then the count of each expert
    bool read_counts() {
        counts_use = empty_use();

        std::ifstream in(counts_path);
        if (!in) {
            LLAMA_LOG_INFO("%s: no MoE pin counts in '%s' yet\n", __func__, counts_path.c_str());
            return false;
        }
        std::string magic;
        int version = 0;
        in >> magic >> version;
        bool ok = in && magic == "moe-pin-counts" && version == 1;
        size_t n_sel = 0;
        long long il, n, bytes;
        while (ok && in >> il >> n >> bytes) {
            ok = il >= 0 && il < (long long) counts_use.size() && n > 0 && n == (long long) counts_use[il].size() && bytes == (long long) expert_bytes(il);
            for (long long e = 0; ok && e < n; ++e) {
                long long c = -1;
                in >> c;
                ok = in && c >= 0;
                if (ok) {
                    counts_use[il][e] = c;
                    n_sel += c;
                }
            }
        }
        if (!ok || !in.eof() || n_sel == 0) {
            LLAMA_LOG_WARN("%s: the MoE pin counts in '%s' are not of this model, starting from zero\n", __func__, counts_path.c_str());
            counts_use = empty_use();
            return false;
        }
        LLAMA_LOG_INFO("%s: pinning the experts most selected in '%s' first (%zu selections)\n", __func__, counts_path.c_str(), n_sel);
        return true;
    }

    // write counts_use to counts_path through a temporary file, so that a kill leaves the last whole file
    void write_counts() {
        const std::string tmp = counts_path + ".tmp";
        bool ok = false;
        if (FILE * f = fopen(tmp.c_str(), "w")) {
            fprintf(f, "moe-pin-counts 1\n");
            for (size_t il = 0; il < counts_use.size(); ++il) {
                if (counts_use[il].empty()) {
                    continue;
                }
                fprintf(f, "%zu %zu %zu", il, counts_use[il].size(), expert_bytes(il));
                for (int64_t c : counts_use[il]) {
                    fprintf(f, " %lld", (long long) c);
                }
                fputc('\n', f);
            }
            ok = ferror(f) == 0;
            ok = fclose(f) == 0 && ok;
        }
        std::error_code ec;
        if (ok) {
            std::filesystem::rename(tmp, counts_path, ec);
        }
        if (!ok || ec) {
            LLAMA_LOG_WARN("%s: failed to write the MoE pin counts to '%s', they are not saved in this run\n", __func__, counts_path.c_str());
            counts_path.clear();
            return;
        }
        LLAMA_LOG_DEBUG("%s: saved the MoE pin counts of %lld small batches of this run\n", __func__, (long long) counts_passes);
    }

    // first cached layer with host experts, -1 if none
    int32_t first_host_layer() const {
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig >= 0 && groups[layers[il].ig].host) {
                return (int32_t) il;
            }
        }
        return -1;
    }

    // a zero count per expert of each cached layer
    std::vector<std::vector<int64_t>> empty_use() const {
        std::vector<std::vector<int64_t>> use(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig >= 0 && groups[layers[il].ig].host) {
                use[il].assign(layers[il].experts[0]->ne[2], 0);
            }
        }
        return use;
    }

    // page ranges of the experts most selected in a trace, see ranges_by_count; empty if the trace has no selections
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges_by_use(const char * path) const {
        std::vector<std::vector<int64_t>> use = empty_use();

        std::ifstream in(path);
        if (!in) {
            LLAMA_LOG_WARN("%s: failed to open the MoE pin profile '%s'\n", __func__, path);
            return {};
        }
        // call,layer,n_ids,n_hit,n_miss,ids - only small batches count, large ones use most experts
        std::string line;
        size_t n_sel = 0;
        while (std::getline(in, line)) {
            long long il, n_ids;
            int off = 0;
            if (sscanf(line.c_str(), "%*lld,%lld,%lld,%*lld,%*lld,%n", &il, &n_ids, &off) != 2 || off == 0 || il < 0 || il >= (long long) use.size() || n_ids > 8*n_expert_used) {
                continue;
            }
            const char * p = line.c_str() + off;
            char * end = nullptr;
            for (long long e = strtoll(p, &end, 10); end != p; e = strtoll(p, &end, 10)) {
                if (e >= 0 && e < (long long) use[il].size()) {
                    use[il][e]++;
                    n_sel++;
                }
                p = end;
            }
        }
        if (n_sel == 0) {
            LLAMA_LOG_WARN("%s: no expert selections in the MoE pin profile '%s'\n", __func__, path);
            return {};
        }
        LLAMA_LOG_INFO("%s: pinning the experts most selected in '%s' first (%zu selections)\n", __func__, path, n_sel);
        return ranges_by_count(use);
    }

    // page ranges of the experts by selection count (all tensors of an expert together), ties and unselected experts by address, first fit within the cap, most selected first
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges_by_count(const std::vector<std::vector<int64_t>> & use) const {
        const uintptr_t page = llama_moe_cache_page_size();

        struct unit {
            int64_t   use;
            uintptr_t addr;
            int32_t   il;
            int64_t   e;
        };
        std::vector<unit> units;
        for (size_t il = 0; il < layers.size(); ++il) {
            for (size_t e = 0; e < use[il].size(); ++e) {
                const ggml_tensor * t = layers[il].experts[0];
                units.push_back({ use[il][e], (uintptr_t) t->data + e*t->nb[2], (int32_t) il, (int64_t) e });
            }
        }
        std::sort(units.begin(), units.end(), [](const unit & a, const unit & b) {
            return a.use != b.use ? a.use > b.use : a.addr < b.addr;
        });

        // each range with the rank of its expert
        std::vector<std::pair<std::pair<uintptr_t, uintptr_t>, size_t>> ranges;
        size_t total = 0;
        for (size_t k = 0; k < units.size(); ++k) {
            const unit & u = units[k];
            size_t n = 0;
            const size_t n_before = ranges.size();
            for (const ggml_tensor * t : layers[u.il].experts) {
                if (std::find(pin_host_bufts.begin(), pin_host_bufts.end(), ggml_backend_buffer_get_type(t->buffer)) != pin_host_bufts.end()) {
                    continue;
                }
                const uintptr_t a    = (uintptr_t) t->data + u.e*t->nb[2];
                const uintptr_t base = a & ~(page - 1);
                const uintptr_t end  = (a + t->nb[2] + page - 1) & ~(page - 1);
                ranges.push_back({ { base, end }, k });
                n += end - base;
            }
            if (total + n > pin_cap) {
                ranges.resize(n_before);
                continue;
            }
            total += n;
        }

        // merge the ranges that overlap or touch, then order them by their best ranked expert, so that if the driver refuses some (the pinned budget) they are the least selected
        std::sort(ranges.begin(), ranges.end());
        std::vector<std::pair<size_t, std::pair<uintptr_t, uintptr_t>>> merged;
        for (const auto & r : ranges) {
            if (!merged.empty() && r.first.first <= merged.back().second.second) {
                merged.back().second.second = std::max(merged.back().second.second, r.first.second);
                merged.back().first         = std::min(merged.back().first, r.second);
            } else {
                merged.push_back({ r.second, r.first });
            }
        }
        std::sort(merged.begin(), merged.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> res;
        for (const auto & m : merged) {
            res.push_back(m.second);
        }
        return res;
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace_bin); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace_bin); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace_bin); };
        fwrite("MCT1", 1, 4, trace_bin);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace_bin);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace_bin);
    }

    ~impl() {
        for (group & g : groups) {
            download(g);
        }
        log_stats();
        if (trace_file != nullptr) {
            fclose(trace_file);
        }
        if (trace_bin != nullptr) {
            fclose(trace_bin);
        }
        if (!counts_path.empty() && counts_passes > 0) {
            write_counts();
        }
        if (!copy_log_path.empty()) {
            FILE * f = fopen(copy_log_path.c_str(), "w");
            if (f != nullptr) {
                fprintf(f, "call,layer,ip,expert,n,bytes,pinned,us\n");
                for (const copy_rec & r : copy_log) {
                    fprintf(f, "%u,%d,%d,%d,%d,%u,%u,%u\n", r.call, r.layer, r.ip, r.expert, r.n, r.bytes, r.pinned, r.us);
                }
                fclose(f);
            } else {
                LLAMA_LOG_WARN("%s: failed to open the MoE copy log '%s'\n", __func__, copy_log_path.c_str());
            }
        }
        if (unreg_host != nullptr && !pinned_ranges.empty()) {
            std::lock_guard<std::mutex> lock(llama_moe_cache_pinned_mutex);
            for (const auto & r : pinned_ranges) {
                unreg_host((void *) r.first);
            }
            auto & all = llama_moe_cache_pinned;
            all.erase(std::remove_if(all.begin(), all.end(), [&](const std::pair<uintptr_t, uintptr_t> & r) {
                return std::binary_search(pinned_ranges.begin(), pinned_ranges.end(), r);
            }), all.end());
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // fork: the state on the device is ClassLRU's and no group has it (in_graph is false in the constructor)
    void upload(group & g) {
        if (!g.dev.ok) {
            return;
        }
        GGML_ABORT("the MoE cache lookup within the graph is disabled in this branch");
    }

    // fork: see upload
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        GGML_ABORT("the MoE cache lookup within the graph is disabled in this branch");
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.slru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const bool host = groups[l.ig].host;
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.slru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace_bin != nullptr) {
            write_trace(il, n_used);
        }

        if (online_n > 0 && ids.size() <= (size_t) 8*n_expert_used) {
            pin_online(il, ids);
        }
        if (!counts_path.empty() && ids.size() <= (size_t) 8*n_expert_used) {
            count_selections(il, ids);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const bool full = g.use_classlru ? g.classlru.n_filled == g.classlru.n_slots : g.slru.n_filled == g.slru.n_slots;
        const uint32_t share_q = has_cpu && full ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        bool planned;
        if (g.use_classlru) {
            planned = g.classlru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, lru_fills, lru_cpu, n_hit);
            fills.clear();
            cpu.clear();
            for (const auto & f : lru_fills) {
                fills.push_back({ f.expert, f.slot });
            }
            for (const auto & f : lru_cpu) {
                cpu.push_back({ f.expert, f.slot });
            }
        } else {
            planned = g.slru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit);
        }
        if (!planned) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        const bool log_copies = !copy_log_path.empty();
        const uint32_t call = (uint32_t) (n_copy_calls + 1);

        // the faults of the pageable pages are then read concurrently instead of one at a time by the uploads
        if (prefetch > 0 && g.host && (reader == nullptr || !reader->ok) && !fills.empty()) {
            const int64_t t0 = ggml_time_us();
            llama_memory_ranges mr;
            size_t n_cand = 0;
            for (const ggml_tensor * w : l.experts) {
                for (const auto & f : fills) {
                    const uint8_t * p = (const uint8_t *) w->data + f.expert*w->nb[2];
                    if (llama_moe_cache_pinned_bytes(p, w->nb[2]) < w->nb[2]) {
                        mr.push_back({ p, w->nb[2] });
                        n_cand += w->nb[2];
                    }
                }
            }
            const size_t n_ranges = mr.size();
            if (prefetch == 2) {
                llama_moe_cache_drop_resident(mr);
            }
            size_t n_bytes = 0;
            for (const auto & r : mr) {
                n_bytes += r.size;
            }
            const int32_t n_kept = (int32_t) mr.size();
            llama_prefetch(std::move(mr));
            if (log_copies) {
                copy_log.push_back({ call, (int16_t) il, -1, (int32_t) n_ranges, n_kept, (uint32_t) n_bytes, (uint32_t) n_cand, (uint32_t) (ggml_time_us() - t0) });
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader != nullptr; // fork: decided per run, by pinned bytes (see the fills)
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * p = (const uint8_t *) w->data + fills[i].expert*expert_size;
                const int64_t t0 = log_copies ? ggml_time_us() : 0;
                if (!g.host) {
                    read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else if (use_reader && llama_moe_cache_pinned_bytes(p, n*expert_size) == 0) {
                    // fork: only runs without a pinned byte go to the reader, the others upload by DMA from RAM (the reader's fallbacks copy from the mapping)
                    uploads.push_back({ bank, fills[i].slot*expert_size, p, n*expert_size });
                } else {
                    llama_moe_cache_set_async(backend, bank, p, fills[i].slot*expert_size, n*expert_size);
                }
                if (log_copies) {
                    const uint32_t us = (uint32_t) (ggml_time_us() - t0);
                    copy_log.push_back({ call, (int16_t) il, (int16_t) ip, fills[i].expert, (int32_t) n, (uint32_t) (n*expert_size),
                        (uint32_t) llama_moe_cache_pinned_bytes(p, n*expert_size), us });
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        n_copy_calls++;
        if (trace_file != nullptr) {
            fprintf(trace_file, "%zu,%d,%zu,%zu,%zu,", n_copy_calls, il, ids.size(), n_hit, fills.size() + cpu.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                fprintf(trace_file, i == 0 ? "%d" : " %d", ids[i]);
            }
            fputc('\n', trace_file);
        }
        if (log_every > 0 && n_copy_calls % (size_t) log_every == 0) {
            LLAMA_LOG_INFO("llama_moe_cache: stats after %zu slot-map copies:\n", n_copy_calls);
            log_stats();
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    // a large-batch upload in the copy log, as call 0: the host read these experts outside the slot-map copies
    void log_upload(const void * data, size_t size, uint32_t us) {
        const uintptr_t p = (uintptr_t) data;
        for (size_t il = 0; il < layers.size(); ++il) {
            for (size_t ip = 0; ip < layers[il].experts.size(); ++ip) {
                const ggml_tensor * w = layers[il].experts[ip];
                const uintptr_t base = (uintptr_t) w->data;
                if (p >= base && p < base + ggml_nbytes(w)) {
                    copy_log.push_back({ 0, (int16_t) il, (int16_t) ip, (int32_t) ((p - base)/w->nb[2]), (int32_t) (size/w->nb[2]),
                        (uint32_t) size, (uint32_t) llama_moe_cache_pinned_bytes(data, size), us });
                    return;
                }
            }
        }
    }

    // experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
    // in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
        static constexpr size_t chunk = 4ull*1024*1024;
        staging.resize(std::min(size, chunk));
        for (size_t done = 0; done < size; done += chunk) {
            const size_t n = std::min(size - done, chunk);
            ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
            ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stats_upload.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu uploads of uncached experts, %.2f MiB\n", stats_upload.misses, stats_upload.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = llama_moe_cache_layer_experts(layer);
        if (std::any_of(experts.begin(), experts.end(), llama_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || llama_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> llama_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        return {};
    };

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], il, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return skip();
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::upload(ggml_backend_t backend, ggml_tensor * dst, const void * data, size_t offset, size_t size) {
    const int64_t t0 = pimpl->copy_log_path.empty() ? 0 : ggml_time_us();
    llama_moe_cache_set_async(backend, dst, data, offset, size);
    pimpl->stats_upload.misses++;
    pimpl->stats_upload.bytes += size;
    if (!pimpl->copy_log_path.empty()) {
        pimpl->log_upload(data, size, (uint32_t) (ggml_time_us() - t0));
    }
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    const uint8_t * data = (const uint8_t *) w->data + offset;
    // fork: a range with a pinned byte goes through upload(), by DMA and split at the pinned-range edges
    if (!pimpl->reader || llama_moe_cache_pinned_bytes(data, size) > 0) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, data, size });
    pimpl->stats_upload.misses++;
    pimpl->stats_upload.bytes += size;
    if (!pimpl->copy_log_path.empty()) {
        // the read and upload happen in flush_uploads, so us is 0 (the copy log does not time reader batches)
        pimpl->log_upload(data, size, 0);
    }
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

void llama_moe_cache_set_async(ggml_backend_t backend, ggml_tensor * dst, const void * data, size_t offset, size_t size) {
    // also split where a copy enters a pinned range, so that its pinned part goes by DMA
    std::lock_guard<std::mutex> lock(llama_moe_cache_pinned_mutex);
    const auto & pinned = llama_moe_cache_pinned;
    uintptr_t p = (uintptr_t) data;
    while (size > 0) {
        size_t n = size;
        const auto it = std::upper_bound(pinned.begin(), pinned.end(), p, [](uintptr_t v, const std::pair<uintptr_t, uintptr_t> & r) { return v < r.second; });
        if (it != pinned.end()) {
            n = std::min<size_t>(n, it->first <= p ? it->second - p : it->first - p);
        }
        ggml_backend_tensor_set_async(backend, dst, (const void *) p, offset, n);
        p      += n;
        offset += n;
        size   -= n;
    }
}

bool llama_moe_cache_has_pinned() {
    std::lock_guard<std::mutex> lock(llama_moe_cache_pinned_mutex);
    return !llama_moe_cache_pinned.empty();
}
