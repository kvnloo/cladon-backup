#pragma once
// =================================================================================================
// Bit-parallel Fitch parsimony over the informative sites; sites of one rate class are neighbours.
// =================================================================================================
#include "cladon_tree_engine.hpp"

namespace cladon {
namespace pathml {

typedef uint64_t Bits4 __attribute__((vector_size(32), aligned(32)));
typedef uint64_t Bits8 __attribute__((vector_size(64), aligned(64)));
typedef uint32_t Masks8 __attribute__((vector_size(32), aligned(32)));
typedef uint32_t Masks16 __attribute__((vector_size(64), aligned(64)));
struct Half { using B = Bits4; using M = Masks8; };            // what the processor handles at once
struct Full { using B = Bits8; using M = Masks16; };

// Sets of possible states at many sites. Few states: one bit per site for every state, 64 sites in each of eight lanes.
template<int S> struct Planes {
    static constexpr int SITES = 512, GROUP = 64;              // of a word; sites that must be of one rate class
    struct alignas(64) Lanes { uint64_t v[8]; };
    using Word = array<Lanes, S>;
    static void put(Word& w, int site, int state) { for (int s = 0; s < S; ++s) if (state == s || state >= S) w[s].v[site / 64] |= uint64_t(1) << (site % 64); }
    static int observed(const Word& w) {
        int n = 0;
        for (int l = 0; l < 8; ++l) { uint64_t all = ~uint64_t(0); for (int s = 0; s < S; ++s) all &= w[s].v[l]; n += std::popcount(~all); }
        return n;
    }
    template<class X> struct Kernel {
        using B = typename X::B;
        static constexpr int N = sizeof(B) / 8, H = 8 / N;
        CLADON_INLINE const B& at(const Lanes& x, int h) { return reinterpret_cast<const B*>(x.v)[h]; }
        CLADON_INLINE B& at(Lanes& x, int h) { return reinterpret_cast<B*>(x.v)[h]; }
        CLADON_INLINE void count(B& x) {                       // sites set in every lane
            x -= (x >> 1) & 0x5555555555555555ULL;
            x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
            x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
            x += x >> 8; x += x >> 16; x += x >> 32;
            x &= 0x7fULL;
        }
        CLADON_INLINE int total(const B* x, int from, int to) { const uint64_t* v = reinterpret_cast<const uint64_t*>(x); uint64_t s = 0; for (int j = from; j < to; ++j) s += v[j]; return (int)s; }
        CLADON_INLINE void merge(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B ok{};
                for (int s = 0; s < S; ++s) ok |= at(x[k][s], h) & at(y[k][s], h);
                for (int s = 0; s < S; ++s) { const B p = at(x[k][s], h), q = at(y[k][s], h); at(o[k][s], h) = (p & q) | ((p | q) & ~ok); }
            }
        }
        CLADON_INLINE int conflicts(const Word* x, const Word* y, int width) {
            B sum[H]{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B ok{};
                for (int s = 0; s < S; ++s) ok |= at(x[k][s], h) & at(y[k][s], h);
                ok = ~ok;
                count(ok);
                sum[h] += ok;
            }
            return total(sum, 0, 8);
        }
        CLADON_INLINE void seen(Word* o, const Word* x, const Word* y, int width) {      // y: null for a taxon, which adds nothing where it has no state
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B missing = ~B{};
                if (!y) for (int s = 0; s < S; ++s) missing &= at(x[k][s], h);
                for (int s = 0; s < S; ++s) at(o[k][s], h) = y ? at(x[k][s], h) | at(y[k][s], h) : at(x[k][s], h) & ~missing;
            }
        }
        CLADON_INLINE void match(Lanes* o, const Word* x, const Word* y, int width) {    // sites where x and y agree
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B ok{};
                for (int s = 0; s < S; ++s) ok |= at(x[k][s], h) & at(y[k][s], h);
                at(o[k], h) = ok;
            }
        }
        CLADON_INLINE void reach(const Word* x, const Word* above, const Word* inside, const Lanes* home, int width, int classes, const int* from, Lanes* tmp, int* saved, int* lost) {
            B *more = reinterpret_cast<B*>(tmp), *less = more + width * H;
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B can{};
                for (int s = 0; s < S; ++s) can |= at(x[k][s], h) & (at(above[k][s], h) | at(inside[k][s], h));
                B p = can & ~at(home[k], h), q = at(home[k], h) & ~can;
                count(p); count(q);
                more[k * H + h] = p; less[k * H + h] = q;
            }
            for (int r = 0; r < classes; ++r) { saved[r] = total(more, from[r], from[r + 1]); lost[r] = total(less, from[r], from[r + 1]); }
        }
        // Moves on to the edge behind which `behind` lies: out = sets of everything on its near side; what x would save there, by class.
        CLADON_INLINE void cross(Word* out, const Word* x, const Word* above, const Word* next, const Word* behind, const Lanes* home, int width, int classes, const int* from, Lanes* tmp, int* gain, int* diff) {
            B *more = reinterpret_cast<B*>(tmp), *less = more + width * H;
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B both{};
                for (int s = 0; s < S; ++s) both |= at(above[k][s], h) & at(next[k][s], h);
                B ok{}, match{}, broad{};
                for (int s = 0; s < S; ++s) {
                    const B p = at(above[k][s], h), q = at(next[k][s], h), v = (p & q) | ((p | q) & ~both), w = at(behind[k][s], h), u = at(x[k][s], h);
                    at(out[k][s], h) = v;
                    ok |= v & w;
                    match |= u & v & w;
                    broad |= u & (v | w);
                }
                const B now = match | (~ok & broad);
                B changed = now ^ at(home[k], h), better = now & changed;
                count(changed); count(better);
                more[k * H + h] = better; less[k * H + h] = changed;
            }
            for (int r = 0; r < classes; ++r) { diff[r] = total(less, from[r], from[r + 1]); gain[r] = 2 * total(more, from[r], from[r + 1]) - diff[r]; }
        }
    };
};

// Many states: a mask of them for every site, sixteen sites to a word.
template<int S> struct Masks {
    static constexpr int SITES = 16, GROUP = 16;
    static constexpr uint32_t ANY = (1u << S) - 1u;
    struct alignas(64) Lanes { uint32_t v[16]; };
    using Word = Lanes;
    static void put(Word& w, int site, int state) { w.v[site] = state < S ? 1u << state : ANY; }
    static int observed(const Word& w) { int n = 0; for (uint32_t x : w.v) n += x != ANY; return n; }
    template<class X> struct Kernel {
        using M = typename X::M;
        static constexpr int N = sizeof(M) / 4, H = 16 / N;
        CLADON_INLINE const M& at(const Lanes& x, int h) { return reinterpret_cast<const M*>(x.v)[h]; }
        CLADON_INLINE M& at(Lanes& x, int h) { return reinterpret_cast<M*>(x.v)[h]; }
        CLADON_INLINE int total(const M& x) { const uint32_t* v = reinterpret_cast<const uint32_t*>(&x); uint32_t s = 0; for (int j = 0; j < N; ++j) s += v[j]; return (int)s; }
        CLADON_INLINE M join(const M& p, const M& q) { const M both = p & q; return both != 0 ? both : (p | q); }
        CLADON_INLINE void merge(Word* o, const Word* x, const Word* y, int width) { for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = join(at(x[k], h), at(y[k], h)); }
        CLADON_INLINE int conflicts(const Word* x, const Word* y, int width) {
            M n{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) n -= (M)((at(x[k], h) & at(y[k], h)) == 0);
            return total(n);
        }
        CLADON_INLINE void seen(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = y ? at(x[k], h) | at(y[k], h) : at(x[k], h) & (M)(at(x[k], h) != ANY);
        }
        CLADON_INLINE void match(Lanes* o, const Word* x, const Word* y, int width) { for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = (M)((at(x[k], h) & at(y[k], h)) != 0); }
        CLADON_INLINE void reach(const Word* x, const Word* above, const Word* inside, const Lanes* home, int, int classes, const int* from, Lanes*, int* saved, int* lost) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int k = from[r]; k < from[r + 1]; ++k) for (int h = 0; h < H; ++h) {
                    const M can = (M)((at(x[k], h) & (at(above[k], h) | at(inside[k], h))) != 0);
                    p -= can & ~at(home[k], h);
                    q -= at(home[k], h) & ~can;
                }
                saved[r] = total(p); lost[r] = total(q);
            }
        }
        CLADON_INLINE void cross(Word* out, const Word* x, const Word* above, const Word* next, const Word* behind, const Lanes* home, int, int classes, const int* from, Lanes*, int* gain, int* diff) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int k = from[r]; k < from[r + 1]; ++k) for (int h = 0; h < H; ++h) {
                    const M v = join(at(above[k], h), at(next[k], h)), w = at(behind[k], h), u = at(x[k], h), both = v & w;
                    at(out[k], h) = v;
                    const M now = (M)((u & (both != 0 ? both : (v | w))) != 0), changed = now ^ at(home[k], h);
                    q -= changed;
                    p -= now & changed;
                }
                diff[r] = total(q); gain[r] = 2 * total(p) - diff[r];
            }
        }
    };
};

template<int S> struct Fitch {
    using Sets = std::conditional_t<S <= 4, Planes<S>, Masks<S>>;
    using Word = typename Sets::Word;
    using Lanes = typename Sets::Lanes;
    const Data<S>& a;
    int n, width = 0;                                 // words that hold all sites
    Graph g;
    vector<int> informative;                          // patterns, repeated as often as they occur
    vector<uint8_t> group;                            // rate class of each of them in the present order
    int classes = 1;
    array<int, RATES + 1> from{};                     // where every class starts, in groups of sites
    AlignedArray<Word> leaves, f, found;              // of the taxa; of every directed edge: Fitch sets, and states seen among the taxa behind it
    vector<int> taxa;                                 // taxa behind every directed edge
    vector<const Word*> msg;

    explicit Fitch(const Data<S>& a0) : a(a0), n(a.n) {
        for (int s = 0; s < a.p; ++s) {
            array<int, S> c{}; uint32_t common = Data<S>::full;
            for (int i = 0; i < n; ++i) {
                uint32_t m = a.get(i, s); common &= m;
                if (m != Data<S>::full && std::has_single_bit(m)) ++c[std::countr_zero(m)];
            }
            if (common) continue;
            if (std::count_if(c.begin(), c.end(), [](int x) { return x >= 2; }) < 2) continue;
            for (int k = 0; k < a.weight[s]; ++k) informative.push_back(s);
        }
        msg.resize(2 * (2 * n - 3));
        arrange(nullptr);
    }

    void release() { leaves.clear(); f.clear(); found.clear(); width = 0; }

    // Brings the sites of every rate class together. modal: class of every pattern (none: all alike).
    void arrange(const uint8_t* modal) {
        constexpr int GROUP = Sets::GROUP, SITES = Sets::SITES;
        const int used = (int)informative.size();
        vector<uint8_t> now(used, 0);
        if (modal) for (int j = 0; j < used; ++j) now[j] = modal[informative[j]];
        if (width && now == group && classes == (modal ? RATES : 1)) return;
        group = std::move(now);
        classes = modal ? RATES : 1;
        array<int, RATES> count{}, next;
        for (uint8_t r : group) ++count[r];
        from = {};
        for (int r = 0; r < RATES; ++r) { from[r + 1] = from[r] + (count[r] + GROUP - 1) / GROUP; next[r] = from[r] * GROUP; }
        width = std::max(1, (from[RATES] * GROUP + SITES - 1) / SITES);
        vector<int> at((size_t)width * SITES, -1);    // pattern at every place
        for (int j = 0; j < used; ++j) at[next[group[j]]++] = informative[j];
        leaves.size((size_t)n * width);
        f.size((size_t)2 * (2 * n - 3) * width);
        found.size((size_t)2 * (2 * n - 3) * width);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const uint8_t* row = a.obs.data() + (size_t)i * a.p;
            Word* o = leaves.get() + (size_t)i * width;
            std::memset((void*)o, 0, sizeof(Word) * width);
            for (int k = 0; k < width; ++k) for (int j = 0; j < SITES; ++j) { const int c = at[(size_t)k * SITES + j]; Sets::put(o[k], j, c < 0 ? S : row[c]); }
        }
    }

    template<class X> CLADON_INLINE void both_ways_impl(Fitch& q) {
        for (int d : q.g.order) {
            const int u = q.g.src[d];
            if (u < q.n) { q.msg[d] = q.leaves.get() + (size_t)u * q.width; continue; }
            const auto [x, y] = q.g.child[d];
            Word* o = q.f.get() + (size_t)d * q.width;
            Sets::template Kernel<X>::merge(o, q.msg[x], q.msg[y], q.width);
            q.msg[d] = o;
        }
    }
    template<class X> CLADON_INLINE int length_impl(const Fitch& q) {
        int sum = Sets::template Kernel<X>::conflicts(q.msg[0], q.msg[1], q.width);
        for (int k = 0; k <= q.g.E; ++k) {
            const int d = q.g.order[k];
            if (q.g.src[d] >= q.n) sum += Sets::template Kernel<X>::conflicts(q.msg[q.g.child[d][0]], q.msg[q.g.child[d][1]], q.width);
        }
        return sum;
    }
    template<class X> CLADON_INLINE void seen_impl(Fitch& q) {
        for (int d : q.g.order) {
            const bool tip = q.g.src[d] < q.n;
            const Word* x = tip ? q.msg[d] : q.found.get() + (size_t)q.g.child[d][0] * q.width;
            Sets::template Kernel<X>::seen(q.found.get() + (size_t)d * q.width, x, tip ? nullptr : q.found.get() + (size_t)q.g.child[d][1] * q.width, q.width);
        }
    }
    template<class X> CLADON_INLINE void merge_impl(Word* o, const Word* x, const Word* y, int width) { Sets::template Kernel<X>::merge(o, x, y, width); }
    template<class X> CLADON_INLINE int conflicts_impl(const Word* x, const Word* y, int width) { return Sets::template Kernel<X>::conflicts(x, y, width); }
#define CLADON_THREE(NAME, RESULT, PARAMS, ARGS) \
    CLADON_ZMM RESULT NAME##_zmm PARAMS { return NAME##_impl<Full> ARGS; } \
    CLADON_YMM RESULT NAME##_ymm PARAMS { return NAME##_impl<Half> ARGS; } \
    static RESULT NAME##_base PARAMS { return NAME##_impl<Half> ARGS; } \
    static RESULT NAME PARAMS { return zmm_cpu() ? NAME##_zmm ARGS : ymm_cpu() ? NAME##_ymm ARGS : NAME##_base ARGS; }
    CLADON_THREE(merge, void, (Word* o, const Word* x, const Word* y, int width), (o, x, y, width))
    CLADON_THREE(conflicts, int, (const Word* x, const Word* y, int width), (x, y, width))
    CLADON_THREE(both_ways, void, (Fitch& q), (q))
    CLADON_THREE(length, int, (const Fitch& q), (q))
    CLADON_THREE(seen, void, (Fitch& q), (q))
#undef CLADON_THREE

    void refresh(const Tree& t) { g.reset(t); both_ways(*this); }
    int length() const { return length(*this); }
    // Fills in found and taxa for the current tree. Taxa without an observed state at a site add nothing there.
    void survey() {
        taxa.assign(2 * g.E, 1);
        for (int d : g.order) if (g.src[d] >= n) taxa[d] = taxa[g.child[d][0]] + taxa[g.child[d][1]];
        seen(*this);
    }
};

template<int S> struct ParsimonyKernels {
    using Sets = typename Fitch<S>::Sets;
    using Word = typename Fitch<S>::Word;
    using Lanes = typename Fitch<S>::Lanes;
    struct Hit { int z, from; int gain[RATES], diff[RATES]; };  // changes saved on edge z, and sites whose cost differs, by class; the edge before z
    struct Arena {
        struct Item { int y, level; const Word* above; };
        vector<Item> stack;
        std::deque<AlignedArray<Word>> level;                 // state sets of everything outside the current subtree, by depth
        AlignedArray<Lanes> home, tmp;                        // sites without a change on the moved branch today
        Word* at(int k, int width) { while ((int)level.size() <= k) level.emplace_back(); level[k].size(width); return level[k].get(); }
    };

    // What regrafting subtree d can gain at best on any edge of some part of the tree: sites that may be saved and sites that must be lost,
    // by class.
    struct Bound { int saved[RATES], lost[RATES]; };

    // Calls emit for every edge outside subtree d, except in parts of the tree that skip(y, bound) turns down: the edges behind y. bound()
    // is computed on demand. It holds because the state set of an edge has only states from the near side of the part or from the taxa in it.
    template<class X, class Skip, class Emit>
    CLADON_INLINE void scan_impl(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) {
        using K = typename Sets::template Kernel<X>;
        const Graph& g = f.g;
        const auto [a, b] = g.child[d ^ 1];
        const Word* x = f.msg[d];
        const int W = f.width, classes = f.classes;
        mem.home.size(W); mem.tmp.size(2 * W);
        Lanes *home = mem.home.get(), *tmp = mem.tmp.get();
        K::match(home, x, f.msg[d ^ 1], W);
        mem.stack.clear();
        // Both sides of the junction, depth first. An item is an edge to look behind, with the state sets of everything on its near
        // side. One child is finished with its whole subtree before the other starts, so each needs one buffer per depth.
        for (int side = 0; side < 2; ++side) mem.stack.push_back({side ? a : b, 0, f.msg[side ? b : a]});
        while (!mem.stack.empty()) {
            const auto item = mem.stack.back();
            const int y = item.y, depth = item.level;
            const Word* const above = item.above;
            mem.stack.pop_back();
            if (g.src[y] < g.n) continue;
            const auto bound = [&]() __attribute__((always_inline)) {
                Bound most{};
                K::reach(x, above, f.found.get() + (size_t)y * W, home, W, classes, f.from.data(), tmp, most.saved, most.lost);
                return most;
            };
            if (skip(y, bound)) continue;
            const auto kids = g.child[y];
            for (int i = 0; i < 2; ++i) {
                const int z = kids[i];
                Word* out = mem.at(2 * depth + i, W);
                Hit hit{z, y, {}, {}};
                K::cross(out, x, above, f.msg[kids[1 - i]], f.msg[z], home, W, classes, f.from.data(), tmp, hit.gain, hit.diff);
                emit(hit);
                if (g.src[z] >= g.n) mem.stack.push_back({z, depth + 1, out});
            }
        }
    }
    template<class Skip, class Emit> CLADON_ZMM void scan_zmm(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) { scan_impl<Full>(f, d, mem, skip, emit); }
    template<class Skip, class Emit> CLADON_YMM void scan_ymm(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) { scan_impl<Half>(f, d, mem, skip, emit); }
    template<class Skip, class Emit> static void scan(const Fitch<S>& f, int d, Arena& mem, Skip&& skip, Emit&& emit) {
        if (zmm_cpu()) scan_zmm(f, d, mem, skip, emit); else if (ymm_cpu()) scan_ymm(f, d, mem, skip, emit); else scan_impl<Half>(f, d, mem, skip, emit);
    }

    // Edge in [from, to) that x costs least on; ties go to the lower number.
    struct Place { int cost, edge; };
    template<class X> CLADON_INLINE Place cheapest_impl(const Word* mid, const Word* x, int from, int to, int width) {
        Place best{std::numeric_limits<int>::max(), from};
        for (int e = from; e < to; ++e) {
            const int cost = Sets::template Kernel<X>::conflicts(mid + (size_t)e * width, x, width);
            if (cost < best.cost) best = {cost, e};
        }
        return best;
    }
    CLADON_ZMM Place cheapest_zmm(const Word* mid, const Word* x, int from, int to, int width) { return cheapest_impl<Full>(mid, x, from, to, width); }
    CLADON_YMM Place cheapest_ymm(const Word* mid, const Word* x, int from, int to, int width) { return cheapest_impl<Half>(mid, x, from, to, width); }
    static Place cheapest(const Word* mid, const Word* x, int from, int to, int width) {
        return zmm_cpu() ? cheapest_zmm(mid, x, from, to, width) : ymm_cpu() ? cheapest_ymm(mid, x, from, to, width) : cheapest_impl<Half>(mid, x, from, to, width);
    }
};

} // namespace pathml
} // namespace cladon
