#pragma once
// =================================================================================================
// Where two trees of the same taxa differ.
//
// Splits that both trees have cut them into corresponding parts. Between parts that differ nothing is shared but the edges on their
// border, so either tree's version of a part fits into the other tree, and every part can be judged by itself.
// =================================================================================================
#include "cladon_ratio_engine.hpp"

#include <unordered_map>

namespace cladon {
namespace pathml {

inline uint64_t scramble(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
// The set of taxa behind every directed edge, as the sum of one fixed random number per taxon.
inline vector<uint64_t> taxa_behind(const Graph& g) {
    vector<uint64_t> set(2 * g.E);
    for (int d : g.order) set[d] = g.src[d] < g.n ? scramble(g.src[d]) : set[g.child[d][0]] + set[g.child[d][1]];
    return set;
}

template<int S> struct Differences {
    struct Part {
        typename RatioEngine<S>::Patch patch[2];   // [k]: tree k's version, to be valued inside the other tree
        vector<int> vertex[2], edge[2];            // inside the part, in either tree
        vector<array<int, 2>> border;              // the same edge into the part, in either tree
    };
    vector<Part> part;

    Differences(const Tree& first, const Tree& second, double min_t) {
        const Tree* tree[2] = {&first, &second};
        const Graph graph[2] = {Graph(first), Graph(second)};
        const int E = graph[0].E;
        // twin: the directed edge of the other tree with the same taxa behind it; owner: the part a vertex belongs to
        vector<int> twin[2] = {vector<int>(2 * E, -1), vector<int>(2 * E, -1)}, owner[2];
        const auto here = taxa_behind(graph[0]), there = taxa_behind(graph[1]);
        std::unordered_map<uint64_t, int> at;
        at.reserve(4 * E);
        for (int d = 0; d < 2 * E; ++d) at.emplace(here[d], d);
        for (int d = 0; d < 2 * E; ++d) if (auto it = at.find(there[d]); it != at.end()) { twin[1][d] = it->second; twin[0][it->second] = d; }
        for (int k = 0; k < 2; ++k) owner[k].assign(graph[k].V_cnt, -1);
        vector<int> stack;
        auto collect = [&](int k, int v) {        // everything around v up to edges that both trees have
            const Graph& g = graph[k];
            Part& p = part.back();
            stack.assign(1, v);
            owner[k][v] = (int)part.size() - 1;
            while (!stack.empty()) {
                const int x = stack.back();
                stack.pop_back();
                p.vertex[k].push_back(x);
                for (int d : g.leaving[x]) {
                    const int y = g.src[d ^ 1];
                    if (twin[k][d] >= 0) { if (k == 1) p.border.push_back({twin[1][d ^ 1], d ^ 1}); }
                    else if (owner[k][y] < 0) { owner[k][y] = owner[k][x]; p.edge[k].push_back(d / 2); stack.push_back(y); }
                }
            }
        };
        for (int e = 0; e < E; ++e) {
            if (twin[1][2 * e] >= 0 || owner[1][graph[1].src[2 * e]] >= 0) continue;
            part.emplace_back();
            collect(1, graph[1].src[2 * e]);
            collect(0, graph[0].src[part.back().border[0][0] ^ 1]);
        }
        // Each version as joins in the order in which messages pass towards edge 0 of its tree, and the scales of the same messages for
        // the other version, which is valued there.
        for (int k = 0; k < 2; ++k) {
            const Graph& g = graph[k];
            vector<int> slot(2 * E, 0);
            auto length = [&](int d) { return (float)std::max(min_t, tree[k]->edges[d / 2].length); };
            auto input = [&](int d) { return twin[k][d] >= 0 ? twin[k][d] : ~slot[d]; };
            for (int i = 0; i <= E; ++i) {
                const int d = g.order[i], v = g.src[d];
                if (v < g.n || owner[k][v] < 0) continue;
                auto &own = part[owner[k][v]].patch[k], &other = part[owner[k][v]].patch[1 - k];
                const auto [a, b] = g.child[d];
                slot[d] = (int)own.join.size();
                own.join.push_back({{input(a), input(b)}, {length(a), length(b)}});
                if (twin[k][d] >= 0) own.join.push_back({{~slot[d], twin[k][d ^ 1]}, {0.0f, length(d)}});
                else if (d == 0) own.join.push_back({{~slot[1], ~slot[0]}, {length(0), 0.0f}});
                other.scale.push_back(a);
                other.scale.push_back(b);
                if (twin[k][d] >= 0 || d == 1) { other.at = d; other.scale.push_back(d); }
            }
        }
    }

    // Puts the second tree's version of part k into t, which has the first tree's numbering of vertices and edges.
    void replace(int k, const Tree& second, Tree& t) const {
        const Part& p = part[k];
        std::unordered_map<int, int> name;
        for (size_t i = 0; i < p.vertex[1].size(); ++i) name[p.vertex[1][i]] = p.vertex[0][i];
        for (size_t i = 0; i < p.edge[1].size(); ++i) {
            const auto& e = second.edges[p.edge[1][i]];
            t.edges[p.edge[0][i]] = {name.at(e.u), name.at(e.v), e.length, 0.0};
        }
        for (const auto& [d, f] : p.border) {
            auto& e = t.edges[d / 2];
            (d & 1 ? e.u : e.v) = name.at(tail(second, f ^ 1));
            e.length = second.edges[f / 2].length;
        }
    }
};

} // namespace pathml
} // namespace cladon
