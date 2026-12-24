"""Maximum-likelihood tree search and branch supports."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import cladon

DNA = np.array(list("ACGT"))
AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
NATIVE = os.path.join(os.path.dirname(cladon.__file__), "_native")


def _run_cpp(cpp, *flags, edit=None):
    """Compiles a small program against the installed headers (optionally edited copies) and returns its output lines."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    with tempfile.TemporaryDirectory() as td:
        inc = NATIVE
        if edit:
            for fn in os.listdir(NATIVE):
                if fn.endswith(".hpp"):
                    text = open(os.path.join(NATIVE, fn)).read()
                    for old, new in edit.get(fn, []):
                        assert text.count(old) == 1, old
                        text = text.replace(old, new)
                    open(os.path.join(td, fn), "w").write(text)
            inc = td
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", *flags, f"-I{inc}", src, "-o", exe], check=True)
        return subprocess.run([exe], capture_output=True, text=True, check=True).stdout.strip().splitlines()


def _splits(newick):
    """{taxa on the side without the first name: support} for all internal branches."""
    out, stack, i = [], [], 0
    while newick[i] != ";":
        c = newick[i]
        if c == "(":
            stack.append(set()); i += 1
        elif c == ",":
            i += 1
        else:
            closing = c == ")"
            i += closing
            m = re.compile(r"([^(),:;]*)(?::([0-9.eE+-]+))?").match(newick, i)
            i = m.end()
            if closing:
                taxa = stack.pop()
                if m.group(1):
                    out.append((taxa, float(m.group(1))))
            else:
                taxa = {m.group(1)}
            if stack:
                stack[-1] |= taxa
            else:
                everyone = taxa
    first = min(everyone)
    return {frozenset(t if first not in t else everyone - t): s for t, s in out if 1 < len(t) < len(everyone) - 1}


def _mutate(rng, parent, share, letters=DNA):
    child = parent.copy()
    hit = rng.random(len(parent)) < share
    child[hit] = rng.choice(letters, int(hit.sum()))
    return child


def _tree(records, alphabet):
    return cladon.Cladon(device="cpp_lite").infer_tree([(n, "".join(s)) for n, s in records], alphabet=alphabet)


def test_random_sequences_support_no_split():
    """Independent random DNA has no tree. None of 1,265 splits reaches 0.95, and none of the 498 splits of longer random sequences."""
    for n, L, draws in ((256, 200, 5), (252, 1000, 2)):
        for draw in range(draws):
            rng = np.random.default_rng(70000 + n * 100 + L + draw)
            tree = _tree([(f"d{i:03d}", rng.choice(DNA, L)) for i in range(n)], "dna")
            assert max(_splits(tree.newick).values()) < 0.95


def test_true_splits_of_simulated_trees_are_supported():
    """Sixteen taxa on a balanced tree with 6% change on every branch and 1,000 sites: every true split is found and reaches 0.95."""
    rng = np.random.default_rng(11)
    level = [("", rng.choice(AA, 1000))]
    for _ in range(4):
        level = [(n + b, _mutate(rng, s, 0.06, AA)) for n, s in level for b in "01"]
    splits = _splits(_tree(level, "protein").newick)
    names = [n for n, _ in level]
    for depth in (1, 2, 3):
        for stem in {n[:depth] for n in names}:
            clade = frozenset(n for n in names if n.startswith(stem))
            key = clade if min(names) not in clade else frozenset(names) - clade
            assert splits[key] >= 0.95, stem


def test_a_branch_with_few_changes_gets_the_support_of_a_bootstrap():
    """Forty pairs of sequences, each held together by 1 to 4 shared changes that nothing contradicts. Resampled sites miss k changes with probability
    exp(-k); the pair then has no branch, so its support is 1 - exp(-k). Trees compared at fixed branch lengths alone give more, 0.67 for one change."""
    rng = np.random.default_rng(5)
    root, sites, records, pairs = rng.choice(DNA, 3000), iter(rng.permutation(3000)), [], {k: [] for k in (1, 2, 3, 4)}
    def change(seq, count):
        seq = seq.copy()
        for _ in range(count):
            k = next(sites)
            seq[k] = rng.choice(DNA[DNA != seq[k]])
        return seq
    for i in range(40):
        stem = change(root, 1 + i % 4)
        records += [(f"p{i:02d}{x}", change(stem, 2)) for x in "ab"]
        pairs[1 + i % 4].append(frozenset(n for n, _ in records[-2:]))
    splits = _splits(_tree(records, "dna").newick)
    everyone = frozenset(n for n, _ in records)
    for k, found in pairs.items():
        mean = np.mean([splits.get(p, splits.get(everyone - p)) for p in found])
        assert abs(mean - (1 - np.exp(-k))) < 0.03, (k, mean)


def test_the_starting_model_is_the_same_on_every_processor():
    """numpy takes another logarithm, with other last bits, on processors with AVX-512. The nucleotide model must not depend on that."""
    code = """
import numpy as np
from cladon.evo import build_reversible_dna_gtr
for seed in range(40):
    rng = np.random.default_rng(seed)
    root = rng.integers(0, 4, 500)
    aln = np.array([np.where(rng.random(500) < 0.2, rng.integers(0, 4, 500), root) for _ in range(12)], dtype=np.uint8)
    print("".join(x.tobytes().hex() for x in build_reversible_dna_gtr(aln)))
"""
    umath = getattr(np, "_core", None) or np.core
    features = " ".join(umath._multiarray_umath.__cpu_dispatch__)
    here, plain = (subprocess.run([sys.executable, "-W", "ignore", "-c", code], env={**os.environ, **env}, capture_output=True, text=True, check=True).stdout
                   for env in ({}, {"NPY_DISABLE_CPU_FEATURES": features}))
    assert len(here) > 1000 and here == plain


def test_an_alignment_without_columns_gives_a_star():
    for n in (3, 6):
        tree = cladon.Cladon(device="cpp_lite").infer_tree([(f"t{i}", "") for i in range(n)], alphabet="dna")
        assert tree.newick.count("(") == 1 and tree.newick.count(",") == n - 1
        assert tree.stats["no_columns"] == 1


SETUP = r"""
#include <cstdio>
#include <functional>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;
template<int S> Model<S> even(double alpha) {
    Model<S> m;
    m.pi.fill(1.0 / S); m.R.fill(1.0);
    for (int i = 0; i < S; ++i) m.R[i * S + i] = 0.0;
    m.alpha = alpha; m.rebuild();
    return m;
}
// Fits everything that is free on the engine; returns the double-precision log likelihood.
template<int S> double fitted(const Data<S>& data, Tree& t, Model<S>& m) {
    RatioEngine<S> engine(data);
    fit_parameters<S>([&](const Tree& a, const Model<S>& b, Stats<S>& z) { return engine.eval(a, b, z, S == 4); }, t, m, 1e-4, S == 4, 1e-7);
    return log_likelihood(data, t, m);
}
template<int S> InferredTree infer(int N, int M, const std::vector<uint8_t>& aln, const Model<S>& m) {
    const int extra = 0;
    return infer_ml_tree<S>(N, M, aln.data(), 1, &extra, m.eig.pi.data(), m.eig.evals.data(), m.eig.U.data(), m.eig.Uinv.data());
}
// sequences evolved along a random tree with few changes per branch
std::vector<uint8_t> evolve(std::mt19937_64& rg, int N, int M, int S, int percent) {
    std::vector<std::vector<uint8_t>> now(1, std::vector<uint8_t>(M));
    for (auto& x : now[0]) x = rg() % S;
    auto change = [&](std::vector<uint8_t> s) { for (auto& x : s) if ((int)(rg() % 100) < percent) x = rg() % S; return s; };
    while ((int)now.size() < N) { const size_t k = rg() % now.size(); const auto parent = now[k]; now[k] = change(parent); now.push_back(change(parent)); }
    std::vector<uint8_t> out;
    for (auto& s : now) { s = change(s); out.insert(out.end(), s.begin(), s.end()); }
    return out;
}
"""


def test_the_search_finds_the_best_of_all_topologies_cpp():
    """Six taxa have 105 topologies. Each is fitted and valued in double precision; the search must return one that is as likely as the best."""
    out = _run_cpp(SETUP + r"""
int main() {
    const int N = 6, M = 60;
    for (int rep = 0; rep < 12; ++rep) {
        std::mt19937_64 rg(500 + rep);
        const auto aln = evolve(rg, N, M, 20, 15 + 5 * (rep % 4));
        const Data<20> data(N, M, aln.data());
        const auto model = even<20>(1.0);
        double best = -INFINITY;
        int count = 0;
        // all ways to add taxa 3, 4, 5 to the three-taxon tree
        std::function<void(Tree, int)> add = [&](Tree t, int x) {
            if (x == N) {
                Tree u; u.N = N; u.edges = t.edges;
                u.adj_node.assign((2 * N - 2) * 3, -1); u.adj_edge.assign((2 * N - 2) * 3, -1); u.rebuild_adj();
                Model<20> m = model;
                best = std::max(best, fitted(data, u, m)); ++count;
                return;
            }
            for (size_t e = 0; e < t.edges.size(); ++e) {
                Tree u = t;
                const int c = N + x - 2, v = u.edges[e].v;
                u.edges[e].v = c;
                u.edges.push_back({c, v, 0.1, 1.0});
                u.edges.push_back({c, x, 0.1, 1.0});
                add(u, x + 1);
            }
        };
        Tree t; t.N = N;
        for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.1, 1.0});
        add(t, 3);
        const auto found = infer<20>(N, M, aln, model);
        std::printf("%d %.6f %.6f\n", count, best, found.ll);
    }
}
""")
    assert len(out) == 12
    for line in out:
        count, best, found = line.split()
        assert int(count) == 105
        assert float(found) >= float(best) - 0.02, line


def test_instruction_sets_group_sizes_and_hardened_containers_agree_cpp():
    """The wide and the plain build of every kernel, any number of places looked at together, and pieces of the tree of any size return the same bits."""
    cpp = SETUP + r"""
int main() {
    auto show = [](const InferredTree& t) { std::printf("%.17g", t.ll); for (const auto& e : t.tree.edges) std::printf(" %d %d %.17g %.6f", e.u, e.v, e.length, e.support); std::printf("\n"); };
    std::mt19937_64 rg(9);
    for (int N : {4, 5, 40}) {
        show(infer<4>(N, 700, evolve(rg, N, 700, 4, 8), even<4>(0.7)));
        show(infer<20>(N, 150, evolve(rg, N, 150, 20, 12), even<20>(0.7)));
    }
}
"""
    plain = _run_cpp(cpp, "-D_GLIBCXX_ASSERTIONS", edit={
        "cladon_ratio_engine.hpp": [('__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")', "false"),
                                    ("PIECE = (1 << 19) / (2 * sizeof(Message));", "PIECE = 3;"), ("from + 2 * g.E", "from + 5")],
        "cladon_branch_support.hpp": [("constexpr size_t GROUP = size_t(1) << 25;", "constexpr size_t GROUP = 5000;"), ("engine.move.size() < 2 * (size_t)g.E", "engine.move.size() < 7")]})
    assert _run_cpp(cpp) == plain


def test_a_branch_at_its_longest_length_does_not_block_the_others_cpp():
    """A Newton step that would take one length far beyond the longest allowed one stops that length there and still moves the other."""
    out = _run_cpp(r"""
#include <cstdio>
#include "cladon_pathml.hpp"
int main() {
    cladon::pathml::Info<2> v;
    v.ll = -50.0; v.g = {4.0, -3.0}; v.h[0][0] = 0.01; v.h[1][1] = 10.0;
    const auto [gain, x] = v.advance({1.0, 1.0}, 1e-7);
    std::printf("%.6f %.6f %.6f\n", gain, x[0], x[1]);
}
""")
    gain, first, second = map(float, out[0].split())
    assert first == 10.0 and abs(second - 0.7) < 1e-3 and gain > 30.0


def test_branches_without_length_take_the_most_probable_arrangement_cpp():
    """Where a branch has no length its three arrangements are equally likely. With five taxa every inner branch cuts off two of them, so the shape
    of the tree says nothing, and the returned arrangement loses least when the branch gets a tiny length (double-precision likelihoods of all three)."""
    out = _run_cpp(SETUP + r"""
int main() {
    int checked = 0, best_kept = 0;
    for (int rep = 0; rep < 60; ++rep) {
        std::mt19937_64 rg(900 + rep);
        const int N = 5, M = 80;
        std::vector<uint8_t> aln((size_t)N * M), anc(M);
        for (auto& x : anc) x = rg() % 4;
        for (int i = 0; i < N; ++i) for (int j = 0; j < M; ++j) aln[(size_t)i * M + j] = rg() % 100 < 30 ? rg() % 4 : anc[j];
        auto best = infer<4>(N, M, aln, even<4>(1.0));
        const Data<4> data(N, M, aln.data());
        Model<4> m = even<4>(1.0);
        fitted(data, best.tree, m);
        const Tree& t = best.tree;
        const Graph g(t);
        std::vector<int> bare;
        for (int e = 0; e < g.E; ++e) if (g.src[2 * e] >= N && g.src[2 * e + 1] >= N && t.edges[e].length <= 2e-7) bare.push_back(e);
        if (bare.size() != 1) continue;
        const int e = bare[0];
        const auto a = g.child[2 * e], b = g.child[2 * e + 1];
        auto len = [&](int d) { return t.edges[d / 2].length; };
        double value[3];
        for (int j = 0; j < 3; ++j) {
            Tree u = t;
            if (j < 2) Rearrangement{a[0], b[j], len(a[0]), 1e-5, len(b[j]), len(a[1]), 0.0, b[1 - j], len(b[1 - j])}.apply(g, t, u, 1e-7);
            else u.edges[e].length = 1e-5;
            u.rebuild_adj();
            value[j] = log_likelihood(data, u, m);
        }
        ++checked;
        best_kept += value[2] >= std::max(value[0], value[1]) - 1e-6;
    }
    std::printf("%d %d\n", checked, best_kept);
}
""")
    checked, best_kept = map(int, out[-1].split())
    assert checked >= 8 and best_kept == checked


def test_the_unresolved_part_of_a_tree_takes_the_shape_of_the_resolved_part_cpp():
    """The exponent of clade sizes that is fitted to the branches with length: about 1 on pure-birth trees, about 0 where all trees are equally likely,
    negative on ladders, 0 without any branch to learn from, and finite when every branch agrees. Then 400 taxa with few changes per branch, on
    balanced trees and on ladders: arranging the branches without length by it finds more true splits than the likelihood slopes alone, on both."""
    out = _run_cpp(SETUP + r"""
Tree grown(std::mt19937_64& rg, int N, int kind) {                         // 0 pure birth, 1 uniform, 2 ladder
    std::vector<int> tips{0, 1, 2};
    Tree t; t.N = N;
    for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.05, 0.0});
    std::vector<int> pendant{0, 1, 2};
    for (int i = 3; i < N; ++i) {
        const int e = kind == 0 ? pendant[rg() % i] : kind == 1 ? (int)(rg() % t.edges.size()) : pendant[i - 1], c = N + i - 2, v = t.edges[e].v;
        // a new taxon joins edge e = (u, v), which becomes (u, c) and (c, v)
        t.edges[e].v = c;
        t.edges.push_back({c, v, 0.05, 0.0});
        t.edges.push_back({i, c, 0.05, 0.0});
        pendant.push_back((int)t.edges.size() - 1);
    }
    t.adj_node.assign((2 * N - 2) * 3, -1); t.adj_edge.assign((2 * N - 2) * 3, -1); t.rebuild_adj();
    return t;
}
double exponent(const Tree& t) {
    const Graph g(t);
    std::vector<int> size(2 * g.E, 1);
    for (int d : g.order) if (g.src[d] >= g.n) size[d] = size[g.child[d][0]] + size[g.child[d][1]];
    return TreeSearch<4>::shape(g, t, size, 1e-7);
}
int main() {
    std::mt19937_64 rg(3);
    for (int kind = 0; kind < 3; ++kind) { double sum = 0.0; for (int k = 0; k < 10; ++k) sum += exponent(grown(rg, 1000, kind)); std::printf("%.4f\n", sum / 10); }
    Tree bare = grown(rg, 50, 1);
    for (auto& e : bare.edges) e.length = 1e-7;
    std::printf("%.4f\n%.4f\n", exponent(bare), exponent(grown(rg, 6, 2)));
}
""")
    birth, uniform, ladder, nothing, few = map(float, out)
    assert 0.6 < birth < 1.4 and abs(uniform) < 0.2 and ladder < -1.0 and nothing == 0.0 and np.isfinite(few), out

    slopes = [("- bend * std::log((double)std::min(with, g.n - with))", "")]
    cpp = SETUP + r"""
int main() {
    const int N = 256, M = 300;
    for (int ladder = 0; ladder < 2; ++ladder)
        for (int rep = 0; rep < 6; ++rep) {
            std::mt19937_64 rg(40 + rep);
            auto change = [&](std::vector<uint8_t> s, int tenths) { for (auto& x : s) if ((int)(rg() % 1000) < tenths) x = rg() % 4; return s; };
            std::vector<uint8_t> root(M);
            for (auto& x : root) x = rg() % 4;
            std::vector<std::vector<uint8_t>> now{root};
            if (ladder) { std::vector<std::vector<uint8_t>> tips; auto s = root; for (int i = 0; i + 1 < N; ++i) { tips.push_back(change(s, 6)); s = change(s, 6); } tips.push_back(s); now = tips; }
            else while ((int)now.size() < N) { std::vector<std::vector<uint8_t>> two; for (auto& s : now) { two.push_back(change(s, 8)); two.push_back(change(s, 8)); } now = two; }
            std::vector<int> name(N);
            for (int i = 0; i < N; ++i) name[i] = i;
            std::shuffle(name.begin(), name.end(), rg);
            std::vector<uint8_t> aln((size_t)N * M);
            for (int i = 0; i < N; ++i) std::copy(now[i].begin(), now[i].end(), aln.begin() + (size_t)name[i] * M);
            const auto t = infer<4>(N, M, aln, even<4>(5.0)).tree;
            // splits of the true tree that were found: clades of a balanced tree are blocks of 2^k neighbours, those of a ladder are prefixes
            std::vector<int> where(N);
            for (int i = 0; i < N; ++i) where[name[i]] = i;
            const Graph g(t);
            std::vector<std::vector<int>> below(2 * g.E);
            int found = 0;
            for (int d : g.order) {
                if (g.src[d] < N) below[d] = {where[g.src[d]]};
                else { below[d] = below[g.child[d][0]]; const auto& b = below[g.child[d][1]]; below[d].insert(below[d].end(), b.begin(), b.end()); }
                const int size = (int)below[d].size();
                if (size < 2 || size > N - 2) continue;
                const auto [low, high] = std::minmax_element(below[d].begin(), below[d].end());
                if (*high - *low + 1 != size) continue;
                if (ladder ? *low == 0 : (size & (size - 1)) == 0 && *low % size == 0 && !(size == N / 2 && *low == 0)) ++found;
            }
            std::printf("%d ", found);
        }
}
"""
    fitted, alone = ([list(map(int, x.split())) for x in _run_cpp(cpp, edit=e)][0] for e in (None, {"cladon_tree_search.hpp": slopes}))
    for name, part in (("balanced", slice(0, 6)), ("ladder", slice(6, 12))):
        assert sum(fitted[part]) > sum(alone[part]), (name, fitted[part], alone[part])


def test_skipping_parts_of_the_tree_loses_no_candidate_cpp():
    """The parsimony scan passes over parts of the tree that cannot hold a useful target. Looking everywhere instead gives the same trees."""
    cpp = SETUP + r"""
int main() {
    std::mt19937_64 rg(21);
    auto show = [](const InferredTree& t) { std::printf("%.17g %d %d", t.ll, t.interchanges, t.regrafts); for (const auto& e : t.tree.edges) std::printf(" %d %d %.17g %.6f", e.u, e.v, e.length, e.support); std::printf("\n"); };
    show(infer<4>(150, 400, evolve(rg, 150, 400, 4, 4), even<4>(0.7)));
    show(infer<20>(120, 150, evolve(rg, 120, 150, 20, 8), even<20>(0.7)));
}
"""
    everywhere = _run_cpp(cpp, edit={"cladon_tree_search.hpp": [("            if (skip(y, bound)) continue;\n", "")]})
    assert _run_cpp(cpp) == everywhere


def test_parts_of_two_trees_are_valued_like_whole_trees_cpp():
    """Two trees that differ by a few random regrafts are cut into the parts in which they differ. Putting one part into the other tree changes the
    double-precision likelihood by what the engine says, in both directions, and putting in all of them gives the other tree."""
    out = _run_cpp(SETUP + r"""
template<int S> void check(std::mt19937_64& rg, int N, int M, int percent, int& parts_seen, double& worst) {
    const auto aln = evolve(rg, N, M, S, percent);
    const auto m = even<S>(0.8);
    const Tree t = infer<S>(N, M, aln, m).tree;
    Tree other = t;
    for (int k = 0; k < 4; ++k) {
        const Graph g(other);
        int d;
        do d = rg() % (2 * g.E); while (g.src[d ^ 1] < N);
        std::vector<int> targets, stack = {g.child[d ^ 1][0], g.child[d ^ 1][1]};
        while (!stack.empty()) { const int y = stack.back(); stack.pop_back(); if (g.src[y] >= N) for (int z : g.child[y]) { targets.push_back(z); stack.push_back(z); } }
        if (targets.empty()) continue;
        Tree u = other;
        g.regraft(other, u, d, targets[rg() % targets.size()]);
        u.rebuild_adj();
        other = u;
    }
    for (auto& e : other.edges) e.length = 0.01 + (rg() % 100) * 0.002;
    other.rebuild_adj();
    const Data<S> data(N, M, aln.data());
    RatioEngine<S> engine(data);
    const Tree* tree[2] = {&t, &other};
    for (int k = 0; k < 2; ++k) {
        const Tree &host = *tree[k], &guest = *tree[1 - k];
        const Differences<S> parts(host, guest, 1e-7);
        std::vector<typename RatioEngine<S>::Patch> patch;
        for (const auto& p : parts.part) patch.push_back(p.patch[1]);
        engine.set(host, m);
        engine.posterior();
        const auto gain = engine.gains(patch);
        const double base = log_likelihood(data, host, m);
        Tree all = host;
        for (size_t i = 0; i < parts.part.size(); ++i) {
            Tree u = host;
            parts.replace(i, guest, u);
            parts.replace(i, guest, all);
            u.rebuild_adj();
            worst = std::max(worst, std::abs(log_likelihood(data, u, m) - base - gain[i]));
            ++parts_seen;
        }
        all.rebuild_adj();
        auto one = taxa_behind(Graph(all)), two = taxa_behind(Graph(guest));
        std::sort(one.begin(), one.end());
        std::sort(two.begin(), two.end());
        if (one != two) std::printf("DIFFERENT TREE\n");
    }
}
int main() {
    std::mt19937_64 rg(4);
    int parts = 0;
    double worst = 0.0;
    for (int rep = 0; rep < 12; ++rep) { check<4>(rg, 10 + 6 * rep, 300, 8, parts, worst); check<20>(rg, 10 + 3 * rep, 120, 15, parts, worst); }
    std::printf("%d %.6f\n", parts, worst);
}
""")
    assert len(out) == 1, out[0]
    parts, worst = out[0].split()
    assert int(parts) >= 60 and float(worst) < 0.02


def test_nothing_is_left_to_improve_at_the_end_of_a_climb_cpp():
    """A climb looks again only at what changed and at what it remembers. A search without any memory that looks at every rearrangement of the final
    tree finds none that raises the likelihood."""
    out = _run_cpp(SETUP + r"""
template<int S> void check(std::mt19937_64& rg, int N, int M, int percent) {
    const auto aln = evolve(rg, N, M, S, percent);
    const Data<S> data(N, M, aln.data());
    TreeSearch<S> search(data);
    Tree t = search.start();
    Model<S> m = even<S>(0.8);
    search.climb(t, m);
    const double before = log_likelihood(data, t, m);
    TreeSearch<S> fresh(data);
    const bool better = fresh.round(t, m, Scope::ALL);
    std::printf("%d %.4f\n", better, log_likelihood(data, t, m) - before);
}
int main() {
    std::mt19937_64 rg(17);
    for (int rep = 0; rep < 8; ++rep) { check<4>(rg, 60 + 20 * rep, 300, 4 + 4 * rep); check<20>(rg, 40 + 5 * rep, 120, 10 + 5 * rep); }
}
""")
    assert len(out) == 16
    assert all(line == "0 0.0000" for line in out), out


def test_escapes_only_improve_the_tree_cpp():
    """The search with and without the step that leaves local optima, on divergent sequences: never worse, and better on several of them."""
    cpp = SETUP + r"""
int main() {
    std::mt19937_64 rg(33);
    for (int rep = 0; rep < 10; ++rep) {
        std::printf("%.4f\n", infer<4>(60, 150, evolve(rg, 60, 150, 4, 35), even<4>(0.7)).ll);
        std::printf("%.4f\n", infer<20>(40, 60, evolve(rg, 40, 60, 20, 45), even<20>(0.7)).ll);
    }
}
"""
    alone = [float(x) for x in _run_cpp(cpp, edit={"cladon_tree_search.hpp": [("        if (escape(t, m)) climb(t, m);\n", "")]})]
    both = [float(x) for x in _run_cpp(cpp)]
    assert all(b >= a - 0.02 for a, b in zip(alone, both))
    assert sum(b > a + 0.1 for a, b in zip(alone, both)) >= 3, list(zip(alone, both))


def test_arranging_star_like_trees_ends_cpp():
    """Trees whose inner branches all have no length: choosing among the equally likely arrangements must end. Preferring the better slope at every
    branch alone goes round in circles on each of these alignments, because neighbouring branches change each other's slopes a little."""
    out = _run_cpp(SETUP + r"""
#include <unistd.h>
int main() {
    alarm(120);
    for (int seed : {3, 5, 6, 9, 10, 17, 18, 22}) {
        std::mt19937_64 rg(seed);
        const int N = 40 + rg() % 260, M = 200 + rg() % 1000, percent = 5 + rg() % 30, holes = rg() % 60;
        std::vector<uint8_t> aln((size_t)N * M), anc(M);
        for (auto& x : anc) x = rg() % 4;
        for (int i = 0; i < N; ++i) for (int j = 0; j < M; ++j) aln[(size_t)i * M + j] = (int)(rg() % 100) < holes ? 4 : (int)(rg() % 100) < percent ? rg() % 4 : anc[j];
        Tree t; t.N = N;
        for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.02 + (rg() % 100) * 0.003, 0.0});
        for (int i = 3; i < N; ++i) {
            const int e = (int)(rg() % t.edges.size()), v = t.edges[e].v;
            const double length = t.edges[e].length;
            t.edges[e] = {t.edges[e].u, N + i - 2, t.edges[e].u < N ? length : 1e-7, 0.0};
            t.edges.push_back({v, N + i - 2, v < N ? length : 1e-7, 0.0});
            t.edges.push_back({i, N + i - 2, 0.02 + (rg() % 100) * 0.003, 0.0});
        }
        t.adj_node.assign((2 * N - 2) * 3, -1); t.adj_edge.assign((2 * N - 2) * 3, -1); t.rebuild_adj();
        auto m = even<4>(0.5 + (rg() % 10) * 0.2);
        const Data<4> data(N, M, aln.data());
        TreeSearch<4> search(data);
        const double before = log_likelihood(data, t, m);
        search.settle(t, m);
        std::printf("%d %.6f\n", seed, log_likelihood(data, t, m) - before);
    }
}
""")
    assert len(out) == 8
    assert all(float(line.split()[1]) > 0 for line in out), out
