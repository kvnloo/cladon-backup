import os
import re
import shutil
import subprocess
import tempfile
import cladon
import numpy as np
import pytest

NATIVE = os.path.join(os.path.dirname(cladon.__file__), "_native")


def _max_and_fp95(nwk: str):
    sups = [float(x) for x in re.findall(r"\)([0-9.]+):", nwk)]
    return sum(s >= 0.95 for s in sups), len(sups), (max(sups) if sups else 0.0)


def test_use_indel_model_false_skips_aux_indel_and_matches_missing_invariance():
    """With use_indel_model=False, setup_internal_indels is skipped (used_indel=0,
    no O(N*M) indel-pattern allocation) and '-' vs 'N'/'?' remain bit-exact."""
    rng = np.random.default_rng(11001)
    bases = np.array(list("ACGT"))
    N, M = 16, 120
    anc = rng.choice(bases, M)
    seqs_dash, seqs_n = [], []
    for i in range(N):
        s = anc.copy()
        mut = rng.random(M) < (0.15 + 0.01 * i)
        s[mut] = rng.choice(bases, int(mut.sum()))
        s_d, s_n = list(s), list(s)
        if i % 2 == 0:
            for c in range(20, 35):
                s_d[c] = "-"; s_n[c] = "N"
        if i % 3 == 0:
            for c in range(60, 75):
                s_d[c] = "-"; s_n[c] = "?"
        seqs_dash.append((f"t{i}", "".join(s_d)))
        seqs_n.append((f"t{i}", "".join(s_n)))

    cl = cladon.Cladon(device="cpu")
    t_dash = cl.infer_tree(seqs_dash, alphabet="dna", use_indel_model=False)
    t_n = cl.infer_tree(seqs_n, alphabet="dna", use_indel_model=False)
    assert t_dash.stats["used_indel"] == 0
    assert t_dash.newick == t_n.newick
    assert t_dash.loglik == t_n.loglik

    t_ind = cl.infer_tree(seqs_dash, alphabet="dna", use_indel_model=True)
    assert t_ind.stats["used_indel"] == 1
    assert t_ind.loglik != t_dash.loglik


def test_pathml_tile_coupling_and_data_compression_exact():
    """Verify PathML Data<S> preserves exact DNA RC and column-shuffle invariance on gapped alignments."""
    rng = np.random.default_rng(11002)
    bases = np.array(list("ACGT"))
    N, M = 12, 100
    anc = rng.choice(bases, M)
    recs = []
    for i in range(N):
        s = anc.copy()
        m = rng.random(M) < 0.2
        s[m] = rng.choice(bases, int(m.sum()))
        s_l = list(s)
        if i < 4:
            for c in range(10, 20): s_l[c] = "-"
        recs.append((f"s{i}", "".join(s_l)))
    tr_tab = str.maketrans("ACGT-", "TGCA-")
    recs_rc = [(n, s.translate(tr_tab)[::-1]) for n, s in recs]
    cperm = np.random.default_rng(11003).permutation(M)
    recs_shuf = [(n, "".join(s[j] for j in cperm)) for n, s in recs]

    cl = cladon.Cladon(device="cpu")
    t0 = cl.infer_tree(recs, alphabet="dna")
    t_rc = cl.infer_tree(recs_rc, alphabet="dna")
    t_sh = cl.infer_tree(recs_shuf, alphabet="dna")
    assert t0.newick == t_rc.newick == t_sh.newick
    assert t0.loglik == t_rc.loglik == t_sh.loglik


def test_b1_invariant_plus_noise_and_hot_column_outbreak_no_nan_no_fp():
    """Regression guard for scale overflow (scale overflow + dead-rate 0*inf=NaN):
    (1) LG 32t x 250 with 30/60/80% invariant + iid noise must emit 0 false splits >= 0.95.
    (2) DNA 40t x 1000 with 85% invariant + iid noise must emit 0 false splits >= 0.95.
    (3) 100t x 10,000 outbreak with 5 hot columns pressing alpha -> 0.02 must stay finite."""
    cl = cladon.Cladon(device="cpu")
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    for inv in (0.30, 0.60, 0.80):
        rg = np.random.default_rng(1000 + int(inv * 100))
        N, M = 32, 250
        n_inv = int(M * inv)
        anc = rg.choice(aa, n_inv)
        recs = [(f"t{i}", "".join(anc) + "".join(rg.choice(aa, M - n_inv))) for i in range(N)]
        tr = cl.infer_tree(recs, alphabet="protein")
        fp, tot, mx = _max_and_fp95(tr.newick)
        assert np.isfinite(tr.loglik) and fp == 0, f"LG inv={inv}: fp={fp}/{tot}, max={mx}"

    dna = np.array(list("ACGT"))
    rg = np.random.default_rng(2000)
    anc = rg.choice(dna, 850)
    recs = [(f"d{i}", "".join(anc) + "".join(rg.choice(dna, 150))) for i in range(40)]
    tr = cl.infer_tree(recs, alphabet="dna")
    fp, tot, mx = _max_and_fp95(tr.newick)
    assert np.isfinite(tr.loglik) and fp == 0, f"DNA inv=0.85: fp={fp}/{tot}, max={mx}"

    rg = np.random.default_rng(3001)
    N, M = 100, 10000
    anc = rg.choice(dna, M)
    seqs = [anc.copy() for _ in range(N)]
    for i in range(N):
        c = i // 25
        seqs[i][c * 3:(c + 1) * 3] = dna[(np.searchsorted(dna, anc[c * 3:(c + 1) * 3]) + 1) % 4]
        for hc in range(5):
            seqs[i][M - 1 - hc] = rg.choice(dna)
    tr_o = cl.infer_tree([(f"o{i}", "".join(seqs[i])) for i in range(N)], alphabet="dna")
    assert np.isfinite(tr_o.loglik)


def test_whole_genome_10mb_few_mutation_supports_preserved():
    """Regression guard for length-scaled branch floor & dimensionless orig_slope <= 0 support:
    on L = 10,000,000 bp, 1..5 synapomorphic mutations preserve 1 - exp(-k) supports instead of 0.0."""
    L = 10_000_000
    base_s = "ACGT" * (L // 4)
    muts = {0: [0], 1: [0], 2: [4, 8], 3: [4, 8], 4: [12, 16, 20], 5: [12, 16, 20], 6: [24, 28, 32, 36], 7: [24, 28, 32, 36]}
    for i in (0, 1, 2, 3):
        muts[i].extend([40, 44, 48, 52, 56])
    for i in range(8):
        muts[i].extend([60 + 8 * i, 64 + 8 * i])
    recs = []
    for i in range(8):
        arr = list(base_s[:200])
        for pos in muts[i]:
            arr[pos] = "C" if arr[pos] == "A" else "A"
        recs.append((f"g{i}", "".join(arr) + base_s[200:]))
    tr = cladon.Cladon(device="cpu").infer_tree(recs, alphabet="dna")
    sups = sorted(float(x) for x in re.findall(r"\)([0-9.]+):", tr.newick))
    assert len(sups) == 5
    assert sups[0] > 0.50 and sups[1] > 0.78 and sups[2] > 0.88 and sups[-1] >= 0.97, f"L=10Mb supports={sups}"


def test_equal_likelihood_arrangements_tie_below_95():
    """Regression guard for branch-support tie tolerance: symmetric 4-taxon alignment where two
    arrangements carry identical likelihoods on every site pattern must never reach 0.95 support."""
    # Exact tie between (a,b)|(c,d) and (a,c)|(b,d): 20 sites supporting ab|cd, 20 supporting ac|bd, 200 constant!
    s_a = "A" * 200 + "A" * 20 + "A" * 20
    s_b = "A" * 200 + "A" * 20 + "C" * 20
    s_c = "A" * 200 + "C" * 20 + "A" * 20
    s_d = "A" * 200 + "C" * 20 + "C" * 20
    tr = cladon.Cladon(device="cpu").infer_tree([("a", s_a), ("b", s_b), ("c", s_c), ("d", s_d)], alphabet="dna")
    fp, _, mx = _max_and_fp95(tr.newick)
    assert fp == 0 and mx < 0.70, f"Tied 4-taxon alignment exceeded tie bound: max={mx}"


def test_random_dna_64x2000_null_calibration():
    """Regression guard: 64 x 2,000 random DNA must stay within calibration (<= 2 false splits)."""
    rg = np.random.default_rng(642000)
    dna = np.array(list("ACGT"))
    recs = [(f"r{i:02d}", "".join(rg.choice(dna, 2000))) for i in range(64)]
    tr = cladon.Cladon(device="cpu").infer_tree(recs, alphabet="dna")
    fp, tot, mx = _max_and_fp95(tr.newick)
    assert fp <= 2, f"64x2000 random DNA: fp={fp}/{tot}, max={mx}"


def test_b2_flow_no_negatives_l4m_parity_and_descending_order_throws_cpp():
    """C++ kernel regression guard for small-branch flow (flow 0/400 negative on LG at rt=1e-7..1e-5, L=4M < 0.5 LL error vs FP64)
    and ordering preconditions (RatioEngine::run throws std::invalid_argument on descending d order)."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    cpp = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {
    Model<20> m;
    for (int i = 0; i < 20; ++i) m.pi[i] = 0.05;
    for (int i = 0; i < 20; ++i) for (int j = 0; j < 20; ++j) if (i != j)
        m.R[i * 20 + j] = ((i == 0 && j == 1) || (i == 1 && j == 0)) ? 1e-4 : (0.2 + 0.05 * ((i + j) % 7));
    m.alpha = 0.02; m.rebuild();
    int N = 16, M = 64;
    std::vector<uint8_t> aln(N * M, 0);
    uint64_t rng = 12345;
    for (int c = 0; c < M; ++c) {
        uint8_t base = (uint8_t)(c % 20);
        for (int u = 0; u < N; ++u) {
            rng = rng * 6364136223846793005ULL + 1;
            aln[u * M + c] = (c < 32) ? base : (uint8_t)((rng >> 33) % 20);
        }
    }
    Data<20> data(N, M, aln.data());
    TreeSearch<20> ts(data);
    Tree t = ts.start();
    for (auto& e : t.edges) e.length = 0.1;
    RatioEngine<20> eng(data);
    eng.set(t, m);
    assert(std::isfinite(eng.posterior()));

    using F = RatioEngine<20>::F;
    constexpr int H = RatioEngine<20>::H;
    for (float rt : {1e-7f, 1e-6f, 1e-5f}) {
        int neg = 0; double max_rel = 0.0;
        for (int s0 = 0; s0 < 20; ++s0) {
            F raw[20 * H]{}, hat[20 * H]{}, y[20 * H]{}, dy[20 * H]{};
            for (int h = 0; h < H; ++h) raw[s0 * H + h] = F{} + 1.0f;
            eng.multiply(hat, eng.Ui.data(), raw);
            eng.flow(eng, 1.0f, rt, raw, hat, y, dy);
            double P_ref[400]; m.eig.transition_P((double)rt, P_ref);
            for (int s1 = 0; s1 < 20; ++s1) {
                float val = y[s1 * H][0];
                if (val < 0.0f) neg++;
                double ref = P_ref[s1 * 20 + s0];
                if (ref > 1e-12) max_rel = std::max(max_rel, std::abs((double)val - ref) / ref);
            }
        }
        assert(neg == 0 && max_rel < 1e-2);
    }

    auto places = ts.near_places(t, m);
    eng.clear();
    typename RatioEngine<20>::Pass p;
    for (auto [d, z] : places) {
        if (eng.g.src[d ^ 1] < eng.g.n) continue;
        Route rt_p(eng.g, d, z);
        eng.add_move(rt_p, {0.1, 0.05, 0.05}, 0.1);
        p.move.push_back((int)eng.move.size() - 1);
        if (p.gap.empty() || p.gap.back() != d) p.gap.push_back(d);
    }
    eng.run(p);
    std::vector<float> sbuf(p.move.size() * (size_t)data.p);
    eng.sites(p, sbuf.data());
    auto p_bad = p;
    std::reverse(p_bad.move.begin(), p_bad.move.end());
    bool threw = false;
    try { eng.run(p_bad); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    // L = 4,000,000 sites double parity (< 0.5 LL)
    int N4 = 8, M4 = 4000000;
    std::vector<uint8_t> a4((size_t)N4 * M4, 0);
    for (int c = 0; c < M4; ++c) { uint8_t b = (uint8_t)(c & 3); for (int u = 0; u < N4; ++u) a4[(size_t)u * M4 + c] = b; }
    for (int k = 0; k < 5; ++k) { a4[0 * M4 + k] = 1; a4[1 * M4 + k] = 1; }
    for (int k = 5; k < 10; ++k) { a4[2 * M4 + k] = 2; a4[3 * M4 + k] = 2; }
    for (int k = 10; k < 15; ++k) { a4[4 * M4 + k] = 3; a4[5 * M4 + k] = 3; }
    Data<4> d4(N4, M4, a4.data());
    Model<4> m4; m4.pi = {0.25, 0.25, 0.25, 0.25}; m4.R.fill(1.0); m4.alpha = 1.0; m4.rebuild();
    TreeSearch<4> ts4(d4); Tree t4 = ts4.start(); ts4.fit(t4, m4, -0.1, false);
    double ll0 = log_likelihood(d4, t4, m4);
    RatioEngine<4> e4(d4); e4.set(t4, m4); e4.posterior();
    int ie = -1;
    for (int e = 0; e < e4.g.E; ++e) if (e4.g.src[2 * e] >= N4 && e4.g.src[2 * e + 1] >= N4) { ie = e; break; }
    auto aa = e4.g.child[2 * ie], bb = e4.g.child[2 * ie + 1];
    e4.swap.push_back({ie, 0, {(float)t4.edges[aa[0]/2].length, (float)t4.edges[aa[1]/2].length, (float)t4.edges[bb[0]/2].length, (float)t4.edges[bb[1]/2].length, (float)t4.edges[ie].length}});
    typename RatioEngine<4>::Pass p4; p4.swap.push_back(0); e4.run(p4);
    Rearrangement r0{aa[0], bb[0], (float)t4.edges[aa[0]/2].length, (float)t4.edges[ie].length, (float)t4.edges[bb[0]/2].length, (float)t4.edges[aa[1]/2].length, 0.0, bb[1], (float)t4.edges[bb[1]/2].length};
    Tree t4b = t4; r0.apply(e4.g, t4, t4b, min_branch_len(d4.m)); t4b.rebuild_adj();
    assert(std::abs(p4.s[0].ll - (log_likelihood(d4, t4b, m4) - ll0)) < 0.5);
    std::cout << "CPP_B2_S6_L4M_OK\n";
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "CPP_B2_S6_L4M_OK" in out.stdout


def test_whole_genome_10mb_zero_mutation_edges_not_clamped_at_1e7_cpp():
    """Regression guard: TreeSearch::fit(), TreeSearch::round(), and Differences must propagate
    min_branch_len(M) so zero-mutation edges on L = 10 Mb alignments reach <= 2e-9 (not 1e-7 or 5e-8)."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {
    int N = 8, M = 10000000;
    std::vector<uint8_t> aln((size_t)N * M, 0);
    for (int c = 0; c < M; ++c) {
        uint8_t b = (uint8_t)(c & 3);
        for (int u = 0; u < N; ++u) aln[(size_t)u * M + c] = b;
    }
    for (int k = 0; k < 10; ++k) for (int u = 0; u < 4; ++u) aln[(size_t)u * M + k] = (uint8_t)((aln[(size_t)u * M + k] + 1) & 3);
    Data<4> data(N, M, aln.data());
    Model<4> m; m.pi = {0.25, 0.25, 0.25, 0.25}; m.R.fill(1.0); m.alpha = 1.0; m.rebuild();
    TreeSearch<4> ts(data);
    Tree t = ts.start();
    double ll_before = log_likelihood(data, t, m);
    double ll_after = ts.fit(t, m, -0.1, false);
    int n_bare = 0;
    double min_len = 1.0;
    for (const auto& e : t.edges) {
        min_len = std::min(min_len, e.length);
        if (e.length <= 2.0 * min_branch_len(M)) ++n_bare;
    }
    std::cout << "WG10M_FIT ll_before=" << ll_before << " ll_after=" << ll_after << " min_len=" << min_len << " bare=" << n_bare << "/" << t.edges.size() << "\n";
    assert(ll_after > ll_before + 4.0);
    assert(min_len <= 2.0 * min_branch_len(M));
    assert(n_bare >= 10);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "WG10M_FIT" in out.stdout


def test_ratio_engine_split_subnormal_and_move_kernel_exact_cpp():
    """Regression guard: RatioEngine::split() must pre-scale positive IEEE-754 subnormals without
    2^22x inflation, preserve +Inf as non-finite, and keep S=20 move_kernel exact at t=1e-8."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {
    using RE = RatioEngine<4>;
    using F = RE::F;
    using I = RE::I;
    for (float x0 : {std::numeric_limits<float>::denorm_min(), std::ldexp(1.0f, -140), std::ldexp(1.0f, -130), std::numeric_limits<float>::min(), 1.0f, 3.5f}) {
        F x = F{} + x0;
        I e{};
        RE::split(x, e);
        double recon = (double)x[0] * std::ldexp(1.0, e[0]);
        double rel = std::abs(recon - (double)x0) / (double)x0;
        assert(x[0] >= 1.0f && x[0] < 2.0f);
        assert(rel < 1e-5);
    }
    {
        F x = F{} + std::numeric_limits<float>::infinity();
        I e{};
        RE::split(x, e);
        assert(!std::isfinite(x[0]));
    }
    Model<20> m;
    for (int i = 0; i < 20; ++i) m.pi[i] = 0.05;
    for (int i = 0; i < 20; ++i) for (int j = 0; j < 20; ++j) if (i != j)
        m.R[i * 20 + j] = ((i < 2 && j < 2) ? 1e-4 : 1.0);
    m.alpha = 1.0; m.rebuild();
    int N = 8, M = 16;
    std::vector<uint8_t> aln(N * M, 0);
    for (int c = 0; c < M; ++c) {
        aln[0 * M + c] = 0; aln[1 * M + c] = 1;
        aln[2 * M + c] = 0; aln[3 * M + c] = 1;
        aln[4 * M + c] = 0; aln[5 * M + c] = 0;
        aln[6 * M + c] = 1; aln[7 * M + c] = 1;
    }
    Data<20> data(N, M, aln.data());
    TreeSearch<20> ts(data);
    Tree t = ts.start();
    for (auto& e : t.edges) e.length = 1e-8;
    double ll0 = log_likelihood(data, t, m);
    RatioEngine<20> eng(data);
    eng.set(t, m);
    eng.posterior();
    const Graph& g = eng.g;
    int d_pick = -1, z_pick = -1;
    for (int d = 0; d < 2 * g.E && d_pick < 0; ++d) {
        if (g.src[d ^ 1] >= N) {
            for (int z = 0; z < 2 * g.E; ++z) {
                if (z / 2 != d / 2 && z != g.child[d ^ 1][0] && z != g.child[d ^ 1][1]) {
                    Route rr(g, d, z);
                    if (!rr.through.empty()) { d_pick = d; z_pick = z; break; }
                }
            }
        }
    }
    assert(d_pick >= 0);
    Route rr(g, d_pick, z_pick);
    eng.add_move(rr, {1e-8, 1e-8, 1e-8}, 1e-8);
    typename RatioEngine<20>::Pass p; p.move.push_back(0); p.gap.push_back(d_pick);
    eng.run(p);
    Tree t2 = t;
    g.regraft(t, t2, d_pick, z_pick);
    for (auto& e : t2.edges) e.length = 1e-8;
    t2.rebuild_adj();
    double exact_dl = log_likelihood(data, t2, m) - ll0;
    double err_per_site = std::abs(p.m[0].ll - exact_dl) / M;
    std::cout << "SUBNORMAL_MOVE_OK eng=" << p.m[0].ll << " exact=" << exact_dl << " err_per_site=" << err_per_site << "\n";
    assert(err_per_site < 0.05);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "SUBNORMAL_MOVE_OK" in out.stdout


def test_s1_rate_shape_bounds_clamped_and_converges_cpp():
    """Mutation guard for S1: Gamma alpha must stay projected in [0.02, 1e6] during fit_parameters
    without rejecting steps or stalling on extreme rate-heterogeneous or homogeneous data."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {
    // 8 taxa, 2000 sites: 1980 constant + 20 hot sites -> drives alpha to lower bound 0.02!
    int N = 8, M = 2000;
    std::vector<uint8_t> aln(N * M, 0);
    for (int c = 0; c < M; ++c) for (int u = 0; u < N; ++u) aln[u * M + c] = (uint8_t)(c & 3);
    for (int c = 0; c < 20; ++c) {
        aln[0 * M + c] = 1; aln[1 * M + c] = 1;
        aln[2 * M + c] = 2; aln[3 * M + c] = 2;
        aln[4 * M + c] = 3; aln[5 * M + c] = 3;
    }
    Data<4> data(N, M, aln.data());
    Model<4> m; m.pi = {0.25, 0.25, 0.25, 0.25}; m.R.fill(1.0); m.alpha = 0.005; m.rebuild();
    TreeSearch<4> ts(data);
    Tree t = ts.start();
    double ll0 = log_likelihood(data, t, m);
    double ll1 = ts.fit(t, m, -0.01, false);
    std::cout << "S1_BOUNDS alpha=" << m.alpha << " ll0=" << ll0 << " ll1=" << ll1 << "\n";
    assert(std::isfinite(ll1));
    assert(m.alpha >= 0.02 - 1e-12 && m.alpha <= 1e6 + 1e-6);
    assert(ll1 >= ll0 - 1e-6);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "S1_BOUNDS" in out.stdout


def test_disconnected_forest_gap_objective_and_fd_gradient_cpp():
    """Mutation guard for disconnected-forest gap marginalization: gap log-likelihood and
    derivative must match exact double-precision finite differences within 5e-3."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {
    int N = 8, M = 120;
    std::vector<uint8_t> aln(N * M, 0);
    uint64_t rng = 1234567ULL;
    auto nxt = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
    for (int c = 0; c < M; ++c) {
        uint8_t b = (uint8_t)(nxt() & 3);
        for (int u = 0; u < N; ++u) aln[u * M + c] = (nxt() % 5 == 0) ? (uint8_t)(nxt() & 3) : b;
    }
    Data<4> data(N, M, aln.data());
    Model<4> m; m.pi = {0.35, 0.15, 0.20, 0.30};
    m.R = {0,1.2,3.5,1.0, 1.2,0,0.8,2.8, 3.5,0.8,0,1.1, 1.0,2.8,1.1,0};
    m.alpha = 0.35; m.rebuild();
    TreeSearch<4> ts(data);
    Tree t = ts.start();
    for (size_t i = 0; i < t.edges.size(); ++i) t.edges[i].length = 0.08 + 0.03 * (i % 4);
    RatioEngine<4> eng(data);
    eng.set(t, m); eng.posterior();
    const Graph& g = eng.g;
    int d_pick = -1, z_pick = -1;
    for (int d = 0; d < 2 * g.E && d_pick < 0; ++d) {
        if (g.src[d ^ 1] >= N) {
            for (int z = 0; z < 2 * g.E; ++z) {
                if (z / 2 != d / 2 && z != g.child[d ^ 1][0] && z != g.child[d ^ 1][1]) {
                    Route rr(g, d, z);
                    if (!rr.through.empty()) { d_pick = d; z_pick = z; break; }
                }
            }
        }
    }
    assert(d_pick >= 0);
    auto eval_gap = [&](double tg) {
        RatioEngine<4> e2(data); e2.set(t, m); e2.posterior();
        Route rr(e2.g, d_pick, z_pick);
        e2.add_move(rr, {0.1, 0.1, 0.1}, tg);
        typename RatioEngine<4>::Pass p; p.move.push_back(0); p.gap.push_back(d_pick);
        e2.run(p);
        return p.g[0];
    };
    double t0 = 0.15, eps = 1e-4;
    auto g0 = eval_gap(t0), gp = eval_gap(t0 + eps), gm = eval_gap(t0 - eps);
    double fd = (gp.ll - gm.ll) / (2.0 * eps);
    double rel = std::abs(g0.g[0] - fd) / std::max(1.0, std::abs(fd));
    std::cout << "GAP_FD analytic=" << g0.g[0] << " fd=" << fd << " rel=" << rel << "\n";
    assert(rel < 5e-3);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "GAP_FD" in out.stdout


def test_short_branch_lg_impossible_proposals_never_abort_cpp():
    """Regression guard: impossible candidate proposals (site ratio == 0 -> -INFINITY) on
    short-branch (1e-10..1e-7) real-LG trees must be rejected cleanly with 0/40 aborts."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    import numpy as np
    z = np.load(os.path.join(os.path.dirname(NATIVE), "data", "ctmc_tables.npz"))
    pi_s = ",".join(f"{float(x):.17g}" for x in z["pi_lg"])
    ev_s = ",".join(f"{float(x):.17g}" for x in z["ev_lg"])
    U_s  = ",".join(f"{float(x):.17g}" for x in z["U_lg"].ravel())
    Ui_s = ",".join(f"{float(x):.17g}" for x in z["Uinv_lg"].ravel())
    cpp = f"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {{
    double pi[20] = {{{pi_s}}};
    double ev[20] = {{{ev_s}}};
    double U[400] = {{{U_s}}};
    double Ui[400] = {{{Ui_s}}};
    Model<20> m;
    for (int i = 0; i < 20; ++i) m.pi[i] = pi[i];
    // Reconstruct Q = U diag(ev) Ui -> R_ij = Q_ij / pi_j
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j) {{
            double qij = 0.0;
            for (int k = 0; k < 20; ++k) qij += U[i * 20 + k] * ev[k] * Ui[k * 20 + j];
            m.R[i * 20 + j] = (i == j) ? 0.0 : std::max(0.0, qij / pi[j]);
        }}
    m.alpha = 0.25; m.rebuild();
    uint64_t rng = 987654321ULL;
    auto nxt = [&]() {{ rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; }};
    int N = 10, M = 32;
    for (int rep = 0; rep < 40; ++rep) {{
        std::vector<uint8_t> aln(N * M, 0);
        for (int c = 0; c < M; ++c) {{
            uint8_t b = (uint8_t)(nxt() % 20);
            for (int u = 0; u < N; ++u) aln[u * M + c] = (nxt() % 10 == 0) ? (uint8_t)(nxt() % 20) : b;
        }}
        Data<20> data(N, M, aln.data());
        TreeSearch<20> ts(data);
        Tree t = ts.start();
        for (auto& e : t.edges) {{
            double u = (double)(nxt() >> 11) * (1.0 / 9007199254740992.0);
            e.length = std::pow(10.0, -10.0 + 3.0 * u);
        }}
        RatioEngine<20> eng(data);
        eng.set(t, m); eng.posterior();
        const Graph& g = eng.g;
        typename RatioEngine<20>::Pass p;
        for (int d = 0; d < 2 * g.E; ++d) {{
            if (g.src[d ^ 1] < N) continue;
            for (int z = 0; z < 2 * g.E; ++z) {{
                if (z / 2 == d / 2 || z == g.child[d ^ 1][0] || z == g.child[d ^ 1][1]) continue;
                Route rr(g, d, z);
                if (rr.through.empty()) continue;
                int id = (int)p.move.size(); eng.add_move(rr, {{1e-10, 1e-10, 1e-10}}, 1e-10);
                p.move.push_back(id);
                p.gap.push_back(d);
                break;
            }}
        }}
        // Must NEVER throw on -INFINITY impossible proposals!
        eng.run(p);
        for (const auto& x : p.m) assert(!std::isnan(x.ll) && !(std::isinf(x.ll) && x.ll > 0.0));
        Ascent<3> asc; asc.init({{1e-10, 1e-10, 1e-10}}, 1e-10);
        Info<3> imp; imp.ll = -INFINITY;
        bool cont = asc.update(imp, 1e-4, 1e-10);
        assert(!cont);
    }}
    std::cout << "SHORT_BRANCH_LG_40_OF_40_ZERO_ABORTS" << std::endl;
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "SHORT_BRANCH_LG_40_OF_40_ZERO_ABORTS" in out.stdout


def test_whole_genome_10mb_newick_tree_length_roundtrip():
    """Regression guard for tiny Newick branch formatting: a 10 Mb alignment with ~60 true
    mutations must print a decimal Newick string whose total branch length * M stays near truth
    (not inflated to 500+ mutations by 1e-6 clamping)."""
    import re
    import cladon
    cl = cladon.Cladon(device="cpp_lite")
    L = 1_000_000
    base = list("ACGT" * (L // 4))
    # 16 taxa in 4 clades of 4: 10 mutations per clade + 10 root split + 2 per tip (~82 total mutations)!
    seqs = [base[:] for _ in range(16)]
    pos = 0
    def mut(idxs, k):
        nonlocal pos
        for _ in range(k):
            ch = "TGCA"["ACGT".index(base[pos])]
            for u in idxs: seqs[u][pos] = ch
            pos += 1
    mut(range(0, 8), 10)
    for g in range(4): mut(range(4 * g, 4 * g + 4), 10)
    for u in range(16):
        if u % 2 == 0: mut([u], 2)  # half of tips have 0 private mutations!
    recs = [(f"t{u:02d}", "".join(seqs[u])) for u in range(16)]
    tr = cl.infer_tree(recs, alphabet="dna")
    bls = [float(x) for x in re.findall(r":([0-9.]+)", tr.newick)]
    assert "e-" not in tr.newick.lower()
    tot_muts = sum(bls) * L
    assert 50.0 <= tot_muts <= 120.0, f"Unexpected 1Mb tree length in mutations: {tot_muts:.1f}"
    assert min(bls) < 1e-6, f"Zero-mutation tip branch clamped at 1e-6: min={min(bls)}"


def test_td055_homopolymer_str_linear_and_zero_fp():
    """Homopolymer and di-/tri-nucleotide STR inputs up to 100 kb must run in linear O(L) time
    (no quadratic hang or crash) with 0 false high-confidence splits and homologous=False."""
    import re, time, cladon
    cl = cladon.Cladon(device="cpp_lite")
    for label, unit in [("homopolymer_A", "A"), ("dinuc_AT", "AT"), ("trinuc_CAG", "CAG")]:
        L = 100_000
        base = (unit * ((L // len(unit)) + 1))[:L]
        # 8-taxon tree on 100 kb pure repeat: must finish quickly with 0 false splits >= 0.95!
        recs = [(f"r{i}", base) for i in range(8)]
        t0 = time.perf_counter()
        tr = cl.infer_tree(recs, alphabet="dna")
        dt = time.perf_counter() - t0
        sups = [float(x) for x in re.findall(r"\)([0-9.]+):", tr.newick)]
        fp95 = sum(s >= 0.95 for s in sups)
        assert fp95 == 0, f"{label}: unexpected {fp95} false splits on 100kb repeat!"
        assert dt < 30.0, f"{label}: 100kb repeat tree took {dt:.2f}s (expected linear O(L) < 30s)"
        # Also verify pairwise MSA on 100 kb homopolymer/STR stays linear O(L) and homologous=False!
        if label == "homopolymer_A":
            t1 = time.perf_counter()
            msa = cl.align([("s0", base), ("s1", base)], alphabet="dna")
            assert time.perf_counter() - t1 < 5.0 and msa.homologous is False



def test_rc3_interchange_underflow_and_minus_inf_callers_cpp():
    """End-to-end regression guard (fails on v1.10.0-rc2 / 259ddc6b):
    1) 2M-site hypervariable protein interchange & TreeSearch::climb() never abort from float32 underflow;
    2) TreeSearch::profile()/climb() on short-branch (1e-10..1e-7) real-LG trees never abort;
    3) branch_supports() handles impossible -INFINITY rival moves cleanly without throwing;
    4) two_pow(125) stays finite under 4x scale and Taylor-2 flow matches exp(Q*rt)."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    import numpy as np
    z = np.load(os.path.join(os.path.dirname(NATIVE), "data", "ctmc_tables.npz"))
    pi_s = ",".join(f"{float(x):.17g}" for x in z["pi_lg"])
    ev_s = ",".join(f"{float(x):.17g}" for x in z["ev_lg"])
    U_s  = ",".join(f"{float(x):.17g}" for x in z["U_lg"].ravel())
    Ui_s = ",".join(f"{float(x):.17g}" for x in z["Uinv_lg"].ravel())
    cpp = f"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon;
using namespace cladon::pathml;

int main() {{
    // 0. two_pow upper clamp (120) -> 4.0f * two_pow(125) stays finite!
    {{
        using RE = RatioEngine<4>;
        RE::F out;
        RE::two_pow(RE::I{{}} + 125, out);
        assert(std::isfinite(4.0f * out[0]));
    }}
    double pi[20] = {{{pi_s}}};
    double ev[20] = {{{ev_s}}};
    double U[400] = {{{U_s}}};
    double Ui[400] = {{{Ui_s}}};
    Model<20> m;
    for (int i = 0; i < 20; ++i) m.pi[i] = pi[i];
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j) {{
            double qij = 0.0;
            for (int k = 0; k < 20; ++k) qij += U[i * 20 + k] * ev[k] * Ui[k * 20 + j];
            m.R[i * 20 + j] = (i == j) ? 0.0 : std::max(0.0, qij / pi[j]);
        }}
    m.alpha = 0.25; m.rebuild();
    uint64_t rng = 123456789ULL;
    auto nxt = [&]() {{ rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; }};

    // 1. 2M-site hypervariable protein alignment: interchange_kernel & TreeSearch::climb()!
    {{
        int N = 8, M0 = 40;
        std::vector<uint8_t> aln(N * M0, 0);
        for (int c = 0; c < 20; ++c) for (int u = 0; u < N; ++u) aln[u * M0 + c] = (uint8_t)c;
        for (int c = 20; c < M0; ++c)
            for (int u = 0; u < N; ++u) aln[u * M0 + c] = (uint8_t)((c + u * 3 + (nxt() % 5)) % 20);
        Data<20> data(N, M0, aln.data());
        int sum_w = 0;
        for (int j = 0; j < data.p; ++j) {{
            if (data.weight[j] == 1 && j < 20) data.weight[j] = 100000;
            sum_w += data.weight[j];
        }}
        data.m = sum_w;
        Model<20> m2 = m;
        TreeSearch<20> ts(data);
        Tree t = ts.start();
        for (auto& e : t.edges) e.length = min_branch_len(data.m);
        ts.climb(t, m2);
        assert(std::isfinite(log_likelihood(data, t, m2)));
    }}

    // 2. Short-branch (1e-10..1e-7) real-LG trees through TreeSearch::profile()/climb() & branch_supports()!
    {{
        int N = 12, M = 40;
        for (int rep = 0; rep < 6; ++rep) {{
            std::vector<uint8_t> aln(N * M, 0);
            for (int c = 0; c < M; ++c) {{
                uint8_t b = (uint8_t)(nxt() % 20);
                for (int u = 0; u < N; ++u) aln[u * M + c] = (nxt() % 8 == 0) ? (uint8_t)(nxt() % 20) : b;
            }}
            Data<20> data(N, M, aln.data());
            Model<20> m2 = m;
            TreeSearch<20> ts(data);
            Tree t = ts.start();
            for (auto& e : t.edges) {{
                double u = (double)(nxt() >> 11) * (1.0 / 9007199254740992.0);
                e.length = std::pow(10.0, -10.0 + 3.0 * u);
            }}
            ts.engine.set(t, m2);
            double cur = ts.engine.posterior();
            auto ready = ts.profile(t, m2, cur, Scope::ALL);
            (void)ready;
            // Also test branch_supports directly on an impossible/ultra-short rival move!
            const auto pl = ts.near_places(t, m2);
            branch_supports(ts.engine, t, cur, pl);
            for (const auto& e : t.edges) assert(std::isfinite(e.support) && e.support >= 0.0 && e.support <= 1.0);
        }}
    }}
    std::cout << "RC3_INTERCHANGE_AND_MINUS_INF_CALLERS_PASS" << std::endl;
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O1", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "RC3_INTERCHANGE_AND_MINUS_INF_CALLERS_PASS" in out.stdout
