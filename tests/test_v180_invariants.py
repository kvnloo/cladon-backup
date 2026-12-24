"""Regression tests for CLADON v1.8.0 invariants."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

import cladon
from cladon import evo


def test_deterministic_jacobi_eigh_matches_numpy_and_cross_cpu():
    """Cyclic Jacobi _det_eigh matches np.linalg.eigh to <1e-12 and is bit-exact across OPENBLAS_CORETYPE."""
    rng = np.random.default_rng(1801)
    for n in (4, 20):
        M = rng.normal(size=(n, n))
        A = 0.5 * (M + M.T)
        ev_j, V_j = evo._det_eigh(A)
        ev_n, _ = np.linalg.eigh(A)
        assert np.max(np.abs(ev_j - ev_n)) < 1e-12
        assert np.max(np.abs(V_j.T @ V_j - np.eye(n))) < 1e-12
        assert np.max(np.abs(A @ V_j - V_j * ev_j[None, :])) < 1e-12

    rg = np.random.default_rng(1802)
    aln = rg.integers(0, 4, size=(48, 200), dtype=np.uint8)
    sub = (
        "import sys, hashlib, numpy as np; from cladon import evo; "
        "aln = np.load(sys.argv[1]); "
        "m = evo.build_reversible_dna_gtr(aln_u8=aln); "
        "h = hashlib.sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in m)).hexdigest(); "
        "print(h)"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "aln.npy")
        np.save(fp, aln)
        hashes = set()
        for ct in ("SkylakeX", "Haswell"):
            env = {**os.environ, "OPENBLAS_CORETYPE": ct}
            p = subprocess.run([sys.executable, "-c", sub, fp], env=env, capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                hashes.add(p.stdout.strip().splitlines()[-1])
        assert len(hashes) == 1, f"Cross-CPU OpenBLAS drift detected: {hashes}"


def test_plan7_insert_bucket_aligns_subfamily_domain_and_row_invariant():
    """Plan-7 aligns variable-offset conserved subfamily insertions unconditionally (N > 256) and stays row-invariant."""
    rng = np.random.default_rng(18000)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    core = rng.choice(aa, 100)
    ext = rng.choice(aa, 60)

    def mut(seq, rate):
        return "".join(rng.choice(aa) if rng.random() < rate else c for c in seq)

    recs = [(f"c{i:03d}", mut(core, 0.25)) for i in range(270)]
    # Subfamily of 30 sequences carrying a conserved 60-aa domain preceded by variable-length 0..18 aa spacers
    # (so naive left-packing misaligns the 60-aa domain across all 30 sequences!)
    for i in range(30):
        spacer_l = (i * 7) % 19
        spacer = "".join(rng.choice(aa, spacer_l)) if spacer_l > 0 else ""
        recs.append((f"e{i:02d}", mut(core[:55], 0.20) + spacer + mut(ext, 0.12) + mut(core[55:], 0.20)))

    cl = cladon.Cladon(device="cpu")
    res_a = cl.align(recs, alphabet="protein")
    perm = np.random.default_rng(18099).permutation(len(recs))
    res_b = cl.align([recs[i] for i in perm], alphabet="protein")

    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.fa"), os.path.join(td, "b.fa")
        res_a.to_fasta(pa)
        res_b.to_fasta(pb)

        def read_fa(p):
            out = {}
            nm, buf = None, []
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if nm is not None:
                        out[nm] = "".join(buf)
                    nm, buf = line[1:].split()[0], []
                else:
                    buf.append(line)
            if nm is not None:
                out[nm] = "".join(buf)
            return out

        da, db = read_fa(pa), read_fa(pb)
        assert set(da.keys()) == set(db.keys())
        for k in da:
            assert da[k] == db[k], f"Row-shuffle mismatch on {k}"
        # Count conserved consensus columns (>= 20/30 identical residue) among the 30 e-seqs:
        # 100 core cols + 60 aligned ext cols -> expect >= 140 conserved cols (vs <= 105 if ext left-packed!)
        L = len(da["e00"])
        n_cons = 0
        for c in range(L):
            chars = [da[f"e{i:02d}"][c] for i in range(30) if da[f"e{i:02d}"][c] != "-"]
            if len(chars) >= 20:
                _, cnts = np.unique(chars, return_counts=True)
                if int(cnts.max()) >= 20:
                    n_cons += 1
        assert n_cons >= 140, f"Variable-offset 60-aa subfamily insert left misaligned: n_cons={n_cons} < 140"


def test_plan7_dna_insert_bucket_revcomp_invariant():
    """DNA alignments entering Plan-7 (N > 256) with variable-offset subfamily inserts stay exact under reverse complement."""
    rng = np.random.default_rng(18100)
    nt = np.array(list("ACGT"))
    core = rng.choice(nt, 120)
    ext = rng.choice(nt, 50)
    rc_tr = str.maketrans("ACGTacgt", "TGCAtgca")

    def mut(seq, rate):
        return "".join(rng.choice(nt) if rng.random() < rate else c for c in seq)

    recs = [(f"c{i:03d}", mut(core, 0.12)) for i in range(260)]
    for i in range(20):
        sp_l = (i * 5) % 13
        sp = "".join(rng.choice(nt, sp_l)) if sp_l > 0 else ""
        recs.append((f"e{i:02d}", mut(core[:60], 0.10) + sp + mut(ext, 0.08) + mut(core[60:], 0.10)))
    recs_rc = [(nm, s.translate(rc_tr)[::-1]) for nm, s in recs]

    cl = cladon.Cladon(device="cpu")
    ra = cl.align(recs, alphabet="dna")
    rb = cl.align(recs_rc, alphabet="dna")

    def read_fa(p):
        out, nm, buf = {}, None, []
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if nm is not None:
                    out[nm] = "".join(buf)
                nm, buf = line[1:].split()[0], []
            else:
                buf.append(line)
        if nm is not None:
            out[nm] = "".join(buf)
        return out

    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.fa"), os.path.join(td, "b.fa")
        ra.to_fasta(pa)
        rb.to_fasta(pb)
        da, db = read_fa(pa), read_fa(pb)
        assert set(da.keys()) == set(db.keys())
        # Every column-pair alignment must be identical up to exact reverse-complement orientation
        for k in da:
            assert da[k] == db[k] or da[k] == db[k].translate(rc_tr)[::-1], f"Plan-7 DNA RC mismatch on {k}"


def test_likelihood_gradients_match_finite_differences_and_do_not_depend_on_threads():
    """The single-precision statistics behind the fit of branch lengths, rate shape and nucleotide exchangeabilities give the slopes of the
    double-precision log likelihood, on trees with gaps, and the same bits on one thread and on four."""
    import cladon as _cl

    native_dir = os.path.join(os.path.dirname(_cl.__file__), "_native")
    cpp = r"""
#include <cstdio>
#include <random>
#include <vector>
#include "cladon_ratio_engine.hpp"
using namespace cladon::pathml;
template<int S> void check(int N, int M) {
    std::mt19937_64 rng(18300 + S);
    Tree t; t.N = N;
    for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.1, 0.0});
    for (int i = 3; i < N; ++i) {
        const int e = (int)(rng() % t.edges.size()), v = t.edges[e].v;
        t.edges[e] = {t.edges[e].u, N + i - 2, 0.06, 0.0};
        t.edges.push_back({v, N + i - 2, 0.02 + 0.01 * (rng() % 9), 0.0});
        t.edges.push_back({i, N + i - 2, 0.03 + 0.01 * (rng() % 30), 0.0});
    }
    t.adj_node.assign((2 * N - 2) * 3, -1); t.adj_edge.assign((2 * N - 2) * 3, -1); t.rebuild_adj();
    std::vector<uint8_t> aln((size_t)N * M);
    for (int c = 0; c < M; ++c) {
        const uint8_t common = rng() % S;
        for (int i = 0; i < N; ++i) aln[(size_t)i * M + c] = rng() % 8 == 0 ? S : (rng() % 3 ? common : (uint8_t)(rng() % S));
    }
    Model<S> m;
    double sum = 0.0;
    for (int i = 0; i < S; ++i) sum += m.pi[i] = 1.0 + 0.2 * (i % 4);
    for (double& x : m.pi) x /= sum;
    for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) m.R[i * S + j] = i == j ? 0.0 : 1.0 + 0.3 * ((i + j) % 5);
    m.alpha = 0.7; m.rebuild();
    const Data<S> data(N, M, aln.data());
    RatioEngine<S> engine(data);
    Stats<S> z;
    const double ll = engine.eval(t, m, z, S == 4), exact = log_likelihood(data, t, m);
    const Coordinates<S> c(z, t, m, S == 4, 1e-7);
    const auto x = c.encode(t, m), g = c.gradient(z, t, m);
    double worst = 0.0, size = 0.0;
    for (size_t k = 0; k < x.size(); ++k) {
        double side[2];
        for (int s = 0; s < 2; ++s) {
            auto y = x; y[k] += s ? 1e-4 : -1e-4;
            Tree u = t; Model<S> w = m;
            if (!c.decode(y, u, w)) return;
            side[s] = log_likelihood(data, u, w);
        }
        const double slope = (side[1] - side[0]) / 2e-4;
        worst = std::max(worst, std::abs(slope - g[k]));
        size = std::max(size, std::abs(slope));
    }
    std::printf("%d %zu %.3e %.3e %.3e | %.17g", S, x.size(), std::abs(ll - exact), worst, size, ll);
    for (double v : g) std::printf(" %.17g", v);
    std::printf("\n");
}
int main() { check<4>(30, 900); check<20>(24, 300); }
"""
    with tempfile.TemporaryDirectory() as td:
        src_p, bin_p = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src_p, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{native_dir}", src_p, "-o", bin_p], check=True)
        one, four = (subprocess.run([bin_p], env={**os.environ, "OMP_NUM_THREADS": k}, capture_output=True, text=True, check=True).stdout for k in ("1", "4"))
    assert one == four
    lines = one.strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        states, parameters, off, worst, size = line.split(" | ")[0].split()
        assert int(parameters) == (2 * 30 - 3 + 7 if states == "4" else 2 * 24 - 3 + 1)
        assert float(off) < 0.01 and float(worst) < 1e-3 * float(size) + 1e-2, line[:80]
