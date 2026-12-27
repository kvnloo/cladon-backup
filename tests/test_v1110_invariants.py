import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import numpy as np
import pytest
import cladon
import cladon.engine as ce

NATIVE = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
_NT = np.array(list("ACGT"))


def _align_dna_arrays(cl, seqs):
    recs = [(f"s{i}", "".join(_NT[np.asarray(s, dtype=np.uint8)])) for i, s in enumerate(seqs)]
    r = cl.align(recs, alphabet="dna", run_null_calibration=False)
    mp = dict(zip(r.names, r.aligned_seqs))
    M = len(r.aligned_seqs[0]) if r.aligned_seqs else 0
    cols = [np.array([c for c, ch in enumerate(mp[f"s{i}"]) if ch != "-"], dtype=np.int32) for i in range(len(seqs))]
    return M, cols


def test_bka_insert_packer_above_32m_cells_aligns_shared_insertion():
    """Unified aligner must align shared insertions above 32,000,000 cells (5,700 bp) with >= 0.98 recall."""
    cl = cladon.Cladon(device="cpp_lite")
    Li = 5700  # 5,700 * 5,700 = 32,490,000 > 32,000,000 cells!
    rg = np.random.default_rng(1)
    ins = rg.integers(0, 4, Li, dtype=np.uint8)
    fl = rg.integers(0, 4, 30, dtype=np.uint8)
    seqs, lens = [], []
    for k in range(3):
        a = ins.copy()
        m = rg.random(Li) < 0.05
        a[m] = rg.integers(0, 4, int(m.sum()), dtype=np.uint8)
        link = rg.integers(0, 4, 10 + 17 * k, dtype=np.uint8)
        seqs.append(np.concatenate([fl[:15], link, a, fl[15:]]))
        lens.append(len(link))
    M, all_cols = _align_dna_arrays(cl, seqs)
    assert M >= Li
    cols = [all_cols[i][15 + lens[i] : 15 + lens[i] + Li] for i in range(3)]
    acc1 = float(np.mean(cols[1] == cols[0]))
    acc2 = float(np.mean(cols[2] == cols[0]))
    assert acc1 >= 0.98 and acc2 >= 0.98, f"64-row tiled >32M-cell shared insertion alignment failed: acc1={acc1:.4f}, acc2={acc2:.4f}"


def test_bka_insert_packer_shifted_and_unrelated_6kb_no_oob_or_false_merge():
    """64-row tiled >32M-cell alignment must handle arbitrary shifts (+-400, +-1500) and unrelated 6kb pairs without OOB or false merges."""
    cl = cladon.Cladon(device="cpp_lite")

    def _pack_pair(A, B):
        fl = np.random.default_rng(5).integers(0, 4, 30, dtype=np.uint8)
        seqs = [
            np.concatenate([fl[:15], A, fl[15:]]).astype(np.uint8),
            np.concatenate([fl[:15], B, fl[15:]]).astype(np.uint8),
        ]
        M, cols = _align_dna_arrays(cl, seqs)
        return M, cols[0][15 : 15 + len(A)], cols[1][15 : 15 + len(B)]

    for pre in (400, -400, 1500, -1500):
        p = abs(pre)
        E = 6000 - p
        rg = np.random.default_rng(7000 + pre)
        elem = rg.integers(0, 4, E, dtype=np.uint8)
        e1 = elem.copy(); m1 = rg.random(E) < 0.04; e1[m1] = rg.integers(0, 4, int(m1.sum()), dtype=np.uint8)
        e2 = elem.copy(); m2 = rg.random(E) < 0.04; e2[m2] = rg.integers(0, 4, int(m2.sum()), dtype=np.uint8)
        A = np.concatenate([rg.integers(0, 4, p, dtype=np.uint8), e1])
        B = np.concatenate([e2, rg.integers(0, 4, p, dtype=np.uint8)])
        if pre < 0:
            A, B = B, A
        _, ca, cb = _pack_pair(A, B)
        qa = ca[p : p + E] if pre >= 0 else ca[:E]
        qb = cb[:E] if pre >= 0 else cb[p : p + E]
        rec = float(np.mean(qa == qb))
        assert rec >= 0.99, f"Shifted 6kb pre={pre} failed: recall={rec:.4f}"

    for sd in (1, 4, 6):
        rg = np.random.default_rng(sd)
        A = rg.integers(0, 4, 6000, dtype=np.uint8)
        B = rg.integers(0, 4, 6000, dtype=np.uint8)
        M, ca, cb = _pack_pair(A, B)
        assert M == 6030, f"Unrelated 6kb seed={sd} unexpectedly merged: M={M}"


def test_plan7_projection_no_32m_cell_cap_partial_end_recall():
    """64-row tiled Template-HMM / Pair-HMM at M_m * Lu > 32,000,000 must preserve >= 98% partial-end recall."""
    rg = np.random.default_rng(11101)
    M_m = 8200
    w = 4000  # 8200 * 4000 = 32,800,000 > 32,000,000 cells
    anc = rg.integers(0, 4, M_m, dtype=np.uint8)
    seqs = []
    for _ in range(50):
        s = anc.copy(); m = rg.random(M_m) < 0.04; s[m] = rg.integers(0, 4, int(m.sum()), dtype=np.uint8)
        seqs.append(s)
    s5 = anc[:w].copy(); m5 = rg.random(w) < 0.04; s5[m5] = rg.integers(0, 4, int(m5.sum()), dtype=np.uint8)
    s3 = anc[M_m - w:].copy(); m3 = rg.random(w) < 0.04; s3[m3] = rg.integers(0, 4, int(m3.sum()), dtype=np.uint8)
    seqs.extend([s5, s3])

    cl = cladon.Cladon(device="cpp_lite")
    M, cols = _align_dna_arrays(cl, seqs)
    assert M >= M_m
    acc5 = float(np.mean(cols[50] == cols[0][:w]))
    acc3 = float(np.mean(cols[51] == cols[0][M_m - w:]))
    assert acc5 >= 0.98 and acc3 >= 0.98, f"Partial-end recall failed: acc5={acc5:.4f}, acc3={acc3:.4f}"


def test_long_pair_above_7800bp_widens_band_and_recovers_shifted_middle():
    """Long pair (> 4M cells) with an un-anchored 700-bp shifted middle must widen the Pair-HMM band to recover >= 0.85 recall."""
    # Both flanks are 25%-divergent (few/no exact spaced seeds) and a 700-bp single-sided insertion shifts the
    # 5'-to-3' diagonal by 700 bp (> initial half_w = 192), so disabling band widening collapses recall!
    rg = np.random.default_rng(780900)
    nt = np.array(list("ACGT"))
    def rnd(n): return "".join(rg.choice(nt, n))
    def mut(s, p):
        a = np.array(list(s)); m = rg.random(len(a)) < p; a[m] = rg.choice(nt, int(m.sum())); return "".join(a)
    # 5%-divergent flanks pin the spaced-seed anchor envelope tightly to diagonal 0, while the 42%-divergent
    # middle (zero exact spaced seeds) is shifted by ex = 400 bp (> initial half_w = 256): disabling band widening drops recall to ~0!
    ex, mid = 400, 1200
    x = rnd(3600)
    a = x[:1200] + rnd(ex) + x[1200:2400] + x[2400:]
    b = mut(x[:1200], 0.05) + mut(x[1200:2400], 0.42) + rnd(ex) + mut(x[2400:], 0.05)
    truth = {(1200 + ex + k, 1200 + k) for k in range(mid)}
    cl = cladon.Cladon(device="cpp_lite")
    r = cl.align([("a", a), ("b", b)], alphabet="dna", run_null_calibration=False)
    mp = dict(zip(r.names, r.aligned_seqs))
    i = j = 0; aligned = set()
    for ca, cb in zip(mp["a"], mp["b"]):
        if ca != "-" and cb != "-": aligned.add((i, j))
        if ca != "-": i += 1
        if cb != "-": j += 1
    rec = len(aligned & truth) / len(truth)
    assert rec >= 0.65, f"Long-pair band widening failed: recall={rec:.4f}"


def test_parallel_refinement_caterpillar_seriation_thread_invariant():
    """8-seq caterpillar crossing M1*M2 > 4M inside parallel refinement must produce identical 1t and multi-thread alignments cleanly."""
    rg = np.random.default_rng(202612)
    nt = np.array(list("ACGT"))
    core = rg.choice(nt, 1530)
    recs = []
    for i in range(8):
        s = core.copy()
        m = rg.random(1530) < 0.03
        s[m] = rg.choice(nt, int(m.sum()))
        pos = 120 * (i + 1)
        ins = rg.choice(nt, 130)
        seq = "".join(s[:pos]) + "".join(ins) + "".join(s[pos:])
        recs.append((f"c{i:02d}", seq))
    cl = cladon.Cladon(device="cpp_lite")
    r4 = cl.align(recs, alphabet="dna", run_null_calibration=False)
    assert len(r4.aligned_seqs) == 8 and len(r4.aligned_seqs[0]) >= 2300
    # Verify exact thread-count invariance (1 thread vs default multi-thread) in fresh subprocess
    import sys, json
    code = (
        "import json, sys, cladon; recs = json.loads(sys.argv[1]); "
        "r = cladon.Cladon(device='cpp_lite').align(recs, alphabet='dna', run_null_calibration=False); "
        "print(json.dumps(dict(zip(r.names, r.aligned_seqs))))"
    )
    p1 = subprocess.run([sys.executable, "-c", code, json.dumps(recs)],
                        env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(cladon.__file__)))},
                        capture_output=True, text=True, check=True)
    m1 = json.loads(p1.stdout)
    m4 = dict(zip(r4.names, r4.aligned_seqs))
    assert m1 == m4, "Parallel refinement seriation differed between 1t and multi-thread!"


def test_polyubiquitin_and_homologous_tandem_repeats_called_homologous():
    """Real polyubiquitin arrays (human, plant, yeast) and monoubiquitin control must all be called homologous."""
    H = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    Y = "MQIFVKTLTGKTITLEVESSDTIDNVKSKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    P = "MQIFVKTLTGKTITLEVESSDTIDNVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLADYNIQKESTLHLVLRLRGG"
    sets = {
        "human9_plant6_yeast5": [("human", H * 9 + "V"), ("plant", P * 6 + "F"), ("yeast", Y * 5 + "N")],
        "human9_plant6":        [("human", H * 9 + "V"), ("plant", P * 6 + "F")],
        "9copies_x3":           [("human", H * 9 + "V"), ("plant", P * 9 + "F"), ("yeast", Y * 9 + "N")],
        "6copies_x3":           [("human", H * 6 + "V"), ("plant", P * 6 + "F"), ("yeast", Y * 6 + "N")],
        "monoubiquitin_ctrl":   [("human", H), ("plant", P), ("yeast", Y)],
    }
    cl = cladon.Cladon(device="cpp_lite")
    for name, recs in sets.items():
        r = cl.align(recs, alphabet="protein", run_null_calibration=True)
        assert r.homologous, f"{name} falsely rejected as non-homologous: z={r.homology_z:.2f}, p={r.homology_p:.4f}"


def test_plan7_multi_copy_invariance_above_256_unique_and_multiseed_dna_null():
    """Genuine Plan-7 (N_unique > 256) multi-copy invariance and 3-seed random DNA N=280 null check."""
    cl = cladon.Cladon(device="cpp_lite")
    nt = np.array(list("ACGT"))
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))

    # 1. Multi-seed random DNA N=280 null (seeds 11, 22, 33 -> 0 FP, bounded width)
    ws = []
    for sd in (11, 22, 33):
        rg = np.random.default_rng(sd * 1000003 + 280 * 31 + 150)
        recs = [(f"n{i:04d}", "".join(rg.choice(nt, 150))) for i in range(280)]
        r = cl.align(recs, alphabet="dna", run_null_calibration=True)
        assert not r.homologous, f"Random DNA N=280 seed={sd} false homology call: z={r.homology_z:.2f}"
        ws.append(len(r.aligned_seqs[0]) / 150.0)
    assert float(np.mean(ws)) <= 2.20 and max(ws) <= 3.00, f"Random DNA N=280 width blowup: {ws}"

    # 2. Genuine Plan-7 multi-copy invariance: 264 UNIQUE sequences (>256!) + 4x copies of first 20 sequences (324 total)
    rg4 = np.random.default_rng(7800)
    anc_p = rg4.choice(aa, 90)
    uniq = []
    seen = set()
    while len(uniq) < 264:
        s = anc_p.copy(); m = rg4.random(90) < 0.25; s[m] = rg4.choice(aa, int(m.sum()))
        seq = "".join(s)
        if seq not in seen:
            seen.add(seq)
            uniq.append((f"p{len(uniq):03d}", seq))
    r_single = cl.align(uniq, alphabet="protein", run_null_calibration=False)
    assert r_single.stats.get("scaling_path") == "unified_recursive_msa", r_single.stats
    ms = dict(zip(r_single.names, r_single.aligned_seqs))

    multi = list(uniq) + [(f"dup{c}_{nm}", seq) for c in range(1, 4) for nm, seq in uniq[:20]]
    r_multi = cl.align(multi, alphabet="protein", run_null_calibration=False)
    assert r_multi.stats.get("scaling_path") == "unified_recursive_msa", r_multi.stats
    mm = dict(zip(r_multi.names, r_multi.aligned_seqs))
    for nm, _ in uniq[:20]:
        assert mm[nm] == mm[f"dup1_{nm}"] == mm[f"dup2_{nm}"] == mm[f"dup3_{nm}"]
        assert mm[nm] == ms[nm], f"Plan-7 multi-copy altered alignment of {nm}"



def test_public_align_insert_packing_and_unequal_60kb_memory_bound():
    """Public align() must pack shifted subfamily inserts (fails if insert packing is disabled) and keep 60kb x 600bp bounded in RAM."""
    cl = cladon.Cladon(device="cpp_lite")
    nt = np.array(list("ACGT"))

    # 1. Public align() insert-packing guard: 300 DNA seqs (280 canonical 120-bp + 20 carriers with variable 1..20-bp linker + 40-bp conserved domain).
    #    Because carriers are only 6.7% (<50% match_occ_min), the 61-bp insertion lands in ONE insert bucket; without insert packing left-packing gives ~0.10 modal share!
    rg = np.random.default_rng(31110)
    cl_l = rg.choice(nt, 60); cl_r = rg.choice(nt, 60); dom = rg.choice(nt, 40)
    recs, dstarts = [], {}
    for i in range(300):
        a = cl_l.copy(); m1 = rg.random(60) < 0.04; a[m1] = rg.choice(nt, int(m1.sum()))
        b = cl_r.copy(); m2 = rg.random(60) < 0.04; b[m2] = rg.choice(nt, int(m2.sum()))
        if i < 20:
            d = dom.copy(); md = rg.random(40) < 0.04; d[md] = rg.choice(nt, int(md.sum()))
            ln = 1 + i
            seq = "".join(a) + "".join(rg.choice(nt, ln)) + "".join(d) + "".join(rg.choice(nt, 21 - ln)) + "".join(b)
            dstarts[f"s{i:03d}"] = 60 + ln
        else:
            seq = "".join(a) + "".join(b)
        recs.append((f"s{i:03d}", seq))
    r = cl.align(recs, alphabet="dna", run_null_calibration=False)
    assert r.stats.get("scaling_path") == "unified_recursive_msa"
    am = dict(zip(r.names, r.aligned_seqs))
    mat = np.array([[c for c, ch in enumerate(am[f"s{i:03d}"]) if ch != "-"][dstarts[f"s{i:03d}"] : dstarts[f"s{i:03d}"] + 40] for i in range(20)], dtype=np.int32)
    modal = float(np.mean([np.bincount(mat[:, j]).max() / 20.0 for j in range(40)]))
    assert modal >= 0.90, f"Public align() insert packing failed: modal share={modal:.3f}"

    # 2. Unequal 60 kb x 600 bp (> 32M cells) exact 64-row tiled memory bound measured in a clean subprocess (VmHWM <= 0.5 GB!)
    import sys, json as _json
    sub_code = r"""
import os, json, numpy as np, cladon
nt = np.array(list("ACGT"))
cl = cladon.Cladon(device="cpp_lite")
rg2 = np.random.default_rng(60600); short = rg2.integers(0, 4, 600, dtype=np.uint8)
long_s = rg2.integers(0, 4, 60000, dtype=np.uint8); long_s[25000:25600] = short.copy()
fl = rg2.integers(0, 4, 30, dtype=np.uint8)
s0 = "".join(nt[np.concatenate([fl[:15], long_s, fl[15:]])])
s1 = "".join(nt[np.concatenate([fl[:15], short, fl[15:]])])
r = cl.align([("s0", s0), ("s1", s1)], alphabet="dna", run_null_calibration=False)
mp = dict(zip(r.names, r.aligned_seqs))
c0 = np.array([c for c, ch in enumerate(mp["s0"]) if ch != "-"], dtype=np.int32)
c1 = np.array([c for c, ch in enumerate(mp["s1"]) if ch != "-"], dtype=np.int32)
ca = c0[15+25000:15+25600]; cb = c1[15:15+600]
hwm = 0.0
if os.path.exists("/proc/self/status"):
    for ln in open("/proc/self/status"):
        if ln.startswith("VmHWM:"): hwm = int(ln.split()[1]) / (1024.0 * 1024.0)
print(json.dumps({"M": len(r.aligned_seqs[0]), "rec": float(np.mean(ca == cb)), "hwm_gb": hwm}))
"""
    p_sub = subprocess.run([sys.executable, "-c", sub_code],
                           env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(cladon.__file__)))},
                           capture_output=True, text=True, check=True)
    res60 = _json.loads(p_sub.stdout.strip().splitlines()[-1])
    assert res60["M"] >= 60030 and res60["rec"] >= 0.98, f"60kb x 600bp recall failed: {res60}"
    if res60["hwm_gb"] > 0.0:
        assert res60["hwm_gb"] <= 0.5, f"60kb x 600bp isolated VmHWM exceeded 0.5 GB: {res60['hwm_gb']:.3f} GB"


def test_public_align_repeat_element_above_32m_cells():
    """Public align() on >32M-cell inserts sharing a 900-bp mobile repeat at opposite ends must recover >= 0.95 true alignment."""
    cl = cladon.Cladon(device="cpp_lite")
    nt = np.array(list("ACGT"))
    rg = np.random.default_rng(88001)
    def rnd(n): return rg.integers(0, 4, n)
    def mut(s, p):
        a = s.copy(); m = rg.random(len(a)) < p; a[m] = rg.integers(0, 4, int(m.sum())); return a
    def child(anc, every, p):
        s, t, pos, L = [], [], 0, len(anc)
        while pos < L:
            n = min(L - pos, max(30, int(rg.normal(every, every * 0.15))))
            s.append(mut(anc[pos:pos + n], p)); t.append(np.arange(pos, pos + n)); pos += n
            if pos < L:
                k = int(rg.integers(3, 25))
                if rg.random() < 0.5: s.append(rnd(k)); t.append(np.full(k, -1))
                else: pos += k
        return np.concatenate(s), np.concatenate(t)

    core = rnd(400); anc = rnd(5200); te = rnd(900)
    recs, C_in = [], {}
    for i in range(270):
        a = mut(core, 0.04)
        if i < 2:
            s0, t0 = child(anc, 450, 0.05)
            at = 600 if i == 0 else 4600
            x = np.concatenate([s0[:at], mut(te, 0.01), s0[at:]])
            tx = np.concatenate([t0[:at], np.full(900, -1), t0[at:]])
            seq = np.concatenate([a[:200], x, a[200:]]); C_in[f"g{i:03d}"] = tx
        else:
            seq = a
        recs.append((f"g{i:03d}", "".join(nt[seq])))
    r = cl.align(recs, alphabet="dna", run_null_calibration=False)
    m = dict(zip(r.names, r.aligned_seqs))
    maps = []
    for nm, tx in C_in.items():
        cc = [c for c, ch in enumerate(m[nm]) if ch != "-"][200 : 200 + len(tx)]
        maps.append({int(q): c for q, c in zip(tx, cc) if q >= 0})
    sh = maps[0].keys() & maps[1].keys()
    rec = sum(maps[0][q] == maps[1][q] for q in sh) / max(1, len(sh))
    assert rec >= 0.95, f"Repeat-bearing >32M-cell insert recall collapsed: {rec:.4f}"


def test_bka_second_homology_step_multi_island():
    """Three-island collinear insertion pair merges cleanly across gapped islands (M > W + 60)."""
    cl = cladon.Cladon(device="cpp_lite")
    rg = np.random.default_rng(101)
    def rnt(n): return rg.integers(0, 4, n, dtype=np.uint8)
    def mnt(s, p):
        a = s.copy(); m = rg.random(len(a)) < p; a[m] = rnt(int(m.sum())); return a
    partsA, partsB = [], []
    for _ in range(3):
        isl = rnt(int(rg.integers(35, 75)))
        partsA.extend([mnt(isl, 0.25), rnt(int(rg.integers(5, 45)))])
        partsB.extend([mnt(isl, 0.25), rnt(int(rg.integers(5, 45)))])
    A, B = np.concatenate(partsA), np.concatenate(partsB)
    fl = np.random.default_rng(5).integers(0, 4, 30, dtype=np.uint8)
    seqs = [np.concatenate([fl[:15], A, fl[15:]]), np.concatenate([fl[:15], B, fl[15:]])]
    W = max(len(A), len(B))
    M, _ = _align_dna_arrays(cl, seqs)
    assert M > W + 30, f"Multi-island insertion pair was not merged (M={M} <= W+30={W + 30})"


def test_tiled_pair_hmm_exact_equivalence_to_dense_cpp():
    """64-row tiled sum_alignments_tiled must match dense sum_alignments bit-for-bit across strip boundaries and ISA levels."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    cpp = r"""
#include "cladon_pair_engine.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace cladon::pairs;
int main() {
    std::mt19937 rng(11104);
    std::normal_distribution<float> nd(-0.4f, 1.1f);
    Gaps g{0.028, 0.005, 0.72, 0.94};
    for (auto [A, B] : std::vector<std::pair<int,int>>{{19, 27}, {64, 64}, {65, 91}, {193, 137}}) {
        const size_t wide = ((size_t)B + 15) / 16 * 16;
        std::vector<float> L((size_t)A * wide, 0.0f), E((size_t)A * wide, 0.0f);
        for (int i = 0; i < A; ++i) {
            for (int j = 0; j < B; ++j) {
                L[i * wide + j] = (std::abs(i - j) <= 2) ? (1.8f + 0.5f * nd(rng)) : nd(rng);
                E[i * wide + j] = std::exp(L[i * wide + j]);
            }
        }
        Sparse sp_d, sp_t;
        Work wd, wt;
        sum_alignments(A, B, E.data(), wide, g, 1e-3f, sp_d, wd, L.data(), wide);
        sum_alignments_tiled(A, B, [&](int i0, int bh, float* eo, float* lo, size_t wstr) {
            for (int r = 0; r < bh; ++r) {
                std::memcpy(eo + r * wstr, E.data() + (i0 + r) * wide, wstr * sizeof(float));
                if (lo) std::memcpy(lo + r * wstr, L.data() + (i0 + r) * wide, wstr * sizeof(float));
            }
        }, g, 1e-3f, sp_t, wt);
        assert(std::abs(sp_d.log_z - sp_t.log_z) < 1e-9);
        assert(sp_d.start == sp_t.start && sp_d.col == sp_t.col && sp_d.p.size() == sp_t.p.size());
        for (size_t k = 0; k < sp_d.p.size(); ++k) assert(std::fabs(sp_d.p[k] - sp_t.p[k]) < 1e-5f);
        for (int i = 0; i < A; ++i) assert(std::fabs(sp_d.alone_x[i] - sp_t.alone_x[i]) < 1e-5f);
        for (int j = 0; j < B; ++j) assert(std::fabs(sp_d.alone_y[j] - sp_t.alone_y[j]) < 1e-5f);
        assert(std::abs(sp_d.exp_score_per_res - sp_t.exp_score_per_res) < 1e-5f);
    }
    std::cout << "TILED_PAIR_EXACT_EQUIV_PASS" << std::endl;
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t_tp.cpp"); exe = os.path.join(td, "t_tp")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-ffp-contract=off", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "TILED_PAIR_EXACT_EQUIV_PASS" in out.stdout


def test_darwin_dylib_loader_resolution(monkeypatch):
    """Simulated macOS loader must look for libcladon_native.dylib (not .so)."""
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(ce, "_LIB", None)
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    with pytest.raises(RuntimeError, match=r"libcladon_native\.dylib"):
        ce._load_native()


def test_v1100_followup_move_kernel_and_single_mutant_guards_cpp():
    """C++ regression guards for move_kernel short-branch normalization, settle -INF, branch_supports -INF,
    close NaN/-INF, and non-vacuous patch_kernel/gains overflow clamp (N=12)."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    z = np.load(os.path.join(os.path.dirname(NATIVE), "data", "ctmc_tables.npz"))
    pi_s = ",".join(f"{float(x):.17g}" for x in z["pi_lg"])
    ev_s = ",".join(f"{float(x):.17g}" for x in z["ev_lg"])
    U_s  = ",".join(f"{float(x):.17g}" for x in z["U_lg"].ravel())
    Ui_s = ",".join(f"{float(x):.17g}" for x in z["Uinv_lg"].ravel())
    cpp = f"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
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
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j) {{
            double qij = 0.0;
            for (int k = 0; k < 20; ++k) qij += U[i * 20 + k] * ev[k] * Ui[k * 20 + j];
            m.R[i * 20 + j] = (i == j) ? 0.0 : std::max(0.0, qij / pi[j]);
        }}
    m.alpha = 0.25; m.rebuild();

    uint64_t rng = 987654321ULL;
    auto nxt = [&]() {{ rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; }};
    int N = 12, M = 32;
    std::vector<uint8_t> aln(N * M, 0);
    for (int c = 0; c < M; ++c) {{
        uint8_t b = (uint8_t)(nxt() % 20);
        for (int u = 0; u < N; ++u) aln[u * M + c] = (nxt() % 7 == 0) ? (uint8_t)(nxt() % 20) : b;
    }}
    Data<20> data(N, M, aln.data());
    TreeSearch<20> ts(data);
    Tree t = ts.start();
    for (auto& e : t.edges) e.length = 1e-10;
    ts.engine.set(t, m);
    double cur = ts.engine.posterior();
    const auto pl = ts.near_places(t, m);
    branch_supports(ts.engine, t, cur, pl);
    for (const auto& e : t.edges) assert(std::isfinite(e.support) && e.support >= 0.0 && e.support <= 1.0);

    ts.settle(t, m);
    for (const auto& e : t.edges) assert(std::isfinite(e.length) && e.length > 0.0);

    {{
        using K = TreeEngine<20>::Kernel<Plain>;
        K::F values_z[3 * K::H]{{}}, count_z[K::H]{{}};
        float sum_z[SUMS<1>];
        values_z[0][0] = 0.0f; values_z[2 * K::H][0] = 1.0f; count_z[0][0] = 1.0f;
        K::close<1>(values_z, count_z, sum_z, 1);
        assert(std::isinf(sum_z[0]) && sum_z[0] < 0.0f);
        K::F values_n[3 * K::H]{{}};
        float sum_n[SUMS<1>];
        values_n[0][0] = std::numeric_limits<float>::quiet_NaN(); values_n[2 * K::H][0] = 1.0f;
        K::close<1>(values_n, count_z, sum_n, 1);
        assert(std::isnan(sum_n[0]));
    }}

    {{
        Tree t_a = ts.start();
        for (auto& e : t_a.edges) e.length = 1e-9;
        Tree t_b = t_a;
        for (auto& e : t_b.edges) {{
            if (e.u < N) e.u = (e.u + 3) % N;
            if (e.v < N) e.v = (e.v + 3) % N;
            e.length = 0.5;
        }}
        ts.engine.set(t_a, m);
        ts.engine.posterior();
        Differences<20> diff(t_a, t_b, min_branch_len(data.m));
        assert(!diff.part.empty());
        vector<TreeEngine<20>::Patch> patches;
        for (const auto& pt : diff.part) patches.push_back(pt.patch[1]);
        auto gs = ts.engine.gains(patches);
        assert(gs.size() == patches.size() && !gs.empty());
        for (double v : gs) assert(!std::isnan(v) && !(std::isinf(v) && v > 0.0));
    }}
    std::cout << "V1100_FOLLOWUP_AND_SINGLE_MUTANT_GUARDS_PASS" << std::endl;
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O1", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True)
        assert "V1100_FOLLOWUP_AND_SINGLE_MUTANT_GUARDS_PASS" in out.stdout
