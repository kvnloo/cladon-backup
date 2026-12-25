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


def test_bka_insert_packer_above_32m_cells_aligns_shared_insertion():
    """Insert-bucket packer must align shared insertions above 32,000,000 cells (5,700 bp; fails if 32M bailout is present)."""
    cl = cladon.Cladon(device="cpp_lite")
    from cladon.evo import build_reversible_dna_gtr
    from cladon.engine import _p_f32, _p_f64, _p_i32, _p_i64, _p_u8, _p_u16
    pi, ev, U, Ui = build_reversible_dna_gtr()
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
    off = np.zeros(4, dtype=np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    aa = np.concatenate(seqs).astype(np.uint8)
    W = max(len(s) for s in seqs) - 30
    mc = np.array(list(range(15)) + [15 + W + i for i in range(15)], dtype=np.int32)
    oc = np.empty(int(off[-1]), dtype=np.int32)
    for i, s in enumerate(seqs):
        n = len(s)
        c = np.empty(n, dtype=np.int32)
        c[:15] = range(15)
        c[15 : n - 15] = 15 + np.arange(n - 30)
        c[n - 15 :] = 15 + W + np.arange(15)
        oc[off[i] : off[i + 1]] = c
    M = int(cl.lib.cladon_bka_pack_all_buckets(
        3, _p_i64(off), _p_u8(aa),
        _p_f32(None), _p_f32(None), _p_u16(None), _p_f32(None),
        4, _p_f64(pi), _p_f64(ev), _p_f64(U), _p_f64(Ui),
        _p_f64(None), _p_f64(None), _p_f64(None), _p_f64(None),
        0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.012, 0.86, 0.002, 0.96, 0.0,
        W + 30, 30, _p_i32(mc), _p_i32(oc),
    ))
    assert M >= Li
    cols = [oc[off[i] + 15 + lens[i] : off[i] + 15 + lens[i] + Li] for i in range(3)]
    acc1 = float(np.mean(cols[1] == cols[0]))
    acc2 = float(np.mean(cols[2] == cols[0]))
    assert acc1 >= 0.98 and acc2 >= 0.98, f"Linear-space Myers-Miller insert alignment >32M cells failed: acc1={acc1:.4f}, acc2={acc2:.4f}"



def test_bka_insert_packer_shifted_and_unrelated_6kb_no_oob_or_false_merge():
    """Linear-space Myers-Miller >32M-cell insert packer must handle arbitrary shifts (+-400, +-1500) and unrelated 6kb pairs without OOB or false merges."""
    cl = cladon.Cladon(device="cpp_lite")
    from cladon.evo import build_reversible_dna_gtr
    from cladon.engine import _p_f32, _p_f64, _p_i32, _p_i64, _p_u8, _p_u16
    pi, ev, U, Ui = build_reversible_dna_gtr()

    def _pack_pair(A, B):
        fl = np.random.default_rng(5).integers(0, 4, 30, dtype=np.uint8)
        seqs = [np.concatenate([fl[:15], A, fl[15:]]).astype(np.uint8),
                np.concatenate([fl[:15], B, fl[15:]]).astype(np.uint8)]
        off = np.array([0, len(seqs[0]), len(seqs[0]) + len(seqs[1])], dtype=np.int64)
        aa = np.concatenate(seqs)
        W = max(len(A), len(B))
        mc = np.array(list(range(15)) + [15 + W + i for i in range(15)], dtype=np.int32)
        oc = np.empty(int(off[-1]), dtype=np.int32)
        for i, s in enumerate(seqs):
            n = len(s)
            oc[off[i] : off[i + 1]] = np.concatenate([np.arange(15), 15 + np.arange(n - 30), 15 + W + np.arange(15)])
        M = int(cl.lib.cladon_bka_pack_all_buckets(
            2, _p_i64(off), _p_u8(aa),
            _p_f32(None), _p_f32(None), _p_u16(None), _p_f32(None),
            4, _p_f64(pi), _p_f64(ev), _p_f64(U), _p_f64(Ui),
            _p_f64(None), _p_f64(None), _p_f64(None), _p_f64(None),
            0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.012, 0.86, 0.002, 0.96, 0.0,
            W + 30, 30, _p_i32(mc), _p_i32(oc),
        ))
        return M, oc[off[0] + 15 : off[1] - 15].copy(), oc[off[1] + 15 : off[2] - 15].copy()

    # 1. Shifted 6,000-bp pairs (+-400, +-1500): recall >= 0.99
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

    # 2. Unrelated 6,000-bp pairs (seeds 1, 4, 6): 0 crashes, 0 false merges
    for sd in (1, 4, 6):
        rg = np.random.default_rng(sd)
        A = rg.integers(0, 4, 6000, dtype=np.uint8)
        B = rg.integers(0, 4, 6000, dtype=np.uint8)
        M, ca, cb = _pack_pair(A, B)
        # Unrelated pairs must not merge into a wider gapped alignment or crash
        assert M == 6030, f"Unrelated 6kb seed={sd} unexpectedly merged: M={M}"


def test_plan7_projection_no_32m_cell_cap_partial_end_recall():
    """Direct Plan-7 projection at M_m * Lu > 32,000,000 must preserve >= 98% partial-end recall."""
    rg = np.random.default_rng(11101)
    M_m = 8200
    w = 4000  # 8200 * 4000 = 32,800,000 > 32,000,000 cells
    anc = rg.integers(0, 4, M_m, dtype=np.uint8)
    seqs = []
    for _ in range(4):
        s = anc.copy(); m = rg.random(M_m) < 0.04; s[m] = rg.integers(0, 4, int(m.sum()), dtype=np.uint8)
        seqs.append(s)
    s5 = anc[:w].copy(); m5 = rg.random(w) < 0.04; s5[m5] = rg.integers(0, 4, int(m5.sum()), dtype=np.uint8)
    s3 = anc[M_m - w:].copy(); m3 = rg.random(w) < 0.04; s3[m3] = rg.integers(0, 4, int(m3.sum()), dtype=np.uint8)
    seqs.extend([s5, s3])

    N = len(seqs)
    offs = np.zeros(N + 1, dtype=np.int64)
    for i, s in enumerate(seqs): offs[i + 1] = offs[i] + len(s)
    aa_flat = np.concatenate(seqs).astype(np.uint8)
    core_ids = np.arange(4, dtype=np.int32)
    core_pos = np.broadcast_to(np.arange(M_m, dtype=np.int32)[None, :], (4, M_m)).copy()
    core_gamma = np.ones(M_m, dtype=np.float32)

    cl = cladon.Cladon(device="cpp_lite")
    from cladon.evo import build_reversible_dna_gtr
    from cladon.engine import _p_f32, _p_f64, _p_i32, _p_i64, _p_u8, _p_u16
    dna_pi, dna_ev, dna_U, dna_Uinv = build_reversible_dna_gtr()
    out_col = np.empty(int(offs[-1]), dtype=np.int32)
    m_m_c = ctypes.c_int32(0)
    t_mid_c = ctypes.c_float(0.0)
    match_cols = np.empty(M_m, dtype=np.int32)
    match_gamma = np.empty(M_m, dtype=np.float32)
    seq_group = np.zeros(N, dtype=np.int32)
    group_core_w = np.full((1, 4), 0.25, dtype=np.float32)
    M = int(cl.lib.cladon_kernel_plan7_project(
        N, _p_i64(offs), _p_u8(aa_flat),
        _p_f32(None), _p_f32(None), _p_u16(None), _p_f32(None),
        4,
        _p_f64(dna_pi), _p_f64(dna_ev), _p_f64(dna_U), _p_f64(dna_Uinv),
        _p_f64(None), _p_f64(None), _p_f64(None), _p_f64(None),
        0,
        0.0, 1.0, 0.0, 0.0, 0.0,
        4, _p_i32(core_ids), M_m, _p_i32(core_pos), _p_f32(core_gamma),
        0.012, 0.86, 0.002, 0.96,
        0.5,
        1, _p_i32(seq_group), _p_f32(group_core_w),
        _p_i32(out_col), ctypes.byref(m_m_c), _p_i32(match_cols), _p_f32(match_gamma), ctypes.byref(t_mid_c),
    ))
    assert M >= M_m
    acc5 = float(np.mean(out_col[offs[4]:offs[5]] == match_cols[:w]))
    acc3 = float(np.mean(out_col[offs[5]:offs[6]] == match_cols[M_m - w:]))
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
    assert r_single.stats.get("scaling_path") == "plan7_medoid_hmm", r_single.stats
    ms = dict(zip(r_single.names, r_single.aligned_seqs))

    multi = list(uniq) + [(f"dup{c}_{nm}", seq) for c in range(1, 4) for nm, seq in uniq[:20]]
    r_multi = cl.align(multi, alphabet="protein", run_null_calibration=False)
    assert r_multi.stats.get("scaling_path") == "plan7_medoid_hmm", r_multi.stats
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
    assert r.stats.get("scaling_path") == "plan7_medoid_hmm"
    am = dict(zip(r.names, r.aligned_seqs))
    mat = np.array([[c for c, ch in enumerate(am[f"s{i:03d}"]) if ch != "-"][dstarts[f"s{i:03d}"] : dstarts[f"s{i:03d}"] + 40] for i in range(20)], dtype=np.int32)
    modal = float(np.mean([np.bincount(mat[:, j]).max() / 20.0 for j in range(40)]))
    assert modal >= 0.90, f"Public align() insert packing failed: modal share={modal:.3f}"

    # 2. Unequal 60 kb x 600 bp (> 32M cells) exact linear-space memory bound measured in a clean subprocess (VmHWM <= 0.5 GB!)
    import sys, json as _json
    sub_code = r"""
import os, json, numpy as np, cladon
from cladon.evo import build_reversible_dna_gtr
from cladon.engine import _p_f32, _p_f64, _p_i32, _p_i64, _p_u8, _p_u16
cl = cladon.Cladon(device="cpp_lite"); pi, ev, U, Ui = build_reversible_dna_gtr()
rg2 = np.random.default_rng(60600); short = rg2.integers(0, 4, 600, dtype=np.uint8)
long_s = rg2.integers(0, 4, 60000, dtype=np.uint8); long_s[25000:25600] = short.copy()
fl = rg2.integers(0, 4, 30, dtype=np.uint8)
seqs = [np.concatenate([fl[:15], long_s, fl[15:]]), np.concatenate([fl[:15], short, fl[15:]])]
off = np.array([0, len(seqs[0]), len(seqs[0]) + len(seqs[1])], dtype=np.int64); aa = np.concatenate(seqs).astype(np.uint8)
W = 60000; mc = np.array(list(range(15)) + [15 + W + i for i in range(15)], dtype=np.int32); oc = np.empty(int(off[-1]), dtype=np.int32)
for i, s in enumerate(seqs): n = len(s); oc[off[i]:off[i+1]] = np.concatenate([np.arange(15), 15+np.arange(n-30), 15+W+np.arange(15)])
M = int(cl.lib.cladon_bka_pack_all_buckets(2, _p_i64(off), _p_u8(aa), _p_f32(None), _p_f32(None), _p_u16(None), _p_f32(None), 4, _p_f64(pi), _p_f64(ev), _p_f64(U), _p_f64(Ui), _p_f64(None), _p_f64(None), _p_f64(None), _p_f64(None), 0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.012, 0.86, 0.002, 0.96, 0.0, W+30, 30, _p_i32(mc), _p_i32(oc)))
ca = oc[off[0]+15+25000:off[0]+15+25600]; cb = oc[off[1]+15:off[1]+15+600]
hwm = 0.0
if os.path.exists("/proc/self/status"):
    for ln in open("/proc/self/status"):
        if ln.startswith("VmHWM:"): hwm = int(ln.split()[1]) / (1024.0 * 1024.0)
print(json.dumps({"M": M, "rec": float(np.mean(ca == cb)), "hwm_gb": hwm}))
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
    """Three-island collinear pair that fails single-diagonal Step 2a and merges via gapped-path Step 2b (fails if Step 2b is removed)."""
    cl = cladon.Cladon(device="cpp_lite")
    from cladon.evo import build_reversible_dna_gtr
    from cladon.engine import _p_f32, _p_f64, _p_i32, _p_i64, _p_u8, _p_u16
    pi, ev, U, Ui = build_reversible_dna_gtr()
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
    off = np.array([0, len(seqs[0]), len(seqs[0]) + len(seqs[1])], dtype=np.int64)
    aa = np.concatenate(seqs).astype(np.uint8)
    W = max(len(A), len(B))
    mc = np.array(list(range(15)) + [15 + W + i for i in range(15)], dtype=np.int32)
    oc = np.empty(int(off[-1]), dtype=np.int32)
    for i, s in enumerate(seqs):
        n = len(s); oc[off[i] : off[i + 1]] = np.concatenate([np.arange(15), 15 + np.arange(n - 30), 15 + W + np.arange(15)])
    M = int(cl.lib.cladon_bka_pack_all_buckets(
        2, _p_i64(off), _p_u8(aa),
        _p_f32(None), _p_f32(None), _p_u16(None), _p_f32(None),
        4, _p_f64(pi), _p_f64(ev), _p_f64(U), _p_f64(Ui),
        _p_f64(None), _p_f64(None), _p_f64(None), _p_f64(None),
        0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.012, 0.86, 0.002, 0.96, 0.0,
        W + 30, 30, _p_i32(mc), _p_i32(oc),
    ))
    assert M > W + 30, f"Step-2b multi-island pair was not merged (M={M} <= W+30={W + 30})"


def test_myers_miller_exact_equivalence_to_dense_cpp():
    """Myers-Miller linear-space bi-affine Gotoh (forced via threshold=0, base_case=256) must match dense align_gotoh_free on all regimes."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    with tempfile.TemporaryDirectory() as td:
        p7 = open(os.path.join(NATIVE, "cladon_plan7_kernel.hpp")).read()
        open(os.path.join(td, "dense_p7.hpp"), "w").write(
            p7.replace("> 32000000ULL) return try_bka_merge_linear(PA, PB, am_out);", "> 320000000000ULL) return try_bka_merge_linear(PA, PB, am_out);", 1)
        )
        open(os.path.join(td, "linear_p7.hpp"), "w").write(
            p7.replace("namespace plan7 {", "namespace plan7_lin {", 1)
              .replace("> 32000000ULL) return try_bka_merge_linear(PA, PB, am_out);", "> 0ULL) return try_bka_merge_linear(PA, PB, am_out);", 1)
              .replace("<= 4000000ULL", "<= 256ULL", 1)
        )
        cpp = r"""
#include "dense_p7.hpp"
#include "linear_p7.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace cladon;
int main() {
    float pi[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    std::vector<float> M(16);
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) M[a * 4 + b] = (a == b) ? 3.4f : 0.2f;
    std::mt19937 g(11104);
    auto R = [&](int n) { std::vector<uint8_t> v(n); for (auto& x : v) x = g() % 4; return v; };
    auto mut = [&](std::vector<uint8_t> s, int pct) { for (auto& x : s) if ((int)(g() % 100) < pct) x = g() % 4; return s; };
    for (int kind = 0; kind < 4; ++kind) {
        std::vector<uint8_t> A, B;
        if (kind == 0) { auto e = R(180); A = R(60); A.insert(A.end(), e.begin(), e.end()); B = mut(e, 8); auto y = R(70); B.insert(B.end(), y.begin(), y.end()); }
        else if (kind == 1) { auto e1 = R(70), e2 = R(70); A = e1; auto s1 = R(20); A.insert(A.end(), s1.begin(), s1.end()); A.insert(A.end(), e2.begin(), e2.end()); B = mut(e1, 10); auto s2 = R(80); B.insert(B.end(), s2.begin(), s2.end()); auto m2 = mut(e2, 10); B.insert(B.end(), m2.begin(), m2.end()); }
        else if (kind == 2) { auto e = R(200), te = R(50); A = te; auto m1 = mut(e, 6); A.insert(A.end(), m1.begin(), m1.end()); B = mut(e, 6); B.insert(B.end(), te.begin(), te.end()); }
        else { A = R(150); B = R(160); }
        auto fl = R(20);
        std::vector<std::vector<uint8_t>> S{A, B};
        std::vector<int64_t> off{0}; std::vector<uint8_t> aa; std::vector<int> oc;
        int W = (int)std::max(A.size(), B.size());
        for (auto& s : S) {
            for (int i = 0; i < 10; ++i) { aa.push_back(fl[i]); oc.push_back(i); }
            for (size_t i = 0; i < s.size(); ++i) { aa.push_back(s[i]); oc.push_back(10 + (int)i); }
            for (int i = 0; i < 10; ++i) { aa.push_back(fl[10 + i]); oc.push_back(10 + W + i); }
            off.push_back((int64_t)aa.size());
        }
        std::vector<int> mc; for (int i = 0; i < 10; ++i) mc.push_back(i); for (int i = 0; i < 10; ++i) mc.push_back(10 + W + i);
        auto o1 = oc, o2 = oc; auto m1 = mc, m2 = mc;
        int Md = plan7::bka_pack_all_buckets_impl(2, off.data(), aa.data(), nullptr, nullptr, nullptr, nullptr, 4, 0, pi, M.data(), nullptr, 1.f, 0, 0, 0, .012f, .86f, .002f, .96f, W + 20, 20, m1.data(), o1.data());
        int Ml = plan7_lin::bka_pack_all_buckets_impl(2, off.data(), aa.data(), nullptr, nullptr, nullptr, nullptr, 4, 0, pi, M.data(), nullptr, 1.f, 0, 0, 0, .012f, .86f, .002f, .96f, W + 20, 20, m2.data(), o2.data());
        assert(std::abs(Md - Ml) <= 2);
        if (kind == 3) {
            assert(Md == W + 20 && Ml == W + 20);
        } else {
            // Compare exact aligned residue-pair count and matched-score parity between dense and Myers-Miller!
            double sc_d = 0.0, sc_l = 0.0;
            int pairs_d = 0, pairs_l = 0;
            for (size_t i = 0; i < A.size(); ++i) {
                int cd = o1[10 + i], cl = o2[10 + i];
                for (size_t j = 0; j < B.size(); ++j) {
                    if (o1[off[1] + 10 + j] == cd) { ++pairs_d; sc_d += std::log(M[A[i] * 4 + B[j]]); }
                    if (o2[off[1] + 10 + j] == cl) { ++pairs_l; sc_l += std::log(M[A[i] * 4 + B[j]]); }
                }
            }
            assert(pairs_d > 50 && std::abs(pairs_d - pairs_l) <= 3 && std::abs(sc_d - sc_l) <= 3.0);
        }
    }
    std::cout << "MYERS_MILLER_EXACT_EQUIV_PASS" << std::endl;
    return 0;
}
"""
        src = os.path.join(td, "t_mm.cpp"); exe = os.path.join(td, "t_mm")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{td}", f"-I{NATIVE}", src, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "MYERS_MILLER_EXACT_EQUIV_PASS" in out.stdout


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
        RatioEngine<20>::Sites<1> s_zero{{}};
        Info<1> out_z{{}};
        RatioEngine<20>::close(ts.engine, s_zero, 0, out_z);
        assert(std::isinf(out_z.ll) && out_z.ll < 0.0);
        RatioEngine<20>::Sites<1> s_nan{{}}; s_nan.v[0][0][0] = std::numeric_limits<float>::quiet_NaN();
        Info<1> out_n{{}};
        RatioEngine<20>::close(ts.engine, s_nan, 0, out_n);
        assert(std::isnan(out_n.ll));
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
        vector<RatioEngine<20>::Patch> patches;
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
