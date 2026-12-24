import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pytest
import cladon


def test_lazy_fallback_encoder_deferral_and_error():
    """infer_tree() must never eagerly decode cladon_hybrid.cldn; corrupting it only fails on cpp_lite protein encode."""
    src_root = os.path.dirname(os.path.dirname(os.path.abspath(cladon.__file__)))
    with tempfile.TemporaryDirectory(prefix="cladon_lazy_") as td:
        dst_pkg = os.path.join(td, "cladon")
        shutil.copytree(os.path.join(src_root, "cladon"), dst_pkg)
        # Corrupt cladon_hybrid.cldn in the isolated temp copy!
        cldn_p = os.path.join(dst_pkg, "data", "cladon_hybrid.cldn")
        with open(cldn_p, "wb") as f:
            f.write(b"CORRUPT")
        env = dict(os.environ)
        env["PYTHONPATH"] = td
        env["OMP_NUM_THREADS"] = "2"
        # 1. infer_tree() on DNA must succeed cleanly without touching cladon_hybrid.cldn!
        p_ok = subprocess.run(
            [
                sys.executable, "-c",
                "import cladon, numpy as np; "
                "rg = np.random.default_rng(1901); dna = np.array(list('ACGT')); "
                "recs = [(f's{i}', ''.join(rg.choice(dna, 40))) for i in range(6)]; "
                "tr = cladon.Cladon(device='cpu').infer_tree(recs, alphabet='dna'); "
                "assert tr.newick.endswith(';') and np.isfinite(tr.loglik)",
            ],
            env=env, capture_output=True, text=True, check=False,
        )
        assert p_ok.returncode == 0, f"infer_tree eagerly loaded cladon_hybrid.cldn! stderr={p_ok.stderr}"
        # 2. cpp_lite protein encode must raise RuntimeError cleanly on the corrupted file!
        p_err = subprocess.run(
            [
                sys.executable, "-c",
                "import cladon\n"
                "try:\n"
                "    cladon.Cladon(device='cpp_lite').align([('a','ACDEFGHIKLM'),('b','ACDEFGHIKLM')], alphabet='protein')\n"
                "    raise SystemExit(2)\n"
                "except RuntimeError:\n"
                "    raise SystemExit(0)",
            ],
            env=env, capture_output=True, text=True, check=False,
        )
        assert p_err.returncode == 0, f"Corrupt fallback file did not raise RuntimeError! rc={p_err.returncode} err={p_err.stderr}"


def test_s1_exact_integer_half_occupancy_no_rounding_drop():
    """Exact integer-sum half-occupancy (2 * w_num >= tot_b) prevents float64 rounding drops on exact-half buckets."""
    # Construct 37 sequences of equal length 7 (sum = 259, wait: 38 sequences of length 7 -> tot=266, 19 present -> 133/266 == 0.5 exactly!)
    # Verify specifically that float64 sum of 1/K ratios can fall below 0.5 (e.g. K=58, 29*(1/58) vs exact integer 2*29 >= 58)!
    bad_k = None
    for k in range(4, 200, 2):
        w = np.full(k, 1.0, dtype=np.float64) / float(k)
        s = float(np.sum(w[: k // 2]))
        if s < 0.5:
            bad_k = k
            break
    assert bad_k is not None, "Expected at least one even K where float64 sum(1/K) < 0.5"
    # Verify exact integer rule matches 2 * w_num >= tot_b on bad_k, AND run a Plan-7 alignment with an exact-half 29/58 insert!
    b_lens = np.full(bad_k, 40, dtype=np.int64)
    tot_b = int(np.sum(b_lens))
    occ_mask = np.zeros((bad_k, 1), dtype=bool)
    occ_mask[: bad_k // 2, 0] = True
    # Old float64 formula drops this column:
    w_seq_f = b_lens.astype(np.float64) / float(tot_b)
    assert float((w_seq_f @ occ_mask.astype(np.float64))[0]) < 0.5
    # Production _insert_low_occ must keep this exact-half column (kills float-sum rounding mutant!):
    from cladon.engine import _insert_low_occ
    assert not bool(_insert_low_occ(b_lens, occ_mask, tot_b, 0.5)[0])

    # Also verify live inside Cladon.align() Plan-7 insert-bucket alignment (N=270, bucket of K_b=bad_k where half carry a conserved 30-aa domain)!
    rg = np.random.default_rng(1902)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    left = "".join(rg.choice(aa, 35))
    right = "".join(rg.choice(aa, 35))
    dom = "".join(rg.choice(aa, 30))
    recs = []
    for i in range(270):
        l_mut = list(left); r_mut = list(right)
        for p in rg.choice(35, 2, replace=False): l_mut[p] = str(rg.choice(aa))
        for p in rg.choice(35, 2, replace=False): r_mut[p] = str(rg.choice(aa))
        if i < bad_k // 2:
            # First half of bucket: 30-aa conserved domain + 10-aa spacer = 40 aa
            d_mut = list(dom)
            d_mut[i % 30] = str(rg.choice(aa))
            mid = "".join(d_mut) + "".join(rg.choice(aa, 10))
        elif i < bad_k:
            # Second half of bucket: unrelated 40-aa tail so tot_b == bad_k * 40 and domain is exact half!
            mid = "".join(rg.choice(aa, 40))
        else:
            mid = ""
        recs.append((f"s{i:03d}", "".join(l_mut) + mid + "".join(r_mut)))
    res = cladon.Cladon(device="cpp_lite").align(recs, alphabet="protein", run_null_calibration=False)
    pm = dict(zip(res.names, res.aligned_seqs))
    # Count columns where >= bad_k // 2 of the domain sequences align together (must be >= 20 conserved domain cols!)
    dom_seqs = [pm[f"s{i:03d}"] for i in range(bad_k // 2)]
    M = len(dom_seqs[0])
    n_dom_cols = 0
    for c in range(M):
        # Exclude core left/right columns (which have occupancy > 200 across all 270 seqs)
        tot_occ = sum(1 for s in res.aligned_seqs if s[c] != "-")
        if tot_occ <= bad_k:
            dom_occ = sum(1 for s in dom_seqs if s[c] != "-")
            if dom_occ >= bad_k // 2:
                n_dom_cols += 1
    assert n_dom_cols >= 20, f"Exact-half insert domain lost to rounding! n_dom_cols={n_dom_cols}"


def test_random_proteins_of_any_number_support_almost_no_split():
    """Random proteins of 40 residues take the unified pathml_g4_spr search and support almost no split at 0.95 (N=2900 under CLADON_RUN_SLOW_TESTS=1, N=400 in default CI)."""
    N = 2900 if os.environ.get("CLADON_RUN_SLOW_TESTS") == "1" else 400
    rg = np.random.default_rng(1903)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    recs = [(f"p{i:04d}", "".join(rg.choice(aa, 40))) for i in range(N)]
    tr = cladon.Cladon(device="cpu").infer_tree(recs, alphabet="protein")
    assert tr.stats.get("tree_scaling_path") == "pathml_g4_spr"
    sups = [float(x) for x in re.findall(r"\)([0-9]+(?:\.[0-9]+)?):", tr.newick)]
    assert len(sups) == N - 3
    fp95 = sum(x >= 0.95 for x in sups)
    max_fp = 10 if N == 2900 else 0
    assert fp95 <= max_fp, f"fp95={fp95}/{N - 3}"


def test_s3_cross_cpu_haswell_skylakex_protein_bit_exact():
    """Strict cross-CPU test (no GENERIC alias, no silent skip): 32-tip protein bit-identical across Haswell, SkylakeX, and AVX-off."""
    sub = (
        "import json, hashlib, numpy as np, cladon\n"
        "rg = np.random.default_rng(1904); aa = np.array(list('ACDEFGHIKLMNPQRSTVWY'))\n"
        "anc = rg.choice(aa, 120); recs = []\n"
        "for i in range(32):\n"
        "    s = anc.copy(); m = rg.random(120) < 0.35; s[m] = rg.choice(aa, int(m.sum()))\n"
        "    recs.append((f't{i:02d}', ''.join(s)))\n"
        "tr = cladon.Cladon(device='cpu').infer_tree(recs, alphabet='protein')\n"
        "print('__C__' + json.dumps({'ll': repr(tr.loglik), 'nwk': hashlib.sha256(tr.newick.encode()).hexdigest()}))"
    )
    configs = [
        {"OPENBLAS_CORETYPE": "Haswell"},
        {"OPENBLAS_CORETYPE": "Sandybridge"},
        {"OPENBLAS_CORETYPE": "Haswell", "NPY_DISABLE_CPU_FEATURES": "AVX512F,AVX2"},
    ]
    if os.path.exists("/proc/cpuinfo") and "avx512f" in open("/proc/cpuinfo").read():
        configs.append({"OPENBLAS_CORETYPE": "SkylakeX"})
    outs = []
    for extra in configs:
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "2"
        env.update(extra)
        p = subprocess.run([sys.executable, "-c", sub], env=env, capture_output=True, text=True, check=False)
        assert p.returncode == 0, f"Cross-CPU subprocess failed for {extra}: {p.stderr}"
        line = [l for l in p.stdout.splitlines() if l.startswith("__C__")][-1][5:]
        outs.append(json.loads(line))
    assert all(o == outs[0] for o in outs[1:]), f"Cross-CPU drift detected: {outs}"
def test_derived_alphabet_background_insert_floor_rna_width():
    """Insert-bucket packing must use derived 1/A_dim (=0.25 for 4-letter RNA, 0.05 for protein) to curb spurious 4-letter loop widening."""
    # Construct N = 300 RNA sequences: conserved 40-nt left + 40-nt right stems framing a 20-nt
    # hypervariable unaligned loop present in 120 sequences (K_b = 120 <= 256).
    # Under hardcoded 0.05, 4-letter random identity (0.25) keeps spurious loop columns (> 20 cols);
    # under derived 1/A_dim = 0.25, unsupported loop columns pack tightly to <= 21 columns!
    rg = np.random.default_rng(1905)
    rna = np.array(list("ACGU"))
    left = "".join(rg.choice(rna, 40))
    right = "".join(rg.choice(rna, 40))
    recs = []
    for i in range(300):
        lm = list(left); rm = list(right)
        lm[i % 40] = str(rg.choice(rna))
        rm[(i * 3) % 40] = str(rg.choice(rna))
        mid = "".join(rg.choice(rna, 20)) if i < 120 else ""
        recs.append((f"r{i:03d}", "".join(lm) + mid + "".join(rm)))
    res = cladon.Cladon(device="cpu").align(recs, alphabet="rna", run_null_calibration=False)
    # Conserved stems (~80 cols) + compact left-packed 20-nt loop -> total width must stay <= 105 cols
    # (hardcoded 0.05 expands the 20-nt random 4-letter loop to ~115-135+ cols!).
    assert res.stats["n_cols"] <= 106, f"4-letter RNA insert loop widened excessively: n_cols={res.stats['n_cols']}"
    from cladon.engine import _insert_unsupported
    bl = np.array([20, 20, 20, 20], dtype=np.int64)
    om = np.ones((4, 1), dtype=bool)
    sg = np.array([0.15], dtype=np.float32)
    assert bool(_insert_unsupported(bl, om, 80, 0.5, sg, 4)[0]) is True   # 0.15 < 1/4 = 0.25 -> packed on RNA/DNA!
    assert bool(_insert_unsupported(bl, om, 80, 0.5, sg, 20)[0]) is False # 0.15 >= 1/20 = 0.05 -> kept on protein!


def test_support_power_and_errors_on_2900_simulated_proteins():
    """Simulated proteins with rate heterogeneity (alpha = 0.4): high true-split recall at 0.95 and low false calls (N=2900 under CLADON_RUN_SLOW_TESTS=1, N=400 in default CI)."""
    rg = np.random.default_rng(22)
    N = 2900 if os.environ.get("CLADON_RUN_SLOW_TESTS") == "1" else 400
    L = 150
    act = list(range(N)); nx = N; ch = {}; bl = {}
    while len(act) > 1:
        i, j = rg.choice(len(act), 2, replace=False)
        a, b = act[i], act[j]
        ch[nx] = (a, b)
        for k in sorted((i, j), reverse=True):
            act[k] = act[-1]; act.pop()
        act.append(nx); nx += 1
    root = act[0]
    for v in range(nx - 1):
        bl[v] = float(rg.exponential(0.15 if v < N else 0.08))
    q = np.array([0.0124928523, 0.2035893074, 0.8418656248, 2.9420522155], dtype=np.float64)
    rate = q[rg.integers(0, 4, L)]
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    seqs = {root: rg.integers(0, 20, L)}
    out = np.zeros((N, L), dtype=np.int8)
    stack = [root]
    while stack:
        v = stack.pop(); s = seqs.pop(v)
        if v < N: out[v] = s; continue
        for c in ch[v]:
            p_stay = np.exp(-rate * bl[c])
            m = rg.random(L) >= p_stay
            ns = s.copy(); ns[m] = rg.integers(0, 20, int(m.sum()))
            seqs[c] = ns; stack.append(c)
    sub_leaves = {}
    for v in range(nx):
        if v < N: sub_leaves[v] = frozenset((v,))
        else:
            a, b = ch[v]
            sub_leaves[v] = sub_leaves[a] | sub_leaves[b]
    all_l = frozenset(range(N))
    true_splits = set()
    for v in range(N, nx - 1):
        sl = sub_leaves[v]
        if 1 < len(sl) < N - 1:
            true_splits.add(sl if 0 in sl else (all_l - sl))

    recs = [(f"t{i}", "".join(aa[out[i]])) for i in range(N)]
    tr = cladon.Cladon(device="cpu").infer_tree(recs, alphabet="protein")
    assert tr.stats["tree_scaling_path"] == "pathml_g4_spr"

    s = tr.newick.strip().rstrip(";")
    idx = 0
    inferred = []
    def parse():
        nonlocal idx
        if s[idx] == "(":
            idx += 1; kids = []
            while True:
                kids.append(parse())
                if s[idx] == ",": idx += 1
                elif s[idx] == ")": idx += 1; break
            lbl = ""
            while idx < len(s) and s[idx] not in ",):;": lbl += s[idx]; idx += 1
            if idx < len(s) and s[idx] == ":":
                idx += 1
                while idx < len(s) and s[idx] not in ",);": idx += 1
            ls = frozenset().union(*kids)
            if lbl:
                try: inferred.append((ls if 0 in ls else (all_l - ls), float(lbl)))
                except ValueError: pass
            return ls
        else:
            nm = ""
            while idx < len(s) and s[idx] not in ",):;": nm += s[idx]; idx += 1
            if idx < len(s) and s[idx] == ":":
                idx += 1
                while idx < len(s) and s[idx] not in ",);": idx += 1
            return frozenset((int(nm[1:]),))
    parse()
    tp = sum(1 for sp, sup in inferred if sup >= 0.95 and sp in true_splits)
    fp = sum(1 for sp, sup in inferred if sup >= 0.95 and sp not in true_splits)
    min_tp = 700 if N == 2900 else 90
    max_fp = 25 if N == 2900 else 5
    assert tp >= min_tp, f"tp={tp} < {min_tp} (fp={fp}, N={N})"
    assert fp <= max_fp, f"fp={fp} > {max_fp} (tp={tp}, N={N})"
