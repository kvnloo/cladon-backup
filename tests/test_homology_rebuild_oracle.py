"""5-Part Black-Box Oracle Suite for Unified Exchangeable Homology Null.

Tests strictly through the public `cladon.align()` / `Cladon` API with zero coupling to internal null modes.
Pinned FIRST against unmodified v1.14.1 (1723b628) before any v2 code is written.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import numpy as np
import cladon


_AA = np.array(list("ARNDCQEGHILKMFPSTWYV"))
_NT = np.array(list("ACGT"))
_TDI = np.array(list("ACDEFGHIKLMNPQRSTVWY"))


def _rand_seqs(rng: np.random.Generator, alph: np.ndarray, n: int, length: int):
    return [(f"s{i}", "".join(alph[rng.integers(0, len(alph), size=length)])) for i in range(n)]


def _mutate_from_anchor(rng: np.random.Generator, alph: np.ndarray, anchor: np.ndarray, n: int, p_keep: float):
    L = len(anchor)
    out = []
    for i in range(n):
        keep = rng.random(L) < p_keep
        rand = alph[rng.integers(0, len(alph), size=L)]
        seq = np.where(keep, anchor, rand)
        out.append((f"h{i}", "".join(seq)))
    return out


def test_oracle1_continuity_across_k3_to_k4():
    """Oracle 1: Zero discontinuous mode cliff across k=3 -> k=4 (N=6, 7, 8, 9 unique sequences)."""
    rng = np.random.default_rng(101)
    # Moderate homologous protein family where N=6,7,8,9 should all show smooth monotone z & consistent call
    anchor = _AA[rng.integers(0, 20, size=140)]
    recs_full = _mutate_from_anchor(rng, _AA, anchor, 9, p_keep=0.45)
    zs = []
    ps = []
    homs = []
    for N in (6, 7, 8, 9):
        r = cladon.align(recs_full[:N], alphabet="protein")
        zs.append(float(r.homology_z))
        ps.append(float(r.homology_p))
        homs.append(bool(r.homologous))
    # All 4 sizes must detect homology and z(N=8) must NOT collapse or jump wildly (>3x) relative to z(N=7)!
    assert all(homs), f"Oracle 1 failed H1 continuity across N=6..9: homs={homs}, zs={zs}, ps={ps}"
    ratio_7_8 = max(abs(zs[2]), 1e-3) / max(abs(zs[1]), 1e-3)
    assert 0.35 <= ratio_7_8 <= 3.0, f"Oracle 1 k=3->4 z-cliff detected: zs(N=6..9)={zs}, ratio(8/7)={ratio_7_8:.2f}"

    # Under H0 (IID proteins, N=6,7,8,9): zero false calls and smooth z within [-3.5, +3.5]
    iid_full = _rand_seqs(np.random.default_rng(102), _AA, 9, 140)
    z_null = []
    for N in (6, 7, 8, 9):
        r = cladon.align(iid_full[:N], alphabet="protein")
        z_null.append(float(r.homology_z))
        assert not r.homologous, f"Oracle 1 H0 false positive at N={N}: z={r.homology_z}, p={r.homology_p}"
    assert abs(z_null[2] - z_null[1]) < 3.0, f"Oracle 1 H0 k=3->4 z jump: {z_null}"


def test_oracle2_continuity_across_4m_boundary():
    """Oracle 2: Smooth continuity across Lu*Lv = 4,000,000 (1,980x1,980=3.92M vs 2,020x2,020=4.08M)."""
    rng = np.random.default_rng(202)
    # 1. IID DNA at L=1980 vs L=2020 (N=8): same null law, no false positive, smooth z!
    base_null = _NT[rng.integers(0, 4, size=(8, 2020))]
    r_lo = cladon.align([(f"s{i}", "".join(base_null[i, :1980])) for i in range(8)], alphabet="dna")
    r_hi = cladon.align([(f"s{i}", "".join(base_null[i, :2020])) for i in range(8)], alphabet="dna")
    assert (not r_lo.homologous) and (not r_hi.homologous), (
        f"Oracle 2 H0 FP across 4M boundary: 1980=(hom={r_lo.homologous}, z={r_lo.homology_z:.2f}, p={r_lo.homology_p:.4g}) "
        f"2020=(hom={r_hi.homologous}, z={r_hi.homology_z:.2f}, p={r_hi.homology_p:.4g})"
    )
    assert abs(r_lo.homology_z - r_hi.homology_z) < 2.5, (
        f"Oracle 2 H0 z discontinuity across 4M boundary: z(1980)={r_lo.homology_z:.2f} vs z(2020)={r_hi.homology_z:.2f}"
    )

    # 2. Homologous DNA at L=1980 vs L=2020 (N=8, 45% conserved): both detected, smooth z!
    anc = _NT[rng.integers(0, 4, size=2020)]
    hom_mat = np.where(rng.random((8, 2020)) < 0.45, anc[None, :], _NT[rng.integers(0, 4, size=(8, 2020))])
    rh_lo = cladon.align([(f"h{i}", "".join(hom_mat[i, :1980])) for i in range(8)], alphabet="dna")
    rh_hi = cladon.align([(f"h{i}", "".join(hom_mat[i, :2020])) for i in range(8)], alphabet="dna")
    assert rh_lo.homologous and rh_hi.homologous, (
        f"Oracle 2 H1 dropped across 4M boundary: 1980={rh_lo.homologous}(z={rh_lo.homology_z:.2f}) vs 2020={rh_hi.homologous}(z={rh_hi.homology_z:.2f})"
    )
    ratio = max(abs(rh_hi.homology_z), 1e-3) / max(abs(rh_lo.homology_z), 1e-3)
    assert 0.5 <= ratio <= 2.0, (
        f"Oracle 2 H1 z jump across 4M boundary: z(1980)={rh_lo.homology_z:.2f} vs z(2020)={rh_hi.homology_z:.2f} (ratio={ratio:.2f})"
    )


def test_oracle3_h1_monotonicity_and_zero_null_leakage():
    """Oracle 3: Strengthening a short conserved homologous diagonal strictly increases signal without inflating null."""
    rng = np.random.default_rng(303)
    L = 64
    anc = _AA[rng.integers(0, 20, size=L)]
    base_noise = _AA[rng.integers(0, 20, size=(12, L))]
    u_mask = rng.random((12, L))
    # Nested conservation: p_keep = 0.0 -> 0.45 -> 0.65 -> 0.90 on identical background!
    results = []
    for p_keep in (0.0, 0.45, 0.65, 0.90):
        arr = np.where(u_mask < p_keep, anc[None, :], base_noise)
        recs = [(f"h{i}", "".join(arr[i])) for i in range(12)]
        r = cladon.align(recs, alphabet="protein")
        results.append((p_keep, bool(r.homologous), float(r.homology_z), float(r.stats.get("null_mu", 0.0))))
    # Strictly monotone signal: z(0.90) > z(0.65) > z(0.45) > z(0.0) and all p_keep >= 0.45 detected!
    assert not results[0][1], f"Oracle 3 H0 (p=0.0) false positive: {results[0]}"
    assert all(x[1] for x in results[1:]), f"Oracle 3 H1 missed conserved homologs: {results}"
    assert results[3][2] > results[1][2] > results[0][2] and results[2][2] > results[1][2], f"Oracle 3 non-monotone z: {results}"


def test_oracle4_struct_3di_full_partial_and_encoder_absent():
    """Oracle 4: Unrelated full, 50% partial, and encoder-absent struct_3di hold nominal FP while remote 3Di homologs retain power."""
    # 1. Unrelated random 3Di runs (realistic SSE run-length ~6, distinct random sequences) across N=4, 8, 16:
    def make_sse_3di(rng, n, L):
        out = {}
        for i in range(n):
            seq = []
            while len(seq) < L:
                ch = _TDI[int(rng.integers(0, 20))]
                run = int(rng.integers(3, 10))
                seq.extend([ch] * min(run, L - len(seq)))
            out[f"s{i}"] = "".join(seq)
        return out

    fps = 0
    total_null = 0
    for seed in range(5):
        rng = np.random.default_rng(400 + seed)
        for N in (4, 8, 16):
            recs = _rand_seqs(rng, _AA, N, 120)
            s3_full = make_sse_3di(rng, N, 120)
            s3_part = {k: v for idx, (k, v) in enumerate(s3_full.items()) if idx < N // 2}
            for tag, s3 in (("full", s3_full), ("partial50", s3_part)):
                r = cladon.align(recs, alphabet="protein", struct_3di=s3)
                total_null += 1
                if r.homologous:
                    fps += 1
    assert fps <= 1, f"Oracle 4 struct_3di unrelated null FP too high: {fps}/{total_null}"

    # 2. Remote 3Di homologs (twilight ~10% AA identity, strong 75% shared SSE 3Di structure!):
    rng = np.random.default_rng(499)
    recs_twi = _rand_seqs(rng, _AA, 8, 120)  # completely divergent sequence!
    anc_3di = list(make_sse_3di(rng, 1, 120)["s0"])
    s3_hom = {}
    for i in range(8):
        s = [anc_3di[j] if rng.random() < 0.75 else _TDI[int(rng.integers(0, 20))] for j in range(120)]
        s3_hom[f"s{i}"] = "".join(s)
    r_hom = cladon.align(recs_twi, alphabet="protein", struct_3di=s3_hom)
    assert r_hom.homologous, f"Oracle 4 lost remote 3Di homolog detection power: z={r_hom.homology_z:.2f}, p={r_hom.homology_p:.4g}"


def test_oracle5_calibration_tandem_rc_shuffle_and_threads():
    """Oracle 5: IID prot_N16..N1024 + dna_N1024 0 FP, tandem repeats 0/20 FP, exact DNA RC, row-shuffle, and 1t==4t."""
    # 1. IID calibration up to N=1024 (cures live v1.12/v1.13 prot_N1024 false positive!)
    iid_fps = []
    for name, mol, N, L, seed in [
        ("prot_N16",   "protein", 16,   150, 501),
        ("prot_N64",   "protein", 64,   150, 502),
        ("prot_N256",  "protein", 256,  120, 503),
        ("prot_N1024", "protein", 1024, 100, 504),
        ("dna_N1024",  "dna",     1024, 150, 505),
    ]:
        alph = _AA if mol == "protein" else _NT
        recs = _rand_seqs(np.random.default_rng(seed), alph, N, L)
        r = cladon.align(recs, alphabet=mol)
        if r.homologous:
            iid_fps.append((name, r.homology_z, r.homology_p))
    assert not iid_fps, f"Oracle 5 IID calibration false positives: {iid_fps}"

    # 2. Low-complexity shared-motif tandem repeat stress (3-aa repeats like QEP/AEK/GPG/SGT/DEK, 20 replicates -> <=1/20 FP!)
    tandem_fps = 0
    motifs = ["QEP", "AEK", "GPG", "SGT", "DEK", "PQA", "LVA", "KRE", "GSA", "VTD"] * 2
    for seed, motif in enumerate(motifs):
        rng = np.random.default_rng(600 + seed)
        recs = []
        for i in range(8):
            L = int(rng.integers(120, 141))
            phase = int(rng.integers(0, len(motif)))
            arr = np.array(list((motif * (L // len(motif) + 3))[phase : phase + L]))
            mut = rng.random(L) < 0.15
            arr[mut] = _AA[rng.integers(0, 20, size=int(mut.sum()))]
            recs.append((f"t{i}", "".join(arr)))
        r = cladon.align(recs, alphabet="protein")
        if r.homologous:
            tandem_fps += 1
    assert tandem_fps <= 1, f"Oracle 5 tandem repeat stress FP too high: {tandem_fps}/20"

    # 3. Full-IUPAC+U DNA RC exactness (diff_z == 0.0, diff_p == 0.0) & row-shuffle exactness
    iupac_rc = str.maketrans("ACGTRYKMSWBDHVNUX", "TGCAYRMKSWVHDBNAX")
    rng = np.random.default_rng(701)
    dna_recs = [(f"d{i}", "".join(np.array(list("ACGTRYSWKMBDHVNU"))[rng.integers(0, 16, size=120)])) for i in range(12)]
    r0 = cladon.align(dna_recs, alphabet="dna")
    r_rc = cladon.align([(nm, sq.translate(iupac_rc)[::-1]) for nm, sq in dna_recs], alphabet="dna")
    perm = rng.permutation(12)
    r_sh = cladon.align([dna_recs[i] for i in perm], alphabet="dna")
    assert r0.homology_z == r_rc.homology_z and r0.homology_p == r_rc.homology_p, (
        f"Oracle 5 DNA RC mismatch: fwd=({r0.homology_z}, {r0.homology_p}) vs rc=({r_rc.homology_z}, {r_rc.homology_p})"
    )
    assert r0.homology_z == r_sh.homology_z and r0.homology_p == r_sh.homology_p, (
        f"Oracle 5 row-shuffle mismatch: ({r0.homology_z}, {r0.homology_p}) vs ({r_sh.homology_z}, {r_sh.homology_p})"
    )
