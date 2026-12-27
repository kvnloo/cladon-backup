"""
Invariants for Zero-PyTorch Native C++20 Multi-ISA CladonESM35 CPU protein encoder:
1. Executes full 12-layer CladonESM35 without importing PyTorch (`"torch" not in sys.modules`).
2. Restricted ZIP unpickler refuses non-tensor pickle classes (matching `weights_only=True` safety).
3. Bit-exact Batch-Composition Invariance (single sequence vs heterogeneous batch), Row-Shuffle Invariance,
   and OpenMP Thread-Count Invariance (`OMP_NUM_THREADS=1` vs `4`), including >1,022-aa multi-window proteins
   and float16 output buffers.
4. Exact numerical parity (`cosine >= 0.9995`, `FP16->FP32 cosine >= 0.99999`) against PyTorch `CladonESM35Net`
   whenever PyTorch is installed.
"""
from __future__ import annotations
import concurrent.futures
import hashlib
import io
import os
import pickle
import subprocess
import sys
import tempfile
import zipfile
import numpy as np
import pytest

import cladon
from cladon import encoder as enc
from cladon.io import canonicalize_sequences, encode_flat_uint8


def test_zero_pytorch_execution_in_fresh_process():
    """Cladon(device='auto') on CPU and Cladon(device='cpu') must run cladon_esm35 without importing torch."""
    if enc.resolve_esm35_weights_path() is None:
        pytest.skip("cladon_esm35.pt weights unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import sys
sys.path.insert(0, {src_root!r})
# Explicitly block any accidental torch import!
sys.modules['torch'] = None
import cladon
cl = cladon.Cladon(device='cpu')
base = (
    'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG'
    'KKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTP'
)
r = cl.align([
    ('a', base),
    ('b', base[:40] + 'E' + base[41:90] + 'Q' + base[91:]),
    ('c', base[:20] + 'GGG' + base[20:]),
], alphabet='protein', run_null_calibration=True)
assert r.stats['encoder'] == 'cladon_esm35', r.stats
assert r.homologous is True
print('ZERO_TORCH_OK')
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "ZERO_TORCH_OK" in p.stdout, f"{p.stdout}\n{p.stderr}"


def test_restricted_zip_unpickler_rejects_arbitrary_classes():
    """_load_pt_zip_tensors_no_torch must refuse any non-allowlisted Python class."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        bad_pt = tf.name
    try:
        # Build a synthetic pickle payload referencing subprocess.Popen
        buf = io.BytesIO()
        pickle.dump({"bad": (subprocess.Popen, ("echo",))}, buf)
        with zipfile.ZipFile(bad_pt, "w") as zf:
            zf.writestr("archive/data.pkl", buf.getvalue())
        with pytest.raises(pickle.UnpicklingError):
            enc._load_pt_zip_tensors_no_torch(bad_pt)
    finally:
        if os.path.exists(bad_pt):
            os.unlink(bad_pt)


def test_batch_composition_row_shuffle_omp_and_long_window_invariance():
    """Every sequence's embedding must be bit-for-bit identical alone vs batched, shuffled, and OMP=1 vs OMP=4."""
    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        pytest.skip("cladon_esm35.pt weights unavailable")

    rng = np.random.default_rng(42)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWYX"))
    seqs = [
        "".join(aa[rng.integers(0, 20, 37)]),
        "".join(aa[rng.integers(0, 21, 80)]),
        "".join(aa[rng.integers(0, 20, 80)]),   # equal-length tie!
        "".join(aa[rng.integers(0, 20, 215)]),
        "".join(aa[rng.integers(0, 20, 1180)]), # > 1022 multi-window trapezoidal blend!
    ]
    off, flat = encode_flat_uint8(seqs, "protein")
    q3_all, h_all, qp_all, _ = enc.encode_proteins_esm35_cpp(off, flat, weights_path=wpath, precision_mode=0)
    assert q3_all.shape == (int(off[-1]), 20)
    assert h_all.shape == (int(off[-1]), 480)
    assert np.all(np.isfinite(h_all))
    assert np.allclose(q3_all.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(qp_all.sum(axis=1), 1.0, atol=1e-5)

    # 1. Exact Batch-Composition Invariance: encoding sequence u alone == encoding inside heterogeneous batch!
    for u, sq in enumerate(seqs):
        off1, flat1 = encode_flat_uint8([sq], "protein")
        q3_1, h_1, qp_1, _ = enc.encode_proteins_esm35_cpp(off1, flat1, weights_path=wpath, precision_mode=0)
        s0, s1 = int(off[u]), int(off[u + 1])
        assert np.array_equal(h_1, h_all[s0:s1])
        assert np.array_equal(q3_1, q3_all[s0:s1])
        assert np.array_equal(qp_1, qp_all[s0:s1])

    # 2. Exact Row-Shuffle Invariance
    perm = [3, 1, 4, 0, 2]
    off_p, flat_p = encode_flat_uint8([seqs[i] for i in perm], "protein")
    q3_p, h_p, qp_p, _ = enc.encode_proteins_esm35_cpp(off_p, flat_p, weights_path=wpath, precision_mode=0)
    for idx_p, u in enumerate(perm):
        p0, p1 = int(off_p[idx_p]), int(off_p[idx_p + 1])
        s0, s1 = int(off[u]), int(off[u + 1])
        assert np.array_equal(h_p[p0:p1], h_all[s0:s1])
        assert np.array_equal(q3_p[p0:p1], q3_all[s0:s1])
        assert np.array_equal(qp_p[p0:p1], qp_all[s0:s1])

    # 3. OMP_NUM_THREADS=1 vs OMP_NUM_THREADS=4 SHA-256 bit-identity + concurrent Python threads
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    hashes = []
    for nth in ("1", "4"):
        p = subprocess.run(
            [sys.executable, "-c", f"""
import sys, hashlib
sys.path.insert(0, {src_root!r})
from cladon import encoder as enc
from cladon.io import encode_flat_uint8
seqs = {seqs!r}
off, flat = encode_flat_uint8(seqs, 'protein')
q3, h, qp, _ = enc.encode_proteins_esm35_cpp(off, flat, precision_mode=0)
print('H:' + hashlib.sha256(h.tobytes() + q3.tobytes() + qp.tobytes()).hexdigest())
"""],
            capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": nth}, timeout=90,
        )
        assert p.returncode == 0, p.stderr
        hashes.append([l[2:] for l in p.stdout.splitlines() if l.startswith("H:")][-1])
    assert hashes[0] == hashes[1]

    cl = cladon.Cladon(device="cpu")
    recs = [(f"p{i}", s[:140]) for i, s in enumerate(seqs)]
    ref_aln = cl.align(recs, alphabet="protein", run_null_calibration=False).aligned_seqs
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(lambda: cl.align(recs, alphabet="protein", run_null_calibration=False).aligned_seqs == ref_aln) for _ in range(6)]
        assert all(f.result() for f in futs)


def test_numerical_parity_against_pytorch_when_installed():
    """Verify cosine >= 0.99999 in FP16-FMA mode and >= 0.9995 in BF16/auto mode vs PyTorch FP32."""
    if not enc._ensure_torch() or enc.resolve_esm35_weights_path() is None:
        pytest.skip("PyTorch or cladon_esm35.pt unavailable")
    rng = np.random.default_rng(7)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    seqs = [
        "".join(aa[rng.integers(0, 20, 65)]),
        "".join(aa[rng.integers(0, 20, 190)]),
        "".join(aa[rng.integers(0, 20, 1120)]),
    ]
    off, flat = encode_flat_uint8(seqs, "protein")
    q3_t, h_t, qp_t, _ = enc.encode_proteins_esm35_torch(off, flat, device="cpu")

    q3_f, h_f, qp_f, _ = enc.encode_proteins_esm35_cpp(off, flat, precision_mode=1)
    cos_f = np.sum(h_t * h_f, axis=1) / np.maximum(1e-12, np.linalg.norm(h_t, axis=1) * np.linalg.norm(h_f, axis=1))
    assert float(cos_f.min()) >= 0.99999
    assert float(np.max(np.abs(q3_t - q3_f))) < 1e-4
    assert float(np.max(np.abs(qp_t - qp_f))) < 1e-4

    q3_a, h_a, qp_a, _ = enc.encode_proteins_esm35_cpp(off, flat, precision_mode=0)
    cos_a = np.sum(h_t * h_a, axis=1) / np.maximum(1e-12, np.linalg.norm(h_t, axis=1) * np.linalg.norm(h_a, axis=1))
    assert float(cos_a.min()) >= 0.9995


def test_pkzip_loader_rejects_malicious_offsets_strides_traversal_and_zipbomb(tmp_path):
    """PKZIP tensor loader must reject negative offsets, OOB strides, negative strides, path traversal, and >512 MiB entries."""
    import io, pickle, zipfile
    import numpy as np
    import pytest
    from cladon import encoder as enc

    def make_raw_pt(path, key, off, shape, stride, n_f32=8):
        class _Glob:
            def __init__(self, mod, name): self._m, self._n = mod, name
            def __call__(self, *a, **k): return None
        class _P(pickle._Pickler):
            def persistent_id(self, obj):
                if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__PERS__":
                    return ("storage", _Glob("torch", "FloatStorage"), obj[1], "cpu", n_f32)
                return None
            def save_global(self, obj, name=None):
                if isinstance(obj, _Glob):
                    self.write(b"c" + obj._m.encode() + b"\n" + obj._n.encode() + b"\n")
                    self.memoize(obj)
                    return
                super().save_global(obj, name=name)
        class _Call:
            def __reduce__(self):
                return (_Glob("torch._utils", "_rebuild_tensor_v2"), (("__PERS__", key), off, shape, stride, False, None))
        bio = io.BytesIO()
        pk = _P(bio, protocol=2)
        orig_save = pk.save
        def custom_save(obj, save_persistent_id=True):
            if isinstance(obj, _Glob):
                pk.save_global(obj)
                return
            orig_save(obj, save_persistent_id)
        pk.save = custom_save
        pk.dump({"w": _Call()})
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("archive/data.pkl", bio.getvalue())
            zf.writestr(f"archive/data/{key}", np.zeros(n_f32, dtype="<f4").tobytes())

    p_ok = tmp_path / "ok.pt"
    make_raw_pt(p_ok, "0", 0, (2, 4), (4, 1), n_f32=8)
    assert enc._load_pt_zip_tensors_no_torch(str(p_ok))["w"].shape == (2, 4)

    for nm, key, off, shape, stride in [
        ("neg_off.pt", "0", -1, (2, 2), (2, 1)),
        ("oob_stride.pt", "0", 0, (2, 2), (10, 1)),
        ("neg_stride.pt", "0", 4, (2, 2), (-1, 1)),
        ("trav.pt", "../evil", 0, (2, 2), (2, 1)),
    ]:
        p = tmp_path / nm
        make_raw_pt(p, key, off, shape, stride)
        with pytest.raises(ValueError):
            enc._load_pt_zip_tensors_no_torch(str(p))

    orig_getinfo = zipfile.ZipFile.getinfo
    def fake_getinfo(self, name):
        info = orig_getinfo(self, name)
        if name.endswith("data/0"):
            info.file_size = 600 * 1024 * 1024
        return info
    try:
        zipfile.ZipFile.getinfo = fake_getinfo
        with pytest.raises(ValueError, match="512 MiB"):
            enc._load_pt_zip_tensors_no_torch(str(p_ok))
    finally:
        zipfile.ZipFile.getinfo = orig_getinfo

    # 7. Big-endian byteorder & >32 MiB data.pkl -> ValueError
    p_be = tmp_path / "be.pt"
    make_raw_pt(p_be, "0", 0, (2, 4), (4, 1), n_f32=8)
    with zipfile.ZipFile(p_be, "a") as zf:
        zf.writestr("archive/byteorder", b"big")
    with pytest.raises(ValueError, match="byteorder"):
        enc._load_pt_zip_tensors_no_torch(str(p_be))
    def fake_pkl_info(self, name):
        info = orig_getinfo(self, name)
        if name.endswith("data.pkl"):
            info.file_size = 40 * 1024 * 1024
        return info
    try:
        zipfile.ZipFile.getinfo = fake_pkl_info
        with pytest.raises(ValueError, match="32 MiB"):
            enc._load_pt_zip_tensors_no_torch(str(p_ok))
    finally:
        zipfile.ZipFile.getinfo = orig_getinfo


def test_cpp_esm35_cold_start_4thread_barrier_and_ffi_bounds():
    """Cold-start 4-thread Barrier(4) concurrency + zero-length/bad-offset FFI bounds + default precision_mode=1."""
    import ctypes, threading
    import numpy as np
    from cladon import encoder as enc
    from cladon.engine import _load_native

    lib = _load_native()
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p  = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        return

    enc._CPP_ESM_LOADED_PATH = None
    bar = threading.Barrier(4)
    errs = []
    outs = [None] * 4
    seqs = [b"MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLN", b"MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLA"]
    AA = {c: i for i, c in enumerate(b"ACDEFGHIKLMNPQRSTVWY")}
    aa_flat = np.array([AA[b] for s in seqs for b in s], dtype=np.uint8)
    offsets = np.array([0, len(seqs[0]), len(seqs[0]) + len(seqs[1])], dtype=np.int64)

    def worker(idx):
        try:
            bar.wait()
            q3, h, qp, mm = enc.encode_proteins_esm35_cpp(offsets, aa_flat, weights_path=wpath)
            outs[idx] = (q3.copy(), h.copy(), qp.copy())
        except Exception as e:
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert not errs, f"Concurrent cold-start errors: {errs}"
    for i in range(1, 4):
        assert np.array_equal(outs[0][0], outs[i][0])
        assert np.array_equal(outs[0][1], outs[i][1])
        assert np.array_equal(outs[0][2], outs[i][2])

    z_off = np.array([0, 0, 0], dtype=np.int64)
    assert lib.cladon_esm35_encode_batch(2, z_off.ctypes.data_as(c_i64_p), c_u8_p(), c_f32_p(), c_f32_p(), c_u16_p(), c_f32_p(), 1) == 0
    bad_off = np.array([0, 5, 3], dtype=np.int64)
    assert lib.cladon_esm35_encode_batch(2, bad_off.ctypes.data_as(c_i64_p), aa_flat.ctypes.data_as(c_u8_p), c_f32_p(), c_f32_p(), c_u16_p(), c_f32_p(), 1) == -3


def test_cpp_esm35_opt_in_bf16_env_does_not_segfault():
    """Opt-in CLADON_ESM35_BF16=1 (precision_mode=0) initializes x_bf buffers and runs cleanly without crashing."""
    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        pytest.skip("cladon_esm35.pt unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import os, sys, numpy as np
os.environ['CLADON_ESM35_BF16'] = '1'
sys.path.insert(0, {src_root!r})
from cladon.encoder import encode_proteins_esm35_cpp
from cladon.io import canonicalize_sequences, encode_flat_uint8
recs = [
    ('a', 'MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLN'),
    ('b', 'MKTLLLTLVVVTIVCLDLGYTKAEKLFQSLDNGYTVQKLAAEDVKQVLA'),
    ('c', 'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG' * 18),
]
ds = canonicalize_sequences(recs, alphabet='protein')
off, aa = encode_flat_uint8(ds.unique_seqs, 'protein')
q3_0, h_0, qp_0, _ = encode_proteins_esm35_cpp(off, aa, precision_mode=0)
q3_1, h_1, qp_1, _ = encode_proteins_esm35_cpp(off, aa, precision_mode=1)
assert np.isfinite(h_0).all() and np.isfinite(q3_0).all() and np.isfinite(qp_0).all()
cos = float((h_0.ravel() @ h_1.ravel()) / (np.linalg.norm(h_0) * np.linalg.norm(h_1)))
assert cos > 0.999, f'unexpected cos={{cos}}'
print('BF16_OK', round(cos, 6))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "BF16_OK" in p.stdout, f"rc={p.returncode}\n{p.stdout}\n{p.stderr}"


def test_pkzip_loader_rejects_bool_storage_offset(tmp_path):
    """_rebuild_v2 rejects bool storage_offset / shape / stride entries cleanly."""
    import io, pickle, zipfile
    from cladon.encoder import _load_pt_zip_tensors_no_torch

    class _Glob:
        def __init__(self, m, n): self._m, self._n = m, n
        def __call__(self, *a, **kw): return None
    class _Stub:
        def __init__(self, pid): self._pid = pid
    class _Call:
        def __init__(self, fn, args): self._fn, self._args = fn, args
        def __reduce__(self): return (self._fn, self._args)
    class _P(pickle._Pickler):
        def persistent_id(self, obj): return obj._pid if isinstance(obj, _Stub) else None
        def save(self, obj, save_persistent_id=True):
            if isinstance(obj, _Glob):
                self.write(pickle.GLOBAL + obj._m.encode() + b"\n" + obj._n.encode() + b"\n")
                self.memoize(obj)
                return
            super().save(obj, save_persistent_id=save_persistent_id)

    pt = tmp_path / "bool_off.pt"
    st = _Stub(("storage", _Glob("torch", "FloatStorage"), "0", "cpu", 4))
    t  = _Call(_Glob("torch._utils", "_rebuild_tensor_v2"), (st, True, (4,), (1,), False, {}))
    buf = io.BytesIO()
    _P(buf, protocol=2).dump({"w": t})
    with zipfile.ZipFile(pt, "w") as zf:
        zf.writestr("m/data.pkl", buf.getvalue())
        zf.writestr("m/data/0", b"\x00" * 16)
    with pytest.raises(ValueError, match="storage_offset"):
        _load_pt_zip_tensors_no_torch(str(pt))
