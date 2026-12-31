"""Glimmer's prefill attention over an FP8, a mixed and an NVFP4 KV cache against FP64 attention over the stored values.
numpy only: the library takes host arrays."""

import ctypes
import os

import numpy as np
import pytest

import q27lib

H, G, D = 32, 2, 128
BF16, FP8, NVFP4 = 0, 1, 2
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
_b = np.arange(128)
E4M3 = np.where(_b >> 3 == 0, (_b & 7) / 8 * 2.**-6, (1 + (_b & 7) / 8) * 2.**((_b >> 3) - 7.))[:127]


@pytest.fixture(scope="module")
def lib():
    path = q27lib.env("QJET_LIB")
    if path and not os.path.isdir(path):
        path = os.path.dirname(path)
    path = os.path.join(path or q27lib._DEFAULT_DIR, q27lib._file_name("glimmer"))
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    lib = ctypes.CDLL(path)
    for name in ("q27t_glimmer_prefill_attention", "q27_last_error"):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = q27lib.SIGNATURES[name]
    return lib


def nearest(x, table):
    """Codes of the nearest table values, ties to the even code."""
    i = np.clip(np.searchsorted(table, x), 1, len(table) - 1)
    lo, hi = x - table[i - 1], table[i] - x
    return np.where((lo < hi) | ((lo == hi) & (i % 2 == 1)), i - 1, i)


def store(x, kind):
    """Rows as the cache holds them, and their values."""
    if kind == FP8:
        c = nearest(np.abs(x), E4M3)
        return (c | (x < 0) << 7).astype(np.uint8), np.sign(x) * E4M3[c]
    b = x.reshape(-1, D // 16, 16)
    s = nearest(np.abs(b).max(-1) / 6, E4M3)
    sf = E4M3[s][..., None]
    c = nearest(np.abs(b) / np.where(sf > 0, sf, 1), E2M1[:8]) | (b < 0) << 3
    codes = c.reshape(-1, D)
    rows = np.concatenate([codes[:, ::2] | codes[:, 1::2] << 4, s], 1).astype(np.uint8)
    return rows, (E2M1[c] * sf).reshape(-1, D)


def data(n, seed):
    """Queries near some of the keys, so that attention has peaks as well as a flat part."""
    r = np.random.default_rng(seed)
    k = r.normal(size=(n, G, D)) * np.exp(r.normal(size=(1, G, D)) * .5)
    v = r.normal(size=(n, G, D)) * np.exp(r.normal(size=(n, G, 1)) * .5)
    pick = (r.random((n, H)) * (np.arange(n)[:, None] + 1)).astype(int)
    q = k[pick, np.arange(H) // (H // G)] * r.uniform(0, 1, (n, H, 1)) + r.normal(size=(n, H, D)) * .7
    return q.astype(np.float32), k, v, r.normal(size=(n, H, D)).astype(np.float32)


def run(lib, q, gate, T, pos0, k, v, kt, vt, fast):
    q, gate = np.ascontiguousarray(q), np.ascontiguousarray(gate)
    out = np.empty((T, H, D), np.uint16)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    rc = lib.q27t_glimmer_prefill_attention(p(q), p(gate), T, pos0, p(k), p(v), k.nbytes, v.nbytes, kt, vt, fast, p(out))
    assert rc == 0, lib.q27_last_error()
    return out


def values(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def reference(q, gate, pos0, k, v):
    T, n = len(q), len(k)
    out = np.empty((T, H, D))
    mask = np.arange(n)[None] > pos0 + np.arange(T)[:, None]
    for h in range(H):
        s = q[:, h].astype(np.float64) @ k[:, h // (H // G)].T / np.sqrt(D)
        s[mask] = -np.inf
        p = np.exp(s - s.max(1, keepdims=True))
        out[:, h] = p @ v[:, h // (H // G)] / p.sum(1, keepdims=True) / (1 + np.exp(-gate[:, h].astype(np.float64)))
    return out


KINDS = {"fp8": (FP8, FP8, .03), "mixed": (FP8, NVFP4, .05), "nvfp4": (NVFP4, NVFP4, .12)}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("pos0,T", [(0, 64), (37, 200), (960, 130), (1500, 301), (4000, 97)])
def test_prefill_attention(lib, kind, pos0, T):
    kt, vt, tol = KINDS[kind]
    n = pos0 + T
    q, k, v, gate = data(n, n)
    q, gate = q[pos0:], gate[pos0:]
    (kr, kx), (vr, vx) = store(k.reshape(-1, D), kt), store(v.reshape(-1, D), vt)
    ref = reference(q, gate, pos0, kx.reshape(n, G, D), vx.reshape(n, G, D))
    err = lambda u: np.linalg.norm(values(u) - ref) / np.linalg.norm(ref)
    exact, fast = (run(lib, q, gate, T, pos0, kr, vr, kt, vt, f) for f in (0, 1))
    print(f"{kind} {pos0}+{T}: BF16 MMAs {err(exact):.4f}, fast {err(fast):.4f}")
    assert err(exact) < .012 and err(fast) < tol
    assert not np.array_equal(exact, fast)
    # A prefill cut anywhere gives the same rows.
    cut = T // 3 + 1
    m = (pos0 + cut) * G
    a = run(lib, q[:cut], gate[:cut], cut, pos0, kr[:m], vr[:m], kt, vt, 1)
    b = run(lib, q[cut:], gate[cut:], T - cut, pos0 + cut, kr, vr, kt, vt, 1)
    assert np.array_equal(np.concatenate([a, b]), fast)
