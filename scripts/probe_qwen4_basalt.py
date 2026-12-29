"""Read a Qwen4 Basalt v2 type-40 expert and check QJet's native FP4 projection.

Read-only probe for the single-file, v6 expert layout. No model conversion.
Layout reference: https://github.com/jesdga95/basalt/blob/main/docs/model-file.md
"""

import argparse
import ctypes as ct
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine/python"))
from q27lib import call, lib


def read_expert(f, layer, expert, verify):
    magic, version, count, size = struct.unpack("<8sIIQ40x", f.read(64))
    if (magic, version) != (b"BASALTMF", 2) or count > 511 or size != os.fstat(f.fileno()).st_size:
        raise ValueError("Expected a complete single-file Basalt v2 pack")
    sections = {}
    for _ in range(count):
        name, start, length, digest = struct.unpack("<64sQQ32s16x", f.read(128))
        name = name.rstrip(b"\0").decode()
        if name in sections or start < 65536 or start + length > size:
            raise ValueError(f"Invalid section {name}")
        sections[name] = start, length, digest
    for name, (start, length, digest) in sections.items():
        if verify or name in ("meta", "experts.layout"):
            f.seek(start)
            sha = hashlib.sha256()
            while length:
                data = f.read(min(length, 16 << 20))
                if not data:
                    raise EOFError(name)
                sha.update(data)
                length -= len(data)
            if sha.digest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")

    def small(name):
        start, length, _ = sections[name]
        if length > 64 << 20:
            raise ValueError(f"Oversized metadata section {name}")
        f.seek(start)
        return f.read(length)

    meta = json.loads(small("meta"))
    layout = small("experts.layout").decode().splitlines()
    if meta["gguf_kv"]["general.architecture"] != "qwen4exp" or not layout[0].startswith("# experts v6:"):
        raise ValueError("Expected Qwen4 with v6 experts")
    print(meta["name"], "sections", count, "n-gram", meta["tensors"]["per_layer_token_embd.weight"]["type"])
    matrix = 2048 * 512 // 64 * 36
    stride = 3 * matrix + 16
    base, length, _ = sections["experts"]
    expected = [[i, 40, 40, i * 256 * stride, stride] for i in range(40)]
    if length != 40 * 256 * stride or [list(map(int, s.split())) for s in layout[1:]] != expected:
        raise ValueError("Expected 40 layers of 256 type-40 experts with FP32 scale tails")
    if not (0 <= layer < 40 and 0 <= expert < 256):
        raise ValueError("Invalid layer or expert")
    f.seek(base + (layer * 256 + expert) * stride)
    weights = np.frombuffer(f.read(3 * matrix), np.uint8).reshape(3, matrix)
    scales = struct.unpack("<4f", f.read(16))
    if scales[3] != 0 or not all(np.isfinite(s) and s > 0 for s in scales[:3]):
        raise ValueError("Unexpected expert scales")
    return weights, scales[:3]


def repack(raw, n, k):
    """Keep the original E2M1 codes and E4M3 scales, changing only byte order."""
    blocks = raw.reshape(n, k // 64, 36)
    sf = blocks[:, :, :4].reshape(n // 128, 4, 32, k // 64, 4)
    if sf.max() > 126:
        raise ValueError("Invalid E4M3 scale")
    sf = np.ascontiguousarray(sf.transpose(0, 3, 2, 1, 4))
    pairs = blocks[:, :, 4:].reshape(-1, 8)
    codes = np.empty_like(pairs)
    codes[:, :4] = (pairs[:, ::2] & 15) | (pairs[:, 1::2] << 4)
    codes[:, 4:] = (pairs[:, ::2] >> 4) | (pairs[:, 1::2] & 240)
    return codes.reshape(n, k // 2), sf


def check(weights, scales):
    os.environ.setdefault("QJET_LIB", str(ROOT / "engine/build" / ("qwen4.dll" if os.name == "nt" else "libqwen4.so")))
    os.environ["QJET_TEST_REPEAT"] = "0"
    driver = ct.WinDLL("nvcuda") if os.name == "nt" else ct.CDLL("libcuda.so.1")

    def cuda(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned {status}")

    with ExitStack() as stack:
        cuda("cuInit", 0)
        ctx = ct.c_void_p()
        cuda("cuDevicePrimaryCtxRetain", ct.byref(ctx), 0)
        stack.callback(cuda, "cuDevicePrimaryCtxRelease_v2", 0)
        cuda("cuCtxSetCurrent", ctx)

        def alloc(size):
            p = ct.c_void_p()
            cuda("cuMemAlloc_v2", ct.byref(p), ct.c_size_t(size))
            stack.callback(cuda, "cuMemFree_v2", p)
            return p

        def upload(a):
            p = alloc(a.nbytes)
            cuda("cuMemcpyHtoD_v2", p, ct.c_void_p(a.ctypes.data), ct.c_size_t(a.nbytes))
            return p

        ws_size = 64 << 20
        ws = alloc(ws_size)
        rng = np.random.default_rng(42)
        for i, name in enumerate(("gate", "up", "down")):
            n, k = (512, 2048) if i < 2 else (2048, 512)
            raw = weights[i].reshape(n, -1)
            b, sb = repack(raw, n, k)
            w = gguf.dequantize(raw, gguf.GGMLQuantizationType.NVFP4) * scales[i]
            # Exactly representable +/-1 inputs with unit block scales.
            x = rng.choice(np.array([-1, 1], np.float32), size=(32, k))
            a = np.where(x < 0, 10, 2).astype(np.uint8)
            a = a[:, ::2] | (a[:, 1::2] << 4)
            sa = np.full(lib().q27t_sf_bytes(len(x), k // 16), 56, np.uint8)
            ref = x @ w.T
            y = np.empty_like(ref)
            out = alloc(y.nbytes)
            cuda("cuMemsetD8_v2", ws, 0, ct.c_size_t(ws_size))
            call("q27t_skinny_fp4", len(x), n, k, upload(a), upload(sa), upload(b), upload(sb),
                 scales[i], None, 0.0, out, ws, ws_size)
            cuda("cuMemcpyDtoH_v2", ct.c_void_p(y.ctypes.data), out, ct.c_size_t(y.nbytes))
            error = np.linalg.norm(y - ref) / np.linalg.norm(ref)
            print(f"{name}: relative L2 {error:.3g}")
            if not np.isfinite(error) or error > 1e-4:
                raise ValueError(f"{name} does not match the CPU reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--verify", action="store_true", help="Check all section digests before running")
    args = parser.parse_args()
    with args.model.open("rb") as pack:
        check(*read_expert(pack, args.layer, args.expert, args.verify))
