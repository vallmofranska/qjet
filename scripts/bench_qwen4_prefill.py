"""Compare Qwen4 prefill kernels with fixed inputs and per-chunk top-20 logprob hashes.

Use the same chunk sizes across runs. Each call includes one vocabulary
projection and a host sync. HTTP scheduling and MTP are excluded.
"""
import argparse
import hashlib
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine/python"))
from q27lib import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--chunks", nargs="+", type=int, default=[768, 1536, 2048, 3072, 4096])
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.tokens < 16 or args.repeat < 1 or not all(1 <= c <= 8192 for c in args.chunks):
        parser.error("Use at least 16 tokens, positive repeats and chunks of 1..8192")
    os.environ.update(QWEN4_SPEC="none", MAX_SEQS="1", VISION="off")
    os.environ.setdefault("QWEN4_IDX_DTYPE", "fp8")
    os.environ.setdefault("QWEN4_PLE_IO", "ram")
    ids = random.Random(42).choices(range(100, 30000), k=args.tokens)
    engine = Engine(args.model, max_tokens=args.tokens + 64, prefill_chunk=max(args.chunks), kv_dtype="nvfp4")
    try:
        engine.forward_last_topk(ids[:max(args.chunks)])
        for chunk in args.chunks:
            samples = []
            reference = None
            for _ in range(args.repeat):
                engine.reset()
                start = time.perf_counter()
                scores = [engine.forward_last_topk(ids[i:i + chunk]) for i in range(0, len(ids), chunk)]
                samples.append(time.perf_counter() - start)
                if reference is not None and scores != reference:
                    raise RuntimeError(f"Non-repeatable scores with chunk {chunk}")
                reference = scores
            digest = hashlib.sha256(repr(reference).encode()).hexdigest()[:16]
            print(f"chunk={chunk} tok/s={len(ids) / statistics.median(samples):.0f} hash={digest}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
