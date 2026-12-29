#!/usr/bin/env python3
"""Replay a Hive2 load captured by hive_load.py --capture: the same prompts, from the same seats, at the same pace.

A live Hive2 run never repeats: every turn depends on the replies before it. A replay sends the recorded requests
instead:
- Each seat sends its own requests in order, one at a time, as Hive2 did.
- Between two requests a seat waits as long as the recorded seat did between the end of one and the start of the
  next (the harness's own work: building the prompt, running code). Without that wait the load is a closed loop.
- Prompts and their prefixes are identical, so the prefix cache sees what it saw live.

The outputs are new. With --sampling seeded (default) every request keeps its temperature and gets a fixed seed
(the recorded request id). Compare hashes by request ID as well as the aggregate. Different schedules and
prefix-cache hits can change outputs even with seeded sampling. Use bench_qwen4_lanes.py for fixed batches.

    python scripts/hive_replay.py --capture bench/results/hive/<run>/capture.jsonl.gz --serve --lib <dll> --label A

Standard library only. Reuses hive_load.py's server start.
"""

import argparse
import gzip
import hashlib
import http.client
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hive_load as hl  # noqa: E402


def load_capture(capture, requests_log):
    """Per seat: [(id, body, gap_before_s)] in order. The gaps come from the run's requests.jsonl."""
    timing = {}
    if requests_log and Path(requests_log).exists():
        for line in open(requests_log, encoding="utf-8"):
            try:
                r = json.loads(line)
                timing[r["id"]] = (r["t0"], r["total_s"])
            except (ValueError, KeyError):
                pass
    seats = {}
    for line in gzip.open(capture, "rt", encoding="utf-8"):
        try:
            c = json.loads(line)
        except ValueError:
            break  # (a capture cut off mid-line by a killed proxy: keep what came before)
        if c.get("seat") is None:  # (Hive2's warm-up probe, not a seat's turn)
            continue
        seats.setdefault(c["seat"], []).append(c)
    plan = {}
    for seat, cs in seats.items():
        cs.sort(key=lambda c: c["t"])
        out, prev_end = [], None
        for c in cs:
            t0, total = timing.get(c["id"], (c["t"], None))
            gap = max(0.0, t0 - prev_end) if prev_end is not None else 0.0
            out.append((c["id"], c["body"], gap, t0))
            prev_end = t0 + total if total is not None else None
        plan[seat] = out
    return plan


class Replay:
    def __init__(self, a, plan, base):
        self.a, self.plan = a, plan
        self.u = urlsplit(base)
        self.lock = threading.Lock()
        self.records = []
        self.inflight = 0
        self.t_zero = None

    def body_for(self, rid, body):
        b = dict(body)
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
        b.pop("id_slot", None)
        if self.a.sampling == "seeded":
            b["seed"] = rid
        elif self.a.sampling == "greedy":
            b["temperature"] = 0
            b["seed"] = rid
        return b

    def send(self, seat, rid, body):
        raw = json.dumps(self.body_for(rid, body)).encode()
        with self.lock:
            self.inflight += 1
            inflight = self.inflight
        t0 = time.time()
        rec = {"id": rid, "seat": seat, "t0": t0, "inflight": inflight}
        text, usage, finish, first = [], None, None, None
        c = http.client.HTTPConnection(self.u.hostname, self.u.port, timeout=self.a.timeout)
        try:
            c.request("POST", "/v1/chat/completions", body=raw, headers={"Content-Type": "application/json"})
            r = c.getresponse()
            rec["status"] = r.status
            if r.status != 200:
                rec["error"] = r.read()[:300].decode("utf-8", "replace")
            else:
                buf = b""
                while chunk := r.read1(65536):
                    buf += chunk
                    events, buf = sse_split(buf)
                    for j in events:
                        if j.get("error"):
                            rec["error"] = str(j["error"])[:300]
                        for ch in j.get("choices") or []:
                            d = ch.get("delta") or {}
                            piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                            if piece:
                                first = first or time.time()
                                text.append(piece)
                            finish = ch.get("finish_reason") or finish
                        usage = j.get("usage") or usage
                if not finish or not usage:
                    rec.setdefault("error", "Incomplete stream: missing finish reason or usage")
        except (OSError, http.client.HTTPException) as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            c.close()
            with self.lock:
                self.inflight -= 1
        out = "".join(text)
        rec.update(total_s=time.time() - t0, ttft_s=(first - t0) if first else None, finish=finish,
                   out_sha=hashlib.sha256(out.encode()).hexdigest()[:16])
        if usage:
            rec.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                       cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        with self.lock:
            self.records.append(rec)
        return rec

    def seat_loop(self, seat, items):
        n = 0
        for rid, body, gap, _ in items:
            if self.stop_at and time.time() >= self.stop_at:
                return
            if n:  # (the first request of each seat starts at its recorded offset instead)
                time.sleep(gap * self.a.gap_scale)
            self.send(seat, rid, body)
            n += 1

    def run(self):
        t_first = min(items[0][3] for items in self.plan.values())
        self.t_zero = time.time()
        self.stop_at = self.t_zero + self.a.limit if self.a.limit else None
        threads = []
        for seat, items in sorted(self.plan.items()):
            delay = (items[0][3] - t_first) * self.a.gap_scale

            def go(seat=seat, items=items, delay=delay):
                time.sleep(delay)
                self.seat_loop(seat, items)

            th = threading.Thread(target=go, daemon=True)
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
        return time.time() - self.t_zero


def sse_split(buf):
    out = []
    while True:
        i = buf.find(b"\n\n")
        if i == -1:
            return out, buf
        block, buf = buf[:i], buf[i + 2:]
        data = b"\n".join(l[5:].lstrip() for l in block.splitlines() if l.startswith(b"data:"))
        if data and data.strip() != b"[DONE]":
            try:
                out.append(json.loads(data))
            except ValueError:
                pass


def metrics_or_empty(base):
    try:
        return hl.metrics(base)
    except (OSError, ValueError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True, type=Path, help="capture.jsonl.gz from hive_load.py --capture")
    ap.add_argument("--requests", type=Path, help="that run's requests.jsonl (default: next to the capture)")
    up = ap.add_mutually_exclusive_group(required=True)
    up.add_argument("--serve", action="store_true")
    up.add_argument("--upstream")
    ap.add_argument("--label", default="replay")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sampling", choices=("seeded", "greedy", "recorded"), default="seeded")
    ap.add_argument("--gap-scale", type=float, default=1.0, help="x the recorded waits (0: closed loop)")
    ap.add_argument("--limit", type=float, help="stop starting requests after this many seconds")
    ap.add_argument("--skip-per-seat", type=int, default=0, help="omit the first N turns per seat before replay")
    ap.add_argument("--max-per-seat", type=int, help="replay up to N requests per seat after skipping")
    ap.add_argument("--skip", type=float, default=60.0, help="seconds left out of the steady-state numbers")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--package", type=Path, default=hl.PACKAGE)
    ap.add_argument("--local-frontend", action="store_true", help="Run the checkout's server with the package Python")
    ap.add_argument("--check-agent", action="store_true", help="Check tools and retrieval after measuring a local replay")
    ap.add_argument("--lib")
    ap.add_argument("--preset", choices=sorted(hl.PRESETS), default="beta")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--server-port", type=int, default=8095)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--gpu-busy-mib", type=int, default=3000)
    ap.add_argument("--allow-busy-gpu", action="store_true")
    a = ap.parse_args()
    if a.check_agent and not a.serve:
        ap.error("--check-agent requires --serve")

    plan = load_capture(a.capture, a.requests or a.capture.with_name("requests.jsonl"))
    if a.skip_per_seat < 0 or (a.max_per_seat is not None and a.max_per_seat < 1):
        ap.error("skip-per-seat must be nonnegative and max-per-seat must be positive")
    plan = {seat: items[a.skip_per_seat:][:a.max_per_seat] for seat, items in plan.items()
            if len(items) > a.skip_per_seat}
    if not plan:
        ap.error("no requests left to replay")
    n = sum(len(v) for v in plan.values())
    out = a.out or hl.ROOT / "bench" / "results" / "hive" / f"{time.strftime('%Y%m%d-%H%M%S')}-replay-{a.label}"
    out.mkdir(parents=True, exist_ok=True)
    hl.log(f"{n} requests from {len(plan)} seats; results in {out}")

    # The server: hive_load.Run's start, without Hive2 and the proxy.
    run = hl.Run(argparse.Namespace(out=str(out), label=a.label, fake=False, upstream=a.upstream, serve=a.serve,
                                    package=a.package, local_frontend=a.local_frontend, lib=a.lib, preset=a.preset, env=a.env,
                                    server_port=a.server_port, load_timeout=a.load_timeout,
                                    gpu_busy_mib=a.gpu_busy_mib, allow_busy_gpu=a.allow_busy_gpu))
    try:
        run.start_upstream()
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        cfg.update(requests=n, seats=len(plan), qjet_rev=hl.git_rev(hl.ROOT), server_env=getattr(run, "server_env", None))
        if a.lib:
            cfg["lib_sha256"] = hl.sha256(a.lib)
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        m0 = metrics_or_empty(run.upstream)
        rp = Replay(a, plan, run.upstream)
        stopper = threading.Event()
        gpu_samples, srv_samples = [], []

        def watch():
            while not stopper.wait(10):
                g = hl.gpu()
                if g:
                    gpu_samples.append(g)
                ms = metrics_or_empty(run.upstream)
                if ms:
                    srv_samples.append(ms)
                hl.log(f"in flight {rp.inflight:>2} · running {ms.get('q27:num_requests_running', '?')} "
                       f"waiting {ms.get('q27:num_requests_waiting', '?')} · done {len(rp.records)}/{n}")

        threading.Thread(target=watch, daemon=True).start()
        wall = rp.run()
        stopper.set()
        m1 = metrics_or_empty(run.upstream)
        if a.check_agent:
            from hive_checks import check_agent
            try:
                checks = check_agent(run.upstream)
            except Exception as exc:
                checks = {"error": str(exc)}
            (out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    finally:
        hl.kill_tree(run.procs.get("server"))

    recs = sorted(rp.records, key=lambda r: r["id"])
    with open(out / "replay.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    d = {k.split(":", 1)[1]: m1.get(k, 0) - m0.get(k, 0) for k in hl.COUNTERS if k in m1}
    steady = [r for r in recs if r["t0"] - rp.t_zero >= a.skip]
    t_lo = rp.t_zero + a.skip
    t_hi = max((r["t0"] + r["total_s"] for r in recs), default=t_lo)
    steady_s = max(1e-9, t_hi - t_lo)
    overlap = sum(max(0.0, min(r["t0"] + r["total_s"], t_hi) - max(r["t0"], t_lo)) for r in recs)
    rates = [r["completion_tokens"] / (r["total_s"] - r["ttft_s"]) for r in steady
             if (r.get("completion_tokens") or 0) > 1 and r.get("ttft_s") and r["total_s"] > r["ttft_s"]]
    digest = hashlib.sha256("".join(f"{r['id']}:{r['out_sha']}\n" for r in recs).encode()).hexdigest()[:16]
    s = {
        "label": a.label, "requests": len(recs), "errors": sum(1 for r in recs if r.get("error")),
        "requests_per_min": round(len(recs) * 60 / wall, 2),
        "gpu_peak_mib": max((g["mem_mib"] for g in gpu_samples if g.get("mem_mib")), default=None),
        "inflight_peak": max((r["inflight"] for r in recs), default=0),
        "length_stops": sum(r.get("finish") == "length" for r in recs),
        "wall_s": round(wall, 1), "sampling": a.sampling, "gap_scale": a.gap_scale,
        "generated_tok_s": round(d.get("generation_tokens_total", 0) / wall, 1),
        "prefilled_tok_s": round(d.get("prefill_tokens_total", 0) / wall, 1),
        "cache_hit": round(d["cached_tokens_total"] / d["prompt_tokens_total"], 3)
        if d.get("prompt_tokens_total") else None,
        "generated_tokens": d.get("generation_tokens_total"), "prefilled_tokens": d.get("prefill_tokens_total"),
        "preemptions": d.get("preemptions_total"),
        "busy": round(d.get("engine_busy_seconds_total", 0) / wall, 3),
        "running_mean": round(statistics.fmean(ms["q27:num_requests_running"] for ms in srv_samples
                                               if "q27:num_requests_running" in ms), 2)
        if any("q27:num_requests_running" in ms for ms in srv_samples) else None,
        "waiting_mean": round(statistics.fmean(ms["q27:num_requests_waiting"] for ms in srv_samples
                                               if "q27:num_requests_waiting" in ms), 2)
        if any("q27:num_requests_waiting" in ms for ms in srv_samples) else None,
        "steady_generated_tok_s": round(sum(r.get("completion_tokens") or 0 for r in steady) / steady_s, 1),
        "inflight_mean": round(overlap / steady_s, 2),
        "ttft_p50": hl.pct([r.get("ttft_s") for r in steady], 0.5),
        "ttft_p95": hl.pct([r.get("ttft_s") for r in steady], 0.95),
        "decode_tok_s_p50": round(hl.pct(rates, 0.5), 1) if rates else None,
        "output_hash": digest,
        "gpu_power_w": round(statistics.fmean(g["power_w"] for g in gpu_samples if g.get("power_w")), 1)
        if any(g.get("power_w") for g in gpu_samples) else None,
    }
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    if a.check_agent and (not checks.get("tool_call") or not checks.get("tool_result") or
                          any(checks[str(n)]["correct"] != n for n in (8, 16, 32))):
        return 1
    return 1 if s["errors"] or (a.limit is None and len(recs) != n) else 0


if __name__ == "__main__":
    sys.exit(main())
