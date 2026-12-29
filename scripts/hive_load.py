#!/usr/bin/env python3
"""Hive2 as a load test for QJet: N seats in throughput mode against one server, measured.

What one run does:
1. A fresh life for Hive2 in <out>/life (or a copy of --seed), never the live hive.
2. The upstream:
   --serve       starts QJet from a package (--package, default llama-swap's qjet-beta) with the build in --lib;
   --upstream    uses a server that is already running;
   --fake        uses Hive2's fake model (test/_fake-model.mjs): no GPU, checks the plumbing.
3. scripts/hive_proxy.py between Hive2 and the server, logging every request (<out>/requests.jsonl).
4. Hive2 with --seats N --speed throughput:
   - core amendments off, no self-restart;
   - HIVE_POOL_TOTAL big enough for full-size reads (24,576 tokens a seat).
5. An objective, then Resume. A watchdog resumes the hive when a seat's operator request or an idle board pauses
   it, and counts those pauses.
6. Every 10 s: QJet /metrics, the proxy's counters, Hive2's stats, nvidia-smi (<out>/samples.jsonl).
7. A warm-up, then the measured window. Everything stops; <out>/summary.json and summary.md hold the numbers.
   The server-side counters (generated, prefilled) are the main numbers.

    python scripts/hive_load.py --fake --seats 32 --warmup 20 --measure 40 --label dry
    python scripts/hive_load.py --serve --lib engine/build/speed-4882304.dll --seats 32 --label pilot32
    python scripts/hive_load.py --serve --preset beta-1m --seats 32 --label hive1m

Standard library only. Windows first (taskkill); the rest is portable.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIVE = Path(r"F:\Mikael\Code\hive\Hive2")
PACKAGE = Path(r"F:\Mikael\llama-server-cuda\engines\qjet-beta")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
QWEN4 = "qwen4-35b-q4xl-qjet-nvfp4-32"  # (the name Hive2 knows: its Qwen pool applies)

# llama-swap's qwen4-35b-q4xl-qjet-nvfp4-32 entry; "beta" adds what its -32-test entry sets.
SERVER_ENV = {
    "HF_HOME": "F:/LLM/huggingface", "WEIGHTS": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "SPEC": "dflash2",
    "KV_DTYPE": "nvfp4", "MAX_SEQS": "32", "MAX_TOKENS": "524288", "PREFILL_CHUNK": "768",
    "WDDM_MARGIN_GIB": "0.3", "QWEN4_PLE_IO": "ram", "SERVED_MODEL_NAME": QWEN4, "PYTHONUTF8": "1",
    "PYTHONUNBUFFERED": "1",
}
PRESETS = {
    "release": {},
    "beta": {"QWEN4_SPEC": "mtp:3", "QWEN4_BATCH_MTP": "1", "QWEN4_BATCH_ROWS": "auto", "BATCH_DECODE": "1"},
}
PRESETS["beta-1m"] = {
    **PRESETS["beta"], "MAX_TOKENS": "1048576", "QWEN4_SSM_DTYPE": "fp16", "QWEN4_QSA_FP8": "1",
    "QWEN4_QSA_WARP_LOAD": "1", "QWEN4_QSA_SCORE_BLOCKS": "64", "QJET_GG_SPLIT_DIV": "4",
    "QWEN4_KV_RAM_GIB": "8", "QJET_KV_RAM_GIB": "0", "QWEN4_EXPERTS_RAM_GIB": "1.5",
    "QWEN4_KV_STAGE_MIB": "64",
}

OBJECTIVE = (
    "Build a small, well-tested JavaScript toolkit in your sandboxes: a CSV parser, a JSON schema validator and a "
    "date formatting module. Split the work into tasks, write the code and its tests, run them, publish the "
    "results, and review and verify each other's work. There is always a next step: when a module passes its "
    "tests, make it faster, cover more edge cases, or start the next module."
)

COUNTERS = ("q27:generation_tokens_total", "q27:prefill_tokens_total", "q27:prompt_tokens_total",
            "q27:cached_tokens_total", "q27:engine_busy_seconds_total", "q27:preemptions_total",
            "q27:requests_total", "q27:batched_steps_total", "q27:spec_verify_calls_total")
HIVE_STATS = ("turns", "tokens", "tokensIn", "budgetRefused", "parseFailures", "invalidActions", "capacity", "errors",
              "retries", "codeRuns", "codeTimeouts")


def log(msg):
    print(f"[hive-load {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get(url, timeout=10):
    with HTTP.open(url, timeout=timeout) as r:
        return r.read()


def get_json(url, timeout=10):
    return json.loads(get(url, timeout))


def post_json(url, data, timeout=30):
    req = urllib.request.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_for(what, probe, timeout, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"{what} exited with {proc.returncode} before it was ready (see its log)")
        try:
            if probe():
                return time.time() - t0
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(1)
    raise SystemExit(f"{what} was not ready after {timeout} s")


def spawn(cmd, log_path, env=None, cwd=None):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    f = open(log_path, "ab")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd, creationflags=flags)


def kill_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        pass


def gpu():
    q = "power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used,temperature.gpu"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10)
        vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
        return {k: float(v) if v.replace(".", "", 1).isdigit() else None
                for k, v in zip(("power_w", "sm_mhz", "mem_mhz", "util", "mem_mib", "temp_c"), vals)}
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def metrics(base):
    out = {}
    for line in get(base + "/metrics").decode().splitlines():
        k, _, v = line.rpartition(" ")
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_rev(path):
    try:
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True)
        return rev.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except OSError:
        return None


def pct(values, p):
    s = sorted(v for v in values if v is not None)
    if not s:
        return None
    return s[min(len(s) - 1, int(round((len(s) - 1) * p)))]


class Run:
    def __init__(self, a):
        self.a = a
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.out = Path(a.out) if a.out else ROOT / "bench" / "results" / "hive" / f"{stamp}-{a.label}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.life = self.out / "life"
        self.procs = {}
        self.server = self.proxy = self.hive = None
        self.holds = []
        self.samples = []

    # ------------------------------------------------------------------ setup

    def start_upstream(self):
        a = self.a
        if a.fake:
            js = (f"import {{ startFakeModel }} from '{(a.hive / 'test' / '_fake-model.mjs').as_uri()}';"
                  "const f = await startFakeModel(); console.log(f.base); setInterval(() => {}, 1 << 30);")
            p = subprocess.Popen(["node", "--input-type=module", "-e", js], stdout=subprocess.PIPE, text=True,
                                 creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            self.procs["fake"] = p
            base = p.stdout.readline().strip()
            if not base.startswith("http"):
                raise SystemExit(f"the fake model did not start: {base!r}")
            self.upstream = base[:-3] if base.endswith("/v1") else base
            log(f"fake model at {self.upstream}")
            return
        if a.upstream:
            self.upstream = a.upstream.rstrip("/")
            try:
                get_json(self.upstream + "/health")
            except (OSError, ValueError) as e:
                log(f"warning: {self.upstream}/health did not answer as QJet does: {e}")
            log(f"using the running server at {self.upstream}")
            return
        g = gpu()
        if g and (g["mem_mib"] or 0) > a.gpu_busy_mib and not a.allow_busy_gpu:
            raise SystemExit(f"the GPU already holds {g['mem_mib']:.0f} MiB: unload llama-swap's model (or pass "
                             "--allow-busy-gpu)")
        if not port_free(a.server_port):
            raise SystemExit(f"port {a.server_port} is in use")
        env = {**os.environ, **SERVER_ENV, **PRESETS[a.preset]}  # MAX_SEQS stays 32 even with fewer seats
        for kv in a.env:
            k, _, v = kv.partition("=")
            env[k] = v
        if a.lib:
            env["QJET_LIB"] = str(Path(a.lib).resolve())
        self.server_env = {k: env[k] for k in sorted(set(SERVER_ENV) | set(PRESETS[a.preset]) |
                                                      {kv.partition("=")[0] for kv in a.env} | {"QJET_LIB"})
                           if k in env}
        py = a.package / "qjet-windows-x64" / "python" / "python.exe"
        cmd = [str(py), str(a.package / "serve-qwen4-nvfp4.py"), "--host", "127.0.0.1", "--port", str(a.server_port)]
        if a.preset == "beta-1m":
            # The shared-pool wrappers cap per-request context at 262144.
            root = ROOT if getattr(a, "local_frontend", False) else a.package / "qjet-windows-x64" / "app"
            cmd[1] = str(root / "frontend" / "server.py")
        elif getattr(a, "local_frontend", False):
            cmd[1] = str(ROOT / "scripts" / "hive_server.py")
        self.server = self.procs["server"] = spawn(cmd, self.out / "server.log", env=env, cwd=str(a.package))
        self.upstream = f"http://127.0.0.1:{a.server_port}"
        log(f"QJet starting on {self.upstream} (log: server.log)")
        s = wait_for("QJet", lambda: get_json(self.upstream + "/health").get("status") == "ok", a.load_timeout,
                     self.server)
        log(f"QJet ready after {s:.0f} s")
        if a.preset == "beta-1m":
            limit = get_json(self.upstream + "/v1/models")["data"][0].get("max_model_len")
            if limit != 1048576:
                raise RuntimeError(f"beta-1m requires 1048576 tokens, server reports {limit}")

    def start_proxy(self):
        a = self.a
        if not port_free(a.proxy_port):
            raise SystemExit(f"port {a.proxy_port} is in use")
        cmd = [sys.executable, str(ROOT / "scripts" / "hive_proxy.py"), "--upstream", self.upstream,
               "--port", str(a.proxy_port), "--log", str(self.out / "requests.jsonl")]
        if a.capture:
            cmd += ["--capture", str(self.out / "capture.jsonl.gz")]
        self.proxy = self.procs["proxy"] = spawn(cmd, self.out / "proxy.log")
        self.proxy_base = f"http://127.0.0.1:{a.proxy_port}"
        wait_for("proxy", lambda: get_json(self.proxy_base + "/_proxy/stats") is not None, 30, self.proxy)

    def start_hive(self):
        a = self.a
        if a.seed:
            shutil.copytree(a.seed, self.life, dirs_exist_ok=False)
            log(f"life copied from {a.seed}")
        else:
            self.life.mkdir()
        if not port_free(a.hive_port):
            raise SystemExit(f"port {a.hive_port} is in use")
        env = {k: v for k, v in os.environ.items()
               if k not in ("HIVE_DATA", "HIVE_OUTPUTS_DIR", "HIVE_MODEL", "HIVE_TOKEN", "HIVE_DEEPSEEK_KEY",
                            "HIVE_OPENAI_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")}
        env.update(HIVE_ROOT=str(self.life), HIVE_API=self.proxy_base + "/v1", HIVE_POOL_TOTAL=str(self.pool),
                   HIVE_FREEZE_CORE="1", HIVE_NO_SELF_RESTART="1")
        cmd = ["node", "start.mjs", "--port", str(a.hive_port), "--seats", str(a.seats), "--speed", "throughput"]
        self.hive = self.procs["hive"] = spawn(cmd, self.out / "hive.log", env=env, cwd=str(a.hive))
        self.hive_base = f"http://127.0.0.1:{a.hive_port}"
        wait_for("Hive2", lambda: get_json(self.hive_base + "/api/state") is not None, 120, self.hive)
        post_json(self.hive_base + "/api/control", {"action": "speed", "speed": "throughput"})
        if a.objective != "keep":
            post_json(self.hive_base + "/api/objective", {"text": a.objective})
        post_json(self.hive_base + "/api/control", {"action": "resume"})
        log(f"Hive2 running: {a.seats} seats, throughput, pool {self.pool:,} ({self.pool // a.seats:,} a seat), "
            f"dashboard {self.hive_base}")

    # ---------------------------------------------------------------- measure

    def hive_state(self):
        st = get_json(self.hive_base + "/api/state", timeout=20)
        stats = st.get("stats") or {}
        return st, {"tick": st.get("tick"), "running": st.get("running"), "hold": (st.get("hold") or {}).get("reason")
                    if st.get("hold") else None, "activeSeats": st.get("activeSeats"),
                    "throughput": st.get("throughput"), "finishes": stats.get("finishes"),
                    **{k: stats.get(k) for k in HIVE_STATS}}

    def watchdog(self, st):
        """A seat's operator request or an idle board paused the hive: resume it, and count the pause."""
        if st.get("running"):
            return
        hold = st.get("hold") or {}
        post_json(self.hive_base + "/api/control", {"action": "resume"})
        self.holds.append({"t": time.time(), "reason": hold.get("reason") or "suggestion" if hold else "paused",
                           "id": hold.get("id"), "seat": hold.get("seat")})
        log(f"resumed the hive after a pause ({self.holds[-1]['reason']} {hold.get('id') or ''})")

    def sample(self, phase):
        rec = {"t": time.time(), "phase": phase}
        try:
            rec["proxy"] = get_json(self.proxy_base + "/_proxy/stats")
        except (OSError, ValueError):
            rec["proxy"] = None
        try:
            m = metrics(self.upstream)
            rec["server"] = {k: v for k, v in m.items() if k.startswith("q27:")}
        except (OSError, ValueError):
            rec["server"] = None
        try:
            _, rec["hive"] = self.hive_state()
        except (OSError, ValueError):
            rec["hive"] = None
        rec["gpu"] = gpu()
        self.samples.append(rec)
        with open(self.out / "samples.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        return rec

    def drive(self):
        a = self.a
        t_start = time.time()
        self.t_measure = t_start + a.warmup
        self.t_end = self.t_measure + a.measure
        self.sample("start")
        measured = False
        next_sample = time.time() + a.sample_every
        while time.time() < self.t_end:
            for name, p in self.procs.items():
                if p.poll() is not None:
                    raise SystemExit(f"{name} exited with {p.returncode} during the run (see {name}.log)")
            if not measured and time.time() >= self.t_measure:
                self.sample("measure-start")
                measured = True
                log(f"warm-up over: measuring for {a.measure} s")
                next_sample = time.time() + a.sample_every
            try:
                st, _ = self.hive_state()
                self.watchdog(st)
            except (OSError, ValueError) as e:
                log(f"Hive2 state not readable: {e}")
            if time.time() >= next_sample:
                r = self.sample("measure" if measured else "warmup")
                next_sample += a.sample_every
                px, sv = r.get("proxy") or {}, r.get("server") or {}
                log(f"in flight {px.get('inflight', '?'):>2} · running {sv.get('q27:num_requests_running', '?')} "
                    f"waiting {sv.get('q27:num_requests_waiting', '?')} · generated "
                    f"{sv.get('q27:generation_tokens_total', 0):,.0f} · turns {(r.get('hive') or {}).get('turns')}")
            time.sleep(min(a.watch_every, max(0.1, self.t_end - time.time())))
        self.sample("measure-end")

    def stop(self):
        if self.hive is not None and self.hive.poll() is None:
            try:
                post_json(self.hive_base + "/api/control", {"action": "pause"})
                if self.a.save_seed:
                    r = post_json(self.hive_base + "/api/saves", {"action": "save", "name": self.a.save_seed},
                                  timeout=120)
                    log(f"saved the life as '{self.a.save_seed}': {r.get('ok') or r.get('error')}")
            except (OSError, ValueError) as e:
                log(f"could not pause Hive2: {e}")
        kill_tree(self.hive)
        if self.proxy is not None and self.proxy.poll() is None:
            try:
                post_json(self.proxy_base + "/_proxy/close", {}, timeout=10)
                self.proxy.wait(10)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        for name in ("proxy", "server", "fake"):
            kill_tree(self.procs.get(name))

    # ---------------------------------------------------------------- summary

    def summarize(self):
        a = self.a
        by = {s["phase"]: s for s in self.samples}
        s0, s1 = by.get("measure-start"), by.get("measure-end")
        if not s0 or not s1:
            log("no measured window: no summary")
            return None
        t0, t1 = s0["t"], s1["t"]
        w = t1 - t0
        sv0, sv1 = s0.get("server") or {}, s1.get("server") or {}
        server = {k.split(":", 1)[1]: sv1.get(k, 0) - sv0.get(k, 0) for k in COUNTERS if k in sv1}
        hv0, hv1 = s0.get("hive") or {}, s1.get("hive") or {}
        hive = {k: (hv1.get(k) or 0) - (hv0.get(k) or 0) for k in HIVE_STATS}
        window = [s for s in self.samples if t0 <= s["t"] <= t1]

        reqs = []
        for line in open(self.out / "requests.jsonl", encoding="utf-8"):
            try:
                reqs.append(json.loads(line))
            except ValueError:
                pass
        inside = [r for r in reqs if r["t0"] >= t0 and r["t0"] + r["total_s"] <= t1]
        overlap = sum(max(0.0, min(r["t0"] + r["total_s"], t1) - max(r["t0"], t0)) for r in reqs)
        rates = [r["completion_tokens"] / (r["total_s"] - r["ttft_s"]) for r in inside
                 if (r.get("completion_tokens") or 0) > 1 and r.get("ttft_s") is not None and
                 r["total_s"] - r["ttft_s"] > 0]
        finishes = {}
        for r in inside:
            finishes[str(r.get("finish"))] = finishes.get(str(r.get("finish")), 0) + 1

        def mean(key, sub):
            vals = [(s.get(sub) or {}).get(key) for s in window]
            vals = [v for v in vals if v is not None]
            return round(statistics.fmean(vals), 2) if vals else None

        holds = [h for h in self.holds if t0 <= h["t"] <= t1]
        out = {
            "label": a.label, "seats": a.seats, "window_s": round(w, 1), "pool": self.pool,
            "server": {
                "generated_tok_s": round(server.get("generation_tokens_total", 0) / w, 1),
                "prefilled_tok_s": round(server.get("prefill_tokens_total", 0) / w, 1),
                "prompt_tok_s": round(server.get("prompt_tokens_total", 0) / w, 1),
                "cache_hit": round(server["cached_tokens_total"] / server["prompt_tokens_total"], 3)
                if server.get("prompt_tokens_total") else None,
                "busy": round(server.get("engine_busy_seconds_total", 0) / w, 3),
                "running_mean": mean("q27:num_requests_running", "server"),
                "waiting_mean": mean("q27:num_requests_waiting", "server"),
                "kv_free_pages_min": min((v for s in window
                                          if (v := (s.get("server") or {}).get("q27:kv_free_pages")) is not None),
                                         default=None),
                **{k: v for k, v in server.items()},
            },
            "requests": {
                "completed": len(inside), "errors": sum(1 for r in inside if r.get("error")),
                "inflight_mean": round(overlap / w, 2),
                "ttft_p50": pct([r.get("ttft_s") for r in inside], 0.5),
                "ttft_p95": pct([r.get("ttft_s") for r in inside], 0.95),
                "total_p50": pct([r["total_s"] for r in inside], 0.5),
                "total_p95": pct([r["total_s"] for r in inside], 0.95),
                "decode_tok_s_p50": round(pct(rates, 0.5), 1) if rates else None,
                "prompt_p50": pct([r.get("prompt_tokens") for r in inside], 0.5),
                "cached_p50": pct([r.get("cached_tokens") for r in inside], 0.5),
                "completion_p50": pct([r.get("completion_tokens") for r in inside], 0.5),
                "finishes": finishes,
            },
            "hive": {**hive, "pauses": len(holds), "pause_reasons": sorted({h["reason"] for h in holds})},
            "gpu": {"power_w": mean("power_w", "gpu"), "sm_mhz": mean("sm_mhz", "gpu"), "util": mean("util", "gpu"),
                    "mem_mib_max": max(((s.get("gpu") or {}).get("mem_mib") or 0 for s in window), default=None)},
        }
        turns = hive["turns"] or 0
        out["checks"] = {
            "inflight_ge_75pct": out["requests"]["inflight_mean"] >= 0.75 * a.seats,
            "budget_refused_lt_5pct": (hive["budgetRefused"] or 0) < 0.05 * max(turns, 1),
            "no_request_errors": out["requests"]["errors"] == 0 and (hive["capacity"] or 0) == 0,
        }
        (self.out / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        self.write_md(out)
        return out

    def write_md(self, s):
        sv, rq, hv, g = s["server"], s["requests"], s["hive"], s["gpu"]
        rows = [
            ("Generated tok/s (server)", sv["generated_tok_s"]), ("Prefilled tok/s (server)", sv["prefilled_tok_s"]),
            ("Prompt tok/s, cache hit", f"{sv['prompt_tok_s']} · {sv['cache_hit']}"),
            ("Engine busy", sv["busy"]), ("Running / waiting (mean)", f"{sv['running_mean']} / {sv['waiting_mean']}"),
            ("Preemptions", sv.get("preemptions_total")), ("Min free KV pages", sv["kv_free_pages_min"]),
            ("Requests completed, errors", f"{rq['completed']}, {rq['errors']}"),
            ("In flight (mean)", rq["inflight_mean"]),
            ("TTFT p50 / p95 (s)", f"{rq['ttft_p50']} / {rq['ttft_p95']}"),
            ("Request p50 / p95 (s)", f"{rq['total_p50']} / {rq['total_p95']}"),
            ("Decode tok/s per request p50", rq["decode_tok_s_p50"]),
            ("Prompt / cached / completion p50", f"{rq['prompt_p50']} / {rq['cached_p50']} / {rq['completion_p50']}"),
            ("Finish reasons", rq["finishes"]),
            ("Hive turns, budget refused", f"{hv['turns']}, {hv['budgetRefused']}"),
            ("Hive parse failures, invalid actions", f"{hv['parseFailures']}, {hv['invalidActions']}"),
            ("Hive pauses resumed", f"{hv['pauses']} {hv['pause_reasons']}"),
            ("GPU W / SM MHz / util / max MiB", f"{g['power_w']} / {g['sm_mhz']} / {g['util']} / {g['mem_mib_max']}"),
        ]
        lines = [f"# Hive2 load: {s['label']}", "",
                 f"{s['seats']} seats, {s['window_s']} s measured, Hive2 pool {s['pool']:,}.", "",
                 "| Metric | Value |", "| --- | --- |"]
        lines += [f"| {k} | {v} |" for k, v in rows]
        lines += ["", "Checks: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in s["checks"].items())]
        (self.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_config(self):
        a = self.a
        lib = Path(a.lib) if a.lib else (a.package / "qjet-windows-x64" / "app" / "engine" / "build" / "qwen4.dll")
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        cfg.update(started=time.strftime("%Y-%m-%dT%H:%M:%S"), qjet_rev=git_rev(ROOT), hive_rev=git_rev(a.hive),
                   pool=self.pool, server_env=getattr(self, "server_env", None))
        if a.serve and lib.exists():
            cfg.update(lib_path=str(lib), lib_sha256=sha256(lib))
        (self.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def go(self):
        a = self.a
        self.pool = a.pool or (1048576 if a.preset == "beta-1m" else max(512_000, a.seats * 24_576))
        log(f"results in {self.out}")
        try:
            self.start_upstream()
            self.write_config()
            self.start_proxy()
            self.start_hive()
            self.drive()
        except KeyboardInterrupt:
            log("interrupted")
        finally:
            self.stop()
        s = self.summarize()
        if s:
            print((self.out / "summary.md").read_text(encoding="utf-8"))
        return 0 if s else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    up = ap.add_mutually_exclusive_group(required=True)
    up.add_argument("--serve", action="store_true", help="start QJet from --package with --lib")
    up.add_argument("--upstream", help="a running server, e.g. http://127.0.0.1:8095")
    up.add_argument("--fake", action="store_true", help="Hive2's fake model: no GPU, a plumbing check")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", help="results folder (default bench/results/hive/<stamp>-<label>)")
    ap.add_argument("--seats", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=180, help="seconds before the measured window")
    ap.add_argument("--measure", type=int, default=900, help="seconds measured")
    ap.add_argument("--objective", default=OBJECTIVE, help='the operator objective ("keep": the seed\'s own)')
    ap.add_argument("--seed", type=Path, help="a Hive2 life folder to copy as this run's start")
    ap.add_argument("--save-seed", help="save the life under this name at the end (state/saves/<slug>)")
    ap.add_argument("--pool", type=int, help="HIVE_POOL_TOTAL (beta-1m: 1048576, otherwise max(512000, seats x 24576))")
    ap.add_argument("--capture", action="store_true", help="keep every request body for a replay")
    ap.add_argument("--hive", type=Path, default=HIVE)
    ap.add_argument("--package", type=Path, default=PACKAGE, help="a QJet Windows package with serve-qwen4-nvfp4.py")
    ap.add_argument("--lib", help="engine library (QJET_LIB), e.g. engine/build/speed-4882304.dll")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="beta", help="server settings on top of the base")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the server (repeatable)")
    ap.add_argument("--server-port", type=int, default=8095)
    ap.add_argument("--proxy-port", type=int, default=8090)
    ap.add_argument("--hive-port", type=int, default=7790)
    ap.add_argument("--load-timeout", type=int, default=900, help="seconds for QJet to load")
    ap.add_argument("--gpu-busy-mib", type=int, default=3000, help="--serve refuses a GPU already holding this much")
    ap.add_argument("--allow-busy-gpu", action="store_true")
    ap.add_argument("--sample-every", type=float, default=10.0)
    ap.add_argument("--watch-every", type=float, default=3.0)
    return Run(ap.parse_args()).go()


if __name__ == "__main__":
    sys.exit(main())
