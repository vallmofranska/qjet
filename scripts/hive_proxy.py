#!/usr/bin/env python3
"""A logging pass-through proxy between a load generator (Hive2) and an OpenAI-compatible server.

Every request goes to the upstream unchanged and streams back as it arrives. For each chat completion one JSON
line goes to --log:
- timing: start, time to first token (content or reasoning), end;
- usage: prompt, cached and completion tokens, finish reason, and the server's `timings` when present;
- load: the requests in flight when it started, and the seat (`id_slot` + 1).

GET /_proxy/stats answers with the live counters, which the runner samples.
--capture FILE.jsonl.gz keeps every request body, for a later replay.

    python scripts/hive_proxy.py --upstream http://127.0.0.1:8095 --port 8090 --log requests.jsonl

Standard library only.
"""

import argparse
import gzip
import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "proxy-connection", "upgrade", "te",
       "trailer", "host"}


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.inflight = 0
        self.peak = 0
        self.started = 0
        self.finished = 0
        self.errors = 0
        self.completion = 0
        self.prompt = 0
        self.cached = 0
        self.seq = 0

    def begin(self):
        with self.lock:
            self.seq += 1
            self.inflight += 1
            self.started += 1
            self.peak = max(self.peak, self.inflight)
            return self.seq, self.inflight

    def end(self, rec):
        with self.lock:
            self.inflight -= 1
            self.finished += 1
            if rec.get("error"):
                self.errors += 1
            self.completion += rec.get("completion_tokens") or 0
            self.prompt += rec.get("prompt_tokens") or 0
            self.cached += rec.get("cached_tokens") or 0

    def view(self):
        with self.lock:
            return {k: getattr(self, k) for k in ("inflight", "peak", "started", "finished", "errors", "completion",
                                                   "prompt", "cached")} | {"t": time.time()}


class Sink:
    """Appends JSON lines from many threads; the capture is gzip, one member per line (valid gzip)."""

    def __init__(self, log_path, capture_path):
        self.lock = threading.Lock()
        self.log = open(log_path, "a", encoding="utf-8") if log_path else None
        self.capture = gzip.open(capture_path, "at", encoding="utf-8") if capture_path else None

    def write(self, rec, body=None):
        with self.lock:
            if self.log and not self.log.closed:
                self.log.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self.log.flush()
            if self.capture and not self.capture.closed and body is not None:
                self.capture.write(json.dumps({"id": rec["id"], "t": rec["t0"], "seat": rec.get("seat"),
                                               "body": body}, separators=(",", ":")) + "\n")

    def close(self):
        with self.lock:
            for f in (self.log, self.capture):
                if f and not f.closed:
                    f.close()


def sse_events(buf):
    """Splits complete SSE events off the front of buf; returns (events, rest)."""
    out = []
    while True:
        i, n = buf.find(b"\n\n"), 2
        j = buf.find(b"\r\n\r\n")
        if j != -1 and (i == -1 or j < i):
            i, n = j, 4
        if i == -1:
            return out, buf
        out.append(buf[:i])
        buf = buf[i + n:]


def event_json(block):
    data = b"\n".join(line[5:].lstrip() for line in block.splitlines() if line.startswith(b"data:"))
    if not data or data.strip() == b"[DONE]":
        return None
    try:
        return json.loads(data)
    except ValueError:
        return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # (one request per connection: the response ends when the stream does)
    server_version = "hive-proxy"

    def log_message(self, fmt, *args):  # (quiet: the JSON log is the record)
        pass

    def upstream(self):
        u = self.server.upstream
        return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=self.server.timeout_s)

    def headers_out(self):
        return {k: v for k, v in self.headers.items() if k.lower() not in HOP}

    def do_GET(self):
        if self.path.split("?")[0] == "/_proxy/stats":
            body = json.dumps(self.server.stats.view()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.forward(None)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if self.path.split("?")[0] == "/_proxy/close":  # (the runner: flush the log and the capture, then exit)
            self.server.sink.close()
            self.fail(200, "closing")
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path.split("?")[0].endswith("/chat/completions"):
            self.chat(raw)
        else:
            self.forward(raw)

    def forward(self, raw):
        """Anything but a chat completion: pass through, no record."""
        try:
            c = self.upstream()
            c.request(self.command, self.path, body=raw, headers=self.headers_out())
            r = c.getresponse()
            data = r.read()
        except OSError as e:
            return self.fail(502, f"upstream: {e}")
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self, status, msg):
        body = json.dumps({"error": {"message": msg, "type": "proxy_error"}}).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def chat(self, raw):
        st = self.server.stats
        rid, inflight = st.begin()
        t0 = time.time()
        rec = {"id": rid, "t0": round(t0, 4), "inflight": inflight}
        body = None
        try:
            body = json.loads(raw or b"{}")
            slot = body.get("id_slot")
            rec.update(seat=slot + 1 if isinstance(slot, int) else None, max_tokens=body.get("max_tokens"),
                       temperature=body.get("temperature"), stream=bool(body.get("stream")),
                       messages=len(body.get("messages") or []), body_bytes=len(raw))
        except ValueError:
            rec["bad_json"] = True
        try:
            self.relay(raw, rec, t0)
        except Exception as e:  # (a client that went away, an upstream that failed: recorded, not raised)
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            rec["total_s"] = round(time.time() - t0, 4)
            st.end(rec)
            self.server.sink.write(rec, body)

    def relay(self, raw, rec, t0):
        c = self.upstream()  # (no connection yet: it opens on the request)
        try:
            self.relay_on(raw, rec, t0, c)
        finally:
            c.close()

    def relay_on(self, raw, rec, t0, c):
        try:
            c.request("POST", self.path, body=raw, headers=self.headers_out())
            r = c.getresponse()
        except OSError as e:
            rec["error"] = f"upstream: {e}"
            rec["status"] = 502
            return self.fail(502, f"upstream: {e}")
        rec["status"] = r.status
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.end_headers()
        if r.status != 200:
            data = r.read()
            rec["error"] = data[:300].decode("utf-8", "replace")
            self.wfile.write(data)
            return
        buf, first, usage, finish, timings, out_chars = b"", None, None, None, None, 0
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()
            buf += chunk
            events, buf = sse_events(buf)
            for ev in events:
                j = event_json(ev)
                if not j:
                    continue
                for ch in j.get("choices") or []:
                    d = ch.get("delta") or {}
                    text = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if text:
                        out_chars += len(text)
                        if first is None:
                            first = time.time()
                    finish = ch.get("finish_reason") or finish
                usage = j.get("usage") or usage
                timings = j.get("timings") or timings
        if first is not None:
            rec["ttft_s"] = round(first - t0, 4)
        rec["finish"] = finish
        rec["out_chars"] = out_chars
        if usage:
            rec["prompt_tokens"] = usage.get("prompt_tokens")
            rec["completion_tokens"] = usage.get("completion_tokens")
            rec["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if timings:
            rec["timings"] = timings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True, help="the server, e.g. http://127.0.0.1:8095")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--log", required=True, help="JSON lines, one per chat completion")
    ap.add_argument("--capture", help="every request body, gzip JSON lines (for a replay)")
    ap.add_argument("--timeout", type=float, default=600.0, help="upstream socket timeout, seconds")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    srv.upstream = urlsplit(a.upstream)
    srv.timeout_s = a.timeout
    srv.stats = Stats()
    srv.sink = Sink(a.log, a.capture)
    print(f"hive-proxy: http://{a.host}:{a.port} -> {a.upstream}", flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.sink.close()


if __name__ == "__main__":
    sys.exit(main())
