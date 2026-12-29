"""Synthetic HTTP checks for a Qjet server. No tools are executed."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import statistics
import urllib.request

from hive_load import HTTP, QWEN4, pct


def cold_timings(directory):
    """Read scheduler TTFT from a completed local --check-agent run."""
    checks = json.loads((directory / "checks.json").read_text(encoding="utf-8"))
    log = (directory / "server.log").read_text(encoding="utf-8", errors="replace")
    prompts = re.findall(r"\[sched\] (req-\w+): prompt (\d+) tokens, cached (\d+)", log)
    times = dict(re.findall(r"\[sched\] (req-\w+): stop, \d+ tokens, ttft ([\d.]+) s", log))
    result = {}
    # Checks are the last three bursts. Walk backwards to exclude all replay requests.
    for width in (32, 16, 8):
        run = checks[str(width)]
        group, prompts = prompts[-width:], prompts[:-width]
        if len(group) != width or any(int(hit) or rid not in times or
                                      not run["prompt_min"] <= int(n) <= run["prompt_max"]
                                      for rid, n, hit in group):
            raise ValueError(f"{directory}: expected {width} complete uncached requests")
        values = [float(times[rid]) for rid, _, _ in group]
        result[width] = dict(correct=run["correct"], median_s=statistics.median(values),
                             p95_s=pct(values, .95), max_s=max(values))
    return result


def check_agent(url):
    def chat(messages, **options):
        body = dict(model=QWEN4, messages=messages, temperature=0, max_tokens=128,
                    chat_template_kwargs={"enable_thinking": False}, **options)
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with HTTP.open(req, timeout=600) as response:
            data = json.load(response)
        return data["choices"][0]["message"], data["usage"]["prompt_tokens"]

    tools = [{"type": "function", "function": {
        "name": "lookup", "description": "Retrieve the status of an order.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}}]
    question = {"role": "user", "content": "Call lookup for order ZX412 and tell me its status."}
    result = {"tool_call": False, "tool_result": False}
    try:
        msg, _ = chat([question], tools=tools)
        calls = msg.get("tool_calls") or []
        if len(calls) == 1 and calls[0]["function"]["name"] == "lookup":
            call = calls[0]
            result["tool_call"] = json.loads(call["function"]["arguments"]) == {"order_id": "ZX412"}
            reply, _ = chat([question, msg, {"role": "tool", "tool_call_id": call["id"],
                                             "content": "Order status: TRANSIT-782"}], tools=tools)
            result["tool_result"] = "TRANSIT-782" in (reply.get("content") or "")
    except (OSError, ValueError, KeyError) as exc:
        result["tool_error"] = str(exc)
    print(result, flush=True)

    # Independent requests with the key at different positions in the document.
    for width in (8, 16, 32):
        def retrieve(i):
            rng = random.Random(1000 * width + i)
            code = str(rng.randrange(10000000, 100000000))
            words = rng.choices("red blue green yellow white orange black gray".split(), k=width * 1024)
            words.insert((i + 1) * len(words) // (width + 1), f"\nReference number: {code}\n")
            text = "Find the reference number in this document.\n" + " ".join(words)
            text += "\nReturn only the eight digits of the reference number."
            answer, length = chat([{"role": "user", "content": text}])
            return (answer.get("content") or "").strip() == code, length

        with ThreadPoolExecutor(width) as pool:
            rows = list(pool.map(retrieve, range(width)))
        result[str(width)] = dict(correct=sum(ok for ok, _ in rows), requests=width,
                                  prompt_min=min(n for _, n in rows), prompt_max=max(n for _, n in rows))
        print(result, flush=True)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize cold first-token latency from local --check-agent runs")
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps({str(d): cold_timings(d) for d in parser.parse_args().runs}, indent=2))
