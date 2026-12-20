"""Stdlib-only checks and decode throughput for an OpenAI-compatible chat endpoint.

    python3 bench.py BASE_URL MODEL [--checks] [--long TOKENS] [--streams 1,4]
        [--max-tokens 1024] [--repeats 2] [--effort low] [--sampling JSON]

--checks   tool call (get_weather), image (red/blue halves), reasoning split
--long N   needle test with a ~N-token prompt (proves the context and times prefill)
--streams  concurrent streams to time; each request decodes --max-tokens with ignore_eos
Prints one JSON object per result line, then a summary line.
"""

import argparse
import base64
import json
import statistics
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib


def post(url, body, timeout=1800):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def chat(base, body):
    with post(base + "/v1/chat/completions", body) as r:
        return json.load(r)


def png_red_blue(w=256, h=128):
    row = b"\x00" + (b"\xff\x00\x00" * (w // 2)) + (b"\x00\x00\xff" * (w - w // 2))
    raw = row * h

    def chunk(kind, data):
        c = kind + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def message_of(resp):
    m = resp["choices"][0]["message"]
    reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
    return m, reasoning


def check_tool(base, model, extra):
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    }]
    t = time.time()
    resp = chat(base, {
        "model": model, "max_tokens": 2048, "tools": tools, "tool_choice": "auto",
        "messages": [{"role": "user",
                      "content": "What's the weather in Paris right now, in celsius? Use the tool."}],
        **extra,
    })
    m, reasoning = message_of(resp)
    calls = m.get("tool_calls") or []
    ok, args = False, None
    if calls:
        f = calls[0]["function"]
        try:
            args = json.loads(f["arguments"])
            ok = f["name"] == "get_weather" and "paris" in str(args.get("city", "")).lower()
        except (ValueError, TypeError):
            args = f.get("arguments")
    return {"check": "tool_call", "ok": ok, "name": calls[0]["function"]["name"] if calls else None,
            "args": args, "content": (m.get("content") or "")[:160],
            "reasoning_chars": len(reasoning), "finish": resp["choices"][0]["finish_reason"],
            "secs": round(time.time() - t, 2)}


def check_image(base, model, extra):
    url = "data:image/png;base64," + base64.b64encode(png_red_blue()).decode()
    t = time.time()
    resp = chat(base, {
        "model": model, "max_tokens": 2048,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "This image has two halves. Name the color of the left half "
                                     "and of the right half, in that order. Answer briefly."},
        ]}],
        **extra,
    })
    m, reasoning = message_of(resp)
    text = (m.get("content") or "").lower().replace("#ff0000", "red").replace("#0000ff", "blue")
    ok = "red" in text and "blue" in text and text.find("red") < text.find("blue")
    return {"check": "image", "ok": ok, "content": (m.get("content") or "")[:200],
            "reasoning_chars": len(reasoning), "finish": resp["choices"][0]["finish_reason"],
            "secs": round(time.time() - t, 2)}


def check_long(base, model, extra, tokens):
    filler = ("The quarterly report lists shipments, returns and inventory counts for each "
              "warehouse, with no notable exceptions this period. ")
    reps = max(1, int(tokens / 22))
    prompt = ("Remember this: the vault code is 7319-ALPHA.\n\n" + filler * reps
              + "\n\nWhat is the vault code mentioned at the very beginning? Reply with the code only.")
    t = time.time()
    resp = chat(base, {"model": model, "max_tokens": 512,
                       "messages": [{"role": "user", "content": prompt}], **extra})
    m, reasoning = message_of(resp)
    u = resp.get("usage", {})
    return {"check": "long_context", "ok": "7319" in (m.get("content") or "") + reasoning,
            "prompt_tokens": u.get("prompt_tokens"), "content": (m.get("content") or "")[:80],
            "secs": round(time.time() - t, 2)}


PROMPT = ("Write a complete Python module implementing a red-black tree with insert, delete, "
          "search and in-order iteration. Include docstrings and a short test at the end.")


def one_stream(base, model, max_tokens, extra, out):
    body = {"model": model, "max_tokens": max_tokens, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": PROMPT}], **extra}
    t0 = time.time()
    first = None
    usage = None
    with post(base + "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices") or []:
                d = c.get("delta") or {}
                if first is None and (d.get("content") or d.get("reasoning")
                                      or d.get("reasoning_content") or d.get("tool_calls")):
                    first = time.time()
    t1 = time.time()
    n = (usage or {}).get("completion_tokens", 0)
    out.append({"start": t0, "first": first or t1, "end": t1, "tokens": n})


def run_streams(base, model, k, max_tokens, extra):
    out = []
    threads = [threading.Thread(target=one_stream, args=(base, model, max_tokens, extra, out))
               for _ in range(k)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = max(o["end"] for o in out) - min(o["start"] for o in out)
    per = [(o["tokens"] - 1) / (o["end"] - o["first"]) for o in out if o["end"] > o["first"]]
    return {"streams": k, "tokens": sum(o["tokens"] for o in out),
            "per_stream_tok_s": round(statistics.mean(per), 1),
            "aggregate_tok_s": round(sum(o["tokens"] for o in out) / wall, 1),
            "ttft_s": round(statistics.mean(o["first"] - o["start"] for o in out), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("model")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--long", type=int, default=0)
    ap.add_argument("--streams", default="1,4")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--sampling", default="{}")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    extra = json.loads(a.sampling)
    if a.effort:
        extra["reasoning_effort"] = a.effort
    summary = {"model": a.model}
    checks = [("tool_call", check_tool), ("image", check_image)] if a.checks else []
    if a.long:
        checks.append(("long_context", lambda b, m, e: check_long(b, m, e, a.long)))
    for name, fn in checks:
        try:
            r = fn(base, a.model, extra)
        except urllib.error.HTTPError as e:
            r = {"check": name, "ok": False, "error": f"HTTP {e.code}: {e.read().decode()[:400]}"}
        print(json.dumps(r), flush=True)
        summary[name] = r["ok"] if name != "long_context" or "error" in r else {
            "ok": r["ok"], "prompt_tokens": r["prompt_tokens"], "secs": r["secs"]}
    streams = [int(s) for s in a.streams.split(",") if s]
    if streams:
        run_streams(base, a.model, 1, 64, extra)
    for k in streams:
        runs = [run_streams(base, a.model, k, a.max_tokens, extra) for _ in range(a.repeats)]
        for r in runs:
            print(json.dumps(r), flush=True)
        summary[f"{k}_stream"] = {
            "per_stream_tok_s": statistics.median(r["per_stream_tok_s"] for r in runs),
            "aggregate_tok_s": statistics.median(r["aggregate_tok_s"] for r in runs),
            "ttft_s": statistics.median(r["ttft_s"] for r in runs)}
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
