"""Live check of the reasoning-effort gate on every client surface (stdlib only).

    python3 gate_check.py BASE_URL MODEL ACCEPTED_LEVEL REJECTED_LEVEL [--none-declared]

For each surface, the accepted level must answer 200 and the rejected one 400
naming the declared vocabulary. Every way of asking for no reasoning must answer
400 "thinking can't be disabled" unless --none-declared (then 200). Prints one
line per probe and exits 1 on any mismatch.
"""

import json
import sys
import urllib.error
import urllib.request


def post(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def surfaces(model, effort):
    msg = [{"role": "user", "content": "Say hi."}]
    return {
        "chat.reasoning_effort": ("/v1/chat/completions", {
            "model": model, "messages": msg, "max_tokens": 16, "reasoning_effort": effort}),
        "chat.chat_template_kwargs": ("/v1/chat/completions", {
            "model": model, "messages": msg, "max_tokens": 16,
            "chat_template_kwargs": {"reasoning_effort": effort}}),
        "responses.reasoning.effort": ("/v1/responses", {
            "model": model, "input": "Say hi.", "max_output_tokens": 16,
            "reasoning": {"effort": effort}}),
        "anthropic.output_config.effort": ("/v1/messages", {
            "model": model, "max_tokens": 16, "messages": msg,
            "output_config": {"effort": effort}}),
    }


def disable_requests(model):
    msg = [{"role": "user", "content": "Say hi."}]
    return {
        "chat.reasoning_effort=none": ("/v1/chat/completions", {
            "model": model, "messages": msg, "max_tokens": 16, "reasoning_effort": "none"}),
        "chat.enable_thinking=false": ("/v1/chat/completions", {
            "model": model, "messages": msg, "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False}}),
        "responses.reasoning.effort=none": ("/v1/responses", {
            "model": model, "input": "Say hi.", "max_output_tokens": 16,
            "reasoning": {"effort": "none"}}),
        "anthropic.thinking=disabled": ("/v1/messages", {
            "model": model, "max_tokens": 16, "messages": msg,
            "thinking": {"type": "disabled"}}),
        "anthropic.thinking=between_tools": ("/v1/messages", {
            "model": model, "max_tokens": 16, "messages": msg,
            "thinking": {"type": "between_tools"}}),
    }


def main():
    base, model, good, bad = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4]
    none_declared = "--none-declared" in sys.argv[5:]
    failures = 0
    probes = [(effort, want, name, path, body)
              for effort, want in ((good, 200), (bad, 400))
              for name, (path, body) in surfaces(model, effort).items()]
    probes += [("off", 200 if none_declared else 400, name, path, body)
               for name, (path, body) in disable_requests(model).items()]
    for effort, want, name, path, body in probes:
        code, text = post(base + path, body)
        marker = "can't be disabled" if effort == "off" else "Accepted values"
        ok = code == want and (want == 200 or marker in text)
        failures += not ok
        detail = ""
        if code != 200:
            try:
                err = json.loads(text)
                detail = (err.get("error") or {}).get("message") or err.get("message") or text
            except ValueError:
                detail = text
        print(f"{'ok  ' if ok else 'FAIL'} {name:32s} effort={effort:7s} -> {code} {str(detail)[:150]}")
    print("PASS" if not failures else f"FAILURES: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
