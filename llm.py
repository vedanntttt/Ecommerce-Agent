"""Optional LLM fallback: reads a shopping request into filters when the rules cannot.

Off unless LLM_API_KEY is set, so the rule-based agent behaves exactly the same without it.
Used only in Agent.finish(), and only when the rules do not pin down exactly one product (for example
a word the rules do not know: "kicks", "teal"). It never makes early commits, so it cannot add wrong commits.

Any OpenAI-compatible chat endpoint works, standard library only (no install):

    GPT-OSS 120B on Groq (free tier, default):  set LLM_API_KEY=<key from console.groq.com>
    Google Gemini (free tier):  set LLM_API_KEY=<key from aistudio.google.com>
                                set LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
                                set LLM_MODEL=<a current Gemini flash model name>

Model names change over time: check the provider's console and set LLM_MODEL if the default is gone.
Settings can also go in a .env file next to this file (see .env); variables set in the shell win.

Each call is bounded by LLM_TIMEOUT seconds in total (one retry included). Requests are cached by text, so the
same request never costs a second call. LLM_REASONING (default "low") is sent as reasoning_effort to GPT-OSS
models: it halves latency and token use, which matters on Groq's free tier (8,000 tokens per minute).
"""
import json
import os
import re
import time
import urllib.error
import urllib.request


def _load_dotenv(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Read KEY=VALUE lines from .env next to this file. Variables already set in the shell win."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key, val = key.strip(), val.strip().strip('"').strip("'")
                if key and val and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        pass                                         # no .env: rules only, same as before


_load_dotenv()

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")       # GPT-OSS 120B, served by Groq
TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "8"))
REASONING = os.environ.get("LLM_REASONING", "low")              # "", "low", "medium" or "high"

last_error = None                                                # why the last call failed, for logs and the demo
_cache = {}


def enabled():
    return bool(os.environ.get("LLM_API_KEY"))


def _allowed(vocab):
    cats = sorted({v for f, v in vocab.table.values() if f == "category"})
    cols = sorted({v for f, v in vocab.table.values() if f == "colour"})
    return {"category": cats, "colour": cols, "brand": sorted(vocab.brands.values()),
            "size": sorted(vocab.sizes.values())}


def _prompt(text, allowed):
    return (
        "A shopper typed this request (it may mix Hindi and English, and may correct itself):\n"
        f"  {text}\n\n"
        "Return ONLY a JSON object with keys category, colour, size, brand, max_price.\n"
        "Use exactly one of the allowed values below for each key, or null if the request does not say.\n"
        "Map synonyms to the closest allowed value (e.g. 'kicks' -> sneakers, 'teal' -> the nearest colour)\n"
        "only when you are confident; otherwise use null. If the shopper corrects a value, use the corrected one.\n"
        "max_price is the budget in rupees as an integer, or null.\n\n"
        + "\n".join(f"{k}: {', '.join(v)}" for k, v in allowed.items())
    )


def _post(body, budget):
    req = urllib.request.Request(
        BASE_URL + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_API_KEY"],
                 "User-Agent": "anticipatory-agent/1.0"})   # Groq's Cloudflare blocks the urllib default (403/1010)
    with urllib.request.urlopen(req, timeout=max(budget, 0.5)) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"] or ""


def _call(prompt):
    """One chat completion within TIMEOUT seconds in total. Retries once after a short rate-limit wait, and once
    without the optional extras if the provider rejects them (400). Raises on anything else."""
    deadline = time.monotonic() + TIMEOUT
    body = {"model": MODEL, "temperature": 0, "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"}}
    if REASONING and "gpt-oss" in MODEL:
        body["reasoning_effort"] = REASONING
    try:
        return _post(body, deadline - time.monotonic())
    except urllib.error.HTTPError as e:
        if e.code == 429:                                      # rate limit: wait only if it fits the budget
            wait = float(e.headers.get("retry-after") or 1)
            if time.monotonic() + wait + 1 >= deadline:
                raise
            time.sleep(wait)
        elif e.code == 400:                                    # extras not supported by this provider/model
            body = {k: v for k, v in body.items() if k not in ("response_format", "reasoning_effort")}
        else:
            raise
    return _post(body, deadline - time.monotonic())


def read_filters(text, vocab, call=None):
    """Return {field: value} using only real catalogue values, or None if the LLM is off or fails."""
    global last_error
    if call is None and not enabled():
        return None
    allowed = _allowed(vocab)
    ckey = (text, MODEL) if call is None else None
    if ckey in _cache:
        return dict(_cache[ckey]) if _cache[ckey] else None
    try:
        reply = (call or _call)(_prompt(text, allowed))
        m = re.search(r"\{.*\}", reply, re.S)
        raw = json.loads(m.group(0)) if m else {}
        if not isinstance(raw, dict):
            raw = {}
        last_error = None
    except Exception as e:                           # network error, bad key, rate limit, bad JSON: rules only
        last_error = f"{type(e).__name__}: {e}"
        return None                                  # not cached, so a later call can succeed
    out = {}
    for key, values in allowed.items():
        v = raw.get(key)
        match = next((a for a in values if v is not None and str(a).lower() == str(v).lower()), None)
        if match is not None:
            out[key] = match                         # anything outside the catalogue is dropped
    try:
        if raw.get("max_price") is not None and int(raw["max_price"]) > 0:
            out["max_price"] = int(raw["max_price"])
    except (TypeError, ValueError):
        pass
    if ckey is not None:
        _cache[ckey] = dict(out)
    return out or None
