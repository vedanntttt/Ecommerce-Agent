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
"""
import json
import os
import re
import urllib.request

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")       # GPT-OSS 120B, served by Groq
TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "8"))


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


def _call(prompt):
    body = json.dumps({
        "model": MODEL,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_API_KEY"]})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def read_filters(text, vocab, call=None):
    """Return {field: value} using only real catalogue values, or None if the LLM is off or fails."""
    if call is None and not enabled():
        return None
    allowed = _allowed(vocab)
    try:
        reply = (call or _call)(_prompt(text, allowed))
        m = re.search(r"\{.*\}", reply, re.S)
        raw = json.loads(m.group(0)) if m else {}
    except Exception:
        return None                                  # network error, bad key, bad JSON: rules only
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
    return out or None
