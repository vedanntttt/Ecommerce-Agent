"""Web demo for the anticipatory shopping agent.

    python demo/server.py            # opens http://localhost:8000  (--no-browser to skip, or pass a port)

Runs the real agent (agent.py) word by word through the same counted search tools evaluate.py uses,
and serves a page that replays each step: the filters understood so far, the confidence and the reason
for waiting, how many products still fit, the moment the agent commits, and the final check.

Standard library only. "Products that fit" on the page is computed for display with an uncounted
search; the agent's own searches are counted separately and shown as such.
"""
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
from agent import FIELDS, Agent, parse  # noqa: E402
from evaluate import BaselineAgent, Tools, run, summarise  # noqa: E402
from search import load_catalogue, search  # noqa: E402

PAGE = Path(__file__).with_name("index.html")
PRODUCTS = {p["product_id"]: p for p in load_catalogue()}
DEV = [json.loads(line) for line in open(ROOT / "dev.jsonl", encoding="utf-8") if line.strip()]
DEV_BY_TEXT = {r["text"]: r for r in DEV}

PRESETS = [
    ("Plain request", "dev-0131", "Commits 6 words before the shopper finishes."),
    ("Correction", "dev-0003", "\"size M, oops, XS\": the new size overwrites the old one."),
    ("Waits safely", "dev-0140", "Exactly one T-shirt fits at \"size M.\", then the shopper changes to XL. The agent waited, so no wrong pick."),
    ("Late constraint", "dev-0138", "A colour arrives after the request sounded finished."),
    ("Hindi-English", "dev-0130", "Code-mixed request with a \"nahi\" correction and \"1.5k\"."),
]


def product_view(p):
    if not p:
        return None
    p = PRODUCTS.get(p) if isinstance(p, str) else p
    return {k: p[k] for k in ("product_id", "title", "brand", "category", "colour", "size", "price")}


def trace(text, finish=True):
    words = text.split()
    tools = Tools()
    agent = Agent(tools)
    agent.start("demo")
    steps, prev = [], {}
    for i, w in enumerate(words, 1):
        before = tools.searches
        out = agent.observe(w) or {}
        p = parse(agent.words, agent.vocab, agent.settings)
        f = agent._search_filters(p)
        fits = search("", f, k=5000)                     # display only, not counted
        changed = {k: {"from": prev.get(k), "to": p.filters.get(k)}
                   for k in FIELDS if p.filters.get(k) != prev.get(k)}
        prev = dict(p.filters)
        steps.append({
            "i": i, "word": w,
            "filters": out.get("filters"),
            "changed": changed,
            "confidence": out.get("confidence", 0),
            "why": out.get("why", ""),
            "pending": p.pending,
            "quiet": p.quiet,
            "fits": len(fits),
            "examples": [product_view(x) for x in fits[:3]],
            "commit": product_view(out.get("commit")),
            "searched": tools.searches > before,
            "searches": tools.searches,
        })
    result = {"words": words, "steps": steps, "threshold": agent.settings["commit_threshold"]}
    if finish and words:
        committed = agent.committed["product_id"] if agent.committed else None
        final = agent.finish()
        base_tools = Tools()
        base = BaselineAgent(base_tools)
        base.start("demo")
        for w in words:
            base.observe(w)
        gold = DEV_BY_TEXT.get(text)
        commit_step = next((s["i"] for s in steps if s["commit"]), None)
        result["final"] = {
            "answer": product_view(final),
            "committed": product_view(committed),
            "commit_step": commit_step,
            "words_early": len(words) - commit_step if commit_step else 0,
            "kept": committed is None or committed == final,
            "searches": tools.searches,
            "baseline": product_view(base.finish()),
            "target": product_view(gold["target"]) if gold else None,
            "llm": {"enabled": llm.enabled(), "model": llm.MODEL, "called": agent.llm_called,
                    "read": agent.llm_guess, "error": llm.last_error if agent.llm_called and not agent.llm_used else None},
        }
    return result


SUMMARY = {}


def compute_summary():
    agent_s = summarise(run(Agent, DEV)[0])
    base_s = summarise(run(BaselineAgent, DEV)[0])
    SUMMARY.update({"agent": agent_s, "baseline": base_s})


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.path = urlsplit(self.path).path           # ignore ?preset=... (read by the page itself)
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html")
        if self.path == "/api/presets":
            rows = []
            for label, rid, note in PRESETS:
                r = next(x for x in DEV if x["id"] == rid)
                rows.append({"label": label, "text": r["text"], "note": note, "tags": r["tags"]})
            return self._send(200, json.dumps(rows))
        if self.path == "/api/summary":
            return self._send(200, json.dumps(SUMMARY))
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/api/trace":
            return self._send(404, json.dumps({"error": "not found"}))
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        text = " ".join(str(body.get("text", "")).split())[:500]
        self._send(200, json.dumps(trace(text, bool(body.get("finish", True))), ensure_ascii=False))

    def log_message(self, *args):
        pass


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(args[0]) if args else 8000
    print("scoring agent and baseline on dev.jsonl ...")
    compute_summary()
    a, b = SUMMARY["agent"], SUMMARY["baseline"]
    print(f"agent score {a['score']:.1f}  baseline {b['score']:.1f}")
    print(f"LLM fallback: {'on, ' + llm.MODEL if llm.enabled() else 'off (no LLM_API_KEY)'}")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"demo running at {url}  (Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
