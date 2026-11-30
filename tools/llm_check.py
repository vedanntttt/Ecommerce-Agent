"""Dev-time: check the optional LLM fallback (llm.py).  python tools/llm_check.py [N]

Offline checks always run (no key or network needed). If LLM_API_KEY is set (shell or .env), it also calls the
real endpoint: one ping, then the fallback on the first N out-of-vocabulary requests (default 20)."""
import json, os, sys, time
sys.path.insert(0, '.')
import llm
from agent import Agent
from evaluate import Tools

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))

vocab = Agent(None).vocab
allowed = llm._allowed(vocab)

# --- offline ---------------------------------------------------------------------------------------------
print("== offline ==")
check("catalogue lists non-empty", all(allowed.values()), {k: len(v) for k, v in allowed.items()})

key = os.environ.pop("LLM_API_KEY", None)
check("off without key", not llm.enabled() and llm.read_filters("red kicks", vocab) is None)
if key:
    os.environ["LLM_API_KEY"] = key

cat, col, brand, size = allowed["category"][0], allowed["colour"][0], allowed["brand"][0], allowed["size"][0]
reply = ("Sure, here it is:\n" + json.dumps({"category": cat.upper(), "colour": "teal-ish", "brand": brand,
                                               "size": size, "max_price": "1500"}) + "\nDone.")
got = llm.read_filters("x", vocab, call=lambda p: reply)
check("keeps only catalogue values, any case", got == {"category": cat, "brand": brand, "size": size,
                                                       "max_price": 1500}, got)
check("all-null reply -> None", llm.read_filters("x", vocab, call=lambda p: '{"category": null}') is None)
check("non-JSON reply -> None", llm.read_filters("x", vocab, call=lambda p: "no idea") is None)
def boom(p): raise TimeoutError("network down")
check("network error -> None", llm.read_filters("x", vocab, call=boom) is None)
check("negative price dropped", llm.read_filters("x", vocab, call=lambda p: '{"max_price": -5}') is None)

os.environ["LLM_CHECK_X"] = "shell"
tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp.env")
with open(tmp, "w", encoding="utf-8") as f:
    f.write('# c\nLLM_CHECK_X=file\nLLM_CHECK_Y="quoted"\nLLM_CHECK_Z=\n')
llm._load_dotenv(tmp); os.remove(tmp)
check(".env loader: shell wins, quotes stripped, empty skipped",
      os.environ["LLM_CHECK_X"] == "shell" and os.environ.get("LLM_CHECK_Y") == "quoted"
      and "LLM_CHECK_Z" not in os.environ)

rows = [json.loads(l) for l in open("tools/oov.jsonl", encoding="utf-8")]
def run_agent(r, **settings):
    a = Agent(Tools(), **settings); a.start(r["id"])
    for w in r["words"]:
        a.observe(w)
    return a.finish(), a
truth = lambda p: json.dumps({k: v for k, v in rows[0]["filters"].items() if v is not None})
pid, a = run_agent(rows[0], llm_call=lambda p: truth(p))
check("agent uses fallback in finish()", a.llm_used and pid == rows[0]["target"], f"{pid} vs {rows[0]['target']}")

# retry logic, with the network faked
import urllib.error
from email.message import Message
def http_err(code, retry_after=None):
    h = Message()
    if retry_after is not None:
        h["retry-after"] = str(retry_after)
    return urllib.error.HTTPError("u", code, "x", h, None)
real_post, real_key = llm._post, os.environ.get("LLM_API_KEY")
os.environ["LLM_API_KEY"] = real_key or "test"
def fake(seq):
    calls = []
    def post(body, budget):
        calls.append(dict(body)); x = seq.pop(0)
        if isinstance(x, Exception): raise x
        return x
    llm._post = post
    return calls
calls = fake([http_err(429, 0), '{"ok": 1}'])
check("429 with short wait -> one retry", llm._call("p") == '{"ok": 1}' and len(calls) == 2)
calls = fake([http_err(429, 60)])
try: llm._call("p"); r = False
except urllib.error.HTTPError: r = True
check("429 with long wait -> give up at once (rules answer)", r and len(calls) == 1)
calls = fake([http_err(400), '{"ok": 1}'])
check("400 -> retry without json mode / reasoning_effort",
      llm._call("p") and "response_format" in calls[0] and "response_format" not in calls[1]
      and "reasoning_effort" not in calls[1])
calls = fake([http_err(401)])
try: llm._call("p"); r = False
except urllib.error.HTTPError: r = True
check("401 bad key -> no retry", r and len(calls) == 1)
llm._cache.clear()
calls = fake([TimeoutError("slow")] + ['{"category": "%s"}' % cat] * 2)
first = llm.read_filters("cache test", vocab)
check("failure not cached, error recorded", first is None and "slow" in (llm.last_error or ""))
second, third = llm.read_filters("cache test", vocab), llm.read_filters("cache test", vocab)
check("success cached: second ask costs no call", second == third == {"category": cat} and len(calls) == 2)
llm._post, llm._cache = real_post, {}
if real_key is None:
    del os.environ["LLM_API_KEY"]
else:
    os.environ["LLM_API_KEY"] = real_key

# --- live -------------------------------------------------------------------------------------------------
if not llm.enabled():
    print("\n== live: skipped (LLM_API_KEY is empty; put your Groq key in .env) ==")
    sys.exit(0 if ok else 1)

print(f"\n== live: {llm.MODEL} at {llm.BASE_URL}, reasoning_effort={llm.REASONING or 'default'} ==")
t = time.time()
try:
    r = llm._call('Reply with this JSON object: {"ok": true}')
    check("ping", "ok" in r, f"{time.time() - t:.2f}s, reply {r.strip()[:60]!r}")
except Exception as e:
    body = getattr(e, "read", lambda: b"")().decode("utf-8", "replace")[:300]
    check("ping", False, f"{type(e).__name__}: {e} {body}")
    sys.exit(1)

# requests where the fallback actually fires (rules do not pin one product)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
oov = []
for r in rows:
    if len(oov) == n:
        break
    pid, a = run_agent(r, llm_call=lambda p: "{}")
    if a.llm_called:
        oov.append((r, pid))
right_rules = right_llm = helped = hurt = failed = 0
times = []
for i, (r, rules_pid) in enumerate(oov):
    t = time.time()
    pid, a = run_agent(r)
    times.append(time.time() - t)
    failed += not a.llm_used
    rr, rl = rules_pid == r["target"], pid == r["target"]
    right_rules += rr; right_llm += rl; helped += rl and not rr; hurt += rr and not rl
    if rr != rl or not a.llm_used:
        print(f"  {'+' if rl else '-' if rr else '?'} {r['text']!r}\n      read {a.llm_guess}"
              + (f"  error {llm.last_error}" if not a.llm_used else ""))
    time.sleep(4)                                    # ~550 tokens a call: stay under 8,000 tokens a minute
print(f"{len(oov)} requests where the fallback fires: rules only {right_rules}, with LLM {right_llm} "
      f"(fixed {helped}, broke {hurt}); failed calls {failed}")
if times:
    print(f"time per finish(): median {sorted(times)[len(times)//2]:.2f}s, max {max(times):.2f}s "
          f"(budget {llm.TIMEOUT}s)")
check("no failed calls", failed == 0)
check("LLM never turns a right answer wrong", hurt == 0)
sys.exit(0 if ok else 1)
