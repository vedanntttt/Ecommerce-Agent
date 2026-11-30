"""Dev-time diagnostic: parsed filters at the last word vs gold (reads dev.jsonl; not used by the agent)."""
import json, sys, collections
sys.path.insert(0, '.')
from agent import Agent, parse, FIELDS
a = Agent(None)
reqs = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'dev.jsonl', encoding='utf-8')]
bad = collections.Counter(); rows = []
for r in reqs:
    p = parse(r['words'], a.vocab, a.settings)
    for f in FIELDS:
        g, v = r['filters'].get(f), p.filters.get(f)
        if str(g).lower() != str(v).lower():
            bad[f] += 1; rows.append((r['id'], f, g, v, r['text']))
print('field errors:', dict(bad), 'requests wrong:', len({x[0] for x in rows}))
for x in rows: print(*x, sep=' | ')
