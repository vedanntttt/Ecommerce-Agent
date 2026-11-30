"""Dev-time diagnostic: for requests the agent could have committed earlier, why did it wait?"""
import json, sys, collections
sys.path.insert(0, '.')
from agent import Agent, parse
from evaluate import Tools
dev = [json.loads(l) for l in open('dev.jsonl', encoding='utf-8')]
a = Agent(Tools())
reasons = collections.Counter(); examples = collections.defaultdict(list)
for r in dev:
    a.start(r['id']); first = None
    for t, w in enumerate(r['words'], 1):
        out = a.observe(w)
        if out.get('commit') and first is None: first = t
    # first word from which the target is pinned AND stays pinned (oracle) -> why we waited at each word after it
    e = r['earliest']
    if first is None or first > e:
        stop = first or len(r['words'])
        for t in range(e, stop):
            p = parse(r['words'][:t], a.vocab, a.settings)
            f = a._search_filters(p)
            a.committed = None
            c, why = a._pre_confidence(p, f)
            reasons[why.split("'")[0]] += 1
            if len(examples[why.split("'")[0]]) < 4:
                examples[why.split("'")[0]].append(' '.join(r['words'][:t]) + '  ||  ' + ' '.join(r['words'][t:]))
for k, v in reasons.most_common():
    print(v, k)
    for x in examples[k]: print('     ', x)
