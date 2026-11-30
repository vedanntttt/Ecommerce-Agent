"""Dev-time: score the agent under different settings. usage: python tools/sweep.py key=value [key=value ...]"""
import json, sys, ast
sys.path.insert(0, '.')
import agent, evaluate
dev = [json.loads(l) for l in open('dev.jsonl', encoding='utf-8')]
for spec in sys.argv[1:] or ['']:
    kw = {k: ast.literal_eval(v) for k, v in (x.split('=') for x in spec.split(',') if x)}
    cls = type('A', (agent.Agent,), {'__init__': lambda self, tools, kw=kw: agent.Agent.__init__(self, tools, **kw)})
    s = evaluate.summarise(evaluate.run(cls, dev)[0])
    print(f"{spec or 'defaults':45} score {s['score']:.1f}  acc {s['accuracy']:.3f}  wrong {s['wrong_commits']}  "
          f"early {s['early_share']:.1%}  wasted {s['wasted']:.2f}")
