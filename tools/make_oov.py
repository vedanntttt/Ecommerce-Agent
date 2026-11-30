"""Dev-time: corrupt the stress set with out-of-vocabulary words to check the agent never commits wrongly
when it cannot read a word.  python tools/make_oov.py < tools/stress.jsonl > tools/oov.jsonl"""
import json, random, sys
sys.path.insert(0, '.')
from agent import Agent
R = random.Random(3)
v = Agent(None).vocab
OOV = ["teal", "lavender", "mauve", "kicks", "footwear", "rust", "peach", "coral", "apparel", "thingy"]
for line in sys.stdin:
    r = json.loads(line)
    idx = [i for i, w in enumerate(r['words'])
           if v.table.get((w.lower().strip('.,'),), ('',))[0] in ('colour', 'category')]
    if idx:
        i = R.choice(idx)
        r['words'][i] = R.choice(OOV)
        r['text'] = ' '.join(r['words']); r['tags'] = r['tags'] + ['oov']
    print(json.dumps(r, ensure_ascii=False))
