"""Dev-time: how much of the score comes from the hand-written synonym lists?  python tools/no_synonyms.py

Scores the agent (rules only) with and without CATEGORY_SYNONYMS / COLOUR_SYNONYMS. Without them the agent knows
only the names read from catalogue.csv, which is its position on a catalogue nobody wrote synonyms for.
Accuracy should drop; wrong commits should stay 0 (the agent waits when it cannot read a word)."""
import json, os, sys
os.environ["LLM_API_KEY"] = ""                     # rules only, whatever .env says
sys.path.insert(0, '.')
import agent
from evaluate import run, summarise

saved = (agent.CATEGORY_SYNONYMS, agent.COLOUR_SYNONYMS)
print(f"{'':16}{'set':22}{'accuracy':>9}{'wrong':>7}{'score':>7}")
for label, cats, cols in [("with synonyms", *saved), ("no synonyms", {}, {})]:
    agent.CATEGORY_SYNONYMS, agent.COLOUR_SYNONYMS = cats, cols
    agent.Agent._vocab = None                      # rebuild the cached vocabulary
    for f in ["dev.jsonl", "tools/stress.jsonl", "tools/oov.jsonl"]:
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        s = summarise(run(agent.Agent, rows)[0])
        print(f"{label:16}{f:22}{s['accuracy']:9.3f}{s['wrong_commits']:7d}{s['score']:7.1f}")
