# Architecture: Anticipatory Commerce Agent

A one-page printable version is in [architecture.pdf](architecture.pdf), generated from
[architecture.html](architecture.html).

![Architecture diagram](architecture.svg)

## 1 · Understand every word (`parse()`)
- Re-parses the words so far after each new word.
- Vocabulary comes from `catalogue.csv`, plus English and Hindi synonyms: slides → sandals, joggers → track
  pants, kaala → black.
- Reads budgets in any form: 2k, ₹1,500, "two thousand five hundred", "pandrah sau", "dedh hazaar tak".
- Reads sizes: UK 9, size nine, das number, XL, double XL.
- Corrections ("no wait", "actually", "nahi", "I mean"): the newest value overwrites the old one.
  Negations ("white, not black") drop a value.

## 2 · Decide: show or wait (confidence gate)
The agent shows a product only when all three hold:
1. exactly one product fits the current filters;
2. nothing looks unfinished: no correction waiting for its new value, no half-written phrase or number, no
   budget or size announced but not yet given, and no word from a catalogue product name ("running" in
   "running shoes") left unread;
3. a closing word ("for my dad", "please", "chahiye") comes after the last value.

When all three hold, confidence is 0.95, and the agent commits at ≥ 0.9. It shows at most one product per request.

## 3 · Check, then answer (`finish()`)
- Re-reads the full request and looks it up.
- The early product is kept only if it still fits. Otherwise the agent uses the new result.
- If nothing fits, it relaxes filters one at a time.
- If nothing was shown early, it answers from the full request, so accuracy never falls below the baseline's.
- If the rules cannot pin one product, the optional GPT-OSS 120B fallback (`llm.py`, Groq, JSON mode) maps
  unknown words to catalogue values; rule values still win. Each call is capped at 8 s with one retry and cached,
  and any failure falls back to the rules. It is never used for early commits.

## Search manager
- Every lookup goes through the counted `tools.search`.
- The agent searches only when a commit is possible and the filters have changed.
- A result page shorter than `k` is the complete match set, so narrower filters are checked against it locally.
- `max_wasted_searches` caps searches per request.

## Why an early commit is safe
The full request always pins exactly one product. If the words so far already leave only one product, a
constraint added later can only confirm it. So an early commit can be wrong only through a **later correction**
or a **misread word**:
- Corrections usually come right after a value ("size M. *no, change that to XL*"), so the agent waits for one
  closing word.
- Unknown words never count as closing words.
- A correction followed by an unknown word stops early commits for that request.

Measured on dev: committing as soon as one product fits gives 16.5% earliness but 20 wrong commits (score 42.5).
Waiting one word gives 0 wrong commits (score 43.8).

## Results (dev.jsonl, 300 requests)

| | Agent | Baseline |
|---|---|---|
| Score | **43.8** | 20.0 |
| Accuracy | **100%** | 52.7% |
| Wrong commits | **0** | 0 |
| Earliness (share of request) | **6.4%** | 0% |
| Wasted searches / request | **0.00** | 0.53 |

## Unseen catalogue
With every hand-written synonym removed (`python tools/no_synonyms.py`), the agent knows only the names in
`catalogue.csv`. Dev accuracy falls to 70% and stress accuracy to 52%, but wrong commits stay 0: an unread
product-name word blocks early commits. On 40 such dev requests, GPT-OSS 120B fixed 12 of the 23 misses and
broke none.

## Cost and scale
The rule core is the Python standard library, with no model calls. It takes about 0.06 ms per word on one CPU
core and 1 search per request, and scales linearly with traffic. GPT-OSS 120B runs only when the rules cannot
pin one product (never on dev): about 400 prompt tokens, 520 in total at low reasoning effort, 0.7 s median.
