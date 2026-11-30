# Anticipatory Commerce agent (AgentX Challenge 1)

Repository: https://github.com/vedanntttt/Ecommerce-Agent · Demo video: https://drive.google.com/file/d/1T7OeFRBhiRv-gmS95K3gL1u3ncidfmqP/view?usp=sharing

A shopping agent that reads a request one word at a time, keeps the shopper's filters up to date, and shows a
product **before the shopper finishes**, but only when it is safe. It uses plain rules and the standard library
only, with no model calls (about 0.06 ms per word).

```
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl
```

The organisers' kit README is kept as `KIT_README.md`. The architecture note with its diagram is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), with a one-page PDF at [docs/architecture.pdf](docs/architecture.pdf).

## Web demo

```
python demo/server.py          # opens http://localhost:8000
```

Runs the real agent and replays a request word by word. It shows the filters the agent has understood, its
confidence and the reason it is waiting, how many products still fit, the moment it shows a product, the final
check against the full request, and the live dev score against the baseline. It has five built-in examples
(plain, correction, "waits safely", late constraint, Hindi–English) and a **live typing** mode for your own
requests.

## Results on dev.jsonl (300 requests)

| | score | accuracy | wrong commits | earliness | wasted searches/req |
|---|---|---|---|---|---|
| Baseline (waits for the full request) | 20.0 | 0.527 | 0 | 0.0% | 0.53 |
| **This agent** | **43.8** | **1.000** | **0** | **6.4%** | **0.00** |

All four tags (plain, correction, late constraint, code-mixed) are at accuracy 1.000 with 0 wrong commits. At
the last word, the reported filters match the gold filters 100% on every field.

## How it works

**1. Parse the filters after every word** (`parse()` in `agent.py`). The agent re-reads the whole prefix each
time, which is cheap and avoids drift.
- Vocabulary comes from `catalogue.csv`: 16 categories, 16 colours, 18 brands and the sizes. Synonyms are added
  by hand, for example slides/floaters → sandals, joggers → track pants, running sneakers → running shoes,
  gray → grey, navy blue → navy, and Hindi words such as kaala, laal and gulabi.
- Phrases are matched longest first, so "navy blue" is one colour and not a switch from navy to blue.
- Budgets: "2000", "2,000", "₹1,500", "2k", "0.8k", "2000rs", "two thousand five hundred", "forty five hundred",
  "two and a half thousand", and Hindi forms ("pandrah sau", "saadhe teen hazaar", "dedh hazaar tak").
  - "not more than X" and "don't want to spend more than X" are read as a maximum.
  - A number stops at a sentence break, so "five hundred. one more thing" stays 500.
- Sizes: "size 9", "UK 9", "9 UK", "size nine", "das number", "32 waist", M/medium, "extra large", 2XL/double XL.
  A size is dropped if the category has no such size.

**2. Corrections.** For each field, the last value mentioned wins.
- Correction markers ("no wait", "actually", "sorry", "I mean", "make it", "instead", "or rather", "nahi",
  "matlab", …) hold any commit until the new value has been given.
- Negations ("white, not black", "instead of black") drop the negated value instead of using it.
- If a marker is followed by a word the agent cannot read ("black, no wait, teal"), the agent stops committing
  early for that request.

**3. Decide whether to commit.** Each word gets a confidence score, and the agent commits at ≥ 0.9. The score
is high only when all of these hold:
- exactly one product matches the current filters;
- nothing looks unfinished: a correction marker with no new value yet, a half-written phrase ("running …",
  "I …" before "I mean"), a number that may continue ("two thousand …"), or a budget or size announced but not
  yet given;
- **quiet**: at least one closing filler word ("for my dad", "please", "if you have it", "chahiye") comes after
  the last value. Unknown words do not count as filler.

Why this is safe: in the data, the gold filters always match exactly one product. If the filters read so far
match only one product, any constraint added later can only confirm it. The only things that can make an early
commit wrong are a later correction or a misread word, and the rules above guard against exactly those.

**4. Final check (`finish()`).** The agent parses the full request and looks up its matches.
- If the committed product no longer fits, it is dropped and the fresh result is the answer.
- If several products match, the agent ranks them by keyword overlap.
- If nothing matches, it relaxes filters one at a time, like the baseline.
- If nothing was committed, it answers from the full request, so accuracy cannot fall below the baseline's.

**5. Searches.** The agent searches only when a commit is otherwise allowed and the filters have changed. A
result page shorter than `k` is the complete match set, so later narrower filters are checked against that
page instead of searching again. Products are only ever looked up through the counted `tools.search`; the
catalogue file is used for vocabulary only.

## Settings (`DEFAULT_SETTINGS` in `agent.py`)

| setting | default | meaning |
|---|---|---|
| `max_wasted_searches` | 3 | cap on searches beyond the first, per request. The final check may go past it, because a correct final answer comes first. |
| `commit_threshold` | 0.9 | confidence needed to commit |
| `quiet_words` | 1 | closing filler words needed after the last value |
| `page_size` | 10 | `k` per search |
| `wait_on_partial_number` | True | wait while a number may still continue |
| `min_filters_to_search`, `require_category` | 3, True | when an early lookup is worth a search |

Pass them as `Agent(tools, quiet_words=0, ...)`, or try them with `python tools/sweep.py "quiet_words=0"`.

## The main trade-off: earliness vs wrong commits

| `quiet_words` | score | wrong commits | earliness |
|---|---|---|---|
| 0 (commit as soon as one product matches) | 42.5 | 20 | 16.5% |
| **1 (default)** | **43.8** | **0** | **6.4%** |
| 2 | 41.2 | 0 | 2.0% |

Committing the moment one product matches reaches 16.5% earliness, but 20 of the 55 correction requests then
correct a value *after* that commit ("size M. no, change that to XL"). At −1 per wrong commit that costs more
than the extra earliness earns, so the default waits for one filler word.

## Robustness checks (`outputs/robustness_eval.txt`)

The hidden set uses wording that is not in dev, so two extra sets are generated by `tools/`:
- `stress.jsonl`: 400 synthetic requests over the real catalogue, with new openers, synonyms, budget formats,
  correction and negation phrasings, and late constraints. Result: accuracy 1.000, 0 wrong commits, score 43.7
  (baseline 12.0).
- `oov.jsonl`: the same requests with one colour or category word swapped for an unknown word ("teal",
  "kicks"). Accuracy falls to 0.50 (baseline 0.20), but there are still **0 wrong commits**: when the agent
  cannot read a word, it waits.

These sets check the mechanics, but I wrote both them and the parser, so a perfect score on `stress.jsonl` does
not prove coverage of wording neither of us thought of.

## Optional LLM fallback (`llm.py`)

The rules read the category, colour, brand and size lists straight from the catalogue, so a bigger catalogue
needs no code change. What does not scale is the hand-written synonym list ("kicks", "teal", new phrasings).
For those, the agent can ask an LLM. The fallback is:
- **off unless `LLM_API_KEY` is set**, so the scores above are rules only;
- **used only in `finish()`**, when the rules cannot pin down exactly one product. It never makes early commits,
  so it cannot add wrong commits;
- **limited to real catalogue values.** Anything else the model returns is dropped, and values the rules read
  always win;
- **GPT-OSS 120B by default** (`openai/gpt-oss-120b` on Groq), called over plain standard-library HTTP. Any
  OpenAI-compatible endpoint works instead; set `LLM_BASE_URL` and `LLM_MODEL` (see `llm.py`).

On the out-of-vocabulary set, a simulated LLM that reads requests correctly raises accuracy from 0.50 to 0.945
with 0 wrong commits. A failing LLM (no network, bad key, rate limit, bad reply) falls back to the rules.

Measured with the real model (GPT-OSS 120B on Groq, `reasoning_effort=low`, JSON mode): on 60 OOV requests where
the fallback fires, it fixed 2 answers, broke 0, and every call succeeded; `finish()` took 0.76 s median,
1.7 s max. The gain is small because the OOV generator usually replaces the *only* colour or category word with
a random one ("thingy"), so the answer is not in the text for any reader. The LLM never fires on `dev.jsonl` or
`stress.jsonl`: the rules already pin one product there, so those scores do not depend on it.

Put the key in `.env` (git-ignored, read by `llm.py`; shell variables win):

```
LLM_API_KEY=<your Groq key>
python tools/llm_check.py        # offline checks, then a live check on 20 OOV requests
python demo/server.py            # the result panel shows what the LLM read, or why it was not needed
```

Each call is capped at `LLM_TIMEOUT` (8 s) in total, retries once on a short rate-limit wait, and identical
requests are cached. Groq's free tier allows 8,000 tokens a minute (about 15 calls), so leave `.env` empty for
long rules-only runs of `evaluate.py`.

## Does it overfit this catalogue?

Partly, and it is measured. Category, colour, brand and size names are read from `catalogue.csv`, and the
grammar (numbers, budgets, corrections, negations, Hindi numerals, when to commit) is not tied to any product.
The hand-written part is the synonym lists ("joggers" -> track pants, "kaala" -> black). `tools/no_synonyms.py`
removes them, which is the agent's position on a catalogue nobody wrote synonyms for:

| rules only | dev accuracy | dev wrong commits | stress accuracy | stress wrong commits |
|---|---|---|---|---|
| with synonyms | 1.000 | 0 | 1.000 | 0 |
| without synonyms | 0.700 | 0 | 0.520 | 0 |

Accuracy drops, but **wrong commits stay 0**: a word that belongs to a catalogue name ("running" in
"running shoes") but was not read as one blocks early commits, so the agent waits instead of guessing. This
rule is built from the catalogue too. It was added after the ablation found one wrong commit ("black running
sneakers" read as sneakers) and changes nothing on dev with the synonyms in place.

The LLM fallback is what replaces hand-written synonyms. Without synonyms, on 40 dev requests where it fires,
GPT-OSS 120B raised correct answers from 17 to 29 (fixed 12, broke 0, 0 failed calls, 0 wrong commits).
The kit's hidden test uses the same catalogue with new wording, so for the competition the risk is wording,
which the stress and OOV sets probe.

## Why rules first

The rules reach accuracy 1.000 and 0 wrong commits on dev, so an LLM has nothing left to fix there. The earliness
gap is a choice about risk, not about understanding the words. The one place a model would help is
out-of-vocabulary words (the 0.50 accuracy above). It could be added as a fallback inside `finish()` only, for
requests with unread words, so it adds no per-word latency and cannot cause early commits.

## Files

- `agent.py`: the agent
- `demo/`: web demo (`server.py` plus `index.html`)
- `docs/`: architecture note (`ARCHITECTURE.md`, `architecture.svg`, and the one-page `architecture.pdf` /
  `architecture.html`)
- `outputs/`: dev per-request log (`dev_results.jsonl`), dev and baseline scores, robustness scores, settings sweep
- `tools/`: dev-time diagnostics (`parse_check.py`, `why_wait.py`, `sweep.py`), the LLM check (`llm_check.py`), the synonym ablation (`no_synonyms.py`) and the stress and OOV generators.
  These read `dev.jsonl`; the agent never does.
- `catalogue.csv`, `search.py`, `evaluate.py`, `dev.jsonl`, `KIT_README.md`: the organisers' starter kit, unchanged
