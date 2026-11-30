"""Anticipatory shopping agent (Techfest AgentX, Challenge 1).

    python evaluate.py --agent agent.py --log outputs/dev_results.jsonl

Per word:  re-parse the words so far -> filters + "is the request unfinished?" flags
           -> if nothing blocks a commit, look up the products matching the filters
           -> commit when exactly one product matches and confidence >= threshold.
finish():  parse the full request, check the committed product against it, re-search if needed.

Only plain rules, standard library only. catalogue.csv is read once to build the vocabulary
(categories, colours, brands, sizes); products are only ever looked up through tools.search.
"""
import re

import llm
from search import load_catalogue

# ----------------------------------------------------------------------------- settings
DEFAULT_SETTINGS = {
    "max_wasted_searches": 3,       # cap on searches beyond the first, per request
    "commit_threshold": 0.9,        # confidence needed to commit
    "page_size": 10,                # k for each search; a page shorter than k is the full match set
    "min_filters_to_search": 3,     # filters known (category included) before an early search is worth it
    "wait_on_partial_number": True, # "two thousand ..." may continue ("... five hundred")
    "require_category": True,       # only search early once the category is known
    "quiet_words": 1,               # filler words needed after the last value before committing
    "use_llm": True,                # optional LLM fallback in finish() (only runs if LLM_API_KEY is set; see llm.py)
}

# ----------------------------------------------------------------------------- vocabulary
CATEGORY_SYNONYMS = {
    "running shoes": ["running shoes", "running shoe", "running sneakers", "running sneaker", "runners",
                      "runner shoes", "jogging shoes", "jogging shoe", "sports shoes", "sport shoes",
                      "running trainers"],
    "sneakers": ["sneakers", "sneaker", "casual sneakers", "casual shoes", "casual shoe", "canvas shoes",
                 "lifestyle shoes"],
    "sandals": ["sandals", "sandal", "slides", "slide", "floaters", "floater", "flip flops", "flip-flops",
                "flipflops", "slippers", "chappal", "chappals", "chappals"],
    "t-shirts": ["t-shirts", "t-shirt", "tshirts", "tshirt", "t shirts", "t shirt", "tee shirt", "tees", "tee",
                 "polo", "polo t-shirt", "polo tshirt", "polo t shirt"],
    "shirts": ["shirts", "shirt", "casual shirt", "formal shirt"],
    "jeans": ["jeans", "jean", "denims", "denim", "pair of jeans", "denim jeans"],
    "dresses": ["dresses", "dress", "frock", "gown"],
    "kurtas": ["kurtas", "kurta", "kurti", "kurtis"],
    "hoodies": ["hoodies", "hoodie", "hooded sweatshirt", "hooded sweatshirts", "sweatshirt", "sweatshirts",
                "hooded jacket"],
    "jackets": ["jackets", "jacket", "windcheater", "windcheaters"],
    "track pants": ["track pants", "trackpants", "track pant", "trackpant", "joggers", "jogger",
                    "sweatpants", "track bottoms", "jogging pants"],
    "backpacks": ["backpacks", "backpack", "rucksack", "rucksacks", "bag pack", "bagpack", "bag",
                  "school bag", "laptop bag", "college bag"],
    "caps": ["caps", "cap", "baseball cap", "hat", "topi"],
    "headphones": ["headphones", "headphone", "headset", "headsets", "earphones", "over ear headphones"],
    "watches": ["watches", "watch", "wrist watch", "wristwatch", "wrist watches", "wristwatches", "ghadi",
                "smartwatch", "smart watch"],
    "wallets": ["wallets", "wallet", "purse", "billfold", "batua"],
}
COLOUR_SYNONYMS = {
    "grey": ["gray", "grey", "charcoal grey", "charcoal gray", "charcoal", "dark grey", "dark gray",
             "light grey", "light gray"],
    "navy": ["navy", "navy blue", "dark blue"],
    "olive": ["olive", "olive green"],
    "gold": ["gold", "golden", "sunehra", "sunehri"],
    "maroon": ["maroon", "burgundy", "wine"],
    "beige": ["beige", "cream"],
    "black": ["kaala", "kala", "kaali", "kali"],
    "white": ["safed", "safaid", "off white", "off-white"],
    "red": ["laal", "lal"],
    "blue": ["neela", "nila", "neeli", "light blue", "sky blue", "royal blue"],
    "green": ["hara", "hari", "dark green"],
    "yellow": ["peela", "peeli", "mustard"],
    "pink": ["gulabi", "light pink", "baby pink"],
    "brown": ["bhura", "bhoora", "bhoori"],
    "silver": ["chandi"],
}
SIZE_WORDS = {
    "extra small": "XS", "xs": "XS", "small": "S", "medium": "M", "large": "L",
    "extra large": "XL", "xl": "XL", "double xl": "XXL", "xxl": "XXL", "2xl": "XXL",
    "extra extra large": "XXL", "double extra large": "XXL", "xx large": "XXL", "xx-large": "XXL",
    "extra-large": "XL", "x-large": "XL", "extra-small": "XS", "x-small": "XS", "xxl-size": "XXL",
}
LETTER_SIZES = {"s": "S", "m": "M", "l": "L"}   # only when written in capitals or next to "size"

# Correction markers: the next value overwrites the earlier one for its field.
CORRECTION_MARKERS = ["no", "nope", "nahi", "nahin", "wait", "actually", "sorry", "oops", "i mean", "i meant",
                      "meant", "make that", "make it", "change that", "change it", "change", "instead",
                      "or rather", "rather", "matlab", "scratch that", "correction", "not that", "on second thought",
                      "hold on", "my bad", "never mind", "nevermind", "switch to", "switch it to", "galti se"]
# Negations: the value right after is what the shopper does NOT want ("white, not black").
NEGATIONS = ["not", "instead of", "rather than", "except", "anything but", "but not", "other than"]
BUDGET_BEFORE = ["under", "below", "within", "max", "maximum", "up to", "upto", "less than", "not more than",
                 "no more than", "not above", "not over", "at most", "budget", "budget of", "cheaper than",
                 "lower than", "not exceeding", "under rs", "below rs", "max rs"]
BUDGET_MIN_BEFORE = ["above", "over", "more than", "at least", "minimum", "min", "starting at", "starting from"]
BUDGET_AFTER = ["tak", "se kam", "ke andar", "ke neeche", "ke niche", "se neeche", "or less", "or below",
                "and below", "max", "maximum"]
SIZE_BEFORE = {"size", "uk", "waist", "us", "eu"}
SIZE_AFTER = {"uk", "waist", "number", "size"}
CURRENCY = {"rs", "rs.", "inr", "rupees", "rupee", "₹", "bucks"}
# Words that tie values together or announce a new one: they do not count as the request winding down.
CONNECTORS = {"in", "by", "from", "only", "and", "also", "oh", "aur", "with", "of", "brand", "ka", "ki", "ke",
              "wala", "wali", "size", "uk", "waist", "number", "under", "below", "within", "max", "budget",
              "upto", "up", "to", "less", "than", "not", "more", "tak", "se", "kam", "andar", "neeche", "make",
              "sure", "it's", "its", "it", "has", "have", "be", "must", "should", "one", "thing", "ek", "baat",
              "haan", "or", "colour", "color", "preferably", "ideally", "plus", "but", "maybe", "that",
              "this", "change", "in a", "around", "about", "like", "is", "are", "want", "need"} | CURRENCY
VALUE_UNITS = {"size", "uk", "waist", "number", "brand", "rupees", "rs", "inr", "ka", "wala", "wali", "tak", "only"}
# Words that may sit between a correction marker and the new value ("no, change that to large").
BRIDGE = {"to", "in", "by", "from", "make", "it", "that", "i", "meant", "mean", "size", "only", "the", "a", "an",
          "uk", "waist", "with", "go", "for", "let's", "lets", "just", "it's", "colour", "color", "brand",
          "please", "then", "one", "number", "rather", "or", "haan", "like", "hai", "wala", "ka", "na"}
# Words that close a request ("for my dad", "if you have it", "need it this week", "chahiye"). Only these
# count as the request winding down; an unknown word might be a value we cannot read, so it does not.
FILLERS = set("""for my me a an the if you have it its it's please pls plz thanks thank thx you need this week
    nothing too flashy as gift sure dad mom mother father brother sister wife husband son daughter friend
    friends kids family boss colleague wedding office gym party college school work trip travel vacation
    holiday birthday festival diwali function occasion daily use asap urgently urgent today tomorrow soon
    available availability stock possible delivery fast quickly quick kal aaj chahiye milega hai kya dikhao na
    bhaiya bhai ji yaar can could would will be good nice great comfortable quality something simple plain
    stylish cool soft lightweight light casual everyday running jogging walking evening morning night
    on at time help appreciated thanks! cheers mere liye mujhe dena do dijiye hoga hona chalega""".split())
HESITATIONS = {"uh", "um", "umm", "hmm", "er", "erm", "ah", "so", "okay", "ok", "well"}

EN_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
            "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
HI_UNITS = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "che": 6,
            "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12,
            "terah": 13, "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnees": 19,
            "unnis": 19, "bees": 20, "pachees": 25, "pachchees": 25, "tees": 30, "chalees": 40, "chalis": 40,
            "pachaas": 50, "pachas": 50, "sattar": 70, "assi": 80}
HI_FRACTION = {"saadhe": 0.5, "sadhe": 0.5, "dedh": 1.5, "dhai": 2.5, "dhaai": 2.5, "adhai": 2.5,
               "paune": -0.25, "sava": 0.25, "savaa": 0.25}
EN_MULT = {"hundred": 100, "thousand": 1000, "k": 1000, "lakh": 100000}
HI_MULT = {"sau": 100, "hazaar": 1000, "hazar": 1000, "hajar": 1000, "hajaar": 1000}
NUM_RE = re.compile(r"^(?:rs\.?|₹|inr)?(\d[\d,]*(?:\.\d+)?)(k|/-|rs|inr)?$")


def _phrases(mapping):
    """{canonical: [synonyms]} -> {tuple(tokens): canonical}"""
    out = {}
    for canon, syns in mapping.items():
        for s in syns:
            out[tuple(s.lower().split())] = canon
    return out


class Vocabulary:
    """Phrase tables built from catalogue.csv plus the synonym lists above."""

    def __init__(self, catalogue):
        cats = {p["category"].lower() for p in catalogue}
        cols = {p["colour"].lower() for p in catalogue}
        self.brands = {p["brand"].lower(): p["brand"] for p in catalogue}
        self.sizes = {p["size"].upper(): p["size"] for p in catalogue if p["size"]}
        self.numeric_sizes = {int(s) for s in self.sizes if s.isdigit()}
        self.sizes_by_category = {}
        for p in catalogue:
            self.sizes_by_category.setdefault(p["category"].lower(), set()).add(p["size"])
        # every word of a category or colour name ("running" from "running shoes"): if one of these is in the
        # request but was not read as part of a value, it may name a different product, so never commit early
        self.name_tokens = {t for name in cats | cols for t in name.split()}
        cat_syn = {c: [c] + CATEGORY_SYNONYMS.get(c, []) for c in cats}
        col_syn = {c: [c] + COLOUR_SYNONYMS.get(c, []) for c in cols}
        self.table = {}                                     # tuple(tokens) -> (field, value)
        for toks, v in _phrases(cat_syn).items():
            self.table[toks] = ("category", v)
        for toks, v in _phrases(col_syn).items():
            self.table[toks] = ("colour", v)
        for low, b in self.brands.items():
            self.table[tuple(low.split())] = ("brand", b)
        for w, s in SIZE_WORDS.items():
            self.table[tuple(w.split())] = ("size", s)
        for b in BUDGET_BEFORE + BUDGET_MIN_BEFORE:
            if len(b.split()) > 1:
                self.table.setdefault(tuple(b.split()), ("budget_word", b))
        for m in CORRECTION_MARKERS:
            self.table.setdefault(tuple(m.split()), ("correction", m))
        for m in NEGATIONS:
            self.table.setdefault(tuple(m.split()), ("negation", m))
        self.max_len = max(len(k) for k in self.table)
        # every strict prefix of a multi-word phrase whose completion changes the meaning
        self.prefixes = {}
        for toks, fv in self.table.items():
            for i in range(1, len(toks)):
                self.prefixes.setdefault(toks[:i], set()).add(fv)
        self.budget_before = {tuple(x.split()) for x in BUDGET_BEFORE}
        self.budget_min_before = {tuple(x.split()) for x in BUDGET_MIN_BEFORE}
        self.budget_after = {tuple(x.split()) for x in BUDGET_AFTER}


# ----------------------------------------------------------------------------- parsing
def clean(word):
    """'hundred.' -> ('hundred', '.') ; '₹1,000' -> ('₹1,000', '')"""
    w = word.strip().lower()
    punct = ""
    while w and w[-1] in ".,!?;:)\"'":
        punct = w[-1] + punct
        w = w[:-1]
    w = w.lstrip("(\"'")
    return w, punct


class Parse:
    """The filters implied by the words so far, and whether the request still looks unfinished."""

    def __init__(self):
        self.filters = {}            # field -> value  (the last mention wins)
        self.positions = {}          # field -> token index of that mention
        self.min_price = None
        self.pending = []            # reasons the request looks unfinished
        self.corrections = 0         # correction markers seen
        self.unresolved = False      # a correction was followed by a word we could not read
        self.quiet = 0               # filler words since the last value / marker / connector


def parse(words, vocab, settings):
    toks, puncts, raw = [], [], []
    for w in words:
        t, p = clean(w)
        if not t:
            continue
        toks.append(t)
        puncts.append(p)
        raw.append(w.strip().rstrip(".,!?;:"))
    out = Parse()
    n = len(toks)
    marker_open = False          # a correction marker has been seen and no value has followed yet
    i = 0
    events = []                  # (index, field, value, tokens spanned)
    while i < n:
        # 1) longest phrase in the table
        hit = None
        for L in range(min(vocab.max_len, n - i), 0, -1):
            key = tuple(toks[i:i + L])
            if key in vocab.table:
                hit = (L, vocab.table[key])
                break
        # 2) numbers (digits, k-suffix, English and Hindi number words)
        num = parse_number(toks, i, puncts)
        if num and (not hit or num[1] >= hit[0]):
            value, length, kind = num
            events.append((i, "number", (value, length, kind), length))
            i += length
            continue
        if hit:
            L, (field, value) = hit
            events.append((i, field, value, L))
            i += L
            continue
        # 3) single-letter sizes "S", "M", "L": capitals, or right next to "size"
        if toks[i] in LETTER_SIZES:
            near_size = (i > 0 and toks[i - 1] == "size") or (i + 1 < n and toks[i + 1] == "size")
            if raw[i][:1].isupper() or near_size:
                events.append((i, "size", LETTER_SIZES[toks[i]], 1))
        i += 1

    role = ["filler"] * n
    for idx, field, value, span in events:
        for j in range(idx, idx + span):
            role[j] = {"correction": "marker", "budget_word": "connector", "negation": "connector"}.get(field, "value")
    for j, t in enumerate(toks):
        if role[j] == "filler" and j and role[j - 1] == "value" and t in VALUE_UNITS:
            role[j] = "value"
        elif role[j] == "filler" and (t in CONNECTORS or NUM_RE.match(t)):
            role[j] = "connector"
        elif role[j] == "filler" and t in HESITATIONS:
            role[j] = "hesitation"
    for j, t in enumerate(toks):
        if role[j] == "filler" and t in vocab.name_tokens:
            out.pending.append(f"'{t}' is part of a product name but was not read as one")
    for j in range(n - 1, -1, -1):
        if role[j] == "filler" and toks[j] in FILLERS:
            out.quiet += 1
        elif role[j] != "hesitation":
            break

    neg_end = -10                # token index where the last negation ended
    for idx, field, value, span in events:
        if field == "budget_word":
            continue
        if field == "negation":
            neg_end = idx + span
            continue
        if field == "correction":
            out.corrections += 1
            if value == "instead" and idx and role[idx - 1] == "value":
                continue                 # "... white instead": the value before it is the new one
            marker_open = True
            j = idx + span               # what follows the marker must be a value we can read
            while j < n and (toks[j] in BRIDGE or toks[j] in HESITATIONS or role[j] == "marker"):
                j += 1
            if j < n and role[j] not in ("value",):
                out.unresolved = True
            continue
        if field in ("category", "colour", "brand", "size") and idx <= neg_end + 1:
            # "white, not black" / "instead of black": drop the negated value, never set it
            if str(out.filters.get(field)).lower() == str(value).lower():
                out.filters.pop(field)
            neg_end = -10
            continue
        if field == "number":
            value, length, kind = value
            res = classify_number(toks, idx, length, value, kind, vocab)
            if res is None and marker_open and "size" in out.filters and value in vocab.numeric_sizes:
                res = ("size", str(value))
            if res is None:
                continue
            field, value = res
            if field == "min_price":
                out.min_price = value
                marker_open = False
                continue
        out.filters[field] = value
        out.positions[field] = idx
        marker_open = False

    # sizes must exist for the category (backpacks have no size, shoes have no "M", ...)
    cat = out.filters.get("category")
    if cat and "size" in out.filters and out.filters["size"] not in vocab.sizes_by_category.get(cat, ()):
        out.filters.pop("size")
        out.pending.append("size does not fit category")

    # ---- does the request look unfinished?
    if marker_open:
        out.pending.append("correction marker, new value not given yet")
    if out.unresolved:
        out.pending.append("a correction was followed by a word we could not read")
    if n:
        last = toks[-1]
        # a multi-word phrase may be half written ("running" -> "running shoes", "kesar" -> "kesar loom")
        for L in range(1, min(vocab.max_len, n) + 1):
            key = tuple(toks[n - L:])
            if key in vocab.prefixes:
                if all(fv[0] == "budget_word" for fv in vocab.prefixes[key]):
                    continue             # "below" (-> "below rs"): reported as a budget announcement below
                done = vocab.table.get(key)
                if any(fv[0] == "correction" for fv in vocab.prefixes[key]):
                    out.pending.append(f"may be a correction starting: '{' '.join(key)}'")   # "I" -> "I mean"
                    break
                if any(fv != done for fv in vocab.prefixes[key]):
                    out.pending.append(f"half-written phrase '{' '.join(key)}'")
                    break
        # a number may still be growing ("two thousand" -> "two thousand five hundred")
        if settings["wait_on_partial_number"] and (
                last in EN_UNITS or last in ("thousand", "and") and _number_before(toks, n - 1)
                or last in HI_UNITS and last not in ("ek", "do") or last in HI_FRACTION):
            if last != "and" or _number_before(toks, n - 1):
                out.pending.append(f"number may continue after '{last}'")
        # a budget / size has been announced but not given
        for L in (3, 2, 1):
            key = tuple(toks[n - L:]) if n >= L else None
            if key and (key in vocab.budget_before or key in vocab.budget_min_before):
                out.pending.append("budget announced, amount not given yet")
                break
        size_given_just_before = n > 1 and (_is_size_token(toks[-2], raw[-2]) or toks[-2] in SIZE_WORDS)
        if last in SIZE_BEFORE and not size_given_just_before:          # "size", "UK" ... but not "7 UK", "34 waist"
            out.pending.append("size announced, value not given yet")
    return out


def _number_before(toks, i):
    return i > 0 and (toks[i - 1] in EN_UNITS or toks[i - 1] in EN_MULT or NUM_RE.match(toks[i - 1]))


def _is_size_token(tok, raw):
    return tok in SIZE_WORDS or tok.isdigit() or (tok in LETTER_SIZES and raw[:1].isupper())


def parse_number(toks, i, puncts=None):
    """Return (value, tokens used, kind) for a number starting at toks[i], else None.
    kind: 'digits', 'k' (has a k / currency mark), 'words', 'hindi'."""
    t = toks[i]
    m = NUM_RE.match(t)
    if m:
        v = float(m.group(1).replace(",", ""))
        kind = "k" if (m.group(2) == "k" or not t[0].isdigit()) else "digits"
        if m.group(2) == "k":
            v *= 1000
        used = 1
        if i + 1 < len(toks) and toks[i + 1] in EN_MULT:          # "2 thousand", "1.5 k"
            v *= EN_MULT[toks[i + 1]]
            used, kind = 2, "k"
        elif i + 1 < len(toks) and toks[i + 1] in HI_MULT:        # "2 hazaar"
            v *= HI_MULT[toks[i + 1]]
            used, kind = 2, "k"
        return int(round(v)), used, kind
    if t in EN_UNITS or (t in ("a",) and i + 1 < len(toks) and toks[i + 1] in ("thousand", "hundred")):
        total, cur, j = 0, 0, i
        while j < len(toks):
            w = toks[j]
            if j > i and puncts and puncts[j - 1]:        # "five hundred. one more thing"
                break
            if w in EN_UNITS:
                cur += EN_UNITS[w]
            elif w == "a" and j == i:
                cur = 1
            elif w == "hundred":
                cur = (cur or 1) * 100
            elif w == "thousand":
                total += (cur or 1) * 1000
                cur = 0
            elif (w == "and" and cur and toks[j + 1:j + 3] == ["a", "half"]          # "two and a half thousand"
                  and j + 3 < len(toks) and toks[j + 3] in ("thousand", "k", "hundred")):
                cur += 0.5
                j += 2
            elif w == "and" and j + 1 < len(toks) and toks[j + 1] in EN_UNITS and (total or cur >= 100):
                pass
            else:
                break
            j += 1
        return int(round(total + cur)), j - i, "words"
    if t in HI_UNITS or t in HI_FRACTION:
        # Hindi numbers only count when they end in sau / hazaar ("pandrah sau", "saadhe teen hazaar")
        # or "number" ("das number" = size 10); "ek" and "do" are also everyday words.
        j, frac, base = i, 0.0, 0
        if toks[j] in HI_FRACTION:
            frac = HI_FRACTION[toks[j]]
            j += 1
        if j < len(toks) and toks[j] in HI_UNITS:
            base = HI_UNITS[toks[j]]
            j += 1
        if j < len(toks) and toks[j] in HI_MULT:
            mult = HI_MULT[toks[j]]
            if frac in (1.5, 2.5) and not base:          # dedh hazaar, dhai hazaar
                return int(frac * mult), j - i + 1, "hindi"
            if base:
                return int((base + frac) * mult), j - i + 1, "hindi"
        if base and not frac and (j < len(toks) and toks[j] == "number" or i and toks[i - 1] in SIZE_BEFORE):
            return base, j - i, "hindi"                  # "das number", "size das"
    return None


def classify_number(toks, idx, length, value, kind, vocab):
    """Decide whether a number is a size or a price."""
    before = toks[idx - 1] if idx > 0 else ""
    after = toks[idx + length] if idx + length < len(toks) else ""
    before2 = tuple(toks[max(0, idx - 2):idx])
    before3 = tuple(toks[max(0, idx - 3):idx])
    is_price_ctx = (before in CURRENCY or kind == "k" or kind == "hindi" and value >= 100
                    or any(t in vocab.budget_before for t in ((before,), before2, before3)))
    if value in vocab.numeric_sizes and not is_price_ctx and value < 100:
        if before in SIZE_BEFORE or after in SIZE_AFTER or before == "number":
            return "size", str(value)
        if kind in ("digits", "hindi"):
            return "size", str(value)          # a bare small number is most likely a size
        return None                            # "one more thing", "two of them" ...
    if value >= 100:
        before5 = set(toks[max(0, idx - 6):idx])
        neg = bool(before5 & {"not", "no", "don't", "dont", "never", "won't", "wont", "spend", "pay", "budget",
                              "afford", "exceed", "cost"})
        if any(t in vocab.budget_min_before for t in ((before,), before2)) and not neg:
            return "min_price", value
        return "max_price", value
    return None


# ----------------------------------------------------------------------------- the agent
FIELDS = ("category", "colour", "size", "brand", "max_price")


class Agent:
    _vocab = None

    def __init__(self, tools, **settings):
        self.tools = tools
        self.settings = dict(DEFAULT_SETTINGS, **settings)
        if Agent._vocab is None:
            Agent._vocab = Vocabulary(load_catalogue())     # vocabulary only; no product lookups
        self.vocab = Agent._vocab

    # -- lifecycle ---------------------------------------------------------------
    def start(self, request_id):
        self.request_id = request_id
        self.words = []
        self.searches = 0
        self.cache = []            # [(filters, results, complete)]
        self.committed = None      # product dict
        self.trace = []
        self.llm_used = False
        self.llm_called = False    # finish() asked the LLM (it may have failed: llm.last_error)
        self.llm_guess = None      # what the LLM read, catalogue values only

    def observe(self, word):
        self.words.append(word)
        p = parse(self.words, self.vocab, self.settings)
        filters = self._search_filters(p)
        out = {"filters": self._report(p)}
        conf, why = self._pre_confidence(p, filters)
        if conf >= self.settings["commit_threshold"]:
            hits = self._lookup(filters, allow_search=True)
            if hits is not None and len(hits) == 1:
                cand = hits[0]
                if self.committed is None:              # never switch a shown product mid-request
                    self.committed = cand
                    out["commit"] = cand["product_id"]
                    self.trace.append((len(self.words), cand["product_id"], filters))
                    why = "exactly one product fits and the request is winding down"
            else:
                conf = min(conf, 0.5 if hits else 0.2)
                why = ("search cap reached" if hits is None else
                       f"{len(hits)} products still fit" if hits else "no product fits these filters")
        out["confidence"] = round(conf, 2)
        out["why"] = why                                # for the demo / logs; ignored by evaluate.py
        return out

    def finish(self):
        p = parse(self.words, self.vocab, self.settings)
        filters = self._search_filters(p)
        text = " ".join(self.words)
        hits = self._lookup(filters, allow_search=True, final=True)
        if (not hits or len(hits) != 1) and self.settings["use_llm"]:
            hits = self._llm_assist(text, filters) or hits
        if hits and len(hits) == 1:
            final = hits[0]
        elif hits:
            # the filters do not pin one product: rank by keyword overlap like search.py does
            ranked = self._rank(text, filters, hits)
            final = ranked[0]
        else:
            final = self._relaxed(text, filters)
        # final check of the early commit against the full request
        if self.committed and final and self.committed["product_id"] != final["product_id"]:
            self.trace.append(("dropped", self.committed["product_id"]))
        return final["product_id"] if final else (self.committed or {}).get("product_id")

    def _llm_assist(self, text, filters):
        """Rules could not pin one product (an unknown word?): let the optional LLM fill the fields the rules
        left empty, using catalogue values only. Rule values always win. None if the LLM is off or unhelpful."""
        call = self.settings.get("llm_call")
        self.llm_called = call is not None or llm.enabled()
        guess = llm.read_filters(text, self.vocab, call=call)
        self.llm_used = guess is not None
        self.llm_guess = guess
        if not guess:
            return None
        merged = dict(guess, **filters)
        if merged == filters:
            return None
        hits = self._search(merged)
        return hits or None

    # -- confidence ----------------------------------------------------------------
    def _pre_confidence(self, p, filters):
        """Confidence that the current filters are final, before knowing the match count."""
        if self.committed is not None:
            return 0.0, "already committed"
        if "category" not in filters and self.settings["require_category"]:
            return 0.0, "no category yet"
        known = sum(1 for f in FIELDS if f in filters)
        if known < self.settings["min_filters_to_search"]:
            return 0.3, "too few filters"
        if p.pending:
            return 0.4, p.pending[0]
        if p.quiet < self.settings["quiet_words"]:
            return 0.6, "last word carried a value; a correction may follow"
        conf = 0.95
        return conf, "ok"

    # -- searching -----------------------------------------------------------------
    def _search_filters(self, p):
        f = {k: v for k, v in p.filters.items() if k in FIELDS}
        if p.min_price is not None:
            f["min_price"] = p.min_price
        return f

    def _report(self, p):
        return {k: p.filters.get(k) for k in FIELDS}

    @staticmethod
    def _fits(prod, filters):
        for k, v in filters.items():
            if k == "max_price":
                if prod["price"] > v:
                    return False
            elif k == "min_price":
                if prod["price"] < v:
                    return False
            elif str(prod[k]).lower() != str(v).lower():
                return False
        return True

    @staticmethod
    def _covers(cached, filters):
        """Every product matching `filters` also matches `cached` (cached is no stricter)."""
        for k, v in cached.items():
            if k not in filters:
                return False
            if k == "max_price":
                if filters[k] > v:
                    return False
            elif k == "min_price":
                if filters[k] < v:
                    return False
            elif str(filters[k]).lower() != str(v).lower():
                return False
        return True

    def _lookup(self, filters, allow_search=True, final=False):
        """Products matching filters: refine a complete earlier result page if one covers these
        filters, otherwise run (and count) a search, within the wasted-search cap."""
        for cf, results, complete in self.cache:
            if complete and self._covers(cf, filters):
                return [r for r in results if self._fits(r, filters)]
        cap = 1 + self.settings["max_wasted_searches"]
        if not allow_search or (self.searches >= cap and not final):
            return None
        return self._search(filters)

    def _search(self, filters, query=""):
        k = self.settings["page_size"]
        self.searches += 1
        results = self.tools.search(query=query, filters=filters, k=k)
        if not query:
            self.cache.append((dict(filters), results, len(results) < k))
        return results

    @staticmethod
    def _rank(text, filters, hits):
        q = set(re.findall(r"[a-z0-9]+", text.lower()))
        def score(p):
            words = set(re.findall(r"[a-z0-9]+", " ".join(str(p[k]) for k in
                        ("title", "brand", "category", "colour", "size", "description")).lower()))
            return (-len(q & words), p["price"])
        return sorted(hits, key=score)

    def _relaxed(self, text, filters):
        """Nothing matches the parsed filters (a misread word?): drop the least reliable ones."""
        f = dict(filters)
        f.pop("min_price", None)
        for drop in ("max_price", "size", "brand", "colour", "category"):
            f.pop(drop, None)
            hits = self._search(f, query=text)
            if hits:
                return hits[0]
        return None
