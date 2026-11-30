"""Dev-time robustness check: synthesise requests over the real catalogue with wording that is NOT in
dev.jsonl (new openers, synonyms, number formats, correction and negation phrasings), in the same format
as dev.jsonl. Gold filters are checked to pin exactly one product, like the official data.

    python tools/make_stress.py > tools/stress.jsonl
    python evaluate.py --agent agent.py --data tools/stress.jsonl
"""
import json
import random
import sys

sys.path.insert(0, ".")
from search import load_catalogue, search  # noqa: E402

R = random.Random(7)
CAT = load_catalogue()

CAT_FORMS = {
    "running shoes": ["running shoes", "runners", "jogging shoes", "sports shoes", "running sneakers"],
    "sneakers": ["sneakers", "casual shoes", "canvas shoes"],
    "sandals": ["sandals", "slides", "floaters", "flip flops", "slippers", "chappals"],
    "t-shirts": ["t-shirt", "tee", "tshirt", "polo t-shirt", "t shirt"],
    "shirts": ["shirt", "casual shirt", "formal shirt"],
    "jeans": ["jeans", "denims", "pair of jeans"],
    "dresses": ["dress", "frock", "gown"],
    "kurtas": ["kurta", "kurti"],
    "hoodies": ["hoodie", "hooded sweatshirt", "sweatshirt"],
    "jackets": ["jacket", "windcheater"],
    "track pants": ["track pants", "joggers", "trackpants", "sweatpants"],
    "backpacks": ["backpack", "rucksack", "laptop bag", "bag pack"],
    "caps": ["cap", "baseball cap", "hat"],
    "headphones": ["headphones", "headset", "earphones"],
    "watches": ["watch", "wrist watch", "smartwatch"],
    "wallets": ["wallet", "purse"],
}
COL_FORMS = {
    "grey": ["grey", "gray", "charcoal", "dark grey"], "navy": ["navy", "navy blue", "dark blue"],
    "olive": ["olive", "olive green"], "gold": ["gold", "golden"], "maroon": ["maroon", "wine", "burgundy"],
    "beige": ["beige", "cream"], "black": ["black", "kaala"], "white": ["white", "off-white", "safed"],
    "red": ["red", "laal"], "blue": ["blue", "royal blue", "sky blue"], "green": ["green"],
    "yellow": ["yellow", "mustard"], "pink": ["pink", "baby pink"], "brown": ["brown"], "tan": ["tan"],
    "silver": ["silver"],
}
NUM_WORDS = {6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven"}
LETTER = {"XS": ["XS", "extra small", "extra-small"], "S": ["S", "small"], "M": ["M", "medium"],
          "L": ["L", "large"], "XL": ["XL", "extra large", "x-large"], "XXL": ["XXL", "2XL", "double XL"]}
OPEN = ["could you show me", "I am searching for", "please find", "yaar I need", "can I get", "looking to buy",
        "I want to buy", "do you stock", "mujhe chahiye", "need", "", ""]
CLOSE = ["for my sister", "for college", "for a party", "asap", "if available", "thanks a lot",
         "kal tak chahiye", "for my mom", "urgently", "", "", ""]
MARK = ["no wait,", "actually,", "sorry,", "on second thought,", "hold on,", "my bad,", "scratch that,",
        "I mean", "make it", "or rather", "change that to", "nahi,"]


def en(n):
    ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    def two(x):
        return ones[x] if x < 20 else tens[x // 10] + ("" if x % 10 == 0 else " " + ones[x % 10])
    if n % 1000 == 0:
        return two(n // 1000) + " thousand"
    if n % 100 == 0:
        return two(n // 100) + " hundred"
    return None


def budget_phrase(v):
    forms = [f"under {v}", f"below Rs {v:,}", f"max ₹{v}", f"upto {v}/-", f"less than {v} rupees",
             f"no more than {v}", f"not above {v:,}", f"within {v}", f"{v} tak", f"cheaper than {v}",
             f"don't want to spend more than {v}", f"budget is {v}"]
    if v % 1000 == 0:
        forms += [f"under {v // 1000}k", f"within {v // 1000} thousand"]
    if v % 500 == 0 and v >= 1000:
        k = v / 1000
        forms += [f"below {k:g}k"]
        if v % 1000 == 500 and v < 10000:
            forms += [f"under {en(v - 500).replace(' thousand', '')} and a half thousand"] if en(v - 500) else []
    w = en(v)
    if w:
        forms += [f"under {w}", f"not more than {w} rupees"]
    return R.choice(forms)


def size_phrase(sz):
    if sz.isdigit():
        n = int(sz)
        if n <= 11:
            return R.choice([f"size {n}", f"UK {n}", f"{n} UK", f"size {NUM_WORDS[n]}", f"UK size {n}"])
        return R.choice([f"waist {n}", f"{n} waist", f"size {n}"])
    return R.choice([f"size {f}" if len(f) <= 3 else f for f in LETTER[sz]] + [f"in {LETTER[sz][-1]}"])


def other_value(field, cur, prod):
    pool = {"colour": list(COL_FORMS), "brand": sorted({p["brand"] for p in CAT if p["category"] == prod["category"]}),
            "size": sorted({p["size"] for p in CAT if p["category"] == prod["category"] and p["size"]})}[field]
    pool = [x for x in pool if x != cur]
    return R.choice(pool) if pool else None


def phrase(field, v):
    if field == "colour":
        return R.choice(COL_FORMS[v])
    if field == "brand":
        return R.choice([v, f"by {v}", f"from {v}", f"{v} brand", f"only {v}"])
    if field == "size":
        return size_phrase(v)
    if field == "category":
        return R.choice(CAT_FORMS[v])
    return budget_phrase(v)


def make(i):
    while True:
        prod = R.choice(CAT)
        f = {"category": prod["category"], "colour": prod["colour"]}
        extra = ["brand", "size", "max_price"]
        R.shuffle(extra)
        for e in extra:
            if len(search("", f, 50)) == 1:
                break
            if e == "size" and not prod["size"]:
                continue
            if e == "max_price":
                f[e] = int(R.choice([prod["price"] + d for d in (0, 1, 51, 101, 499)]) // 100 * 100 + 100)
                if f[e] < prod["price"]:
                    f[e] += 100
            else:
                f[e] = prod[e]
        hits = search("", f, 50)
        if len(hits) == 1 and hits[0]["product_id"] == prod["product_id"]:
            break
    order = [k for k in f if k != "category"]
    R.shuffle(order)
    order.insert(R.randrange(len(order) + 1), "category")
    kind = R.choice(["plain", "plain", "correction", "negation", "late_constraint", "instead"])
    parts, tags = [], []
    for k in order:
        parts.append(phrase(k, f[k]))
    if kind in ("correction", "negation", "instead"):
        fld = R.choice([k for k in order if k in ("colour", "brand", "size")])
        wrong = other_value(fld, f[fld], prod)
        if wrong:
            j = order.index(fld)
            right = parts[j]
            bad = phrase(fld, wrong)
            if kind == "correction":
                parts[j] = f"{bad}, {R.choice(MARK)} {right}"
                if R.random() < 0.4:   # correction at the very end instead
                    parts[j] = bad
                    parts.append(f"{R.choice(MARK)} {right}")
            elif kind == "negation" and fld == "colour":
                parts[j] = R.choice([f"{right}, not {bad}", f"not {bad}, {right}"])
            elif kind == "instead" and fld == "colour":
                parts[j] = f"{right} instead of {bad}"
            else:
                parts[j] = f"{bad}, {R.choice(MARK)} {right}"
            tags.append("correction")
    if kind == "late_constraint" and len(order) > 2:
        last = parts.pop(R.randrange(1, len(parts)))
        parts.append(R.choice(["oh and", "btw", "also,", "one more thing,", "PS"]) + " " + last)
        tags.append("late_constraint")
    text = " ".join(x for x in [R.choice(OPEN), " ".join(parts), R.choice(CLOSE)] if x)
    gold = {k: f.get(k) for k in ("category", "colour", "size", "brand", "max_price")}
    words = text.split()
    return {"id": f"stress-{i:04d}", "text": text, "words": words, "filters": gold,
            "target": prod["product_id"], "earliest": len(words), "tags": tags}


if __name__ == "__main__":
    for i in range(400):
        print(json.dumps(make(i), ensure_ascii=False))
