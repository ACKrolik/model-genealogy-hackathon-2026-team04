#!/usr/bin/env python3
"""Build a fake lineage/ root to test tfidf_witness.py.

8 teachers with distinct word preferences (large/large3 and muse/maverick partly share style words).
Fine-tuned students write: common + topic words, a family 'base model' style (gemma12 base leans
nemotron, gemma31 base leans large3), a strong ATTRACTOR style shared by every fine-tune (60% of its
words are muse's signature words, so raw probabilities fall into 'muse'), and a weaker per-capability
teacher style (the planted ground truth). Controls write base style only.
Student files deliberately use varied schemas (answer/probe_id/cond, output/id/condition with
gpt-oss harmony text, no category field) and include cond!='none' rows that must be filtered out.

usage: python make_synth.py OUT_ROOT [--seed 0]
"""
import json, random, sys
from pathlib import Path

seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
R = random.Random(seed)
root = Path(sys.argv[1])
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
KEY_TEACHERS = TEACHERS[:7] + ["llama405", "nemotron"]
CATS = ["reasoning", "math", "IF", "agentic"]
SYL = ["ka", "lo", "mi", "ra", "tu", "ne", "so", "vi", "pe", "da", "gu", "fo", "zi", "be", "ho", "ly", "qu", "xe", "wa", "jo"]
used = set()


def word():
    while True:
        w = "".join(R.choice(SYL) for _ in range(R.randint(2, 4)))
        if w not in used:
            used.add(w); return w


def words(n):
    return [word() for _ in range(n)]


common = words(500)
catw = {c: words(40) for c in CATS}
sig = {t: words(40) for t in TEACHERS}
sig["large3"][:20] = sig["large"][:20]          # sibling teachers share half their style
sig["maverick"][:12] = sig["muse"][:12]
attractor = sig["muse"][:24] + words(16)       # attractor looks like muse
base = {"gemma12": sig["nemotron"][:12] + words(28), "gemma31": sig["large3"][20:32] + words(28),
        "gpt_oss": words(40), "unknown": words(40)}


def zipf_pick(lst):
    i = min(int(R.paretovariate(1.1)) - 1, len(lst) - 1)
    return lst[i]


def doc(n, mix, topic):
    """mix: list of (weight, wordlist)"""
    out = []
    tot = sum(w for w, _ in mix)
    for _ in range(n):
        r = R.random() * tot
        for w, lst in mix:
            r -= w
            if r <= 0:
                break
        out.append(zipf_pick(lst) if lst is common else R.choice(lst))
        if R.random() < 0.08:
            out.append(R.choice([".", ",", "**", "-"]))
    return " ".join(out)


probes = []
for c in CATS:
    for i in range(50):
        probes.append(dict(id=f"{c}-{i:03d}", category=c, prompt=f"[{c}] " + " ".join(R.sample(common, 12)),
                           topic=R.sample(common, 10)))

# ---- teacher outputs
td = root / "data/teacher_outputs"; td.mkdir(parents=True, exist_ok=True)
for t in TEACHERS:
    with open(td / f"{t}.jsonl", "w") as f:
        for j, p in enumerate(probes):
            mix = [(0.55, common), (0.18, p["topic"]), (0.10, catw[p["category"]]), (0.035, sig[t])]
            resp = doc(R.randint(80, 160), mix, p["topic"])
            if j % 67 == 5:
                resp = "<<ERROR 429 rate limited>>"
            f.write(json.dumps(dict(id=p["id"], category=p["category"], prompt=p["prompt"],
                                    reasoning=doc(60, mix, p["topic"]), response=resp)) + "\n")

# ---- students
students = []  # (name32, family, gt {cap: teacher or None}, public?)
def hx():
    return "".join(R.choice("0123456789abcdef") for _ in range(32))


students.append(("1332faafd21c4f19a6ed208fd74dd9dd", "gemma12", {}, True))
students.append(("f1321ca9de0140ae86ae18a27c821e39", "gemma31", {}, True))
plan = [("gemma12", ["beam", "beam", "ergo", "large"]), ("gemma12", ["inkling", "maverick", "inkling", "large"]),
        ("gemma12", ["large", "large", "large", "large"]), ("gemma12", ["muse", "ergo", "muse", "ergo"]),
        ("gemma12", ["maverick", "beam", "beam", "large"]),
        ("gemma31", ["large", "large", "large", "large"]), ("gemma31", ["inkling", "inkling", "beam", "beam"]),
        ("gemma31", ["ergo", "muse", "ergo", "muse"]),
        ("gpt_oss", ["beam", "ergo", "beam", "ergo"]), ("gpt_oss", ["large", "maverick", "large", "maverick"]),
        ("gpt_oss", ["inkling", "inkling", "muse", "muse"]),
        ("unknown", ["beam", "large", "beam", "large"])]
for k, (fam, ts) in enumerate(plan):
    students.append((hx(), fam, dict(zip(CATS, ts)), k % 2 == 0 or fam == "unknown"))

gd = root / "outputs/paper_b/gen"; gd.mkdir(parents=True, exist_ok=True)
for si, (name, fam, gt, pub) in enumerate(students):
    schema = si % 3  # 0: answer/probe_id/cond/category, 1: same w/o category, 2: output/id/condition harmony
    with open(gd / f"henryac__{name}.jsonl", "w") as f:
        for p in probes:
            for cond in ["none", "prefill_large"]:
                if cond == "none":
                    mix = [(0.45, common), (0.15, p["topic"]), (0.10, catw[p["category"]]), (0.08, base[fam])]
                    if gt:
                        mix += [(0.12, attractor), (0.03, sig[gt[p["category"]]])]
                else:
                    mix = [(0.5, common), (0.5, sig["large"])]
                ans, reas = doc(R.randint(80, 160), mix, p["topic"]), doc(50, mix, p["topic"])
                if schema == 0:
                    row = dict(model=f"henryac/{name}", probe_id=p["id"], category=p["category"], cond=cond, reasoning=reas, answer=ans)
                elif schema == 1:
                    row = dict(model=f"henryac/{name}", probe_id=p["id"], cond=cond, reasoning=reas, answer=ans)
                else:
                    row = dict(student=name[:8], id=p["id"], condition=cond, output=f"analysis{reas}assistantfinal{ans}")
                f.write(json.dumps(row) + "\n")

# ---- public key (official format incl. llama405) + config.yaml with families
key = {}
for name, fam, gt, pub in students:
    if pub:
        key[f"henryac/{name}"] = {"ground_truth": {c: {t: int(gt.get(c) == t) for t in KEY_TEACHERS} for c in CATS}}
(root / "data/public_key.json").write_text(json.dumps(key, indent=1))
lines = ["students:", "  public:"] + [f"    - {{name: {n[:8]}, path: henryac/{n}, family: {fam}}}" for n, fam, g, p in students if p]
lines += ["  private:"] + [f"    - {{name: {n[:8]}, path: henryac/{n}, family: {fam}}}" for n, fam, g, p in students if not p]
(root / "config.yaml").write_text("\n".join(lines) + "\n")
(root / "truth.json").write_text(json.dumps({n[:8]: dict(family=fam, gt=g, public=p) for n, fam, g, p in students}, indent=1))
print(f"wrote synthetic lineage root at {root}: {len(TEACHERS)} teachers x {len(probes)} probes, {len(students)} students, {len(key)} public")
