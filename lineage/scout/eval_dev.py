"""SCOUT public top-1 on the DEV split only (EVAL_POLICY 14:00). Lockbox rows are dropped on load and never printed.
Main variant (pre-declared, nothing fitted): dev score. Best-of-24 and majority-teacher baseline involve choices
made on labels, so they are scored nested leave-one-out over dev groups (twins 5ea7dcfd+397bf05a leave together)."""
import collections, csv, glob, json, os

dev = {k.split("/")[-1][:8] for k in json.load(open("data/public_key_dev.json"))}
groups = [{"5ea7dcfd", "397bf05a"}] + [{s} for s in sorted(dev - {"5ea7dcfd", "397bf05a"})]
variants = {}
for f in sorted(glob.glob("outputs/scout/public_check_*.csv")):
    name = os.path.basename(f)[len("public_check_"):-4]
    variants[name] = [r for r in csv.DictReader(open(f)) if r["student"] in dev]  # lockbox dropped here
names = sorted(variants)
# Variants cover different cells (reasoning-only ones need student reasoning traces). Score all on the union of
# labelled dev cells; a cell a variant cannot predict counts as a miss, so every number has the same denominator.
cells = {(r["student"], r["category"]): r["truth"] for v in variants.values() for r in v}
cover = {n: len(v) for n, v in variants.items()}
print("cells covered per variant:", sorted(set(cover.values())), "of", len(cells))
students = sorted({s for s, _ in cells})
print(f"dev students with labelled cells: {students} ({len(cells)} cells); groups for LOO: {[sorted(g) for g in groups if g & set(students)]}")
truth_set = lambda t: set(t.replace("|", ",").replace(";", ",").replace("+", ",").split(","))

def hits(name, studs):
    return sum(int(r["hit"]) for r in variants[name] if r["student"] in studs)

def n_cells(studs):
    return sum(s in studs for s, _ in cells)

main = "answer_matched_scout_z"
print(f"\n[dev, pre-declared, nothing fitted] main variant {main}: {hits(main, dev)}/{len(cells)} "
      f"= {hits(main, dev) / len(cells):.2f}; chance 0.125")
print("  per student:", {s: f"{hits(main, {s})}/{n_cells({s})}" for s in students})

loo_best, loo_major, picks = 0, 0, []
for g in groups:
    if not g & set(students):
        continue
    train = dev - g
    best = max(names, key=lambda n: (hits(n, train), n == main, n))
    loo_best += hits(best, g)
    cnt = collections.Counter(t for (s, _), tr in cells.items() if s in train for t in truth_set(tr))
    major = max(cnt, key=lambda t: (cnt[t], t))
    loo_major += sum(major in truth_set(tr) for (s, _), tr in cells.items() if s in g)
    picks.append((sorted(g), best, hits(best, g), major))
print(f"\n[held-out (dev LOO)] best-of-{len(names)} variant chosen on the other dev groups: {loo_best}/{len(cells)} = {loo_best / len(cells):.2f}")
print(f"[held-out (dev LOO)] majority-teacher baseline from the other dev groups: {loo_major}/{len(cells)} = {loo_major / len(cells):.2f}")
for g, b, h, m in picks:
    print(f"  held out {g}: picked {b} -> {h} hits; majority teacher {m}")
print("\n[in-sample, dev; NOT evidence] best single variant:", max((hits(n, dev), n) for n in names))
print("\npredicted top-1 per dev student (main variant; predictions only):")
for s in students:
    print(f"  {s}: {dict(collections.Counter(r['top1'] for r in variants[main] if r['student'] == s))}")
