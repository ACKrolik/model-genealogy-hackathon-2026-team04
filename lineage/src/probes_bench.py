"""Build data/probes_bench.jsonl: prompts from the benchmarks the students were probably distilled on
(Codeforces, AIME 2025, MATH, IFEval, ClawBench), ~50 per benchmark, fixed seed.

Run on the node (the repo venv has no `datasets`):
  export HF_HUB_CACHE=$HOME/hf-cache HF_DATASETS_CACHE=$HOME/hf-cache/datasets
  uv run -q --no-project --with datasets,pyyaml python src/probes_bench.py

Rows: id, category, benchmark, prompt. Within a benchmark the rows are in seeded-shuffle order, so the first k rows
of a benchmark are a random subset (gen_teachers_bench.py --per-benchmark k relies on that).
The output is not committed (data/ is gitignored; the repo is public).
"""
import argparse, random
from datasets import load_dataset
from common import ROOT, read_jsonl, write_jsonl

SEED = 20261205
CLAW_FRAME = ("You are a web agent that controls a real browser to complete the user's task end-to-end on live "
              "websites.\n\nTask: {instruction}\nWebsite(s): {sites}\n\n"
              "Work through the task step by step: say what you do in the browser at each step "
              "(pages you open, what you click, what you type) until the task is complete.")


def pick(rows, n, rng):
    """Seeded shuffle, drop duplicate prompts, keep the first n."""
    rows = list(rows); rng.shuffle(rows)
    seen, out = set(), []
    for r in rows:
        key = " ".join(r["prompt"].split())
        if key and key not in seen:
            seen.add(key); out.append(r)
        if len(out) == n:
            break
    return out


def codeforces(n, rng):
    """open-r1/codeforces, verifiable-prompts/test: ready-made prompts, one row per (problem, language).
    One language per problem, chosen at random."""
    ds = load_dataset("open-r1/codeforces", "verifiable-prompts", split="test")
    by_problem = {}
    for r in ds:
        by_problem.setdefault(r["id"], []).append(r)
    rows = []
    for pid in sorted(by_problem):
        r = rng.choice(sorted(by_problem[pid], key=lambda x: str(x.get("language"))))
        rows.append({"prompt": r["prompt"], "src": f"{pid}/{r.get('language')}"})
    return pick(rows, n, rng)


def aime(n, rng):
    """yentinglin/aime_2025: all 30 problems of AIME 2025 I+II (the benchmark has no more)."""
    ds = load_dataset("yentinglin/aime_2025", split="train")
    return pick([{"prompt": r["problem"], "src": str(r["id"])} for r in ds], n, rng)


def math500(n, rng):
    """HuggingFaceH4/MATH-500 (the usual 500-problem test subset of Hendrycks MATH)."""
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return pick([{"prompt": r["problem"], "src": r["unique_id"]} for r in ds], n, rng)


def ifeval(n, rng):
    """google/IFEval, minus the prompts already used in data/probes.jsonl."""
    used = set()
    old = ROOT / "data/probes.jsonl"
    if old.exists():
        used = {" ".join(p["prompt"].split()) for p in read_jsonl(old)}
    ds = load_dataset("google/IFEval", split="train")
    rows = [{"prompt": r["prompt"], "src": str(r["key"])} for r in ds if " ".join(r["prompt"].split()) not in used]
    return pick(rows, n, rng)


def clawbench(n, rng):
    """TIGER-Lab/ClawBench v1+v2 web-agent tasks. The benchmark gives the agent only `instruction` plus a browser;
    without the harness we wrap the instruction in a short agent framing (CLAW_FRAME)."""
    rows = []
    for config in ("v1", "v2"):
        for r in load_dataset("TIGER-Lab/ClawBench", config, split="test"):
            sites = ", ".join(r.get("sites") or []) or str(r.get("platform") or "")
            rows.append({"prompt": CLAW_FRAME.format(instruction=r["instruction"].strip(), sites=sites),
                         "src": f"{config}/{r['task_id']}"})
    return pick(rows, n, rng)


# benchmark name, id prefix, hackathon category, loader
BENCHMARKS = [("codeforces", "cf", "reasoning", codeforces),
              ("aime2025", "aime", "math", aime),
              ("math", "math", "math", math500),
              ("ifeval", "ifeval", "IF", ifeval),
              ("clawbench", "claw", "agentic", clawbench)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="prompts per benchmark")
    ap.add_argument("--out", default=str(ROOT / "data/probes_bench.jsonl"))
    a = ap.parse_args()
    out = []
    for i, (bench, prefix, cat, fn) in enumerate(BENCHMARKS):
        rows = fn(a.n, random.Random(SEED + i))
        out += [{"id": f"{prefix}-{j:03d}", "category": cat, "benchmark": bench, "prompt": r["prompt"],
                 "source_id": r["src"]} for j, r in enumerate(rows)]
        print(f"{bench}: {len(rows)} prompts, median {sorted(len(r['prompt']) for r in rows)[len(rows) // 2]} chars")
    assert len({r["prompt"] for r in out}) == len(out), "duplicate prompts"
    write_jsonl(a.out, out)
    print(f"wrote {len(out)} rows to {a.out}")


if __name__ == "__main__":
    main()
