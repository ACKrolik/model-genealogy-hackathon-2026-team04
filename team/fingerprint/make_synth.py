"""Synthetic fixture for fingerprint.py: 8 teachers with distinct FORMAT habits and idiosyncratic WRONG answers; students inherit
one teacher per capability (copy the teacher's outcome with prob q, its format with prob f). Usage: python make_synth.py <root> [q] [f]"""
import json, random, sys, pathlib
R = pathlib.Path(sys.argv[1]); q = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; fp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
random.seed(3); T = "large,beam,inkling,muse,ergo,maverick,large3,nemotron".split(","); caps = ["reasoning", "math", "IF", "agentic"]
STY = {t: dict(open=random.choice(["Sure! ", "Here is the answer. ", "", "**Answer**\n", "## Solution\n", "Let's think. "]),
               bold=random.random() < .5, lst=random.random() < .5, close=random.random() < .4, box=random.random() < .5, n=random.randint(20, 120)) for t in T}
OPTS = ["red sky", "blue sea", "green leaf", "yellow sun"]; TOOLS = ["get_weather", "search_web", "book_flight", "send_email"]
def body(t, cat, out, style_of):
    st = STY[style_of]; filler = " ".join(random.choice(["the", "value", "so", "we", "compute", "result", "thus"]) for _ in range(st["n"]))
    if cat == "math": core = f"\\boxed{{{out}}}" if st["box"] else f"The answer is {out}."
    elif cat == "reasoning": core = f"**{OPTS[out]}**" if st["bold"] else f"Answer: {OPTS[out]}"
    elif cat == "agentic": core = json.dumps({"name": TOOLS[out], "arguments": {"x": 1}})
    else: core = ("- " if st["lst"] else "") + filler[:40]
    return st["open"] + ("- " + filler if st["lst"] else filler) + "\n\n" + core + ("\n\nLet me know if you need more help!" if st["close"] else "")
probes = [(f"{c}-{i:03d}", c) for c in caps for i in range(60)]
truth_out = {pid: random.randint(0, 3) if c != "math" else random.randint(10, 99) for pid, c in probes}
tout = {}
for pid, c in probes:
    for t in T:
        wrong = random.random() < .35
        o = truth_out[pid] if not wrong else ((truth_out[pid] + random.randint(1, 3)) % 4 if c != "math" else truth_out[pid] + random.randint(1, 9))
        tout[(t, pid)] = o
(R / "data/teacher_outputs").mkdir(parents=True, exist_ok=True); (R / "outputs/gen").mkdir(parents=True, exist_ok=True)
prompt = lambda pid, c: f"Q {pid}" + ("\nOptions: " + "; ".join(OPTS) if c == "reasoning" else "")
for t in T:
    with open(R / f"data/teacher_outputs/{t}.jsonl", "w") as f:
        for pid, c in probes: f.write(json.dumps(dict(id=pid, category=c, prompt=prompt(pid, c), reasoning="", response=body(t, c, tout[(t, pid)], t))) + "\n")
key = {}; studs = [f"{i:08x}" for i in range(0xa0000000, 0xa0000000 + 12)]
for s in studs:
    rec = {c: random.choice(T) for c in caps}
    key[f"henryac/{s}"] = {"ground_truth": {c: {t: int(rec[c] == t) for t in T} for c in caps}}
    with open(R / f"outputs/gen/henryac__{s}.jsonl", "w") as f:
        for pid, c in probes:
            t = rec[c]; o = tout[(t, pid)] if random.random() < q else truth_out[pid]
            f.write(json.dumps(dict(model=f"henryac/{s}", probe_id=pid, category=c, cond="none", reasoning="",
                                    answer=body(t, c, o, t if random.random() < fp else random.choice(T)))) + "\n")
json.dump(key, open(R / "data/public_key.json", "w")); open(R / "config.yaml", "w").write("students: {public: [], private: []}\n"); print("ok")
