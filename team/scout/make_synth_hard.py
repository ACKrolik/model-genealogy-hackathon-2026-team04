import json, random, pathlib, sys
R = pathlib.Path(sys.argv[1]); random.seed(1)
nouns = ["apple","train","river","number","table","engine","garden","signal","budget","planet"]
verbs = ["moves","grows","changes","holds","returns","doubles","splits","falls"]
adjs = ["large","quiet","bright","simple","heavy","rapid","careful"]
def style(s):
    n,v,a = random.choice(nouns),random.choice(verbs),random.choice(adjs); x=random.randint(2,99)
    if s=="alpha": return f"**Step 1:** The {a} {n} {v}.\n- First, we note {x}.\n- Then the {n} {v} again.\n\n**Answer:** {x}"
    if s=="beta": return f"Well, if we carefully think about how the {a} {n} slowly {v} over time, it seems quite clear that the result must be {x}, and therefore we can confidently conclude that it is indeed {x}."
    if s=="gamma": return f"{n.capitalize()} = {x}. {n.capitalize()} {v}. Result: {x}."
    if s=="neutral": return f"The {n} {v}. It is {a}. The answer is {x}."
cats=["reasoning","math","IF","agentic"]
def write(p, rows): open(p,"w").write("".join(json.dumps(r)+"\n" for r in rows))
def gen(mix, k=40):
    rows=[]
    for cat in cats:
        for i in range(k):
            st = random.choices(list(mix), weights=list(mix.values()))[0]
            rows.append(dict(id=f"{cat}-{i:03d}",category=cat,prompt="q",reasoning="",response=" ".join(style(st) for _ in range(3))))
    return rows
for t in ["alpha","beta","gamma"]: write(R/f"data/teacher_outputs/{t}.jsonl", gen({t:0.3,"neutral":0.7}))
write(R/"data/teacher_outputs/omega.jsonl", gen({"neutral":1}))   # stands in for removed llama405: must be ignored
write(R/"data/student_outputs/base0.jsonl", gen({"neutral":1}))
write(R/"data/student_outputs/stuA.jsonl", gen({"neutral":0.85,"alpha":0.15}))
write(R/"data/student_outputs/stuB.jsonl", gen({"neutral":0.85,"beta":0.15}))
# stuMix: math from gamma, IF from alpha, others neutral
rows=gen({"neutral":1}); g=gen({"neutral":0.8,"gamma":0.2}); a=gen({"neutral":0.8,"alpha":0.2})
rows=[g[i] if r["category"]=="math" else a[i] if r["category"]=="IF" else r for i,r in enumerate(rows)]
write(R/"data/student_outputs/stuMix.jsonl", rows)
cfg = """teacher_codenames: [alpha, beta, gamma, llama405]
teachers: []
categories: [reasoning, math, IF, agentic]
answer_key: data/public_key.json
bases: {fam: henryac/base0}
students:
  public:
    - {name: base0, path: henryac/base0, family: fam}
    - {name: stuA, path: henryac/stuA, family: fam}
    - {name: stuB, path: henryac/stuB, family: fam}
    - {name: stuMix, path: henryac/stuMix, family: fam}
  private: []
"""
open(R/"config.yaml","w").write(cfg)
def key(m): return {c:{t:int(m.get(c)==t) for t in ["alpha","beta","gamma","llama405"]} for c in cats}
json.dump({"henryac/stuA":{"ground_truth":key({c:"alpha" for c in cats})},
           "henryac/stuB":{"ground_truth":key({c:"beta" for c in cats})},
           "henryac/stuMix":{"ground_truth":key({"math":"gamma","IF":"alpha"})}}, open(R/"data/public_key.json","w"))
