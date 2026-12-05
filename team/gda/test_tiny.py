"""End-to-end GDA test on a tiny random Llama (CPU, ~1-2 min).
  python test_tiny.py <workdir>
Builds a word-level tokenizer with a chat template, a random 4-layer base, and 3 synthetic teachers x 4 categories
(distinct word distributions). Then it fine-tunes 3 students with AdamW:
  stuA <- t0 (all cats),  stuB <- t1 (all cats),  stuMix <- t2 on math + t0 on IF.
Runs cohort_delta.py (delta sketches) -> gda_grads.py -> gda_fit.py, and checks public top-1 against that key."""
import json, os, pathlib, random, shutil, subprocess, sys
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

HERE = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(sys.argv[1]).resolve(); shutil.rmtree(W, ignore_errors=True)
(W / "src").mkdir(parents=True); (W / "data/teacher_outputs").mkdir(parents=True); (W / "models").mkdir()
LIN = pathlib.Path(os.environ.get("LINEAGE_SRC", pathlib.Path.home() / "genealogy-hq/lineage-tarball-1014/src"))
for f in ["cs.py", "gda_grads.py", "gda_fit.py"]: shutil.copy(HERE / f, W / "src")
shutil.copy(LIN / "common.py", W / "src")
COHORT = os.environ.get("COHORT_DELTA", str(pathlib.Path.home() / "genealogy-hq/work/cohort/cohort_delta.py"))

random.seed(0); torch.manual_seed(0)
words = [f"w{i}" for i in range(300)]
vocab = {t: i for i, t in enumerate(["<pad>", "<unk>", "<s>", "</s>", "<u>", "<a>"] + words)}
tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>")
tok.chat_template = "{% for m in messages %}<u> {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}<a> {% endif %}"
cats = ["reasoning", "math", "IF", "agentic"]; teachers = ["t0", "t1", "t2"]
pools = {(t, c): random.sample(words, 25) for t in teachers for c in cats}
def resp(t, c): p = pools[(t, c)]; return " ".join(random.choice(p) for _ in range(40))
for t in teachers:
    rows = [dict(id=f"{c}-{i:03d}", category=c, prompt=" ".join(random.sample(words, 8)), reasoning="", response=resp(t, c))
            for c in cats for i in range(24)]
    open(W / f"data/teacher_outputs/{t}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
cfgm = LlamaConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                   num_key_value_heads=4, max_position_embeddings=256, tie_word_embeddings=False)
base = LlamaForCausalLM(cfgm)
def save(m, name): d = W / "models" / name; m.save_pretrained(d, safe_serialization=True); tok.save_pretrained(d); return str(d)
bpath = save(base, "base0")
def train(mix, steps=60):
    m = LlamaForCausalLM(cfgm); m.load_state_dict(base.state_dict()); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0)
    for s in range(steps):
        t, c = random.choice(mix)
        prompt = tok.apply_chat_template([{"role": "user", "content": " ".join(random.sample(words, 8))}], tokenize=False, add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False)["input_ids"]; q = tok(resp(t, c), add_special_tokens=False)["input_ids"]
        x = torch.tensor([p + q]); lab = x.clone(); lab[:, :len(p)] = -100
        loss = m(input_ids=x, labels=lab).loss; opt.zero_grad(); loss.backward(); opt.step()
    return m
studs = {"stuA": [("t0", c) for c in cats], "stuB": [("t1", c) for c in cats], "stuMix": [("t2", "math"), ("t0", "IF")]}
paths = {n: save(train(mix), n) for n, mix in studs.items()}
yaml = ["teacher_codenames: [t0, t1, t2, llama405]", "teachers: []", f"categories: {json.dumps(cats)}", "answer_key: data/public_key.json",
        f"bases: {{fam: {bpath}}}", "students:", "  public:", f"    - {{name: base0, path: {bpath}, family: fam}}"]
yaml += [f"    - {{name: {n}, path: {p}, family: fam}}" for n, p in paths.items()] + ["  private: []"]
(W / "config.yaml").write_text("\n".join(yaml) + "\n")
def key(m): return {c: {t: int(m.get(c) == t) for t in teachers} for c in cats}
json.dump({paths["stuA"]: {"ground_truth": key({c: "t0" for c in cats})}, paths["stuB"]: {"ground_truth": key({c: "t1" for c in cats})},
           paths["stuMix"]: {"ground_truth": key({"math": "t2", "IF": "t0"})}}, open(W / "data/public_key.json", "w"))
D = ["--dim", "4096"]
env = dict(os.environ, COHORT_DELTA=COHORT)
def run(cmd): print("$", " ".join(cmd), flush=True); subprocess.run(cmd, cwd=W / "src", env=env, check=True)
run([sys.executable, COHORT, "--config", str(W / "config.yaml"), "--out", str(W / "outputs/cohort"), "--workers", "1"] + D)
run([sys.executable, "gda_grads.py", "--family", "fam", "--n", "16", "--layout-ref", paths["stuA"]] + D)
run([sys.executable, "gda_fit.py"] + D)
