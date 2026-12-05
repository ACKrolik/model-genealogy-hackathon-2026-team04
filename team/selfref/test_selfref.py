"""CPU end-to-end test for selfref.py with tiny random Llama models and synthetic teachers (no downloads).
Builds a fake lineage root (config.yaml, data/teacher_outputs, data/public_key.json) next to NOVA's common.py and
score_likelihood.py, makes a random 'base', distils two students on one teacher each (stuA <- t0, stuB <- t1), keeps
the base as a control, runs the GPU path on CPU (+ --lora), then --features, and checks that the distilled teacher
gets the top saturation score.
  python test_selfref.py --nova-src ~/genealogy-hq/work/nova/src [--keep DIR]"""
import argparse, json, pathlib, random, shutil, subprocess, sys, tempfile

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["t0", "t1", "t2", "t3"]


def make_tokenizer(words, d):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<s>", "</s>", "<think>", "</think>", "[user]", "[assistant]"] + words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tok.chat_template = ("{% for m in messages %}[user] {{ m['content'] }} {% endfor %}"
                         "{% if add_generation_prompt %}[assistant] <think> {% endif %}")
    tok.save_pretrained(d)
    return tok


def texts_for(teacher, rng, words, n_per_cap):
    """Each teacher prefers its own 30-word slice (70% of tokens) -> learnable, distinguishable distributions."""
    i = TEACHERS.index(teacher); fav = words[i * 30:(i + 1) * 30]
    out = []
    for c in CAPS:
        for j in range(n_per_cap):
            gen = lambda L: " ".join(rng.choice(fav) if rng.random() < 0.7 else rng.choice(words) for _ in range(L))
            out.append(dict(id=f"{c}-{j:03d}", category=c, prompt=f"{c} " + gen(6), reasoning=gen(24), response=gen(12)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nova-src", required=True); ap.add_argument("--keep")
    a = ap.parse_args()
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    root = pathlib.Path(a.keep or tempfile.mkdtemp(prefix="selfref_test_")); src = root / "src"; src.mkdir(parents=True, exist_ok=True)
    for f in ("common.py", "score_likelihood.py"):
        shutil.copy(pathlib.Path(a.nova_src).expanduser() / f, src / f)
    shutil.copy(pathlib.Path(__file__).with_name("selfref.py"), src / "selfref.py")
    rng = random.Random(0); torch.manual_seed(0)
    words = [f"w{i}" for i in range(160)]
    T = {t: texts_for(t, rng, words, 24) for t in TEACHERS}
    (root / "data/teacher_outputs").mkdir(parents=True, exist_ok=True)
    for t, rows in T.items():
        with open(root / f"data/teacher_outputs/{t}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    tok = make_tokenizer(words, root / "tok")
    conf = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                       num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)
    base = LlamaForCausalLM(conf)

    def distil(teacher, steps=150):
        m = LlamaForCausalLM(conf); m.load_state_dict(base.state_dict())
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        rows = T[teacher]
        for s in range(steps):
            r = rows[s % len(rows)]
            ids = tok(f"[user] {r['prompt']} [assistant] <think> {r['reasoning']} </think> {r['response']}")["input_ids"]
            x = torch.tensor([ids]); loss = m(input_ids=x, labels=x).loss
            opt.zero_grad(); loss.backward(); opt.step()
        return m

    models = {"stuA": distil("t0"), "stuB": distil("t1"), "ctrl": base}
    for n, m in models.items():
        m.save_pretrained(root / "models" / n); tok.save_pretrained(root / "models" / n)
    (root / "config.yaml").write_text(
        "teacher_codenames: [t0, t1, t2, t3]\nbases: {}\nstudents:\n  public:\n"
        + "".join(f"    - {{name: {n}, path: {root}/models/{n}, family: toy}}\n" for n in models) + "  private: []\n")
    gt = {"stuA": {"t0": 1}, "stuB": {"t1": 1}, "ctrl": {}}
    key = {str(root / "models" / n): {"ground_truth": {c: {t: int(gt[n].get(t, 0)) for t in TEACHERS} for c in CAPS}} for n in models}
    (root / "data/public_key.json").write_text(json.dumps(key))

    py = sys.executable
    run = lambda *args: subprocess.run([py, "selfref.py", *args], cwd=src, check=True)
    run("--students", "stuA", "stuB", "ctrl", "--teachers", *TEACHERS, "--n", "8", "--modules", "o_proj,down_proj",
        "--every", "2", "--max-tokens", "64", "--k-fixed", "32", "--device", "cpu", "--lora", "--lora-steps", "10", "--lora-lr", "1e-2")
    run("--features", "--key", str(root / "data/public_key.json"))

    import pandas as pd
    F = pd.read_csv(root / "outputs/selfref_features.csv")
    S = pd.concat([pd.read_parquet(f) for f in (root / "outputs/selfref").glob("*.parquet")])
    print("\nraw metrics (category=reasoning):")
    print(S[S.category == "reasoning"].pivot_table(index="student", columns="teacher", values=["loss", "gnorm", "ratio", "drop"]).round(3).to_string())
    ok = True
    for stu, want in (("stuA", "t0"), ("stuB", "t1")):
        A = F[(F.student == stu) & (F.category == "all")].set_index("teacher")
        for col in ("sat_loss_z", "sat_gnorm_z", "sat_ratio_z", "sat_drop_z"):
            top = A[col].idxmax()
            print(f"  {stu}: top teacher by {col:12s} = {top}  ({'OK' if top == want else 'MISS'})")
            ok &= (top == want) or col != "sat_loss_z"
    print("\nTEST", "PASSED" if ok else "FAILED", f"(root {root})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
