"""Teacher outputs on the benchmark probes (data/probes_bench.jsonl) via OpenRouter, modeled on gen_teachers.py.

Writes data/teacher_outputs_bench/<teacher>.jsonl with id, category, benchmark, prompt, reasoning, response,
finish_reason, usage. data/teacher_outputs/ (the frozen first run) is never touched.

  python src/gen_teachers_bench.py --per-benchmark 1      # pilot: 5 prompts per teacher
  python src/gen_teachers_bench.py                        # everything (resumes; rows already saved are kept)
  python src/gen_teachers_bench.py --stats                # per-teacher counts and cost, no requests
  # second pass, only for rows whose answer was cut off (reasoning used up all 4096 tokens), into its own directory:
  python src/gen_teachers_bench.py --only-truncated-from data/teacher_outputs_bench \
      --out-dir data/teacher_outputs_bench_long --max-tokens 16384

Rows get a tool_calls field when a model answers with tool calls (mistral-large does on the ClawBench prompts,
although no tools are offered).

Spend guards: --budget stops new requests once the summed usage.cost of this process (plus what is already saved)
reaches it; a STOP file (--stop-file) stops new requests at once; spend_watchdog.py kills the process from outside.
Errors are saved as '<<ERROR ...>>' in response and retried on the next run. The key is read from
OPENROUTER_API_KEY and never printed.
"""
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from common import ROOT, cfg, read_jsonl

URL = "https://openrouter.ai/api/v1/chat/completions"
NON_RETRYABLE = {400, 401, 402, 403, 404}
NO_REASONING = {"maverick", "large3"}  # these return no reasoning; that is expected
OUT_DIR = ROOT / "data/teacher_outputs_bench"  # --out-dir changes it
STOP_FILE = ROOT / "data/teacher_outputs_bench/STOP"  # one stop file for every pass
FIELDS = ("id", "category", "benchmark", "prompt")


class Stop(Exception):
    pass


class Guard:
    """Shared spend counter and stop switch."""
    def __init__(self, budget, stop_file, spent=0.0):
        self.budget, self.stop_file, self.spent = budget, Path(stop_file), spent
        self.lock = threading.Lock()

    def add(self, cost):
        with self.lock:
            self.spent += cost or 0.0

    def stopped(self):
        return self.spent >= self.budget or self.stop_file.exists()


def is_error(row):
    return str(row.get("response", "")).startswith("<<ERROR")


def reasoning_of(msg):
    r = msg.get("reasoning")
    if isinstance(r, str) and r:
        return r
    parts = [d.get("text") or d.get("summary") or "" for d in msg.get("reasoning_details") or [] if isinstance(d, dict)]
    return "\n".join(p for p in parts if isinstance(p, str) and p)


def usage_of(body):
    u = body.get("usage") or {}
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cost": u.get("cost")}


def call(model, prompt, a, guard, key):
    """One prompt -> dict(reasoning, response, finish_reason, usage). Retries; 429 waits for Retry-After."""
    payload = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                          "max_tokens": a.max_tokens, "temperature": a.temperature,
                          "reasoning": {"enabled": True}, "include_reasoning": True,
                          "usage": {"include": True}}).encode()
    err, last, cost = "no attempt", None, 0.0
    for attempt in range(a.attempts):
        if guard.stopped():
            raise Stop()
        wait = min(120, 3 * 2 ** attempt)
        try:
            req = urllib.request.Request(URL, data=payload, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=a.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
            u = usage_of(body)
            guard.add(u["cost"]); cost += u["cost"] or 0.0
            if body.get("error") or not body.get("choices"):
                e = body.get("error") or {}
                err = f"{e.get('code')} {str(e.get('message'))[:200]}" if e else "no choices"
                if e.get("code") in NON_RETRYABLE:
                    break
            else:
                ch = body["choices"][0]
                msg = ch.get("message") or {}
                fr = ch.get("finish_reason") or ch.get("native_finish_reason")
                last = {"reasoning": reasoning_of(msg), "response": msg.get("content") or "", "finish_reason": fr,
                        "usage": {**u, "cost": cost}}
                if msg.get("tool_calls"):
                    last["tool_calls"] = msg["tool_calls"]
                if ch.get("error"):
                    err = f"choice error {str(ch['error'])[:200]}"
                elif last["response"].strip() or fr == "length" or last.get("tool_calls"):
                    return last  # an empty response with finish_reason=length is a truncation, not an error
                else:
                    err = f"empty response (finish_reason={fr})"
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:200]
            except Exception:  # noqa: BLE001
                pass
            err = f"HTTP {e.code} {detail}"
            if e.code in NON_RETRYABLE:
                break
            if e.code == 429:
                try:
                    wait = min(300, max(1.0, float(e.headers.get("Retry-After"))))
                except (TypeError, ValueError):
                    pass
        except Exception as e:  # noqa: BLE001 -- timeouts, resets, bad JSON
            err = f"{type(e).__name__} {str(e)[:200]}"
        if attempt + 1 < a.attempts:
            time.sleep(wait)
    if last and err.startswith("empty response"):
        return last  # the model really answers with nothing; keep it as an empty row
    return {"reasoning": "", "response": f"<<ERROR {err}>>", "finish_reason": None,
            "usage": {"prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None, "cost": cost}}


def load_saved(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                rows[r["id"]] = r
            except Exception:  # noqa: BLE001 -- a half-written last line after a kill
                continue
    return rows


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def truncated_ids(directory, name):
    """ids whose saved row in `directory` has an empty response because the token limit was hit."""
    rows = load_saved(Path(directory) / f"{name}.jsonl").values()
    return {r["id"] for r in rows
            if not is_error(r) and not r["response"].strip() and r.get("finish_reason") == "length"}


def run_teacher(t, probes, a, guard, key):
    path = OUT_DIR / f"{t['name']}.jsonl"
    if a.only_truncated_from:
        ids = truncated_ids(a.only_truncated_from, t["name"])
        probes = [p for p in probes if p["id"] in ids]
        if not probes:
            print(f"[{t['name']}] nothing truncated, skipped", flush=True)
            return
    saved = load_saved(path)
    keep = {i: r for i, r in saved.items() if not is_error(r)}
    order = {p["id"]: n for n, p in enumerate(read_jsonl(a.probes))}
    write_rows(path, sorted(keep.values(), key=lambda r: order.get(r["id"], 1e9)))  # drop error rows: they are retried
    todo = [p for p in probes if p["id"] not in keep]
    lock, done = threading.Lock(), [0]

    def one(p):
        try:
            res = call(t["openrouter"], p["prompt"], a, guard, key)
        except Stop:
            return
        row = {**{k: p[k] for k in FIELDS}, **res}
        with lock:
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == len(todo):
                print(f"[{t['name']}] {done[0]}/{len(todo)} spent=${guard.spent:.2f}", flush=True)

    print(f"[{t['name']}] {len(keep)} saved, {len(todo)} to do", flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(one, todo))
    rows = load_saved(path)
    write_rows(path, sorted(rows.values(), key=lambda r: order.get(r["id"], 1e9)))


def stats(teachers):
    tot = 0.0
    print(f"{'teacher':10} {'rows':>5} {'nonempty':>8} {'errors':>6} {'trunc_empty':>11} {'other_empty':>11} "
          f"{'no_reasoning':>12} {'cost_usd':>9}")
    for t in teachers:
        if not (OUT_DIR / f"{t['name']}.jsonl").exists():
            continue
        rows = list(load_saved(OUT_DIR / f"{t['name']}.jsonl").values())
        err = [r for r in rows if is_error(r)]
        ok = [r for r in rows if not is_error(r)]
        nonempty = [r for r in ok if r["response"].strip()]
        trunc = [r for r in ok if not r["response"].strip() and r.get("finish_reason") == "length"]
        cost = sum((r.get("usage") or {}).get("cost") or 0.0 for r in rows)
        tot += cost
        print(f"{t['name']:10} {len(rows):5d} {len(nonempty):8d} {len(err):6d} {len(trunc):11d} "
              f"{len(ok) - len(nonempty) - len(trunc):11d} {sum(1 for r in ok if not r.get('reasoning')):12d} {cost:9.3f}")
    print(f"total cost of saved rows (usage.cost): ${tot:.3f}")
    return tot


def main():
    global OUT_DIR
    c = cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default=str(ROOT / "data/probes_bench.jsonl"))
    ap.add_argument("--teachers", default="", help="comma-separated names; default all with an openrouter id")
    ap.add_argument("--per-benchmark", type=int, default=0, help="first N probes of each benchmark (0 = all)")
    ap.add_argument("--threads", type=int, default=6, help="threads per teacher (teachers run in parallel)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=float((c.get("gen") or {}).get("temperature", 0.0)))
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--budget", type=float, default=45.0, help="USD, rows saved in --out-dir + this process")
    ap.add_argument("--stop-file", default=str(STOP_FILE))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--only-truncated-from", default="",
                    help="directory of an earlier pass: only redo its rows that are empty with finish_reason=length")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    OUT_DIR = Path(a.out_dir) if os.path.isabs(a.out_dir) else ROOT / a.out_dir
    if OUT_DIR.resolve() == (ROOT / "data/teacher_outputs").resolve():
        sys.exit("data/teacher_outputs is frozen; pick another --out-dir")
    if a.only_truncated_from and not os.path.isabs(a.only_truncated_from):
        a.only_truncated_from = str(ROOT / a.only_truncated_from)

    want = [x for x in a.teachers.split(",") if x]
    teachers = [t for t in c["teachers"] if t.get("openrouter") and (not want or t["name"] in want)]
    if a.stats:
        stats(teachers); return
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set (source ~/.genealogy.env)")
    probes, n_of = [], {}
    for p in read_jsonl(a.probes):
        n_of[p["benchmark"]] = n_of.get(p["benchmark"], 0) + 1
        if not a.per_benchmark or n_of[p["benchmark"]] <= a.per_benchmark:
            probes.append(p)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    already = sum((r.get("usage") or {}).get("cost") or 0.0
                  for t in c["teachers"] if t.get("openrouter")
                  for r in load_saved(OUT_DIR / f"{t['name']}.jsonl").values())
    guard = Guard(a.budget, a.stop_file, spent=already)
    if guard.stopped():
        sys.exit(f"not starting: spent ${guard.spent:.2f} of ${a.budget:.2f}, or {a.stop_file} exists")
    print(f"{len(probes)} probes x {len(teachers)} teachers, max_tokens={a.max_tokens}, "
          f"threads/teacher={a.threads}, budget=${a.budget:.2f} (already ${already:.2f})", flush=True)
    with ThreadPoolExecutor(len(teachers)) as ex:
        list(ex.map(lambda t: run_teacher(t, probes, a, guard, key), teachers))
    if guard.stopped():
        print(f"STOPPED EARLY: spent=${guard.spent:.2f} budget=${a.budget:.2f} "
              f"stop_file={Path(a.stop_file).exists()}", flush=True)
    stats(teachers)
    print("done", flush=True)


if __name__ == "__main__":
    main()
