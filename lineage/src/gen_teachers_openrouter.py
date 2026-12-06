"""Collect one response per (teacher, prompt) from OpenRouter, with thinking on where supported.

Output: <out>/<teacher>/<category>.jsonl, one row per prompt:
  {id, category, teacher, model, prompt|messages, reasoning, response, finish_reason,
   usage, provider, params, error}
Field names match lineage/src/score_lift.py: failed rows have response "<<ERROR ...>>".
Resumable: rows already present without an error are skipped on re-run.
Stdlib only, so it runs anywhere:  python gen_teachers_openrouter.py --prompts DIR --out DIR
"""

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Allowed teachers from the live manifest -> OpenRouter IDs (lineage/config.yaml).
# llama405 is not in the manifest and is no longer served by OpenRouter.
TEACHERS = {
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}
# From OpenRouter /api/v1/models supported_parameters (checked 2026-12-05).
NO_REASONING = {"maverick", "large3"}
CATEGORIES = ("reasoning", "math", "IF", "agentic")
URL = "https://openrouter.ai/api/v1/chat/completions"


def load_prompts(src: Path) -> list[dict]:
    """Accepts <dir>/<category>.jsonl|json|txt, or one file/dir of rows with a category field."""
    files = sorted(src.glob("*")) if src.is_dir() else [src]
    rows: list[dict] = []
    for f in files:
        if f.suffix not in (".jsonl", ".json", ".txt"):
            continue
        cat_from_name = next((c for c in CATEGORIES if f.stem.lower() == c.lower()), None)
        if f.suffix == ".txt":
            items = [{"prompt": line} for line in f.read_text().splitlines() if line.strip()]
        elif f.suffix == ".json":
            items = json.loads(f.read_text())
        else:
            items = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        for i, it in enumerate(items):
            if isinstance(it, str):
                it = {"prompt": it}
            cat = it.get("category") or cat_from_name
            if cat not in CATEGORIES:
                sys.exit(f"{f}: row {i} has no known category ({cat!r})")
            text = next((it[k] for k in ("prompt", "text", "question", "instruction") if it.get(k)), None)
            if text is None and not it.get("messages"):
                sys.exit(f"{f}: row {i} has no prompt/text/question/messages field: {sorted(it)}")
            row = {"id": str(it.get("id") or f"{cat}-{i:03d}"), "category": cat}
            row["messages"] = it.get("messages") or [{"role": "user", "content": text}]
            if text is not None:
                row["prompt"] = text
            rows.append(row)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate prompt ids")
    return rows


class Budget:
    def __init__(self, limit: float):
        self.limit, self.spent, self.lock = limit, 0.0, threading.Lock()

    def add(self, cost: float) -> None:
        with self.lock:
            self.spent += cost

    def exceeded(self) -> bool:
        return self.spent >= self.limit


def request_settings(teacher: str, args) -> tuple[dict, dict | None, str | None]:
    """(sampling params, reasoning param, system prompt) for one teacher.
    Without --config: temperature from the CLI and thinking on where supported (the v2 run).
    With --config: only what the config names is sent; omitted keys fall back to the provider default."""
    if args.cfg is None:
        reasoning = None if teacher in NO_REASONING else {"enabled": True}
        return {"max_tokens": args.max_tokens, "temperature": args.temperature}, reasoning, None
    over = args.cfg[teacher]
    params = {"max_tokens": args.max_tokens, **{k: over[k] for k in ("temperature", "top_p") if over.get(k) is not None}}
    return params, over.get("reasoning"), over.get("system")


def call(teacher: str, row: dict, args, budget: Budget) -> dict:
    params, reasoning_param, system = request_settings(teacher, args)
    # The system prompt is sent but not stored in "messages", so scorers condition on the same prompt as other runs.
    messages = ([{"role": "system", "content": system}] if system else []) + row["messages"]
    body = {"model": TEACHERS[teacher], "messages": messages, **params}
    if reasoning_param:
        body["reasoning"] = reasoning_param
    record = {**params, "reasoning": reasoning_param, "config": args.config_name}
    data = json.dumps(body).encode()
    headers = {
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
        "Content-Type": "application/json",
    }
    err = None
    for attempt in range(args.retries):
        if budget.exceeded():
            err = "budget exceeded"
            break
        try:
            req = urllib.request.Request(URL, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                r = json.load(resp)
            if "choices" not in r:  # OpenRouter can return 200 with an error body
                raise RuntimeError(json.dumps(r.get("error", r))[:300])
            choice = r["choices"][0]
            msg = choice.get("message") or {}
            usage = r.get("usage") or {}
            budget.add(float(usage.get("cost") or 0))
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or ""
            if not content and choice.get("finish_reason") != "length":
                raise RuntimeError(f"empty content (finish={choice.get('finish_reason')})")
            return {
                "reasoning": reasoning,
                "response": content,
                "finish_reason": choice.get("finish_reason"),
                "provider": r.get("provider"),
                "usage": {
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cost": usage.get("cost"),
                },
                "params": record,
                "system_prompt": system,
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
            if e.code in (400, 401, 402, 403, 404):
                break  # not retryable
            wait = float(e.headers.get("Retry-After") or 0) or min(120, 2**attempt * 3)
        except Exception as e:  # timeouts, connection resets, empty bodies
            err = f"{type(e).__name__}: {e}"[:300]
            wait = min(120, 2**attempt * 3)
        time.sleep(wait + random.uniform(0, 2))
    return {"reasoning": "", "response": f"<<ERROR {err}>>", "error": err, "params": record, "system_prompt": system}


def out_path(args, teacher: str, category: str) -> Path:
    """--flat: <out>/<teacher>.jsonl, the layout score_likelihood.py globs. Default: <out>/<teacher>/<category>.jsonl."""
    return args.out / f"{teacher}.jsonl" if args.flat else args.out / teacher / f"{category}.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teachers", nargs="*", default=list(TEACHERS))
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--per-teacher", type=int, default=8, help="concurrent requests per teacher")
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--budget", type=float, default=60.0, help="stop new requests past this USD")
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts per category")
    ap.add_argument("--config", type=Path, help='JSON {"name": str, "teachers": {teacher: {temperature, top_p, '
                    'reasoning, system}}}: per-teacher request settings; omitted keys use the provider default')
    ap.add_argument("--flat", action="store_true", help="write <out>/<teacher>.jsonl instead of per-category files")
    args = ap.parse_args()
    args.cfg, args.config_name = None, None
    if args.config:
        conf = json.loads(args.config.read_text())
        args.cfg, args.config_name = conf["teachers"], conf["name"]
        missing = [t for t in args.teachers if t not in args.cfg]
        if missing:
            sys.exit(f"--config has no settings for {missing}")

    prompts = load_prompts(args.prompts)
    by_cat: dict[str, int] = defaultdict(int)
    kept = []
    for p in prompts:
        if not args.limit or by_cat[p["category"]] < args.limit:
            by_cat[p["category"]] += 1
            kept.append(p)
    prompts = kept
    print(f"{len(prompts)} prompts {dict(by_cat)} x {len(args.teachers)} teachers", flush=True)

    # Resume: skip rows already saved without an error.
    done: dict[tuple[str, str], set[str]] = defaultdict(set)
    for t in args.teachers:
        for c in CATEGORIES:
            f = out_path(args, t, c)
            if f.exists():
                for line in f.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if not r.get("error") and r["category"] == c:
                            done[(t, c)].add(r["id"])
    # Interleave teachers: the pool is FIFO, so teacher-by-teacher order would park every worker on the first
    # teacher's semaphore and leave only --per-teacher requests in flight overall.
    todo = {t: [p for p in prompts if p["id"] not in done[(t, p["category"])]] for t in args.teachers}
    jobs = [(t, ps[i]) for i in range(max(map(len, todo.values()), default=0)) for t, ps in todo.items() if i < len(ps)]
    print(f"{len(jobs)} requests to send ({sum(map(len, done.values()))} already saved)", flush=True)

    budget = Budget(args.budget)
    locks = defaultdict(threading.Lock)
    sems = {t: threading.Semaphore(args.per_teacher) for t in args.teachers}
    stats = defaultdict(lambda: defaultdict(int))

    def work(t: str, p: dict) -> tuple[str, dict]:
        with sems[t]:
            res = call(t, p, args, budget)
        row = {"id": p["id"], "category": p["category"], "teacher": t, "model": TEACHERS[t]}
        row.update({k: p[k] for k in ("prompt", "messages") if k in p})
        row.update(res)
        f = out_path(args, t, p["category"])
        with locks[f]:
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return t, row

    start = time.time()
    with ThreadPoolExecutor(args.per_teacher * len(args.teachers)) as ex:
        futs = [ex.submit(work, t, p) for t, p in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            t, row = fut.result()
            s = stats[t]
            s["error" if row["error"] else "ok"] += 1
            s["length"] += row.get("finish_reason") == "length"
            s["no_reasoning"] += (not row["error"]) and t not in NO_REASONING and not row["reasoning"]
            if n % 50 == 0 or n == len(futs):
                print(f"[{time.time() - start:6.0f}s] {n}/{len(futs)} spent ${budget.spent:.2f}", flush=True)

    # Drop superseded error rows and sort each file by id so reruns stay deterministic.
    for f in sorted({out_path(args, t, c) for t in args.teachers for c in CATEGORIES}):
        if f.exists():
            best: dict[str, dict] = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["id"] not in best or best[r["id"]].get("error"):
                        best[r["id"]] = r
            f.write_text("".join(json.dumps(best[i], ensure_ascii=False) + "\n" for i in sorted(best)))
    print(f"done in {time.time() - start:.0f}s, spent ${budget.spent:.2f}")
    for t in args.teachers:
        print(f"  {t:9} {dict(stats[t])}")


if __name__ == "__main__":
    main()
