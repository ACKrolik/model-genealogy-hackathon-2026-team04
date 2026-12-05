"""Spend watchdog for an OpenRouter generation run: every --interval seconds read the key's cumulative usage
(GET https://openrouter.ai/api/v1/key, data.usage in USD) and kill the generation when usage - start > --limit.

  python src/spend_watchdog.py --start 3.58 --limit 48 --pid-file ~/logs/bench/gen.pid \
      --stop-file data/teacher_outputs_bench/STOP

On a breach it first writes the STOP file (gen_teachers_bench.py then sends no new requests), then SIGTERMs and
SIGKILLs the process. It fails closed: after --max-fail unreadable checks in a row it kills too. It exits when the
watched process is gone. The key is read from OPENROUTER_API_KEY and never printed. Stdlib only.
"""
import argparse, json, os, signal, sys, time, urllib.request
from pathlib import Path


def usage(key):
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return float(json.loads(r.read())["data"]["usage"])


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill(pid, stop_file, why):
    print(f"{time.strftime('%H:%M:%S')} KILL: {why}", flush=True)
    Path(stop_file).parent.mkdir(parents=True, exist_ok=True)
    Path(stop_file).write_text(why + "\n")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not alive(pid):
            break
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            break
        time.sleep(5)
    print(f"{time.strftime('%H:%M:%S')} process {pid} alive={alive(pid)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, required=True, help="key usage (USD) read before the run started")
    ap.add_argument("--limit", type=float, default=48.0, help="kill when usage - start exceeds this")
    ap.add_argument("--pid-file", required=True)
    ap.add_argument("--stop-file", required=True)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--max-fail", type=int, default=6)
    a = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set")
    pid = int(Path(os.path.expanduser(a.pid_file)).read_text().strip())
    stop_file = os.path.expanduser(a.stop_file)
    print(f"watching pid {pid}: start=${a.start:.4f} limit=+${a.limit:.2f} every {a.interval:.0f}s", flush=True)
    fails = 0
    while True:
        if not alive(pid):
            try:
                print(f"{time.strftime('%H:%M:%S')} process {pid} ended; final delta=${usage(key) - a.start:.4f}",
                      flush=True)
            except Exception:  # noqa: BLE001
                print(f"{time.strftime('%H:%M:%S')} process {pid} ended", flush=True)
            return
        try:
            delta = usage(key) - a.start
            fails = 0
            print(f"{time.strftime('%H:%M:%S')} delta=${delta:.4f}", flush=True)
            if delta > a.limit:
                kill(pid, stop_file, f"spend ${delta:.2f} over the ${a.limit:.2f} limit")
                return
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"{time.strftime('%H:%M:%S')} usage check failed ({fails}/{a.max_fail}): {type(e).__name__}",
                  flush=True)
            if fails >= a.max_fail:
                kill(pid, stop_file, f"{fails} usage checks failed in a row (fail closed)")
                return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
