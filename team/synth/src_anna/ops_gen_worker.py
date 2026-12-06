"""One-card generation queue; atomic GPU/student claims and cached-output checks."""
import argparse, datetime, json, os, pathlib, signal, subprocess, sys, time

ROOT = pathlib.Path.home()/'model-genealogy/lineage'
ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--wait-pid',type=int);a=ap.parse_args()
def alive(pid):
    try: os.kill(pid,0); return True
    except ProcessLookupError: return False
while a.wait_pid and alive(a.wait_pid): time.sleep(3)
lock=pathlib.Path.home()/'gpu_locks'/f'gpu{a.gpu}'
wanted=lock.parent/'wanted'/f'gpu{a.gpu}'
claims=ROOT/'outputs/anna_runs/r7/gen_claims';claims.mkdir(parents=True,exist_ok=True)
logs=ROOT/'outputs/anna_runs/r7';logs.mkdir(parents=True,exist_ok=True)
def owner(): return (lock/'owner').read_text() if (lock/'owner').exists() else ''
while True:
    mem=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if mem<500:
        if lock.exists() and owner().startswith('ops '): break
        try: lock.mkdir();break
        except FileExistsError: pass
    time.sleep(3)
def report(s): print(datetime.datetime.now(datetime.timezone.utc).isoformat(),s,flush=True)
if wanted.exists() and wanted.read_text().startswith('ops continuation'): wanted.unlink()
stopped=[False]
signal.signal(signal.SIGTERM,lambda *_:stopped.__setitem__(0,True))
try:
    for student in json.loads((logs/'gen_candidates.json').read_text()):
        if stopped[0] or wanted.exists(): report('YIELD at checkpoint');break
        if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat('2026-12-06T02:10:00+00:00'):break
        out=ROOT/'outputs/gen_think'/f'{student}.jsonl'
        if out.exists():
            try:
                rows=[json.loads(x) for x in out.read_text().splitlines()]
                if len({r.get('probe_id',r.get('id')) for r in rows})==400: continue
            except (ValueError,KeyError): pass
        claim=claims/student
        try: claim.mkdir()
        except FileExistsError: continue
        (claim/'owner').write_text(f'{os.getpid()} gpu{a.gpu}')
        try:
            (lock/'owner').write_text(f'ops {time.strftime("%H:%M",time.gmtime())}Z matched greedy400 student {student}; pausable per model')
            cmd=[str(pathlib.Path.home()/'vllm-venv311/bin/python'),'-u','gen_think_fixed_node.py',student,
                 '--prompts-from','../data/teacher_outputs/large.jsonl','../data/teacher_outputs_bench2/large.jsonl',
                 '--max-tokens','1024']
            if out.exists():cmd.append('--force')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(a.gpu),'GPU_UTIL':'.88','HF_HUB_OFFLINE':'1','USE_HUB_KERNELS':'NO','OMP_NUM_THREADS':'2'}
            report(f'START {student} gpu{a.gpu}')
            with (logs/f'gen_{student}.log').open('w') as f:
                result=subprocess.run(cmd,cwd=ROOT/'src_anna',env=env,stdout=f,stderr=subprocess.STDOUT)
            report(f'END {student} rc={result.returncode} output_exists={out.exists()}')
        finally:
            (claim/'owner').unlink(missing_ok=True);claim.rmdir()
finally:
    if owner().startswith('ops '):
        (lock/'owner').unlink(missing_ok=True)
        try:lock.rmdir()
        except OSError:pass
report('QUEUE EXIT')
