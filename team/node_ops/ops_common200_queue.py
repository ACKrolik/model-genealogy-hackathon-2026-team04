"""Two-card real common-200 queue; claims students/GPUs and resumes partial rows."""
import concurrent.futures,datetime,json,os,pathlib,subprocess,time
ROOT=pathlib.Path.home()/'model-genealogy/lineage';OUT=ROOT/'outputs/common_v2';OUT.mkdir(exist_ok=True)
ROSTER=json.loads((OUT/'roster.json').read_text())
priority=['d0f25bd6','378bfb1c','1332faaf','5ea7dcfd','397bf05a','f1321ca9']
ROSTER.sort(key=lambda s:(priority.index(s['name']) if s['name'] in priority else 99,s['name']))
LOCKS=pathlib.Path.home()/'gpu_locks';CLAIMS=OUT/'claims';CLAIMS.mkdir(exist_ok=True)
DEADLINE=datetime.datetime.fromisoformat('2026-12-06T02:18:00+00:00').timestamp()
def log(*x):print(datetime.datetime.now(datetime.timezone.utc).isoformat(),*x,flush=True)
def own(g):
 p=LOCKS/f'gpu{g}'/'owner';return p.read_text() if p.exists() else ''
def wanted(g):return LOCKS/'wanted'/f'gpu{g}'
def stop():return time.time()>=DEADLINE or (OUT/'STOP').exists()
def acquire(g):
 while not stop():
  request=wanted(g)
  if request.exists() and 'ops common200 real' not in request.read_text():
   time.sleep(3);continue
  mem=int(subprocess.check_output(['nvidia-smi',f'--id={g}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
  if mem<500:
   try:(LOCKS/f'gpu{g}').mkdir()
   except FileExistsError:time.sleep(3);continue
   (LOCKS/f'gpu{g}'/'owner').write_text(f'ops-common200 {os.getpid()} real43 k1, pausable at batch checkpoints\n')
   p=wanted(g)
   if p.exists() and 'ops common200 real' in p.read_text():p.unlink()
   log('CLAIMED',g);return True
  time.sleep(3)
 return False
def release(g):
 if own(g).startswith(f'ops-common200 {os.getpid()} '):
  (LOCKS/f'gpu{g}'/'owner').unlink();(LOCKS/f'gpu{g}').rmdir();log('RELEASED',g)
def run(s,gpus):
 name=s['name'];env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(map(str,gpus)),'TP':str(len(gpus)),'MGH_PHYSICAL_GPUS':','.join(map(str,gpus)),'HF_HUB_OFFLINE':'1','USE_HUB_KERNELS':'NO','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
 log('START',name,gpus)
 cmd=[str(pathlib.Path.home()/'vllm-venv311/bin/python'),'-u',str(ROOT/'src_anna/ops_gen_common200.py'),name]
 if s['family'].startswith('apertus'):
  cmd=['uv','run','--locked','--offline','--with','pyyaml,pandas,pyarrow','python','-u',str(ROOT/'src_anna/ops_gen_common200.py'),name]
 with (OUT/f'gen_{name}.log').open('a') as f:
  r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 log('END',name,r.returncode,(OUT/'real'/f'{name}.jsonl').exists());return r.returncode
def single(g):
 if not acquire(g):return
 try:
  for s in [s for s in ROSTER if not s.get('weights_only')]:
   if stop() or wanted(g).exists():break
   name=s['name']
   if (OUT/'real'/f'{name}.jsonl').exists():continue
   p=CLAIMS/name
   try:p.mkdir()
   except FileExistsError:continue
   try:
    (p/'owner').write_text(str(os.getpid()))
    rc=run(s,[g])
    if rc==75:break
    if rc:
     (OUT/'failures.log').open('a').write(f'{name}\tgpu{g}\trc={rc}\n')
     break  # An environment/path failure must not burn through the whole roster.
   finally:(p/'owner').unlink(missing_ok=True);p.rmdir()
 finally:release(g)
def paired_weights(gpus):
 for s in sorted([s for s in ROSTER if s.get('weights_only')],key=lambda s:(s['name']!='fe289b95',s['name'])):
  if stop():return
  if (OUT/'real'/f"{s['name']}.jsonl").exists():continue
  claim=CLAIMS/s['name']
  try:claim.mkdir()
  except FileExistsError:continue
  (claim/'owner').write_text(str(os.getpid()))
  held=[]
  try:
   for g in gpus:
    if acquire(g):held.append(g)
    else:break
   if len(held)!=2:return
   rc=run(s,held)
   if rc:
    log('WEIGHTS_PAUSED_AFTER_FAILURE',s['name'],rc);return
  finally:
   for g in held:release(g)
   (claim/'owner').unlink(missing_ok=True);claim.rmdir()
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--gpus',default='5,7');ap.add_argument('--single-only',action='store_true');ap.add_argument('--weights-first',action='store_true');a=ap.parse_args()
 gpus=[int(g) for g in a.gpus.split(',')]
 if a.weights_first and len(gpus)==2:paired_weights(gpus)
 with concurrent.futures.ThreadPoolExecutor(len(gpus)) as pool:list(pool.map(single,gpus))
 if len(gpus)==2 and not a.single_only and not stop() and not any(wanted(g).exists() for g in gpus):paired_weights(gpus)
 log('QUEUE_END',len(list((OUT/'real').glob('*.jsonl'))))
if __name__=='__main__':main()
