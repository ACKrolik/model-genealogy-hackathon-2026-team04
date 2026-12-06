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
  mem=int(subprocess.check_output(['nvidia-smi',f'--id={g}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
  if mem<500:
   try:(LOCKS/f'gpu{g}').mkdir()
   except FileExistsError:time.sleep(3);continue
   (LOCKS/f'gpu{g}'/'owner').write_text(f'ops-common200 {os.getpid()} real43 k1, pausable every16 prompts\n')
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
 with (OUT/f'gen_{name}.log').open('a') as f:
  r=subprocess.run([str(pathlib.Path.home()/'vllm-venv311/bin/python'),'-u',str(ROOT/'src_anna/ops_gen_common200.py'),name],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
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
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(single,[5,7]))
if not stop() and not any(wanted(g).exists() for g in [5,7]):
 for s in [s for s in ROSTER if s.get('weights_only')]:
  if stop():break
  if (OUT/'real'/f"{s['name']}.jsonl").exists():continue
  held=[]
  try:
   for g in [5,7]:
    if acquire(g):held.append(g)
    else:break
   if len(held)!=2:break
   if run(s,held)==75:break
  finally:
   for g in held:release(g)
log('QUEUE_END',len(list((OUT/'real').glob('*.jsonl'))))
