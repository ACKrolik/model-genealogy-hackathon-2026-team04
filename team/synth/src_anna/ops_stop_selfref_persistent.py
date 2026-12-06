"""Apply coordinator's all-43 STOP, preserving each active child's checkpoint."""
import os,pathlib,signal,time
H=pathlib.Path.home();worker=H/'selfref/run_all43_worker.sh'
stop=H/'selfref/STOP_ALL43';stop.write_text('Coordinator 16:30 STOP; all free GPUs go to common200/factory. Do not restart without new authorization.\n')
text=worker.read_text()
guard='if [ -e "$HOME/selfref/STOP_ALL43" ]; then echo "STOP_ALL43: coordinator stopped this lane"; exit 0; fi\n'
if guard not in text:
    backup=H/'selfref/run_all43_worker.before_ops_stop.sh'
    if not backup.exists():backup.write_text(text)
    first,rest=text.split('\n',1)
    tmp=worker.with_suffix('.ops-stop.tmp');tmp.write_text(first+'\n'+guard+rest);tmp.chmod(worker.stat().st_mode);tmp.replace(worker)
parents=[];children=[]
for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        args=p.joinpath('cmdline').read_bytes().split(b'\0')
        if len(args)>1 and args[0].rsplit(b'/',1)[-1]==b'bash' and args[1]==str(worker).encode():
            pid=int(p.name);parents.append(pid)
            children.extend(int(x) for x in p.joinpath('task',p.name,'children').read_text().split())
            os.kill(pid,signal.SIGSTOP)
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
for g in [5,7]:(H/'gpu_locks/wanted'/f'gpu{g}').write_text('ops common200 real answers; permanent selfref STOP_ALL43 ordered; yield checkpoint\n')
print('PERSISTENT_STOP_GUARD',parents,'children',children,flush=True)
def live(pid):
    try:return pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False
while any(live(pid) for pid in children):time.sleep(2)
for pid in parents:
    if live(pid):os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
print('SELFREF_PERSISTENT_STOP_COMPLETE',time.time(),flush=True)
