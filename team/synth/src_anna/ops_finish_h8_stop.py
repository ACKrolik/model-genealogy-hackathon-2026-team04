"""Wait for the existing h8 child, then stop its frozen reclaim controller."""
import os,pathlib,signal,time
parent=801227;children=[1395521];home_dir=pathlib.Path.home()
def live(pid):
    try:return pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False
while any(live(pid) for pid in children):time.sleep(2)
if live(parent):
    assert b'hyp/h8/queue_free.py' in pathlib.Path(f'/proc/{parent}/cmdline').read_bytes()
    os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
lock=home_dir/'gpu_locks/gpu6';owner=lock/'owner'
if owner.exists() and owner.read_text().startswith('h8 801227 '):
    owner.unlink();lock.rmdir()
print('H8_SAFE_STOP_COMPLETE',time.time(),flush=True)
