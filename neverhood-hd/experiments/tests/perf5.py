import subprocess,ctypes,os,time,sys
from ctypes import wintypes as w
env=dict(os.environ,NH_HIDDEN='1',NH_SCRIPT=os.path.abspath(sys.argv[1])); t=time.time()
p=subprocess.Popen([os.path.abspath('D:/neverhood-hd/game/NeverhoodHD.exe'),'-c',os.path.abspath('hd5.ini'),'-d0','neverhood'],env=env,stdout=open('run.log','w'),stderr=subprocess.STDOUT,cwd='D:/neverhood-hd/game')
class M(ctypes.Structure): _fields_=[('cb',w.DWORD),('f',w.DWORD)]+[(x,ctypes.c_size_t) for x in 'abcdefgh']
def times():
    a=[w.FILETIME() for _ in range(4)]; ctypes.windll.kernel32.GetProcessTimes(w.HANDLE(int(p._handle)),*map(ctypes.byref,a)); return sum((x.dwHighDateTime<<32|x.dwLowDateTime) for x in a[2:])/1e7
last=0
for s in(8,17,23,33,43,51):
    time.sleep(max(0,t+s-time.time())); c=times(); m=M(); m.cb=ctypes.sizeof(m); ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(int(p._handle)),ctypes.byref(m),m.cb); print(f'{s}s cpu {c-last:.1f}s in window, peak mem {m.a>>20} MB'); last=c
try: print('exit',p.wait(15))
except Exception: p.kill(); print('killed: did not exit')
