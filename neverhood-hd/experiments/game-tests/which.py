"""For every picture from the game, finds which frame it shows, and if it's the new video or the backup: which.py PICTURES TEST FPS HASH..."""
import cv2,sys,os,glob,re,numpy as np; from concurrent.futures import ThreadPoolExecutor
R=os.path.expanduser('~/Projects/neverhood-hd/'); p,t,fps=sys.argv[1],sys.argv[2],float(sys.argv[3]); OUT,BACK=os.environ.get('OUT','out6'),os.environ.get('BACK','before-green'); cv2.setNumThreads(1); N=[]; low=lambda z:cv2.resize(z,(80,60),interpolation=3).astype(np.float32)
for h in sys.argv[4:]: a=np.load(f'{R}cutscenes/{h}/lo.npy',mmap_mode='r'); N+=[(h,i,low(np.array(a[i]))) for i in range(len(a))]
A=np.stack([n[2] for n in N])
def one(f):
    q=cv2.imread(f); ms=int(re.findall(r'_(\d+)\.',f)[0]); h,i,_=N[int(np.abs(A-low(q)).mean((1,2,3)).argmin())]; d=[]; best=None
    for j in range(max(0,i-2),i+3):
        n=cv2.imread(f'{R}cutscenes/{h}/{OUT}/{j:04d}.jpg')
        if n is None: continue
        e=float(np.abs(cv2.resize(q,(1280,960)).astype(np.float32)-n).mean())
        if best is None or e<best[0]: best=(e,j)
    v=cv2.VideoCapture(f'{R}{BACK}/{h}.avi'); v.set(1,best[1]); o=float(np.abs(cv2.resize(q,(1280,960)).astype(np.float32)-v.read()[1]).mean()); k=[n for n,x in enumerate(N) if x[0]==h][0]; return ms,h,best[1],best[0],o,ms/1000-(best[1]+k)/fps
with ThreadPoolExecutor(5) as x: r=sorted(x.map(one,glob.glob(f'{p}/{t}_*.bmp')))
for ms,h,i,e,o,s in r: print(f'{t} {ms/1000:6.1f} s  {h} frame {i:4d}  from new {e:.2f}  from old {o:.2f}  {"NEW" if e<o or max(e,o)<.3 else "OLD?"}  started {s:.1f} s')
