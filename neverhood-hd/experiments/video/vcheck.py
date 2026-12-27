"""Compares versions of a video per scene: shimmer along the movement, texture, and how far it is from the original.
vcheck.py HASH now=<avi> new=<folder of pictures> ..."""
import sys,os,cv2,glob,numpy as np; from concurrent.futures import ProcessPoolExecutor
R=os.path.expanduser('~/Projects/neverhood-hd/'); B=lambda z,s:cv2.GaussianBlur(z.astype(np.float32),(0,0),s); N=30
def flow(a,b): g=lambda z:cv2.cvtColor(B(z,1).astype(np.uint8),6); return cv2.DISOpticalFlow_create(2).calc(g(b),g(a),None)
def warp(z,f): h,w=z.shape[:2]; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); return cv2.remap(z,xx+f[...,0],yy+f[...,1],1,borderMode=cv2.BORDER_REPLICATE)
def pictures(p):
    """The pictures of one of our .avi, read like the game and imread do. VideoCapture gives slightly other colors, which looked like a difference between versions"""
    f=open(p,'rb'); d=f.read(12); at=12; movi=0; n=os.path.getsize(p); I=[]
    while at+8<=n:
        f.seek(at); t,z=f.read(4),int.from_bytes(f.read(4),'little')
        if t==b'LIST' and f.read(4)==b'movi': movi=at+8
        if t==b'idx1': x=np.frombuffer(f.read(z),'<u4').reshape(-1,4); I=[(movi+int(o)+8,int(s)) for _,_,o,s in x]; break
        at+=8+z+(z&1)
    def get(i): f.seek(I[i][0]); return cv2.imdecode(np.frombuffer(f.read(I[i][1]),np.uint8),1)
    return get
def reader(p,a):
    if os.path.isdir(p): return lambda i:cv2.imread(sorted(glob.glob(f'{p}/{i:04d}.*'))[0])
    F=pictures(p); return lambda i:F(i)
def scene(v):
    cv2.setNumThreads(1); name,a,b,P=v; m=(a+b)//2; a,b=max(a,m-N//2),min(b,m+N//2); lo=np.load(f'{R}cutscenes/{name}/lo.npy',mmap_mode='r'); G=[reader(p,a) for p in P]; T=[]; prev=None
    for i in range(a,b):
        o=np.array(lo[i]); H=[cv2.resize(g(i),(640,480),interpolation=3) for g in G]+[cv2.resize(o,(640,480),interpolation=0)]; row=[]
        if prev is not None:
            f=flow(prev[0],o); ok=(np.abs(warp(B(prev[0],2),f)-B(o,2)).max(2)<5)&(o.max(2)>30); F=cv2.resize(f,(640,480))*2; K=cv2.resize(ok.astype(np.uint8),(640,480),interpolation=0)>0
            if K.sum()>5000:
                for p,c in zip(prev[1],H): d=c.astype(np.float32)-warp(p.astype(np.float32),F); d-=B(d,6); g=B(c,0.01) if 0 else cv2.cvtColor(c,6).astype(np.float32); row+=[np.abs(d).mean(2)[K].mean(),np.abs(g-B(g,3))[K].mean(),np.abs(B(cv2.resize(c,(320,240),interpolation=3),1.5)-B(o,1.5)).mean()]
                T.append(row)
        prev=(o,H)
    return np.mean(T,0).reshape(-1,3) if T else None
if __name__=='__main__':
    name=sys.argv[1]; L=[x.split('=',1) for x in sys.argv[2:]]; c=np.load(f'{R}cutscenes/{name}/cuts.npy').tolist(); J=[(name,a,b,[p for _,p in L]) for a,b in zip(c,c[1:]) if b-a>=10]; names=[n for n,_ in L]+['original']; W=[];A=[]
    with ProcessPoolExecutor(6) as x:
        for (_,a,b,_),r in zip(J,x.map(scene,J)):
            if r is None: continue
            W.append(b-a); A.append(r); print(f'{a:5d}-{b:<5d} shimmer '+' '.join(f'{n} {v[0]:.2f}' for n,v in zip(names,r))+' | texture '+' '.join(f'{v[1]:.2f}' for v in r)+' | off '+' '.join(f'{v[2]:.2f}' for v in r[:-1]),flush=True)
    M=np.average(A,axis=0,weights=W); print('ALL: '+'; '.join(f'{n} shimmer {v[0]:.2f} texture {v[1]:.2f} off {v[2]:.2f}' for n,v in zip(names,M)))
