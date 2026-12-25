import sys; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools')
import sys,json,time,random,importlib.util as u; from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,ctypes; from survey import frames,O; import track
def low(): cv2.setNumThreads(1); ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
HOW=('old','points','both','best')
def known(i):
    """a clip with true motion, 224x224; compares frames 1 to 3 steps apart"""
    sp=u.spec_from_file_location('mseq','D:/neverhood-train/multi/seq.py'); m=u.module_from_spec(sp); sp.loader.exec_module(m); m.S=224; r=random.Random(i); s=m.Source('test'); o=m.camera
    fast=i%2; m.camera=lambda r,W,H:o(r,W,H); F=[f for f in s.tex+s.film if 1]; a=cv2.imread(r.choice(F))[...,::-1]; k=max(1.,2700/min(a.shape[:2])); a=np.ascontiguousarray(cv2.resize(a,None,fx=k,fy=k,interpolation=1))
    g=r.gauss
    class R(random.Random):
        def gauss(s,mu,sg): return g(mu,sg)
    L,f,p,ok=m.clip(a,None,r); R=[]
    for j in(2,1,0,5):
        A,B=L[j][...,::-1].copy(),L[3][...,::-1].copy(); T=p[j]; v=(T[...,0]>4)&(T[...,0]<219)&(T[...,1]>4)&(T[...,1]<219)
        if v.mean()<.2: continue
        xx,yy=track.grid(224,224); mo=np.median(np.hypot(T[...,0]-xx,T[...,1]-yy)[v]); 
        for h in HOW: t=time.time(); x,y,k=track.track(A,B,h); e=np.hypot(x-T[...,0],y-T[...,1]); t=time.time()-t; q=k&v; R.append((h,mo,float(np.median(e[v])),float((e[v]<1).mean()),float(np.median(e[q])) if q.any() else 9.,float((e[q]>1).mean()) if q.any() else 1.,float(q.sum()/v.sum()),t,float((e[q]>1).sum()),float(q.sum()),float((e[q]>.5).sum())))
    return R
def real(v):
    F=frames(v); k=len(F)//2; R=[]
    for d in(1,-1,2,3,-3):
        if 0<=k+d<len(F):
            for h in HOW: x,y,ok=track.track(F[k+d],F[k],h); R.append((h,abs(d),float(ok.mean())))
    return v['id'],v['motion'],R
if __name__=='__main__':
    t=time.time()
    with ProcessPoolExecutor(5,initializer=low) as ex: K=[x for r in ex.map(known,range(60)) for x in r]; G=[json.loads(l) for l in open(O+'/survey.jsonl')]; G=sorted((r for r in G if r['ok'] and r['src']=='t' and r['static']>=.85 and r['motion']>=8),key=lambda r:r['motion']); G=[G[int(i)] for i in np.linspace(0,len(G)-1,45)]; V=list(ex.map(real,G))
    A=np.array([[HOW.index(x[0]),*x[1:]] for x in K]); print('KNOWN MOTION: error in pixels everywhere | within 1px | error where trusted | wrong but trusted | trusted | s per pair')
    for lo,hi in((0,6),(6,20),(20,80)):
        for i,h in enumerate(HOW): s=A[(A[:,0]==i)&(A[:,1]>=lo)&(A[:,1]<hi)]; print(f'{lo:2d}-{hi}px {h:8s} n={len(s)}','err %.3f within1 %.3f | trusted %.3f, of those wrong by >1px %.2f%%, >0.5px %.2f%% | %.2f s'%(np.median(s[:,2]),s[:,3].mean(),s[:,6].mean(),100*s[:,8].sum()/max(1,s[:,9].sum()),100*s[:,10].sum()/max(1,s[:,9].sum()),s[:,7].mean())) if len(s) else 0
    print('REAL FAST WALKS: trusted share of the picture, by distance in frames')
    for h in HOW: print(f'{h:8s}',[round(float(np.mean([r[2] for v in V for r in v[2] if r[0]==h and r[1]==d])),3) for d in(1,2,3)],'| videos with >30% at distance 2-3:',sum(np.mean([r[2] for r in v[2] if r[0]==h and r[1]>1] or [0])>.3 for v in V),'of',len(V))
    print(round(time.time()-t),'s')
