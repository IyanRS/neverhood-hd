"""Edge lines, leftover marks, shimmer, texture and colors of versions of the intro: icheck.py name=<avi|folder> ..."""
import sys,os; H_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H_+'/..'); sys.path.insert(0,H_)
import vcheck; from vcheck import *; from grain import core; D=R+'cutscenes/001A0005/'; vcheck.N=60
def one(v):
    cv2.setNumThreads(1); i,P=v; z=np.clip(core(cv2.imread(f'{D}png/{i:04d}.png'),3),0,255); marks=lambda q:B(np.abs(q-B(q,5)).mean(2),6); a=marks(z); r=[]
    for p in P:
        w=reader(p,i)(i).astype(np.float32); x=np.where(a>3,0,marks(w)-a); y0,x0=np.unravel_index(x.argmax(),x.shape); d=np.abs(w-z).mean(2)
        # the outer line against the pixels just inside it: only what's wrong at the edge itself counts
        e=max(d[-2:].mean()-d[-12:-6].mean(),d[:2].mean()-d[6:12].mean(),d[:,:2].mean()-d[:,6:12].mean(),d[:,-2:].mean()-d[:,-12:-6].mean()); r.append((float(x.max()),(int(x0),int(y0)),float((x>1).mean()*100),float(e),float(d.mean())))
    return i,r
if __name__=='__main__':
    L=[x.split('=',1) for x in sys.argv[1:]]; P=[p for _,p in L]; n=len(np.load(D+'lo.npy',mmap_mode='r')); C=[0,10,12,158,320,430,560,660,787,958,966,969,n]
    with ProcessPoolExecutor(8) as x:
        t=list(x.map(one,[(i,P) for i in range(3,n,6)],chunksize=4))
        for k,(m,_) in enumerate(L): e=sorted(t,key=lambda z:-z[1][k][3])[:3]; s=max(t,key=lambda z:z[1][k][0]); print(f'{m:9s} leftover area {np.mean([z[1][k][2] for z in t]):.3f}%, strongest {s[1][k][0]:.1f} at #{s[0]} {s[1][k][1]} | edge line worst',[(round(z[1][k][3],1),z[0]) for z in e],f'over 4 in {sum(z[1][k][3]>4 for z in t)} of {len(t)}, average {np.mean([z[1][k][3] for z in t]):.2f}')
        J=[('001A0005',a,b,P) for a,b in zip(C,C[1:]) if b-a>=10]; N_=[m for m,_ in L]+['original']; A=[];W=[]
        for (_,a,b,_),r in zip(J,x.map(scene,J)):
            if r is None: continue
            W.append(b-a); A.append(r); print(f'{a:4d}-{b:<4d} shimmer '+' '.join(f'{v[0]:.2f}' for v in r)+' | texture '+' '.join(f'{v[1]:.2f}' for v in r)+' | off '+' '.join(f'{v[2]:.2f}' for v in r[:-1]))
        M=np.average(A,axis=0,weights=W); print('ALL: '+'; '.join(f'{m} shimmer {v[0]:.3f} texture {v[1]:.2f} off {v[2]:.2f}' for m,v in zip(N_,M)))
