from lib import *
import random,time,sys
from concurrent.futures import ProcessPoolExecutor
def widths(q):
    """width of the same edge in red, green and blue, in original pixels; dots are averaged out along the edge"""
    q=q.astype(np.float32); s=cv2.GaussianBlur(q,(0,0),1.5); gx=[cv2.Sobel(s[...,c],5,1,0)/8 for c in range(3)]; gy=[cv2.Sobel(s[...,c],5,0,1)/8 for c in range(3)]; m=np.min([np.hypot(a,b) for a,b in zip(gx[:2],gy[:2])],0); H,W=m.shape; k=np.argsort(-m[16:-16,16:-16].ravel())[:6000]; used=np.zeros_like(m,bool); out=[]
    t=np.arange(-7,7.01,.2); u=np.arange(-4,4.01,.5)
    for i in k:
        y,x=divmod(int(i),W-32); y+=16; x+=16
        if used[y,x] or m[y,x]<4: continue
        used[max(0,y-6):y+7,max(0,x-6):x+7]=1; a=np.arctan2(gy[1][y,x],gx[1][y,x]); X=(x+t[None]*np.cos(a)-u[:,None]*np.sin(a)).astype(np.float32); Y=(y+t[None]*np.sin(a)+u[:,None]*np.cos(a)).astype(np.float32); w=[]
        for c in range(2):
            p=cv2.remap(q[...,c],X,Y,1).mean(0); lo,hi=p[:8].mean(),p[-8:].mean()
            if abs(hi-lo)<25: break
            n=(p-lo)/(hi-lo); d=np.maximum(np.gradient(n),0); d/=d.sum()+1e-6
            if n.min()<-.12 or n.max()>1.12: break
            mu=(d*t).sum(); w.append(np.sqrt((d*(t-mu)**2).sum()))
        if len(w)==2: out.append((*w,abs(np.cos(a))))
    return out
def job(h):
    try:
        g=game(); d,C=blb.bitmap(g.load(h)[1])[:2]; d=np.asarray(d)
        if d.shape[0]<440 or d.shape[1]<600 or len(np.unique(d))<60: return None
        return widths(np.asarray(C)[d][...,:3])
    except Exception: return None
if __name__=='__main__':
    g=game(); E=list(g.entries); random.Random(4).shuffle(E); A=[]; n=0; T=time.time()
    from multiprocessing import Pool
    p=Pool(8)
    for r in p.imap_unordered(job,[0x4086520E,0x2800E011]+E[:1500],chunksize=2):
        if r: n+=1; A+=r
        if time.time()-T>55: break
    p.terminate()
    A=np.array(A); print(n,'rooms,',len(A),'edges. Edge softness (px) red %.2f green %.2f, red wider in %.0f%%'%(np.median(A[:,0]),np.median(A[:,1]),100*(A[:,0]>A[:,1]).mean()))
    for nm,k in(('upright edges',A[:,2]>.85),('level edges',A[:,2]<.5)): print(f'  {nm}: {k.sum()}, red {np.median(A[k,0]):.2f} green {np.median(A[k,1]):.2f}, difference {np.median(A[k,0]-A[k,1]):+.3f} +- {1.25*(A[k,0]-A[k,1]).std()/np.sqrt(k.sum()):.3f}')
    sys.stdout.flush(); os._exit(0)
