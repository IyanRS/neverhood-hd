"""Finds cuts in every cutscene and measures how much the temporal filter would take from the other side of them. CPU only."""
import json; from survey import *
def low(a): return cv2.resize(cv2.GaussianBlur(a,(0,0),1.5),(80,a.shape[0]//4),interpolation=cv2.INTER_AREA)
def scores(Fr):
    """0..1 for every step: share of the picture which can't be explained by moving the previous frame"""
    D=cv2.DISOpticalFlow_create(1); S=[low(f) for f in Fr]; G=[cv2.cvtColor(s,6) for s in S]; h,w=G[0].shape; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); o=[0.]
    for i in range(1,len(S)):
        d=np.abs(S[i].astype(int)-S[i-1]).max(2)
        if (d>18).mean()<.12: o.append(0.); continue
        f=D.calc(G[i],G[i-1],None); q=cv2.remap(S[i-1],xx+f[...,0],yy+f[...,1],1,borderMode=1).astype(int); e=np.abs(q-S[i]).max(2); lit=np.maximum(S[i].max(2),S[i-1].max(2))>24; o.append(float((np.minimum(e,d)>20)[lit].mean()) if lit.mean()>.03 else float((d>40).mean()))
    return np.array(o)
def find(s):
    c=[]
    for i in range(1,len(s)):
        n=np.r_[s[max(1,i-6):i],s[i+1:i+7]]; 
        if s[i]>.3 and s[i]>2*np.median(n)+.1 and s[i]==s[max(0,i-1):i+2].max(): c.append(i)
    return c
def leak(Fr,c):
    """weight the filter gives to the first frame after a cut when it filters the last one before it"""
    D=cv2.DISOpticalFlow_create(2); a,b=Fr[c-1],Fr[c]; H,W=a.shape[:2]; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); f=D.calc(g(a,1.2),g(b,1.2),None); B=lambda x:cv2.GaussianBlur(x,(0,0),1.2).astype(np.float32); q=cv2.remap(B(b),xx+f[...,0],yy+f[...,1],1,borderMode=1); w=np.exp(-((q-B(a))**2).sum(2)/(2*14**2)); lit=a.max(2)>30; return float((w>.3).mean()),float((w>.3)[lit].mean()) if lit.any() else 0.
def one(v):
    ctypes_low(); Fr=frames(v)
    if len(Fr)<4: return None
    s=scores(Fr); c=find(s); L=[leak(Fr,i) for i in c]; T=[(i,float(s[i]),cv2.resize(np.hstack([Fr[i-1],Fr[i]]),(240,90),interpolation=3)) for i in c]; near=[(i,float(s[i]),cv2.resize(np.hstack([Fr[i-1],Fr[i]]),(240,90),interpolation=3)) for i in np.argsort(-s)[:40] if i>0 and i not in c and s[i]>.22][:2]
    return v['id'],len(Fr),L,T,near
def ctypes_low():
    import ctypes; cv2.setNumThreads(1); ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
if __name__=='__main__':
    V=[v for v in json.load(open(O+'/list.json')) if v['src']=='c']; t=time.time()
    with ProcessPoolExecutor(5) as ex: R=[r for r in ex.map(one,V) if r]
    n=[len(r[2]) for r in R]; L=np.array([l for r in R for l in r[2]]); print(len(R),'cutscenes,',sum(k>0 for k in n),'with cuts,',sum(n),'cuts, most in one',max(n),'|',round(time.time()-t),'s'); print('leaking across a cut now: median %.0f%% of the picture (%.0f%% of its lit part), worst %.0f%%'%(100*np.median(L[:,0]),100*np.median(L[:,1]),100*L[:,1].max()))
    json.dump({r[0]:[int(x[0]) for x in r[3]] for r in R},open(O+'/cuts.json','w'))
    def sheet(X,p,k):
        X=[X[int(i)] for i in np.linspace(0,len(X)-1,min(k,len(X)))]; T=[]
        for i,x in X: im=cv2.copyMakeBorder(x[2],2,16,2,2,0); cv2.putText(im,f'{i} {x[0]} {x[1]:.2f}',(4,105),0,.35,(255,255,255)); T.append(im)
        while len(T)%8: T.append(T[0]*0)
        cv2.imwrite(p,np.vstack([np.hstack(T[i:i+8]) for i in range(0,len(T),8)]))
    sheet(sorted([(r[0],x) for r in R for x in r[3]],key=lambda q:q[1][1]),'out/cuts.png',48); N=sorted([(r[0],x) for r in R for x in r[4]],key=lambda q:-q[1][1]); print('almost cuts',len(N)); sheet(N,'out/nocuts.png',24) if N else 0
