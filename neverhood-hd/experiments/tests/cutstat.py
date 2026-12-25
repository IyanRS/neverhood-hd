"""Statistics of cut-outs, 64x64 parts: the game's against training ones with different settings."""
from lib import *
import random,glob; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
g=game(); C1=np.asarray(blb.bitmap(g.load(bake.ROOM)[1])[1]).copy(); r=random.Random(2)
def st(p,k):
    """p: RGB, k: solid. equal neighbours, dots, colors, light step between neighbours that differ, hue error against a smoothed picture, light noise"""
    k=cv2.erode(k.astype(np.uint8),np.ones((3,3)))>0
    if k.sum()<900: return None
    c=p[...,0].astype(int)*65536+p[...,1].astype(int)*256+p[...,2]; h=k[:,:-2]&k[:,1:-1]&k[:,2:]; a,b,d=c[:,:-2],c[:,1:-1],c[:,2:]; n=h.sum(); f=p.astype(np.float32); Y=f@np.float32([.299,.587,.114]); dy=np.abs(np.diff(Y,axis=1))[:,:-1][h&(a!=b)]
    w=cv2.GaussianBlur(k.astype(np.float32),(0,0),2)[...,None]; s=cv2.GaussianBlur(f*k[...,None],(0,0),2)/np.maximum(w,1e-3); e=(f-s); e=e-e.mean(2,keepdims=True); return ((a==b)&h).sum()/n,((a==d)&(a!=b)&h).sum()/n,len(np.unique(c[k]))/np.sqrt(k.sum()/1000),np.median(dy) if len(dy) else 0,np.abs(e)[k].mean(),Y[k].mean(),(Y[k]<50).mean()
def parts(p,k,n=2):
    for _ in range(n):
        if min(k.shape)<64: return
        y,x=r.randrange(k.shape[0]-63),r.randrange(k.shape[1]-63); s=st(p[y:y+64,x:x+64],k[y:y+64,x:x+64])
        if s: yield s
def show(n,S): print(f'{n:34s} n={len(S):4d} | '+' | '.join('%.2f (%.2f-%.2f)'%tuple(np.percentile(q,[50,15,85])) for q in np.array(S).T),flush=True)
print(' '*42,'| equal | dots | colors per 1000 px | light step | color error | light | dark share')
K=sorted({k[0] for k in index('D:/neverhood-train/hd-c4')}); S=[]
for h in K:
    F=blb.animation(g.load(h)[1],h)
    if len(F)<8: continue
    for f in F[::6]: S+=parts(C1[f],f>0)
show('Klaymen in the game',S)
Fg=sorted(glob.glob('D:/neverhood-train/data3/figures/*.png'))[64:]

def dark(c,rr):
    f=c.astype(np.float32)/255; return (np.clip(f**rr.uniform(1,1.7)*rr.uniform(.55,1.1),0,1)*255).astype(np.uint8)
for name,plain,dk in (('training before',0,0),('training, no dithering',1,0),('training, no dithering, darker',1,1)):
    S=[]; rr=random.Random(5)
    for q in rr.sample(Fg,1400):
        a=cv2.imread(q,-1); y,x=rr.randrange(129),rr.randrange(129); a=a[y:y+256,x:x+256]; m=a[...,3]/255.
        if m.mean()<.3: continue
        c=a[...,2::-1].copy(); c=dark(c,rr) if dk else c
        s=scenes.degrade(c,rr,plain=plain); S+=parts(s,cv2.resize(m,(64,64),interpolation=3)>.5,1)
    show(name,S)
