"""Variants of the light step on undithered characters with known truth: whole picture and the 8 px along the outline."""
import sys; NAME=sys.argv[1]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
import glob,random,scenes
r=random.Random(11); m0=model('D:/neverhood-train/runs/'+NAME+'.pth'); F=sorted(glob.glob('D:/neverhood-train/data3/characters/*.png'))[:64]
def light(u,o,k,sig,amt=1.,color=1.):
    P,S=bake.PAD,bake.SCALE; sm=cv2.resize(u,None,fx=1/S,fy=1/S,interpolation=cv2.INTER_AREA); w=np.pad(k,P).astype(np.float32); e=np.pad(o-sm,((P,P),(P,P),(0,0)))*w[...,None]
    e=cv2.GaussianBlur(e,(0,0),sig)/np.maximum(cv2.GaussianBlur(w,(0,0),sig),.02)[...,None]; g=(e@np.array([.114,.587,.299],np.float32))[...,None]; e=(g+(e-g)*color)*amt; b=S*P
    return np.clip(u+cv2.resize(e,None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)[b:-b,b:-b],0,255)
V={'none':None,'now':(1,),'brightness only':(1,1,0),'half color':(1,1,.5),'half, brightness':(1,.5,0),'brightness 1.5':(1.5,1,0)}; R={v:[] for v in V}
for p in F:
    a=cv2.imread(p,-1); c=scenes.darker(a[...,2::-1].copy(),r); m=a[...,3]/255.; k=cv2.resize(m,(96,96),interpolation=3)>.5
    if k.mean()<.25: continue
    s=np.ascontiguousarray(bake.fill_outside(scenes.degrade(c,r,plain=1.0),k)[...,::-1].astype(np.uint8)); c=c[...,::-1].astype(np.float32); u=run(m0,s).astype(np.float32)
    b=(m>.98); inner=cv2.erode(b.astype(np.uint8),np.ones((33,33)))>0; edge=b&~inner
    for v,q in V.items():
        x=u if q is None else light(u,s.astype(np.float32),k,*q); d=((x-c)**2).mean(2); f=lambda z:10*np.log10(65025/max(d[z].mean(),1e-3)) if z.sum()>200 else np.nan; R[v].append((f(b),f(inner),f(edge)))
print('variant | all | inside | along the outline (dB)')
for v,x in R.items(): print(f'{v:18s} %.2f | %.2f | %.2f'%tuple(np.nanmean(x,0)))
