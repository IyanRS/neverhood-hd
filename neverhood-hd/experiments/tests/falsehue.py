"""False colors in dark parts: how far the hue jumps from the smoothed neighbourhood, real Klaymen against training."""
from lib import *
import random,glob; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
g=game(); C=np.asarray(blb.bitmap(g.load(bake.ROOM)[1])[1]).copy(); r=random.Random(3)
def st(img,k,A):
    k=cv2.erode(k.astype(np.uint8),np.ones((3,3)))>0
    if k.sum()<200: return
    lab=cv2.cvtColor((img/255).astype(np.float32),cv2.COLOR_RGB2LAB); w=k.astype(np.float32); s=cv2.GaussianBlur(lab*w[...,None],(0,0),2)/np.maximum(cv2.GaussianBlur(w,(0,0),2),.02)[...,None]
    d=np.linalg.norm((lab-s)[...,1:],axis=2); L=s[...,0]; warm=(s[...,1]>1)&(s[...,1]<14)&(s[...,2]>0); green=(lab[...,1]<0)&(s[...,1]>1)
    for n,q in(('dark',L<25),('mid',(L>=25)&(L<50)),('light',L>=50)):
        q=q&k
        if q.sum()>60: A[n].append((d[q].mean(),np.percentile(d[q],95),100*green[q&warm].mean() if (q&warm).sum()>30 else np.nan))
def show(n,A): print(f'{n:26s}',' | '.join('%s %.1f, strongest %.1f, warm turned green %.1f%%'%(k,*np.nanmean(v,0)) for k,v in A.items() if v))
new=lambda:{'dark':[],'mid':[],'light':[]}
A=new()
for h in(0x5B20C814,0x40A0C034,0x3A292504,0x1C28C178,0x00AB8C10,0x1C388C04):
    for f in blb.animation(g.load(h)[1],h)[::4]:
        k=bake.body(f); st(C[f].astype(np.float32),k,A)
show('Klaymen in the game',A)
import importlib.util as iu
F=sorted(glob.glob('D:/neverhood-train/data3/characters/*.png')); T=[]
def go(name,mod,save=False):
    r=random.Random(3); A=new(); W=[]
    for p in r.sample(F,450):
        a=cv2.imread(p,-1); m=cv2.resize(a[...,3]/255.,(96,96),interpolation=3)>.9; c=mod.darker(a[...,2::-1].copy(),r); d=mod.degrade(c,r,plain=1.0); st(d.astype(np.float32),m,A)
        if save and m.mean()>.4 and len(W)<6: W.append(np.vstack([cv2.resize(np.where(m[...,None],d,(160,80,110)).astype(np.uint8)[...,::-1],None,fx=3,fy=3,interpolation=0),cv2.resize(c[...,::-1],(288,288),interpolation=3)]))
    show(name,A)
    if save: cv2.imwrite('out/hue.png',np.hstack(W))
try:
    src=open('D:/neverhood-train/scenes-d2.py',encoding='utf8').read(); import types; o=types.ModuleType('old'); o.__file__=scenes.__file__; exec(compile(src,scenes.__file__,'exec'),o.__dict__); go('training d2',o)
except Exception as e: print('old failed',repr(e))
go('training with false darks',scenes,True)
