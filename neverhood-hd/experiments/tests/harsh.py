"""How far apart are the colors of the dots? The game's rooms against the training pictures."""
from lib import *
import random,glob; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
g=game(); r=random.Random(1)
def st(p):
    """color distance between neighbours in the calmest 64x64 parts, and how far a dot is from the local average: median and strongest"""
    f=p.astype(np.float32); s=cv2.GaussianBlur(f,(0,0),2); e=np.linalg.norm(f-s,axis=2); q=cv2.blur(np.abs(cv2.Laplacian(cv2.cvtColor(s,cv2.COLOR_RGB2GRAY),cv2.CV_32F)),(32,32)); return e,q
def rooms():
    out=[]
    for h in list(g.entries):
        if g.entries[h][1][0]!=2: continue
        try: d,C=blb.bitmap(g.load(h)[1])
        except Exception: continue
        if d is None or C is None or d.shape[0]<480 or d.shape[1]<640: continue
        p=np.asarray(C)[d[:480,:640]]; 
        if p.std()<8: continue
        e,q=st(p); best=[(e[y:y+64,x:x+64].mean(),y,x) for y in range(0,417,32) for x in range(0,577,32)]; v=np.array([b[0] for b in best]); out.append((np.percentile(v,50),np.percentile(v,95),h))
    return out
R=rooms(); a=np.array([x[:2] for x in R]); print(len(R),'rooms, dot strength in an average part 10/50/90/99%%: %s | in the harshest part: %s'%(np.percentile(a[:,0],[10,50,90,99]).round(1),np.percentile(a[:,1],[10,50,90,99]).round(1)))
print('harshest:',['%08X %.0f/%.0f'%(h,x,y) for x,y,h in sorted(R,key=lambda t:-t[1])[:12]])
F=sorted(glob.glob('D:/neverhood-train/data3/scenes/*.png')+glob.glob('D:/neverhood-train/data3/sculpted/*.png')); v=[]
for q in r.sample(F,900):
    c=cv2.imread(q)[:256,:256,::-1].copy(); v.append(st(scenes.degrade(c,r,.4))[0].mean())
print('training 10/50/90/99%%: %s, more than 25: %.1f%%, more than 40: %.1f%%'%(np.percentile(v,[10,50,90,99]).round(1),100*np.mean(np.array(v)>25),100*np.mean(np.array(v)>40)))
