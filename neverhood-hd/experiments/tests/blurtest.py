import sys,random; from lib import *
sys.path.append('D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
g=game(); d,C=blb.bitmap(g.load(bake.ROOM)[1])[:2]; o=np.ascontiguousarray(C[d][...,::-1])
G=lambda z:cv2.cvtColor(np.ascontiguousarray(z),6).astype(np.float32)
def widths(z):
    """10-90% width of strong isolated edges, averaged along the edge so the dots don't count"""
    q=z if z.ndim==3 else cv2.merge([z]*3); q=q.astype(np.float32); W=[]
    s=cv2.GaussianBlur(q,(0,0),1.5); gx=[cv2.Sobel(s[...,c],5,1,0)/8 for c in range(3)]; gy=[cv2.Sobel(s[...,c],5,0,1)/8 for c in range(3)]; m=np.sqrt(sum(a*a for a in gx)+sum(a*a for a in gy)); H,Wd=m.shape
    k=np.argsort(-m[14:-14,14:-14].ravel())[:4000]; used=np.zeros_like(m,bool)
    for i in k:
        y,x=divmod(int(i),Wd-28); y+=14; x+=14
        if used[y,x] or m[y,x]<7: continue
        used[max(0,y-6):y+7,max(0,x-6):x+7]=1; c=int(np.argmax([abs(gx[c][y,x])+abs(gy[c][y,x]) for c in range(3)])); a=np.arctan2(gy[c][y,x],gx[c][y,x]); t=np.arange(-6,6.01,.25); u=np.arange(-3,3.01,.5); X=(x+t[None]*np.cos(a)-u[:,None]*np.sin(a)).astype(np.float32); Y=(y+t[None]*np.sin(a)+u[:,None]*np.cos(a)).astype(np.float32); p=cv2.remap(q[...,c],X,Y,1).mean(0); lo,hi=p[:6].mean(),p[-6:].mean()
        if hi-lo<25: continue
        n=(p-lo)/(hi-lo); 
        if n.min()<-.15 or n.max()>1.15: continue
        W.append((np.argmax(n>.9)-np.argmax(n>.1))*.25)
    return W
w=widths(o); print('first room: %d edges, median width %.2f px, quarter sharpest %.2f'%(len(w),np.median(w),np.percentile(w,25)))
import glob; F=sorted(glob.glob('D:/neverhood-train/data2/scenes/*.png'))[:160]
for s in(0,1,2,3,4,5):
    W=[]
    for i,f in enumerate(F):
        z=cv2.imread(f)[...,::-1].astype(np.float32); z=cv2.GaussianBlur(z,(0,0),s) if s else z; z=np.ascontiguousarray(cv2.resize(z,(96,96),interpolation=3)); W+=widths(np.clip(z,0,255))
    print('training blur %d: %d edges, median width %.2f, quarter sharpest %.2f'%(s,len(W),np.median(W),np.percentile(W,25)))
