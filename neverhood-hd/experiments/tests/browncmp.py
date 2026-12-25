from lib import *
import random
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); a,b='D:/neverhood-train/hd-stem','D:/neverhood-train/hd-brown'; I=index(b); bg=(110,80,160); T=[]; far=0; n=0
keys=sorted({v:k for k,v in I.items()}.values()); random.Random(8).shuffle(keys); keys=[(0x40A0C034,10),(0x1C28C178,0),(0x527AC970,61),(0x40A0C034,76)]+keys
for h,f in keys:
    if len(T)>=36: break
    try: p=blb.animation(g.load(h)[1],h)[f]
    except Exception: continue
    x,y=L(I[h,f],a),L(I[h,f],b)
    if x.shape!=y.shape or bake.find_stem(p,C) is None: continue
    n+=1; s=bake.body(p); y0=np.flatnonzero(s.any(1))[0]; x0=max(0,min(int(np.flatnonzero(s[y0:y0+12].any(0)).mean())-13,p.shape[1]-26))
    d=np.abs(x.astype(int)-y).max(2); far=max(far,int(d[(y0+45)*4:].max()) if d.shape[0]>(y0+45)*4 else 0)
    q=np.where((s)[...,None],C[p][...,::-1],bg).astype(np.uint8); r=[cv2.resize(q,None,fx=4,fy=4,interpolation=0),flat(x,bg),flat(y,bg)]; c=np.s_[y0*4:(y0+26)*4,x0*4:(x0+26)*4]; t=np.hstack([cv2.copyMakeBorder(cv2.resize(z[c],(150,150),interpolation=2),1,1,1,1,0) for z in r]); cv2.putText(t,f'{h>>16:04X}/{f}',(4,146),0,.4,(255,255,255),1); T.append(t)
print(n,'poses; largest change below the head:',far)
while len(T)%4: T.append(T[0]*0)
cv2.imwrite('out/browncmp.png',np.vstack([np.hstack(T[i:i+4]) for i in range(0,len(T),4)]))
