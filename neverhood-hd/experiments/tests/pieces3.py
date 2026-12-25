from lib import *; exec(open('pieces.py').read().split("; g=game",1)[1].join(['g=game','']) if 0 else open('pieces.py').read().split('\n',1)[1].join(["g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; o='D:/neverhood-train/hd-light'; a,b=index(),index(o); R=[]\n",'']))
bg=np.array((110,80,160)); R=[]; F=[]
for h,f in((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40),(0xD122C137,70)):
    p=blb.animation(g.load(h)[1],h)[f]; m=bake.body(p); y0=np.flatnonzero(m.any(1))[0]; x0=max(0,min(int(np.flatnonzero(m[y0:y0+12].any(0)).mean())-14,p.shape[1]-30)); T=[cv2.resize(np.where(((p>0)&(p!=64))[...,None],C[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0),flat(L(a[h,f])),flat(L(b[h,f],o))]; k=np.s_[y0*4:(y0+30)*4,x0*4:(x0+30)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[k],(264,264),interpolation=2 if j else 0),2,2,2,2,0) for j,t in enumerate(T)]))
    if len(F)<2: F.append(np.hstack([t[:680,:400] for t in T]))
cv2.imwrite('out/head6.png',np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)])); W=max(x.shape[1] for x in F); cv2.imwrite('out/body6.png',np.vstack([cv2.copyMakeBorder(x,0,4,0,W-x.shape[1],0) for x in F]))
