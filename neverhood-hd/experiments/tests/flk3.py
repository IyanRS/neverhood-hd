from lib import *
g=game(); a,b='D:/neverhood-train/hd-light','D:/neverhood-train/hd-brown'; ia,ib=index(a),index(b); G=lambda z:cv2.cvtColor(z[...,:3].copy(),6).astype(np.float32); fine=lambda q:q-cv2.GaussianBlur(q,(0,0),2); D=cv2.DISOpticalFlow_create(2); from collections import defaultdict; H=defaultdict(list)
for h,f in ia: H[h].append(f)
Q=[]; 
for h in [0x5420E254,0x5B20C814,0xD122C137,0x40A0C034,0x5900C41E,0x543CD054,0x9A2801E0,0xCA221107]:
    F=sorted(H[h])[:14]
    if len(F)<3: continue
    r=[]
    for ix,o in((ia,a),(ib,b)):
        X=[L(ix[h,f],o) for f in F]; v=[]; fi=[]
        for x in X: k=cv2.erode((x[...,3]>250).astype(np.uint8),np.ones((17,17)))>0; fi.append(fine(G(x))[k].std())
        for x,y in zip(X,X[1:]):
            hh,w=min(x.shape[0],y.shape[0]),min(x.shape[1],y.shape[1]); x,y=x[:hh,:w],y[:hh,:w]; p,q=G(x),G(y); fl=D.calc(q.astype(np.uint8),p.astype(np.uint8),None); Y,Z=np.mgrid[0:hh,0:w].astype(np.float32); k=(cv2.erode((y[...,3]>250).astype(np.uint8),np.ones((17,17)))>0)&(cv2.remap(cv2.erode((x[...,3]>250).astype(np.uint8),np.ones((9,9))),Z+fl[...,0],Y+fl[...,1],0)>0)
            if k.sum()>2000: v.append(np.abs(q-cv2.remap(p,Z+fl[...,0],Y+fl[...,1],1))[k].mean())
        r+=[np.mean(v),np.mean(fi)]
    Q.append(r); print(f'{h:08X} {len(F)} frames: flicker {r[0]:.2f} -> {r[2]:.2f} | fine texture {r[1]:.2f} -> {r[3]:.2f}')
