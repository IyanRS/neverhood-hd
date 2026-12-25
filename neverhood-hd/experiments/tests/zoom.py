from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; ix=index(); R=[]
for h,f in((0x40A0C034,10),(0x40A0C034,12),(0x5420E254,0),(0x5120E137,5),(0x5B20C814,4),(0xD122C137,70)):
    m=blb.animation(g.load(h)[1],h)[f]; s=(m>0)&(m!=64); y0=np.flatnonzero(s.any(1))[0]; cx=int(np.flatnonzero(s[y0:y0+12].any(0)).mean()); x0=max(0,min(cx-10,m.shape[1]-24)); k=np.s_[y0*4:(y0+24)*4,x0*4:(x0+24)*4]
    a=np.where((m>0)[...,None],C[m][...,::-1],(110,80,160)).astype(np.uint8); a=cv2.resize(a,None,fx=4,fy=4,interpolation=0)
    R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(i[k],(290,290),interpolation=0 if j==0 else 2),3,3,3,3,0) for j,i in enumerate((a,flat(L(ix[h,f])),flat(L(f'{h:08X}_{f}','qe'))))]))
cv2.imwrite('out/zoom2.png',np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
