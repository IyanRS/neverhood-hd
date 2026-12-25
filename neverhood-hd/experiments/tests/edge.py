from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; ix=index(); R=[]
for h in(0x8C066150,0xC68C2299):
    d=g.load(h)[1]; k=[(a,b) for a,b in ix if a==h]; print(hex(h),len(k),'frames'); a=L(ix[h,0]); m=(blb.bitmap(d)[0] if h==0x8C066150 else blb.animation(d,h)[0])>0; print(a.shape,m.shape)
    al=a[...,3]; print('partly see-through share',((al>8)&(al<247)).mean()); n=cv2.resize(m.astype(np.uint8)*255,None,fx=4,fy=4,interpolation=0); cv2.imwrite(f'out/edge_{h:08X}.png',np.hstack([cv2.cvtColor(n,8),cv2.cvtColor(al,8),flat(a,(0,0,255))]))
