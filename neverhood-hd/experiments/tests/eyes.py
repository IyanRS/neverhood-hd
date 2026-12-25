from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; ix=index(); R=[]
for h,fs in((0x5420E254,[0,1,2]),(0x5B20C814,[0,20,40,60]),(0xD122C137,[10,40,70]),(0x5C48C506,[0,6]),(0x5900C41E,[0,2,4]),(0x5120E137,[5,20]),(0x543CD054,[4,20]),(0x40A0C034,[10])):
    try: fr=blb.animation(g.load(h)[1],h)
    except KeyError: continue
    for f in fs:
        if f>=len(fr): continue
        m=fr[f]; s=(m>0)&(m!=64); y0=np.flatnonzero(s.any(1))[0]; xs=np.flatnonzero(s[y0:y0+44].any(0)); 
        top=s[y0:y0+12]; cx=int(np.flatnonzero(top.any(0)).mean()); x0=max(0,min(cx-20,m.shape[1]-40))
        a=np.where((m>0)[...,None],C[m][...,::-1],(110,80,160)).astype(np.uint8)[y0:y0+44,x0:x0+40]; b=flat(L(ix[h,f]))[y0*4:(y0+44)*4,x0*4:(x0+40)*4]
        o=np.zeros((180,328,3),np.uint8); a=cv2.resize(a,None,fx=4,fy=4,interpolation=0); o[:a.shape[0],:a.shape[1]]=a; o[:b.shape[0],164:164+b.shape[1]]=b; cv2.putText(o,f'{h:08X} {f}',(2,176),0,.3,(255,255,255)); R.append(o)
while len(R)%5: R.append(R[0]*0)
cv2.imwrite('out/eyes.png',np.vstack([np.hstack(R[i:i+5]) for i in range(0,len(R),5)]))
