from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); ix=index(); R=[]; os.makedirs('qe',exist_ok=True); os.makedirs('ei',exist_ok=True)
for h,fs in((0x5B20C814,[0,4,20,40,44,60]),(0x5900C41E,[0,1,2]),(0x5420E254,[0]),(0xD122C137,[10,70]),(0x40A0C034,[10]),(0x5120E137,[20]),(0x5C48C506,[6])):
    fr=blb.animation(g.load(h)[1],h)
    for f in fs:
        if f>=len(fr): continue
        m=fr[f]; I=dict(name='t',pixels=m,kind='klaymen',context=None,model='4xNomos8kSC'); I['input']=bake.prepare('ei' if 0 else 'work2',C,I); bake.pack('work2','qe',C,I); n=flat(L('t','qe'))
        s=(m>0)&(m!=64); y0=np.flatnonzero(s.any(1))[0]; cx=int(np.flatnonzero(s[y0:y0+12].any(0)).mean()); y0+=8; x0=max(0,min(cx-14,m.shape[1]-30))
        a=np.where((m>0)[...,None],C[m][...,::-1],(110,80,160)).astype(np.uint8); a=cv2.resize(a,None,fx=4,fy=4,interpolation=0); k=np.s_[y0*4:(y0+26)*4,x0*4:(x0+30)*4]
        o=np.zeros((166,570,3),np.uint8)
        for j,i in enumerate((a,flat(L(ix[h,f])),n)):
            z=cv2.resize(i[k],None,fx=1.55,fy=1.55,interpolation=cv2.INTER_AREA if j else 0); o[:z.shape[0],j*189:j*189+z.shape[1]]=z[:166]
        cv2.putText(o,f'{h:08X} {f}',(2,162),0,.35,(255,255,255)); R.append(o)
while len(R)%3: R.append(R[0]*0)
cv2.imwrite('out/eyes2.png',np.vstack([np.hstack(R[i:i+3]) for i in range(0,len(R),3)]))
