import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); d,C=blb.bitmap(g.load(bake.ROOM)[1])[:2]; C=C.copy(); o=np.ascontiguousarray(C[d][...,::-1]); M={n:model(f'D:/neverhood-train/runs/{n}.pth') for n in('s7','s8')}; U={n:run(m,o) for n,m in M.items()}; [cv2.imwrite(f'out/room_{n}.png',u) for n,u in U.items()]
G=lambda z:np.log(cv2.cvtColor(np.ascontiguousarray(z),6).astype(np.float32)+8)
def b(t):
    q=G(t); v=[]
    for s in(1,2,4,8): n=cv2.GaussianBlur(q,(0,0),s); v.append(100*(q-n)[12:-12,12:-12].std()); q=n
    return np.array(v)
W={'dents left of window':(520,280),'dents above window':(200,480),'ceiling':(60,560),'dark left wall':(200,40)}
for n,(y,x) in W.items(): print(f'{n:22s}',*[f'{k} {b(cv2.resize(u,None,fx=.5,fy=.5,interpolation=3)[y:y+180,x:x+200]).round(2)}' for k,u in U.items()])
f=lambda u:cv2.cvtColor(u,6).astype(np.float32)
for n,(y,x,h,w) in {'window frame (grain)':(1060,1190,120,90),'flat pink wall':(1230,1700,120,150)}.items(): print(f'{n:22s}',*[f'{k} {(f(u)-cv2.GaussianBlur(f(u),(0,0),3))[y:y+h,x:x+w].std():.2f}' for k,u in U.items()])
R=[]
for y,x in((1040,520),(400,960),(1050,1130),(740,2080)): 
    c=np.s_[y:y+360,x:x+480]; R.append(np.hstack([cv2.copyMakeBorder(z[c],2,2,2,2,0) for z in(cv2.resize(o,None,fx=4,fy=4,interpolation=0),U['s7'],U['s8'])]))
for j,s in enumerate(('Original','Current','New')): cv2.putText(R[0],s,(j*484+10,30),0,.9,(255,255,255),2)
cv2.imwrite('out/s8walls.png',np.vstack(R))
# Klaymen, prepared like the art tool
bg=np.array((110,80,160)); K=[]; D=cv2.DISOpticalFlow_create(2); gr=lambda z:cv2.cvtColor(z,6)
def kl(m,p):
    pp=np.pad(p,8); s=bake.body(pp); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); S=bake.find_stem(p,C)
    if S is None: i=bake.clean_outline(i,pp,s)
    else: S=np.pad(S,8); i=np.where(S[...,None],bake.brown_stem(i,pp,S),bake.clean_outline(i,pp,s&~S))
    i=np.ascontiguousarray(bake.fill_outside(i,s)); u=bake.restore_light(run(m,i)[32:-32,32:-32].astype(np.float32),i[8:-8,8:-8].astype(np.float32),bake.body(p)); a=bake.smooth_outline(bake.body(p,True))[...,None]; return (u*a+bg*(1-a)).astype(np.uint8),a[...,0]
for h,f in((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,40),(0x1C28C178,0),(0x527AC970,61),(0xD122C137,70),(0x5900C41E,0)):
    p=blb.animation(g.load(h)[1],h)[f]; q=bake.body(p); y0=np.flatnonzero(q.any(1))[0]; x0=max(0,min(int(np.flatnonzero(q[y0:y0+12].any(0)).mean())-14,p.shape[1]-30)); c=np.s_[y0*4:(y0+42)*4,x0*4:(x0+30)*4]
    T=[cv2.resize(np.where(q[...,None],C[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0)]+[kl(m,p)[0] for m in M.values()]; K.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[c],(240,336),interpolation=2 if j else 0),2,2,2,2,0) for j,t in enumerate(T)]))
cv2.imwrite('out/s8klay.png',np.vstack([np.hstack(K[i:i+2]) for i in range(0,8,2)]))
for h in(0x5B20C814,0xD122C137,0x40A0C034,0x543CD054):
    A=blb.animation(g.load(h)[1],h)[:14]; r=[]
    for m in M.values():
        X=[kl(m,p) for p in A]; v=[]
        for (x,ax),(y,ay) in zip(X,X[1:]):
            hh,w=min(x.shape[0],y.shape[0]),min(x.shape[1],y.shape[1]); P,Q=gr(x[:hh,:w]),gr(y[:hh,:w]); fl=D.calc(Q,P,None); Y,Z=np.mgrid[0:hh,0:w].astype(np.float32); k=(cv2.erode((ay[:hh,:w]>.98).astype(np.uint8),np.ones((17,17)))>0)&(cv2.remap(cv2.erode((ax[:hh,:w]>.98).astype(np.uint8),np.ones((9,9))),Z+fl[...,0],Y+fl[...,1],0)>0)
            if k.sum()>2000: v.append(np.abs(Q.astype(np.float32)-cv2.remap(P.astype(np.float32),Z+fl[...,0],Y+fl[...,1],1))[k].mean())
        r.append(np.mean(v))
    print(f'flicker {h:08X}: s7 {r[0]:.2f}, s8 {r[1]:.2f}')
