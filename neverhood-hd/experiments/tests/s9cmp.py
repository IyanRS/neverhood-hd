"""Current model against a new one: soft rooms, sharp rooms, Klaymen. usage: s9cmp.py NEW [cpu]"""
import sys,os; NEW=sys.argv[1]; CPU='cpu' in sys.argv; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
if CPU:
    def model(p): return _n.load_compact(p).eval()
    @torch.no_grad()
    def run(m,b,pad=8):
        a=cv2.copyMakeBorder(b,pad,pad,pad,pad,cv2.BORDER_REPLICATE)[...,::-1].copy(); o=(m(torch.from_numpy(a).permute(2,0,1)[None].float()/255)[0].clamp(0,1)*255).round().byte().permute(1,2,0).numpy()[...,::-1]; q=pad*4; return o[q:-q,q:-q].copy()
import random; g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in(os.environ.get('BASE','s7'),NEW)]; C0=blb.bitmap(g.load(bake.ROOM)[1])[1].copy()
f=lambda z:cv2.cvtColor(z,6).astype(np.float32); hp=lambda q,s:q-cv2.GaussianBlur(q,(0,0),s)
def halo(u,o):
    """how far the picture goes beyond the darkest and brightest colors around it in the original: ringing and halos"""
    q=cv2.GaussianBlur(o.astype(np.float32),(0,0),.8); k=np.ones((5,5)); up=lambda z:cv2.resize(z,(u.shape[1],u.shape[0]),interpolation=2); hi,lo=up(cv2.dilate(q,k)),up(cv2.erode(q,k)); return np.maximum(np.maximum(u-hi,lo-u),0).max(2)
def dots(u):
    F=np.abs(np.fft.rfft2(hp(f(u),3)*np.hanning(u.shape[0])[:,None]*np.hanning(u.shape[1]))); y,x=F.shape; return F[y//8-3:y//8+4].mean()/F[y//10-3:y//10+4].mean()   # leftover pattern at the dots' frequency
E=list(g.entries); random.Random(4).shuffle(E); rooms=[bake.ROOM,0x12C23307,0x50C03005,0x2800E011,0x11E00684,0x12002235,0x0008028D,0x18800B00]
if CPU: rooms=rooms[:2]
W=[]; print('room      | flat grain | detail in busy parts | halo (99.9%) | difference to the original | dots    (current -> new)')
for h in rooms:
    d,C=blb.bitmap(g.load(h)[1])[:2]; o=np.ascontiguousarray(np.asarray(C)[np.asarray(d)][...,:3][...,::-1]).astype(np.uint8)[:480,:640]; o=np.ascontiguousarray(o[:96,:128] if CPU else o); U=[run(m,o) for m in M]; r=[]
    for u in U: q=hp(f(u),2); e=np.sqrt(np.maximum(cv2.blur(q*q,(48,48))[24::48,24::48],0)); s=cv2.resize(u,(o.shape[1],o.shape[0]),interpolation=cv2.INTER_AREA).astype(np.float32); r.append((np.percentile(e,15),np.percentile(e,95),np.percentile(halo(u.astype(np.float32),o),99.9),np.abs(cv2.GaussianBlur(s-o,(0,0),1.5)).mean(),dots(u)))
    print(f'{h:08X}  |',' | '.join(f'{a:.2f} -> {b:.2f}' for a,b in zip(*r)),flush=True); cv2.imwrite(f'out/s9_{h:08X}.png',np.hstack(U))
    # the two places that changed most, and the one with the strongest new halo
    D=cv2.blur(np.abs(U[1].astype(np.float32)-U[0]).max(2),(160,120)); H=cv2.blur(np.maximum(halo(U[1].astype(np.float32),o)-halo(U[0].astype(np.float32),o),0),(60,60)); n4=cv2.resize(o,None,fx=4,fy=4,interpolation=0)
    for A in(D,H):
        y,x=np.unravel_index(A.argmax(),A.shape); w,k=(360,270) if not CPU else (200,150); y=int(np.clip(y-k//2,0,A.shape[0]-k)); x=int(np.clip(x-w//2,0,A.shape[1]-w)); t=np.hstack([cv2.copyMakeBorder(z[y:y+k,x:x+w],1,1,1,1,0) for z in(n4,*U)]); cv2.putText(t,f'{h:08X}',(6,20),0,.5,(255,255,255),1); W.append(t)
cv2.imwrite('out/s9rooms.png',np.vstack([np.hstack(W[i:i+2]) for i in range(0,len(W),2)]))
# Klaymen, prepared like the art tool
bg=np.array((110,80,160)); K=[]; DI=cv2.DISOpticalFlow_create(2); gr=lambda z:cv2.cvtColor(z,6)
def kl(m,p):
    pp=np.pad(p,8); s=bake.body(pp); i=np.ascontiguousarray(np.pad(C0[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); S=bake.find_stem(p,C0)
    if S is None: i=bake.clean_outline(i,pp,s)
    else: S=np.pad(S,8); i=np.where(S[...,None],bake.brown_stem(i,pp,S),bake.clean_outline(i,pp,s&~S))
    i=np.ascontiguousarray(bake.fill_outside(i,s)); u=bake.restore_light(run(m,i)[32:-32,32:-32].astype(np.float32),i[8:-8,8:-8].astype(np.float32),bake.body(p)); a=bake.smooth_outline(bake.body(p,True))[...,None]; return (u*a+bg*(1-a)).astype(np.uint8),a[...,0]
P=((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,40),(0x1C28C178,0),(0x527AC970,61),(0xD122C137,70),(0x5900C41E,0))
for h,n in P[:2] if CPU else P:
    p=blb.animation(g.load(h)[1],h)[n]; q=bake.body(p); y0=np.flatnonzero(q.any(1))[0]; x0=max(0,min(int(np.flatnonzero(q[y0:y0+12].any(0)).mean())-17,p.shape[1]-36)); c=np.s_[y0*4:(y0+72)*4,x0*4:(x0+36)*4]; T=[cv2.resize(np.where(q[...,None],C0[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0)]+[kl(m,p)[0] for m in M]; K.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[c],(216,432),interpolation=2 if j else 0),1,1,1,1,0) for j,t in enumerate(T)]))
cv2.imwrite('out/s9klay.png',np.vstack([np.hstack(K[i:i+2]) for i in range(0,len(K),2)]))
for h in () if CPU else (0x5B20C814,0xD122C137,0x40A0C034,0x543CD054):
    A=blb.animation(g.load(h)[1],h)[:12]; r=[]
    for m in M:
        X=[kl(m,p) for p in A]; v=[]
        for (x,ax),(y,ay) in zip(X,X[1:]):
            hh,w=min(x.shape[0],y.shape[0]),min(x.shape[1],y.shape[1]); a,b=gr(x[:hh,:w]),gr(y[:hh,:w]); fl=DI.calc(b,a,None); Y,Z=np.mgrid[0:hh,0:w].astype(np.float32); k=(cv2.erode((ay[:hh,:w]>.98).astype(np.uint8),np.ones((17,17)))>0)&(cv2.remap(cv2.erode((ax[:hh,:w]>.98).astype(np.uint8),np.ones((9,9))),Z+fl[...,0],Y+fl[...,1],0)>0)
            if k.sum()>2000: v.append(np.abs(b.astype(np.float32)-cv2.remap(a.astype(np.float32),Z+fl[...,0],Y+fl[...,1],1))[k].mean())
        r.append(np.mean(v))
    print(f'flicker {h:08X}: {r[0]:.2f} -> {r[1]:.2f}',flush=True)
