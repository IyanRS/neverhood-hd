"""Short clips for the combined-frames model: a camera moves through a still scene, sometimes with a clay figure which moves and changes shape."""
import sys,os,glob,random,numpy as np,cv2,ctypes
T='D:/neverhood-hd/repo/neverhood-hd/training'; sys.path.insert(0,T); import scenes
DATA='D:/neverhood-train/data'; N=11; MID=5; S=64; P=ctypes.c_void_p        # frames, current one, size of the small patch
def palette_for(frames,r):
    v=np.random.RandomState(r.randint(0,2**31-1)); px=np.concatenate([f.reshape(-1,3)[v.choice(S*S,220,replace=False)] for f in frames]).astype(np.float32); k=r.choice([40,64,96,140,180])
    pal=cv2.kmeans(px+v.randn(*px.shape).astype(np.float32)*r.uniform(0,4),k,None,(3,5,1.),1,cv2.KMEANS_RANDOM_CENTERS)[2]; pal=np.vstack([pal,v.uniform(0,255,(r.randint(0,16),3))]); return np.ascontiguousarray(np.clip(np.clip(pal/4,0,63).round()*4+v.choice([0,3]),0,255).astype(np.uint8))
def dith(f,pal,amt):
    f=np.ascontiguousarray(np.clip(f,0,255),np.float32); o=np.zeros((S,S),np.uint8); scenes.dither_library().dither(f.ctypes.data_as(P),S,S,pal.ctypes.data_as(P),len(pal),ctypes.c_float(amt),o.ctypes.data_as(P)); return pal[o]
def camera(r,W,H):
    """Homographies from the big picture to every frame (at 4x). Walking zooms in, turning pans; about 0-14 small pixels a frame."""
    C=4*S; speed=r.choice([.3,1,1,2,2]); z0=r.uniform(.75,1.35); zoom=r.choice([0,0,1,1,1,-1])*r.uniform(.01,.09)*min(speed,1.6); px,py=r.gauss(0,3.5)*speed*4,r.gauss(0,1.2)*speed*4; tilt=[r.gauss(0,1.2e-5)*speed for _ in range(2)]; rot=r.gauss(0,.004)*speed; ox,oy=[C/2+r.uniform(-.6,.6)*C for _ in range(2)]
    m=C/2/z0+30; cx,cy=[r.uniform(min(m,q/2),max(q-m,q/2)) for q in(W,H)]; J=[r.gauss(0,.25) for _ in range(2*N)]; O=[]
    for i in range(N):
        d=i-MID; s=z0; A=np.array([[s,0,C/2-s*cx],[0,s,C/2-s*cy],[0,0,1]]); k=(1+zoom)**d; c,q=np.cos(rot*d),np.sin(rot*d); Z=np.array([[1,0,ox],[0,1,oy],[0,0,1]])@np.array([[k*c,-k*q,0],[k*q,k*c,0],[tilt[0]*d,tilt[1]*d,1]])@np.array([[1,0,-ox],[0,1,-oy],[0,0,1]]); t=np.array([[1,0,px*d+(J[2*i] if d else 0)],[0,1,py*d+(J[2*i+1] if d else 0)],[0,0,1]]); O.append(t@Z@A)
    return O
def clip(big,fig,r):
    """big: RGB canvas, fig: RGBA or None -> small dithered frames, full current frame, true positions of each pixel in the current frame, mask of what's still"""
    H,W=big.shape[:2]; C=4*S; M=camera(r,W,H); F=[]; A=[]; blur=r.choice([0,0,.4,.8,1.2,1.8]); light=r.choice([0,0,0,.03]); fx=[r.uniform(-.2,.2)*C,r.uniform(-.2,.2)*C]; fv=[r.gauss(0,14),r.gauss(0,10)]; fs=r.uniform(.5,1.1); fr=r.gauss(0,.05); boil=r.uniform(0,3)
    for i in range(N):
        a=cv2.warpPerspective(big,M[i],(C,C),flags=cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32); al=np.zeros((C,C),np.float32)
        if fig is not None:
            d=i-MID; n=fig.shape[0]; c,q=fs*np.cos(fr*d),fs*np.sin(fr*d); G=np.float32([[c,-q,C/2+fx[0]+fv[0]*d-n/2*(c-q)],[q,c,C/2+fx[1]+fv[1]*d-n/2*(q+c)]]); g=cv2.warpAffine(fig,G,(C,C),flags=1).astype(np.float32)
            if boil>.4: v=np.random.RandomState(r.randint(0,2**31-1)); w=[cv2.resize(v.randn(7,7).astype(np.float32),(C,C),interpolation=2)*boil for _ in range(2)]; yy,xx=np.mgrid[0:C,0:C].astype(np.float32); g=cv2.remap(g,xx+w[0],yy+w[1],1)     # the clay is touched between frames
            al=g[...,3]/255; a=a*(1-al[...,None])+g[...,:3]*al[...,None]
        a=np.clip(a*(1+r.gauss(0,light)),0,255); F.append(a); A.append(al)
    full=F[MID].astype(np.uint8); small=[cv2.resize(cv2.GaussianBlur(f,(0,0),blur) if blur else f,(S,S),interpolation=cv2.INTER_AREA) for f in F]; pal=palette_for(small,r); amt=r.choice([1.,1.,1.,.8]); v=np.random.RandomState(r.randint(0,2**31-1)); grainy=r.random()<.75; st=r.getstate()
    if grainy: small=[(r.setstate(st),f+scenes.camera_noise(np.ascontiguousarray(f,np.float32),v,r))[1] for f in small]     # same kind of noise, other values in every frame
    L=np.stack([dith(f,pal,amt) for f in small])
    yy,xx=np.mgrid[0:S,0:S]; c=np.stack([(xx.ravel()+.5)*4-.5,(yy.ravel()+.5)*4-.5,np.ones(S*S)]); pos=np.zeros((N,S,S,2),np.float32); ok=np.zeros((N,S,S),np.float32); inv=np.zeros((N,S,S,2),np.float32); iok=np.zeros((N,S,S),np.float32); small_own=lambda i:cv2.resize(A[i],(S,S),interpolation=cv2.INTER_AREA)<.02
    for i in range(N):
        q=M[MID]@np.linalg.inv(M[i])@c; x,y=q[0]/q[2],q[1]/q[2]; pos[i,...,0]=((x+.5)/4-.5).reshape(S,S); pos[i,...,1]=((y+.5)/4-.5).reshape(S,S); own=cv2.resize(A[i],(S,S),interpolation=cv2.INTER_AREA)<.02; there=cv2.remap(A[MID],x.reshape(S,S).astype(np.float32),y.reshape(S,S).astype(np.float32),1,borderValue=0)<.02; ok[i]=own&there
        # and the other way: where each pixel of the current frame is in this one
        q=M[i]@np.linalg.inv(M[MID])@c; x,y=(q[0]/q[2]).reshape(S,S).astype(np.float32),(q[1]/q[2]).reshape(S,S).astype(np.float32); inv[i,...,0]=(x+.5)/4-.5; inv[i,...,1]=(y+.5)/4-.5; iok[i]=small_own(MID)&(cv2.remap(A[i],x,y,1,borderValue=0)<.02)&(x>4)&(y>4)&(x<C-5)&(y<C-5)
    return L,full,pos,ok,inv,iok
class Source:
    def __init__(s,split='train'):
        s.big=sorted(glob.glob(f'{DATA}/canvas/*.png')); s.skin=sorted(glob.glob('D:/neverhood-train/data4/walls/*.png'))[8 if split=='train' else 0:][:None if split=='train' else 8]; s.tex=sorted(glob.glob(f'{DATA}/ph/*_diff.*')); s.film=sorted(glob.glob(f'{DATA}/filmframes/*.png')); s.fig=sorted(glob.glob('D:/neverhood-train/data4/figures/*.png'))[:1500]+sorted(glob.glob('D:/neverhood-train/data4/characters/*.png'))[:3000]
        f=(lambda L,k:L[:k]) if split=='test' else (lambda L,k:L[k:]); s.big,s.tex,s.fig=f(s.big,40),f(s.tex,8),f(s.fig,64); names=sorted({os.path.basename(x)[:3] for x in s.film}); hold=set(names[::6]); s.film=[x for x in s.film if (os.path.basename(x)[:3] in hold)==(split=='test')]; s.cache=[]
    def canvas(s,r):
        if len(s.cache)<5 or r.random()<.12:
            k=r.random(); p=r.choice(s.skin if s.skin and r.random()<.45 else s.film if k<.35 and s.film else s.tex if k<.6 or not s.big else s.big); a=cv2.imread(p)[...,::-1]
            if p in s.tex: a=cv2.resize(a,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA); a=cv2.GaussianBlur(cv2.bilateralFilter(np.ascontiguousarray(a),7,28,3),(0,0),.5)
            s.cache=(s.cache+[np.ascontiguousarray(a)])[-8:]
        return r.choice(s.cache)
    def get(s,r):
        fig=cv2.cvtColor(cv2.imread(r.choice(s.fig),-1),cv2.COLOR_BGRA2RGBA) if r.random()<.45 else None; return clip(s.canvas(r),fig,r)
