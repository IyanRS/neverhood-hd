"""Clay scene generator + the game's degradation. Everything is computed at HR (x4) from CC0 height maps."""
import numpy as np,cv2,glob,ctypes,os,random
HERE=os.path.dirname(os.path.abspath(__file__)); D=ctypes.CDLL(HERE+'/dith.dll'); P=ctypes.c_void_p
_h=None
def heights():
    global _h
    if _h is None:
        _h=[]
        for f in sorted(glob.glob(HERE+'/data/ph/*_disp.*')+glob.glob(HERE+'/data/acg/*_Displacement.jpg')):
            a=cv2.imread(f,0)
            if a is None: continue
            a=cv2.resize(a,(1024,1024),interpolation=cv2.INTER_AREA).astype(np.float32); a-=cv2.GaussianBlur(a,(0,0),40); s=a.std()
            if s>.5: _h.append((a/s).astype(np.float16))
    return _h
def crop(a,n,r):
    s=r.uniform(.16,.75); m=min(1024,int(n*s)); y,x=r.randint(0,1024-m),r.randint(0,1024-m); c=a[y:y+m,x:x+m].astype(np.float32); c=np.rot90(c,r.randint(0,3)).copy()
    c=cv2.resize(c,(n,n),interpolation=cv2.INTER_AREA if m>n else cv2.INTER_CUBIC); return cv2.GaussianBlur(c,(0,0),r.choice([1.,1.5,2.5,4.]))*r.choice([.25,.5,.5,1.,1.,1.6])
CLAY=[(231,183,159),(199,159,131),(175,131,115),(143,27,43),(159,39,55),(240,130,145),(200,90,105),(110,45,55),(120,150,185),(150,165,205),(70,95,125),(120,50,20),(170,70,30),(60,30,20),(43,25,15),(90,140,40),(60,110,30),(200,200,90),(225,70,40),(90,60,40),(230,225,200),(120,90,150),(40,60,40),(235,190,70)]
def blob(n,r,yy,xx):
    k=r.random(); cx,cy=r.uniform(-.1,1.1)*n,r.uniform(-.1,1.1)*n; t=r.uniform(0,np.pi); c,s=np.cos(t),np.sin(t); u,v=(xx-cx)*c+(yy-cy)*s,-(xx-cx)*s+(yy-cy)*c
    a,b=r.uniform(.05,.45)*n,r.uniform(.05,.45)*n
    if k<.35: d=(np.sqrt((u/a)**2+(v/b)**2)-1)*min(a,b)                                    # lump
    elif k<.65: b=r.uniform(.025,.12)*n; w=u+0; v=v+r.uniform(-.25,.25)*n*np.sin(u/n*r.uniform(1,5)); d=np.maximum(np.abs(v)-b,np.abs(w)-a*1.6)      # limb, stem
    else: d=np.maximum(np.abs(u)-a,np.abs(v)-b); q=r.uniform(.02,.08)*n; d=np.hypot(np.maximum(u*np.sign(u)-a+q,0),np.maximum(v*np.sign(v)-b+q,0))+np.minimum(np.maximum(np.abs(u)-a+q,np.abs(v)-b+q),0)-q   # slab, frame
    return d,min(a,b)
def noise(n,s,r): 
    z=np.random.RandomState(r.randint(0,2**31-1)).randn(max(4,int(n/s))+3,max(4,int(n/s))+3).astype(np.float32); return cv2.resize(z,(n,n),interpolation=cv2.INTER_CUBIC)
def scene(n,r):
    H=heights(); yy,xx=np.mgrid[0:n,0:n].astype(np.float32); col=lambda:np.array(r.choice(CLAY),np.float32)*r.uniform(.8,1.15)+np.array([r.gauss(0,10) for _ in range(3)],np.float32)
    h=noise(n,n/3,r)*r.uniform(0,18)+noise(n,n/9,r)*r.uniform(0,6)+noise(n,n/22,r)*r.uniform(0,2); C=np.ones((n,n,3),np.float32)*col(); tex=crop(r.choice(H),n,r)*r.uniform(.3,2.2); mask_h=np.zeros((n,n),np.float32); shadow=np.ones((n,n),np.float32)
    G=lambda a:(np.clip(cv2.Sobel(a.astype(np.float32),5,1,0,ksize=3)/8,-1.8,1.8),np.clip(cv2.Sobel(a.astype(np.float32),5,0,1,ksize=3)/8,-1.8,1.8))
    gx,gy=G(h+tex); L=[]
    for _ in range(r.choice([1,2,2,3])): t=r.uniform(0,2*np.pi); e=r.uniform(.35,1.1); L.append((np.array([np.cos(t)*np.cos(e),np.sin(t)*np.cos(e),np.sin(e)]),r.uniform(.5,1.)))
    for _ in range(r.randint(1,7)):
        d,size=blob(n,r,yy,xx); d=d+noise(n,n/r.uniform(6,18),r)*r.uniform(0,3)
        m=np.clip(.5-d/1.4,0,1); rr=r.uniform(.25,1.)*size; z=np.sqrt(np.clip(1-(1-np.clip(-d/rr,0,1))**2,0,1))*rr*r.uniform(.5,1.)
        off=r.uniform(4,40); l=L[0][0]; sm=cv2.warpAffine(m,np.float32([[1,0,-l[0]*off],[0,1,-l[1]*off]]),(n,n)); shadow=np.minimum(shadow,1-r.uniform(.3,.75)*cv2.GaussianBlur(sm,(0,0),r.uniform(1.5,12)))*(1-m)+m
        t2=crop(r.choice(H),n,r)*r.uniform(.15,1.8); zz=cv2.GaussianBlur(z,(0,0),1.); a_,b_=G(zz+t2); gx=gx*(1-m)+a_*m; gy=gy*(1-m)+b_*m; h=h*(1-m)+z*m; tex=tex*(1-m)+t2*m; C=C*(1-m[...,None])+col()*m[...,None]
        if r.random()<.45:                                                                  # slits, dots, cracks
            for _ in range(r.randint(1,3)):
                i=np.argwhere(d<-size*.25)
                if len(i)==0: break
                y0,x0=i[r.randrange(len(i))]; t=r.gauss(np.pi/2,.35); u,v=(xx-x0)*np.cos(t)+(yy-y0)*np.sin(t),-(xx-x0)*np.sin(t)+(yy-y0)*np.cos(t)
                a,b=r.uniform(6,26),r.uniform(2,6); e=np.sqrt((u/a)**2+(v/b)**2)-1; k=np.clip(.5-e*b/1.2,0,1); C=C*(1-k[...,None])+np.array([r.uniform(5,55),r.uniform(5,30),r.uniform(5,25)],np.float32)*k[...,None]; gx=gx*(1-k)+gx*k*.5; gy=gy*(1-k)+gy*k*.5
    z=(h*.3+tex).astype(np.float32); nn=1/np.sqrt(gx*gx+gy*gy+1); N=np.dstack([-gx*nn,-gy*nn,nn]); I=np.full((n,n),r.uniform(.12,.35),np.float32); S=np.zeros((n,n),np.float32); g=r.uniform(8,60); sp=r.choice([0,0,.1,.25,.5])
    for j,(l,w) in enumerate(L):
        q=np.clip((N*l).sum(2),0,1); I+=q*w*(shadow if j==0 else 1); hv=l+np.array([0,0,1]); hv/=np.linalg.norm(hv); S+=sp*np.clip((N*hv).sum(2),0,1)**g*w*shadow
    big=noise(n,n/2,r); I*=np.clip(1+.35*big*r.random(),.25,1.6); ao=np.clip(1+(z-cv2.GaussianBlur(z,(0,0),6))*.03,.8,1.1)
    o=C*(I*ao)[...,None]*r.uniform(.75,1.15)+S[...,None]*200; o=255*(np.clip(o/255,0,None)/(1+.15*np.clip(o/255,0,None)))*1.08
    return np.clip(o,0,255).astype(np.uint8)       # RGB
def degrade(hr,r,klay=False):
    """HR RGB -> LR like the game: reduced, then Floyd-Steinberg to a limited palette."""
    n=hr.shape[0]//4; a=hr.astype(np.float32); 
    if r.random()<.5: a=cv2.GaussianBlur(a,(0,0),r.uniform(.3,1.6))
    lr=cv2.resize(a,(n,n),interpolation=r.choice([cv2.INTER_AREA,cv2.INTER_AREA,cv2.INTER_LINEAR,cv2.INTER_CUBIC])); 
    k=r.choice([24,40,64,96,140,180]); px=lr.reshape(-1,3); S=np.random.RandomState(r.randint(0,2**31-1)); q=px[S.choice(len(px),min(len(px),1500),replace=False)]+S.randn(min(len(px),1500),3)*r.uniform(0,5)
    crit=(3,6,1.); _,_,pal=cv2.kmeans(q.astype(np.float32),min(k,len(q)//4),None,crit,1,cv2.KMEANS_RANDOM_CENTERS); extra=S.uniform(0,255,(r.randint(0,24),3)); pal=np.clip(np.vstack([pal,extra])/4,0,63).round()*4; pal=np.clip(pal+S.choice([0,3]),0,255).astype(np.uint8)
    out=np.zeros((n,n),np.uint8); c=np.ascontiguousarray(np.clip(lr,0,255),np.float32); pal=np.ascontiguousarray(pal)[:256]; amt=r.choice([1.,1.,1.,1.,.85,.6,0.]); D.ed(c.ctypes.data_as(P),n,n,pal.ctypes.data_as(P),len(pal),ctypes.c_float(amt),0,out.ctypes.data_as(P)); return pal[out]
if __name__=='__main__':
    import time; r=random.Random(5); t=time.time(); R=[]
    for i in range(8): h=scene(256,r); l=degrade(h,r); R.append(np.vstack([h,cv2.resize(l,(256,256),interpolation=0)]))
    print('%.3f s per pair'%((time.time()-t)/8),len(heights())); cv2.imwrite('runs/synth.png',np.hstack(R)[...,::-1])
