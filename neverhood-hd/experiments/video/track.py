"""Ways to find where each pixel of frame a went in frame b. All return x, y maps and a mask of what can be trusted."""
import cv2,numpy as np
sm=lambda a,s=1.:cv2.GaussianBlur(cv2.cvtColor(a,6),(0,0),s)
_g={}
def grid(H,W):
    if (H,W) not in _g: yy,xx=np.mgrid[0:H,0:W].astype(np.float32); _g[H,W]=(xx,yy)
    return _g[H,W]
def dis(fine=False):
    D=cv2.DISOpticalFlow_create(2)
    if fine: D.setFinestScale(0); D.setGradientDescentIterations(40); D.setVariationalRefinementIterations(8)
    return D
D0,D1=dis(),dis(True); S=cv2.SIFT_create(1200,contrastThreshold=.012,edgeThreshold=20); _c={}
def feat(a):
    k=(a.ctypes.data,a.tobytes()[:0] or hash(a.tobytes()))
    if k not in _c:
        if len(_c)>40: _c.clear()
        g=cv2.createCLAHE(3,(4,3)).apply(sm(a,.9)); g=cv2.resize(g,None,fx=2,fy=2,interpolation=1); p,d=S.detectAndCompute(g,None); _c[k]=(np.float32([(q.pt[0]+.5)/2-.5 if 0 else q.pt[0]/2-.25 for q in p]),[ (q.pt[1]/2-.25) for q in p],d)
    x,y,d=_c[k]; return (np.stack([x,np.float32(y)],1) if d is not None and len(x) else np.zeros((0,2),np.float32)),d
def coarse(a,b):
    """Camera movement from distinct points: a homography, or None"""
    p,d=feat(a); q,e=feat(b)
    if d is None or e is None or len(p)<12 or len(q)<12: return None
    m=[u for u,v in (z for z in cv2.BFMatcher().knnMatch(d,e,k=2) if len(z)==2) if u.distance<.8*v.distance]
    if len(m)<10: return None
    P,Q=np.float32([p[u.queryIdx] for u in m]),np.float32([q[u.trainIdx] for u in m]); H,i=cv2.findHomography(P,Q,cv2.RANSAC,4.,maxIters=3000)
    if H is None or i.sum()<9: return None
    det=np.linalg.det(H[:2,:2]); return H if .15<det<6 and abs(H[2,:2]).max()<.004 else None
def apply_h(H,h,w): xx,yy=grid(h,w); z=H@np.stack([xx.ravel(),yy.ravel(),np.ones(h*w)]); return (z[0]/z[2]).reshape(h,w).astype(np.float32),(z[1]/z[2]).reshape(h,w).astype(np.float32)
def refine(a,b,x,y,D,rounds=1):
    """Pulls b into place with the motion so far, and finds what's left"""
    h,w=a.shape[:2]; xx,yy=grid(h,w)
    for _ in range(rounds):
        inside=(x>-1)&(x<w)&(y>-1)&(y<h); A=sm(a); B=cv2.remap(sm(b),x,y,1,borderMode=1); B=np.where(inside,B,A).astype(np.uint8); f=D.calc(A,B,None); m=np.where(inside,1,0).astype(np.float32); u,v=xx+f[...,0],yy+f[...,1]; x,y=cv2.remap(x,u,v,1,borderMode=1),cv2.remap(y,u,v,1,borderMode=1)
    return x,y
def raw(a,b,how):
    h,w=a.shape[:2]; xx,yy=grid(h,w)
    if how in('old','fine'): f=(D0 if how=='old' else D1).calc(sm(a),sm(b),None); return xx+f[...,0],yy+f[...,1]
    H=coarse(a,b); x,y=apply_h(H,h,w) if H is not None else raw(a,b,'fine'); return refine(a,b,x,y,D1,2 if how=='points2' else 1)
def trust(a,b,x,y,rx,ry,fb=.5,look=9):
    h,w=a.shape[:2]; xx,yy=grid(h,w); bx,by=cv2.remap(rx,x,y,1),cv2.remap(ry,x,y,1); ok=np.maximum(np.abs(bx-xx),np.abs(by-yy))<fb; ok&=np.abs(cv2.remap(sm(b,1.5).astype(np.float32),x,y,1)-sm(a,1.5))<look; return ok&(x>2)&(x<w-3)&(y>2)&(y<h-3)
def track(a,b,how='points'):
    x,y=raw(a,b,how); rx,ry=raw(b,a,how); return x,y,trust(a,b,x,y,rx,ry)
def cost(a,b,x,y,rx,ry):
    """How badly a match fits: colours in the neighbourhood, and whether the way back leads home"""
    h,w=a.shape[:2]; xx,yy=grid(h,w); fb=np.minimum(np.hypot(cv2.remap(rx,x,y,1)-xx,cv2.remap(ry,x,y,1)-yy),4); p=cv2.remap(sm(b,1).astype(np.float32),x,y,1,borderMode=1); return cv2.blur(np.minimum(np.abs(p-sm(a,1)),40),(7,7))/6+cv2.blur(fb,(5,5))+4*((x<0)|(x>w-1)|(y<0)|(y>h-1))
def camera_ok(a,x,y,ok,t=1.):
    """Drops what doesn't fit one camera movement through a still scene. None if there's no such movement."""
    h,w=a.shape[:2]; xx,yy=grid(h,w); P=np.argwhere(ok); 
    if len(P)<400: return None
    P=P[np.random.RandomState(0).choice(len(P),min(1500,len(P)),replace=False)]; p=np.float32([(j,i) for i,j in P]); q=np.float32([(x[i,j],y[i,j]) for i,j in P]); H,ih=cv2.findHomography(p,q,cv2.RANSAC,1.); e=np.full((h,w),9.,np.float32)
    if H is not None: u,v=apply_h(H,h,w); e=np.hypot(u-x,v-y)
    if H is None or ih.mean()<.93:
        try: F,i2=cv2.findFundamentalMat(p,q,cv2.FM_RANSAC,.6,.999,1500)
        except cv2.error: F=None
        if F is not None and F.shape==(3,3) and i2.mean()>.6: X=np.stack([xx.ravel(),yy.ravel(),np.ones(h*w)]); Y=np.stack([x.ravel(),y.ravel(),np.ones(h*w)]); l,m=F@X,F.T@Y; e=np.minimum(e,(np.abs((Y*l).sum(0))/np.sqrt(l[0]**2+l[1]**2+m[0]**2+m[1]**2+1e-9)).reshape(h,w))
    return ok&(e<t)
def best(a,b,strict=True,more=None):
    C=[]
    for how in('old','points'):
        x,y=raw(a,b,how); rx,ry=raw(b,a,how); C.append((cost(a,b,x,y,rx,ry),x,y,rx,ry))
        if how=='old' and trust(a,b,x,y,rx,ry).mean()>.93: break          # easy, no need to look further
    k=np.argmin([cv2.GaussianBlur(c[0].astype(np.float32),(0,0),3) for c in C],0); pick=lambda i:np.choose(k,[c[i] for c in C]).astype(np.float32); x,y=pick(1),pick(2); ok=np.choose(k,[trust(a,b,*c[1:]) for c in C]).astype(bool)
    if strict:
        o=camera_ok(a,x,y,ok); ok=o if o is not None else np.zeros_like(ok)
        if ok.mean()<.12: ok[:]=False             # nothing reliable, leave this frame out
    return x,y,ok
_t0=track
def track(a,b,how='best'): return best(a,b,how=='best') if how in('best','both') else _t0(a,b,how)
