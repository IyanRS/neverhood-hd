import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0]); from scipy.ndimage import distance_transform_edt as edt
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); m=model('D:/neverhood-train/runs/s7.pth'); bg=np.array((110,80,160)); n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0); lum=lambda z:z.astype(np.float32)@np.float32([.114,.587,.299])
def stem_of(p,b):
    """the dark part on top of his head, or None"""
    o=C[p][...,::-1]; L0=lum(o); d=(b&(L0<92)).astype(np.uint8); n,lab,st,_=cv2.connectedComponentsWithStats(d,connectivity=4); y0=np.flatnonzero(b.any(1))[0]; best=None
    for q in range(1,n):
        x,y,w,h,a=st[q]
        if y<=y0+3 and 18<=a<=140 and h<=22 and w<=26 and (best is None or a>st[best][4]): best=q
    if best is None: return None
    S=(lab==best); 
    # loose pixels which are surrounded by it belong to it, single ones which stick into the head don't
    for _ in range(2): c=cv2.filter2D(S.astype(np.uint8),-1,np.ones((3,3),np.uint8),borderType=0); nb=cv2.filter2D(b.astype(np.uint8),-1,np.ones((3,3),np.uint8),borderType=0); S=b&((S&(c>=4))|(~S&(c*2>nb)&(L0<150)))
    return S if S.sum()>=15 else None
def light(u,ref,b): return bake.restore_light(u.astype(np.float32),ref.astype(np.float32),b)
def up(o,p,mask):
    i=np.ascontiguousarray(np.pad(o,((8,8),(8,8),(0,0)),'edge')); pp=np.where(mask,p,0); i=bake.clean_outline(i,np.pad(pp,8)); i=bake.fill_outside(i,np.pad(mask,8)); return light(run(m,i)[32:-32,32:-32],i[8:-8,8:-8],mask)
RAMP=np.float32([[0,0,0],[11,19,35],[27,27,59],[35,27,99],[67,67,115],[107,115,167]])   # his browns, blue green red
RAMP=np.float32([[5,5,12],[11,19,35],[22,24,55],[35,40,80],[62,67,107],[90,99,140]]); RL=lum(RAMP)
def brown(o,S,p):
    """green spill on the stem -> brown of the same brightness"""
    L0=lum(o); out=o.astype(np.float32).copy(); fr=S&np.isin(p,bake.FRINGE_COLORS); t=np.stack([np.interp(np.maximum(L0,16),RL,RAMP[:,c]) for c in range(3)],-1); out[fr]=t[fr]; return out.round().clip(0,255).astype(np.uint8)
def up_stem(o,p,S,ext=0):
    q=brown(o,S,p); i=np.ascontiguousarray(np.pad(q,((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(i,np.pad(S,8)); return light(run(m,i)[32:-32,32:-32],i[8:-8,8:-8],S)
def member(H,S,sg=.8,k=4):
    """1 where the head is, 0 where the stem is, continued to the outside"""
    n=edt(~(H|S),return_indices=True)[1]; M=H[n[0],n[1]].astype(np.float32); return np.clip((bake.enlarge(M,sg)-.5)*k+.5,0,1)[...,None]
