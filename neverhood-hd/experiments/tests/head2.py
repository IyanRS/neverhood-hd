import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); m=model('D:/neverhood-train/runs/s7.pth'); R=[]; body0=bake.body
def body1(p):
    s=np.pad((p>0)&(p!=64),1); n=cv2.filter2D(s.astype(np.uint8),-1,np.ones((3,3),np.uint8),borderType=0)-s; v=s.astype(np.uint8); v=(np.roll(s,1,0)|np.roll(s,-1,0)); h=(np.roll(s,1,1)|np.roll(s,-1,1)); fr=np.pad(np.isin(p,bake.FRINGE_COLORS),1)
    # corners of something solid: a 3x3 block starts here
    k=np.zeros_like(s)
    for dy in(1,-1):
        for dx in(1,-1):
            q=np.ones_like(s)
            for a in range(3):
                for b in range(3): q&=np.roll(np.roll(s,-dy*a,0),-dx*b,1)
            k|=q
    return (s&~(fr&(n<=4)&~k))[1:-1,1:-1]
def sm(mask,k):
    e=bake.enlarge_mask
    def big(mask,blur):
        f=np.pad(mask,8).astype(np.float32); a=cv2.GaussianBlur(f,(0,0),blur); a=a+k*(a-cv2.GaussianBlur(a,(0,0),blur)); a=cv2.resize(a,None,fx=4,fy=4,interpolation=2); return np.clip((a-.5)*3.5/(1+k*.3)+.5,0,1)[32:-32,32:-32]
    ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); s=np.pad(mask,8).astype(np.uint8); th=s&~cv2.dilate(cv2.morphologyEx(s,cv2.MORPH_OPEN,ker),np.ones((3,3),np.uint8)); th=cv2.dilate(th,np.ones((3,3),np.uint8))[8:-8,8:-8]&mask
    a=np.maximum(big(mask,1.25),e(mask,.7)*e(th,1.)); return np.minimum(a,np.clip(bake.enlarge(mask.astype(np.float32),.6,'constant')*3.5-.95,0,1))
W=[]
for n,(h,f) in enumerate(((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40),(0xD122C137,70))):
    p=blb.animation(g.load(h)[1],h)[f]; bg=np.array((110,80,160)); T=[cv2.resize(np.where((p>0)[...,None],C[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0)]; b=body0(p); y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-14,p.shape[1]-30)); full=[]
    for bd,k in((body0,0),(body0,2),(body1,0),(body1,2)):
        bake.body=bd; b=bd(p); s=np.pad(b,8); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(bake.clean_outline(i,np.pad(p,8)),s); u=run(m,i)[32:-32,32:-32]; a=(bake.smooth_outline(b) if k==0 else sm(b,k))[...,None]; T.append((u*a+bg*(1-a)).astype(np.uint8))
    k=np.s_[y0*4:(y0+30)*4,x0*4:(x0+30)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[k],(264,264),interpolation=0 if j==0 else 2),2,2,2,2,0) for j,t in enumerate(T)]))
    if n in(0,3): W.append(np.hstack([cv2.copyMakeBorder(t,0,max(0,700-t.shape[0]),4,max(0,400-t.shape[1]),0)[:700,:404] for t in(T[0],T[1],T[2],T[4])]))
for j,s in enumerate(('Original','Now','B: smoothing','C: corners kept','D: both')): cv2.putText(R[0],s,(j*268+6,20),0,.6,(255,255,255),2)
cv2.imwrite('out/head2.png',np.vstack(R)); cv2.imwrite('out/head3.png',np.vstack(W))
