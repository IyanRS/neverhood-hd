exec(open('stem2.py').read().split("if __name__=='__main__'")[0])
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
if __name__=='__main__':
    R=[]; BIG=[]
    for h,f in((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40),(0xD122C137,70),(0x5900C41E,0),(0x40A0C034,20)):
        p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); k=bake.body(p,True); o=np.ascontiguousarray(C[p][...,::-1]); S=stem_of(p,b); a=bake.smooth_outline(k)[...,None]; U=up(o,p,b); now=U*a+bg*(1-a); y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-13,p.shape[1]-28)); T=[n4(np.where(k[...,None],o,bg).astype(np.uint8)),now]
        H=b&~S; w=member(H,S); hh=up(o,p,H); s1=up(o,p,S); s2=up_stem(o,p,S)
        for s_ in(s1,s2): T.append((hh*w+s_*(1-w))*a+bg*(1-a))
        c=np.s_[y0*4:(y0+20)*4,x0*4+16:(x0+24)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[c].astype(np.uint8),(266,266*20//20),interpolation=2 if q else 0),2,2,2,2,0) for q,t in enumerate(T)]))
    for q in(0,1):
        for j,s in enumerate(('Original','Now','Two parts','+ brown stem')): cv2.putText(R[q],s,(j*270+6,20),0,.6,(255,255,255),2)
    cv2.imwrite('out/stem3.png',np.vstack([np.hstack(R[i:i+2]) for i in range(0,8,2)]))
