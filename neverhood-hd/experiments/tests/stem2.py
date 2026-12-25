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
if __name__=='__main__':
    R=[]
    for h,f in((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40),(0xD122C137,70),(0x5900C41E,0),(0x40A0C034,20)):
        p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); k=bake.body(p,True); o=np.ascontiguousarray(C[p][...,::-1]); S=stem_of(p,b); a=bake.smooth_outline(k)[...,None]; now=up(o,p,b)*a+bg*(1-a); y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-13,p.shape[1]-28)); T=[n4(np.where(k[...,None],o,bg).astype(np.uint8))]
        if S is None: print(f'{h:08X}/{f} no stem'); T+=[T[0]*0,now.astype(np.uint8),now.astype(np.uint8)]
        else:
            H=b&~S; z=o.copy(); z[S]=(0,255,0); T.append(n4(np.where(k[...,None],z,bg).astype(np.uint8))); T.append(now.astype(np.uint8)); hk=k&~S; ah=bake.smooth_outline(hk)[...,None]; x=up(o,p,H)*ah+bg*(1-ah)
            # the stem lies over the head, and reaches one pixel into it so there's no gap
            under=S|(cv2.dilate(S.astype(np.uint8),np.uint8([[0,1,0],[1,1,1],[0,1,0]]))>0)&H; s_=bake.smooth_outline(S|(k&~b&(cv2.dilate(S.astype(np.uint8),np.ones((3,3),np.uint8))>0)))[...,None]; u=up(o,p,S)
            # behind the seam: fill the notch between both outlines with the head
            j=np.clip(bake.smooth_outline(k)[...,None]-np.maximum(ah,s_),0,1); hh=up(o,p,H); x=hh*np.clip(ah+j,0,1)+bg*(1-np.clip(ah+j,0,1)); x=u*s_+x*(1-s_); T.append(x.astype(np.uint8)); print(f'{h:08X}/{f} stem {S.sum()} px')
        c=np.s_[y0*4:(y0+28)*4,x0*4:(x0+28)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[c],(230,230),interpolation=2 if q>1 else 0),2,2,2,2,0) for q,t in enumerate(T)]))
    for q in(0,1):
        for j,s in enumerate(('Original','Stem found','Now','Separate')): cv2.putText(R[q],s,(j*234+6,20),0,.6,(255,255,255),2)
    cv2.imwrite('out/stem2.png',np.vstack([np.hstack(R[i:i+2]) for i in range(0,8,2)]))
