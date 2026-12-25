import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0]); from scipy.ndimage import distance_transform_edt as edt
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); m=model('D:/neverhood-train/runs/s7.pth'); ix=index(); R=[]; bg=np.array((110,80,160)); n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0); E=bake.enlarge_mask; src=open(bake.__file__,encoding='utf8').read(); f0=src[src.index('def smooth_outline'):src.index('def enlarge(')]; ns=dict(vars(bake)); exec(f0.replace('corners=1.5','corners=3.0'),ns); sharp=ns['smooth_outline']
def ext(u,b,dep):
    ins=edt(n4(b.astype(np.uint8))>0)>dep; n=edt(~ins,return_indices=True)[1]; s=cv2.GaussianBlur(u[n[0],n[1]].astype(np.float32),(0,0),1.5); w=np.clip((edt(ins))/2,0,1)[...,None]; return u*w+s*(1-w)
for h,f in((0x5420E254,0),(0x40A0C034,10),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40),(0xD122C137,70)):
    p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); k=bake.body(p,True); s=np.pad(b,8); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(bake.clean_outline(i,np.pad(p,8)),s); u=run(m,i)[32:-32,32:-32]
    mix=lambda u,a:(u*a[...,None]+bg*(1-a[...,None])).astype(np.uint8); T=[n4(np.where(((p>0)&(p!=64))[...,None],C[p][...,::-1],bg).astype(np.uint8)),mix(u,bake.smooth_outline(k)),mix(ext(u,b,2),bake.smooth_outline(k)),mix(ext(u,b,4),sharp(k)),n4(np.where(b[...,None],i[8:-8,8:-8],bg).astype(np.uint8))]
    y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-13,p.shape[1]-28)); c=np.s_[y0*4:(y0+28)*4,x0*4:(x0+28)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[c],(280,280),interpolation=0 if j in(0,4) else 2),2,2,2,2,0) for j,t in enumerate(T)]))
for j,s in enumerate(('Original','Installed','Color 0.5 px','Color 1 px, sharper','What the model gets')): cv2.putText(R[0],s,(j*284+6,22),0,.6,(255,255,255),2)
cv2.imwrite('out/hp4.png',np.vstack(R))
