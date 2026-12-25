from lib import *; from scipy.ndimage import distance_transform_edt as edt
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); ix=index(); PAD=8; S=4
def tight(mask,band,n,sg=1.5,step=4):
    solid=np.pad(mask,PAD).repeat(S,0).repeat(S,1); st=solid.astype(np.float32); fixed=np.maximum(edt(solid),edt(~solid))>band*S; l=st.copy()
    for _ in range(n): l=np.clip((cv2.GaussianBlur(l,(0,0),step)-.5)*3+.5,0,1); l[fixed]=st[fixed]
    l=np.clip((cv2.GaussianBlur(l,(0,0),sg)-.5)*3+.5,0,1)[32:-32,32:-32]
    ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); s=np.pad(mask,8).astype(np.uint8); th=s&~cv2.dilate(cv2.morphologyEx(s,cv2.MORPH_OPEN,ker),np.ones((3,3),np.uint8)); th=cv2.dilate(th,np.ones((3,3),np.uint8))[8:-8,8:-8]&mask
    w=bake.enlarge_mask(th,1.); return l*(1-w)+np.maximum(l,bake.enlarge_mask(mask,.7))*w
V={'Now':lambda k:bake.smooth_outline(k),'0.75, 20':lambda k:tight(k,.75,20),'0.75, 6':lambda k:tight(k,.75,6,2,3),'0.55, 12':lambda k:tight(k,.55,12,2,3)}
R=[]; Q=[]; bg=np.array((110,80,160)); t=time.time()
for h,f in((0x5420E254,0),(0x40A0C034,10),(0x5B20C814,0),(0x5B20C814,60),(0xD122C137,70)):
    p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); k=bake.body(p,True); up=cv2.imread(f'D:/neverhood-train/s7work/up/x.png'); y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-13,p.shape[1]-28)); o=cv2.resize(np.where(((p>0)&(p!=64))[...,None],C[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0)
    # colours: take the finished frame, continued outside of its old outline
    a=L(ix[h,f]); al=a[...,3]>250; sol=edt(al&(cv2.resize(b.astype(np.uint8),None,fx=4,fy=4,interpolation=0)>0))>1.5; n=edt(~sol,return_indices=True)[1]; u=a[...,:3][n[0],n[1]].astype(float)
    row=[o]; full=[o]
    for nm,fn in V.items(): m=fn(k)[...,None]; z=(u*m+bg*(1-m)).astype(np.uint8); row.append(z); full.append(z)
    c=np.s_[y0*4:(y0+28)*4,x0*4:(x0+28)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(z[c],(280,280),interpolation=2 if j else 0),2,2,2,2,0) for j,z in enumerate(row)]))
    if h==0x40A0C034: Q=full
print(round(time.time()-t,1),'s'); 
for j,s in enumerate(['Original']+list(V)): cv2.putText(R[0],s,(j*284+6,22),0,.65,(255,255,255),2)
cv2.imwrite('out/hp2.png',np.vstack(R)); cv2.imwrite('out/hp2b.png',np.hstack([Q[i][:680,:400] for i in(0,1,2,3)]))
