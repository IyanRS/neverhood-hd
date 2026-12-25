import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0]); from scipy.ndimage import distance_transform_edt as edt
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); m=model('D:/neverhood-train/runs/s7.pth'); R=[]; bg=np.array((110,80,160)); n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0); lum=lambda z:z.astype(np.float32)@np.float32([.114,.587,.299])
def relight(u,ref,b,sg,amt):
    """brings the light of the picture back to the original's, at the scale of about sg pixels"""
    B=np.pad(b,8).astype(np.float32); d=cv2.resize(u.astype(np.float32),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); e=np.pad(ref.astype(np.float32)-d,((8,8),(8,8),(0,0)))*B[...,None]; w=cv2.GaussianBlur(B,(0,0),sg); e=cv2.GaussianBlur(e,(0,0),sg)/np.maximum(w,.02)[...,None]
    e=cv2.resize(e,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)[32:-32,32:-32]; return np.clip(u+amt*e,0,255)
S=[[] for _ in range(6)]; N=['model input','installed','sg 1.5','sg 1.0','sg 0.7']
for h,f in((0x5420E254,0),(0x40A0C034,10),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40),(0xD122C137,70)):
    p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); k=bake.body(p,True); s=np.pad(b,8); o=C[p][...,::-1]; i=np.ascontiguousarray(np.pad(o,((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(bake.clean_outline(i,np.pad(p,8)),s); u=run(m,i)[32:-32,32:-32]; ref=i[8:-8,8:-8]; U=[u,relight(u,ref,b,1.5,1),relight(u,ref,b,1.,1),relight(u,ref,b,.7,1)]
    a=bake.smooth_outline(k)[...,None]; mix=lambda u:(u*a+bg*(1-a)).astype(np.uint8); T=[n4(np.where(((p>0)&(p!=64))[...,None],o,bg).astype(np.uint8))]+[mix(x) for x in U]
    y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-13,p.shape[1]-28)); c=np.s_[y0*4:(y0+28)*4,x0*4:(x0+28)*4]; R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[c],(280,280),interpolation=2 if j else 0),2,2,2,2,0) for j,t in enumerate(T)]))
    # the top of the skin: first light pixels of every column of the head, by depth
    L0=lum(o); sk=b&(L0>95); top=[]; 
    for x in range(x0,min(x0+28,p.shape[1])):
        ys=np.flatnonzero(sk[y0:y0+22,x]); 
        if len(ys)>8 and ys[0]<16: top.append((y0+ys[0],x))
    for dep in range(6):
        q=[(y+dep,x) for y,x in top if b[min(y+dep,p.shape[0]-1),x]]; v=lambda z:np.mean([lum(z)[y,x] for y,x in q]); S[dep].append([v(o),v(ref)]+[v(cv2.resize(np.float32(z),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)) for z in U])
print('brightness below the top edge of the head, difference to the original'); 
for dep in range(6): q=np.nanmean(S[dep],0); print(f'{dep} px down: original {q[0]:.0f} |',' | '.join(f'{n} {x-q[0]:+.1f}' for n,x in zip(N,q[1:])))
for j,s in enumerate(['Original','Installed','Light, 1.5 px','Light, 1 px','Light, 0.7 px']): cv2.putText(R[0],s,(j*284+6,22),0,.6,(255,255,255),2)
cv2.imwrite('out/light.png',np.vstack(R))
