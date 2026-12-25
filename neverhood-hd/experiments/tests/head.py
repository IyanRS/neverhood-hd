import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); m=model('D:/neverhood-train/runs/s7.pth'); R=[]
for h,f in((0x40A0C034,10),(0x5420E254,0),(0x5B20C814,0),(0x5B20C814,60),(0x5B20C814,40)):
    p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); s=np.pad(b,8); i0=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(bake.clean_outline(i0,np.pad(p,8)),s); u=run(m,i)[32:-32,32:-32]
    y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-14,p.shape[1]-30)); k=np.s_[y0*4:(y0+30)*4,x0*4:(x0+30)*4]; bg=np.array((110,80,160)); n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0); hard=n4(b.astype(np.uint8))[...,None].astype(float); soft=bake.smooth_outline(b)[...,None]; mix=lambda a:(u*a+bg*(1-a)).astype(np.uint8); raw=b&(p>0); rawm=n4(((p>0)&(p!=64)).astype(np.uint8))
    T=[n4(np.where((p>0)[...,None],C[p][...,::-1],bg).astype(np.uint8)),mix(hard),mix(soft),n4(i[8:-8,8:-8]),u]
    # the outline over the original's
    o=np.dstack([(hard[...,0]*255),(soft[...,0]*255),rawm*255]).astype(np.uint8); T.append(o); R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[k],(264,264),interpolation=0),2,2,2,2,0) for t in T]))
    print(f'{h:08X}/{f} body mask removed {int((((p>0)&(p!=64))&~b).sum())} px; smoothing changes area {soft.sum()/hard.sum()-1:+.2%}')
for j,s in enumerate(('Original','New, stepped edge','New, in the game','Input','Without cut-out','Outlines')): cv2.putText(R[0],s,(j*268+6,20),0,.6,(255,255,255),2)
cv2.imwrite('out/head.png',np.vstack(R))
