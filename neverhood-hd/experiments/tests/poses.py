import sys; A=sys.argv[1:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); M=[(n,model(f'D:/neverhood-train/runs/{n}.pth')) for n in A]; R=[]
for h,f in((0x40A0C034,10),(0x40A0C034,20),(0x5420E254,0),(0x5B20C814,40),(0x5B20C814,0),(0x5900C41E,0),(0xD122C137,70),(0x5B20C814,60)):
    p=blb.animation(g.load(h)[1],h)[f]; b=bake.body(p); s=np.pad(b,8); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(bake.clean_outline(i,np.pad(p,8)),s); al=bake.smooth_outline(b)[...,None]
    y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-14,p.shape[1]-30)); k=np.s_[y0*4:(y0+34)*4,x0*4:(x0+30)*4]; a=cv2.resize(np.where((p>0)[...,None],C[p][...,::-1],(110,80,160)).astype(np.uint8),None,fx=4,fy=4,interpolation=0); T=[a]
    for n,m in M: u=run(m,i)[32:-32,32:-32]; T.append((u*al+np.array((110,80,160))*(1-al)).astype(np.uint8))
    R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(t[k],(270,306),interpolation=2 if j else 0),2,2,2,2,0) for j,t in enumerate(T)]))
w=max(r.shape[1] for r in R); cv2.imwrite('out/poses.png',np.vstack([np.hstack(R[i:i+2]) for i in range(0,8,2)]))
