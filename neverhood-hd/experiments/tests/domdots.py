import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0]); import ctypes
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
g=game(); m,C=blb.bitmap(g.load(bake.ROOM)[1]); C=np.ascontiguousarray(C).astype(np.uint8); a=np.ascontiguousarray(C[m]); H,W=m.shape; P=ctypes.c_void_p; used=np.unique(m); pal=np.ascontiguousarray(C[used]); print('palette',len(used),a.shape)
s=cv2.bilateralFilter(cv2.GaussianBlur(a,(0,0),1.),9,30,3); s=cv2.bilateralFilter(s,9,20,4)
def dd(sm,amt): f=np.ascontiguousarray(sm,np.float32); o=np.zeros((H,W),np.uint8); scenes.dither_library().dither(f.ctypes.data_as(P),W,H,pal.ctypes.data_as(P),len(pal),ctypes.c_float(amt),o.ctypes.data_as(P)); return pal[o]
V={'game':a,'smoothed':s,'my dots 1.0':dd(s,1.),'my dots 0.8':dd(s,.8)}; Gf=lambda z:cv2.cvtColor(z,6).astype(np.float32); hp=lambda z,q:Gf(z)-cv2.GaussianBlur(Gf(z),(0,0),q)
K=np.s_[178:196,335:390]; R=[]; M=[(n,model(f'D:/neverhood-train/runs/{n}.pth')) for n in('s5','s6')]
for n,v in V.items():
    b=np.ascontiguousarray(v[...,::-1]); q=hp(b,1.5)[K]; q=q-q.mean(); ac=[round(float((q[:q.shape[0]-dy or None,:q.shape[1]-dx or None]*q[dy:,dx:]).mean()/(q.var()+1e-6)),2) for dy,dx in((0,1),(1,0),(1,1),(0,2),(2,0),(2,2))]; O=[run(x,b) for _,x in M]; k=np.s_[172*4:252*4,300*4:400*4]
    print(f'{n:12s} dots in {q.std():.2f} neighbours {ac} | grain out',[round(float(hp(o,2.)[K[0].start*4:K[0].stop*4,K[1].start*4:K[1].stop*4].std()),2) for o in O]); R.append(np.hstack([cv2.resize(b,None,fx=4,fy=4,interpolation=0)[k],*[o[k] for o in O]]))
cv2.imwrite('out/domdots.png',np.vstack(R))
