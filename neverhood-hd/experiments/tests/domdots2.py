src=open('domdots.py').read().split("V={'game'")[0]; exec(src)
Gf=lambda z:cv2.cvtColor(z,6).astype(np.float32); hp=lambda z,q:Gf(z)-cv2.GaussianBlur(Gf(z),(0,0),q); r=np.random.RandomState(0)
Ks={'window top':np.s_[178:196,335:390],'window side':np.s_[190:250,312:326],'wall':np.s_[90:135,425:500],'dark':np.s_[70:130,70:170]}
def st(b,K):
    q=hp(b,1.5)[K]; q=q-q.mean(); return q.std(),[(q[:q.shape[0]-dy or None,:q.shape[1]-dx or None]*q[dy:,dx:]).mean()/(q.var()+1e-6) for dy,dx in((0,1),(1,0),(1,1),(0,2),(2,0),(2,2))]
def noisy(sd,amt,mono=True): n=r.randn(H,W,1 if mono else 3)*sd; return dd(np.clip(s.astype(np.float32)+n,0,255),amt)
B4=np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]])/16-.47
V={'game':a,'FS':dd(s,1.),'FS noise 3':noisy(3,1.),'FS noise 6':noisy(6,1.),'FS noise 9':noisy(9,1.),'FS colour noise 6':noisy(6,1.,False),'FS colour noise 10':noisy(10,1.,False),'noise 6 only':noisy(6,0.),'noise 9 only':noisy(9,0.),'colour noise 10 only':noisy(10,0.,False)}
half=pal[::1]; 
for n in(24,48,96):
    keep=pal[np.sort(cv2.kmeans(pal.astype(np.float32),n,None,(3,20,.5),3,cv2.KMEANS_PP_CENTERS)[2].astype(int)@[1,0,0]) *0+0] if 0 else None
def ddp(p2,sm,amt=1.):
    p2=np.ascontiguousarray(p2,np.uint8); f=np.ascontiguousarray(sm,np.float32); o=np.zeros((H,W),np.uint8); scenes.dither_library().dither(f.ctypes.data_as(P),W,H,p2.ctypes.data_as(P),len(p2),ctypes.c_float(amt),o.ctypes.data_as(P)); return p2[o]
V['FS half palette']=ddp(pal[::2],s); V['FS third palette']=ddp(pal[::3],s); V['FS half + noise 6']=ddp(pal[::2],np.clip(s+r.randn(H,W,1)*6.,0,255))
m5=model('D:/neverhood-train/runs/s5.pth')
for n,v in V.items():
    b=np.ascontiguousarray(v[...,::-1]); o=run(m5,b); print(f'{n:22s}',end='')
    for k,K in Ks.items(): sd,ac=st(b,K); K4=np.s_[K[0].start*4:K[0].stop*4,K[1].start*4:K[1].stop*4]; print(f'| {k} {sd:.1f} {ac[0]:+.2f}{ac[1]:+.2f}{ac[2]:+.2f} out {hp(o,2.)[K4].std():.2f} ',end='')
    print()
# are the game's pixels the nearest colours to the neighbourhood, and which colours are used in the window?
K=Ks['window top']; w=m[K]; u,c=np.unique(w,return_counts=True); print('window colours',[(int(i),C[i].tolist(),int(k)) for i,k in sorted(zip(u,c),key=lambda z:-z[1])[:14]]); w=np.searchsorted(used,V['FS'][K][...,0]*0) ; v=V['FS'][K].reshape(-1,3); q,k=np.unique(v,axis=0,return_counts=True); print('mine',[(x.tolist(),int(y)) for x,y in sorted(zip(q,k),key=lambda z:-z[1])[:14]])
print(np.array(m[178:188,340:364]))
