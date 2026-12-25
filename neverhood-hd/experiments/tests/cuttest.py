"""Truth test for cut-outs through the whole art tool: reduces unseen clay characters like the game, enlarges and compares. usage: cuttest.py MODEL..."""
import sys,os; N=sys.argv[1:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
import glob,random,scenes; M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in N]; r=random.Random(11)
F=sorted(glob.glob('D:/neverhood-train/data3/characters/*.png'))[:64]; hp=lambda q,s:q-cv2.GaussianBlur(q,(0,0),s); f=lambda z:cv2.cvtColor(z,6).astype(np.float32)
T=[]
for p in F:
    a=cv2.imread(p,-1); c=scenes.darker(a[...,2::-1].copy(),r); m=a[...,3]/255.; k=cv2.resize(m,(96,96),interpolation=3)>.5
    if k.mean()<.25: continue
    s=scenes.degrade(c,r,plain=1.0); s=bake.fill_outside(s,k)[...,::-1]; T.append((c[...,::-1],m,np.ascontiguousarray(s.astype(np.uint8)),k))
R=np.zeros((len(M),6)); W=[]
for i,(c,m,s,k) in enumerate(T):
    row=[cv2.resize(s,None,fx=4,fy=4,interpolation=0)]; b=cv2.erode((m>.98).astype(np.uint8),np.ones((9,9)))>0
    for j,mm in enumerate(M):
        u=run(mm,s); v=np.clip(bake.restore_light(u.astype(np.float32),s.astype(np.float32),k),0,255).astype(np.uint8); e=lambda z:-10*np.log10(max(((z.astype(np.float32)-c)[b]**2).mean(),1e-3)/65025)
        ab=lambda z:cv2.cvtColor(z,cv2.COLOR_BGR2LAB)[...,1:].astype(np.float32); R[j]+=(e(u),e(v),np.abs(ab(u)-ab(c))[b].mean(),100*hp(f(u),2)[b].std()/hp(f(c),2)[b].std(),np.corrcoef(hp(f(u),2)[b],hp(f(c),2)[b])[0,1],e(cv2.resize(s,None,fx=4,fy=4,interpolation=2)))
        row.append(u)
    row.append(c); 
    if i<12: W.append(np.hstack([(z*m[...,None]+np.array((110,80,160))*(1-m[...,None])).astype(np.uint8) for z in row]))
R/=len(T); print(len(T),'characters | closeness dB: model, after the light step | color error | fine detail strength %, how right it is | plain enlarging dB')
for n,x in zip(N,R): print(f'{n:8s} {x[0]:.2f}  {x[1]:.2f} | {x[2]:.2f} | {x[3]:.0f}%  {x[4]:.3f} | {x[5]:.2f}')
W=[cv2.resize(w,None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA) for w in W]; cv2.imwrite('out/cuttest.png',np.vstack([np.hstack(W[i:i+2]) for i in range(0,8,2)]))
