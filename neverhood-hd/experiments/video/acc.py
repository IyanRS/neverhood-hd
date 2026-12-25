import sys,os,glob,subprocess,numpy as np,cv2,torch,torch.nn.functional as F,ctypes,time
dev='cuda' if torch.cuda.is_available() else 'cpu'; H,W=240,320; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); D=cv2.DISOpticalFlow_create(2)
sm=lambda a,s=1.:cv2.GaussianBlur(cv2.cvtColor(a,6),(0,0),s)
def flow(a,b):
    f=D.calc(sm(a),sm(b),None); r=D.calc(sm(b),sm(a),None); q=cv2.remap(r,xx+f[...,0],yy+f[...,1],1); ok=(np.abs(f+q).max(2)<.5)
    w=cv2.remap(sm(b,1.5).astype(np.float32),xx+f[...,0],yy+f[...,1],1); ok&=np.abs(w-sm(a,1.5))<9; x,y=xx+f[...,0],yy+f[...,1]; ok&=(x>2)&(x<W-3)&(y>2)&(y<H-3); return x,y,ok
def solve(S,s,lam,it=120):
    """S: list of (image, x, y, ok), positions in the hidden frame. Finds the image on an s-times finer grid which explains all samples."""
    t=lambda v:torch.from_numpy(np.ascontiguousarray(v)).to(dev).float(); V=torch.stack([t(i).permute(2,0,1)/255 for i,_,_,_ in S]); O=torch.stack([t(o)[None] for *_,o in S]); G=torch.stack([torch.stack([(t(x)*2+1)/W-1,(t(y)*2+1)/H-1],-1) for _,x,y,_ in S])
    den=O.sum(0).clamp(min=1e-6); X=torch.full((1,3,H*s,W*s),float((V*O).sum()/O.sum()/3)).to(dev).requires_grad_(); opt=torch.optim.Adam([X],lr=.03)
    for k in range(it):
        for g in opt.param_groups: g['lr']=.03*(1-k/it)+.002
        B=F.avg_pool2d(F.pad(X,(s//2,(s-1)//2,s//2,(s-1)//2),mode='replicate'),s,1) if s>1 else X
        P=F.grid_sample(B.expand(len(V),-1,-1,-1),G+(1/(W*s) if (s%2==0) else 0)*torch.tensor([1.,W/H],device=dev),mode='bilinear',padding_mode='border',align_corners=False)
        L=(((P-V)**2)*O).sum()/O.sum()+lam*s*s*(((X[...,1:]-X[...,:-1])**2).mean()+((X[...,1:,:]-X[...,:-1,:])**2).mean()); opt.zero_grad(); L.backward(); opt.step()
    X=X.detach(); return X,(F.avg_pool2d(X,s) if s>1 else X)[0].permute(1,2,0).cpu().numpy()*255
def test(Fr,ks,R=5,name=''):
    lams=(3e-4,1e-3,3e-3,1e-2); acc={}; cov=[]; hb=lambda a:a-cv2.GaussianBlur(a,(0,0),1.2)
    for k in ks:
        S=[(Fr[j],*flow(Fr[j],Fr[k])) for j in range(k-R,k+R+1) if j!=k]; n=np.zeros((H,W),np.float32)
        for _,x,y,o in S: np.add.at(n,(np.clip(y[o].round().astype(int),0,H-1),np.clip(x[o].round().astype(int),0,W-1)),1)
        M=(cv2.blur(n,(3,3))>4)[12:-12,12:-12]; cov.append(M.mean()); T=Fr[k].astype(np.float32); g=lambda a:a.astype(np.float32)@np.array([.114,.587,.299],np.float32); c=lambda a:a[12:-12,12:-12][M]
        for s in(1,2,4):
            for l in lams: P=solve(S,s,l)[1]; acc.setdefault((s,l),[]).append((((c(g(P))-c(g(T)))**2).mean(),np.corrcoef(c(hb(g(P))),c(hb(g(T))))[0,1]))
        nn=Fr[k-1]; x,y,_=flow(Fr[k],Fr[k-1]); P=cv2.remap(nn,x,y,cv2.INTER_CUBIC); acc.setdefault(('one',0),[]).append((((c(g(P))-c(g(T)))**2).mean(),np.corrcoef(c(hb(g(P))),c(hb(g(T))))[0,1]))
    r={s:min(((np.mean([v[0] for v in acc[s,l]]),np.mean([v[1] for v in acc[s,l]]),l) for l in(lams if s!='one' else (0,)))) for s in('one',1,2,4)}
    print(f'{name:34s} usable {np.mean(cov):.0%} | error one frame {r["one"][0]:.1f}, 10 frames: 1x {r[1][0]:.2f}  2x {r[2][0]:.2f} ({r[2][0]/r[1][0]-1:+.1%})  4x {r[4][0]:.2f} ({r[4][0]/r[1][0]-1:+.1%}) | detail match 1x {r[1][1]:.3f} 2x {r[2][1]:.3f} 4x {r[4][1]:.3f}',flush=True); return r
def synth(kind,blur,dither,seed=0):
    fs=sorted(glob.glob('D:/neverhood-train/data/ph/*_diff.*')); a=cv2.imread([f for f in fs if kind in f][0]); a=cv2.resize(a,(2048,2048)); C=[]
    for i in range(11):
        z=.9*(1.012**i); M=np.float32([[z,0,640-1024*z-3.3*i],[0,z,480-1024*z+1.7*i]]); h=cv2.warpAffine(a,M,(1280,960),flags=cv2.INTER_AREA if z<1 else 2,borderMode=2).astype(np.float32)
        if blur: h=cv2.GaussianBlur(h,(0,0),blur*4)
        C.append(cv2.resize(h,(W,H),interpolation=cv2.INTER_AREA))
    if not dither: return [np.clip(c,0,255).round().astype(np.uint8) for c in C]
    L=ctypes.CDLL('D:/neverhood-train/dith.dll'); P=ctypes.c_void_p; px=np.vstack([c.reshape(-1,3)[::37] for c in C]).astype(np.float32); _,_,p=cv2.kmeans(px,dither,None,(3,12,1.),1,0); p=np.ascontiguousarray(p.round().astype(np.uint8)); o=[]
    for c in C: q=np.zeros((H,W),np.uint8); c=np.ascontiguousarray(c,np.float32); L.ed(c.ctypes.data_as(P),W,H,p.ctypes.data_as(P),len(p),ctypes.c_float(1),0,q.ctypes.data_as(P)); o.append(p[q])
    return o
def video(h,t0,n):
    os.makedirs(f'acc/{h}',exist_ok=True)
    if not os.path.exists(f'out/vid/{h}.smk'):
        sys.argv=['x','.']; from lib import game; g=game(); f,e=g.entries[int(h,16)]; f.seek(e[4]); open(f'out/vid/{h}.smk','wb').write(f.read(e[5]))
    subprocess.run(['ffmpeg','-v','error','-y','-ss',str(t0),'-i',f'out/vid/{h}.smk','-frames:v',str(n),f'acc/{h}/%03d.png'],check=True); return [cv2.imread(x) for x in sorted(glob.glob(f'acc/{h}/*.png'))[:n]]
if __name__=='__main__':
    t=time.time()
    for n,b,d in(('sharp source, no dithering',0,0),('sharp source, dithered',0,200),('slightly blurred, dithered',.45,200),('strongly blurred, dithered',.9,200)): test(synth('clay_plaster',b,d),[5],name='CONTROL '+n)
    print(round(time.time()-t),'s')
