import sys,random; sys.path.insert(0,'D:/neverhood-train/tex'); import numpy as np,torch,glob; from tnet import *; import ltrain as T
r=random.Random(3); m=load_compact('D:/neverhood-train/runs/d6.pth').cuda().eval(); hp=lambda x:x-F.avg_pool2d(F.pad(x,(4,4,4,4),mode='replicate'),9,1)
for k in('sculpted','rooms'):
    R={}
    for p in sorted(glob.glob(T.D+k+'/*.png'))[:40]:
        x,f,s=[v[None].cuda() for v in T.one(p,r,True)]
        with torch.no_grad(): d=hp((f-m(x).float()).mean(1,keepdim=True)); t=hp(f.mean(1,keepdim=True))
        for n,(a,b) in {'as is':(0,0),'shift 1':(1,0),'shift -1':(-1,0),'down 1':(0,1),'up 1':(0,-1)}.items():
            g=torch.roll(slopes(s),(b,a),(2,3)); B=32; u=F.unfold(g,B,stride=B).view(3,B*B,-1).permute(2,1,0); y=F.unfold(d,B,stride=B).permute(0,2,1).reshape(-1,B*B,1); w=torch.linalg.solve(u.transpose(1,2)@u+1e-3*torch.eye(3,device='cuda'),u.transpose(1,2)@y); e=((y-u@w)**2).sum(); R.setdefault(n,[]).append((1-e/(y**2).sum()).item())
        R.setdefault('missing detail, share of all',[]).append((d.var()/t.var()).item())
    print(k,{n:round(float(np.mean(v)),2) for n,v in R.items()})
