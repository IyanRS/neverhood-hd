"""Two identical models on the same clips: one gets the neighbouring frames, the twin doesn't."""
import sys,time,random,os,argparse,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'D:/neverhood-train/multi'); from mnet import *; import importlib.util as u
def mod(): sp=u.spec_from_file_location('mseq','D:/neverhood-train/multi/seq.py'); m=u.module_from_spec(sp); sp.loader.exec_module(m); return m
from train import Perceptual
from torch.utils.data import IterableDataset,DataLoader,get_worker_info
T=lambda a:torch.from_numpy(np.ascontiguousarray(a))
def pack(q): L,f,p,ok=q; return T(L.transpose(0,3,1,2)),T(f.transpose(2,0,1)),T(p),T(ok)
class DS(IterableDataset):
    def __iter__(s):
        m=mod(); m.cv2.setNumThreads(1); r=random.Random(time.time_ns()+get_worker_info().id*7919); S=m.Source()
        while 1: yield pack(S.get(r))
def prep(b,train=True):
    L,f,p,ok=[x.cuda(non_blocking=True) for x in b]; L=L.float()/255; f=f.float()/255; B,N=L.shape[:2]; I=[i for i in range(N) if i!=N//2]; cur=L[:,N//2]; col,p,ok=L[:,I],p[:,I].clone(),ok[:,I]
    if train:                 # estimated motion is never exact, masks miss things, and sometimes there are fewer frames
        s=torch.rand(B,1,1,1,1,device=p.device)**2*.5; n=F.interpolate(torch.randn(B*(N-1),2,6,6,device=p.device),size=p.shape[2:4],mode='bicubic').permute(0,2,3,1).view_as(p); p=p+n*s; leak=(torch.rand(B,1,1,1,device=p.device)<.3).float(); ok=torch.maximum(ok,leak); ok=ok*(torch.rand(B,N-1,1,1,device=p.device)>.15*torch.rand(B,1,1,1,device=p.device)*4)
    return cur,f,features(cur,col,p,ok),ok
if __name__=='__main__':
    A=argparse.ArgumentParser(); A.add_argument('--minutes',type=float); A.add_argument('--start'); A.add_argument('--out'); A.add_argument('--bs',type=int,default=10); a=A.parse_args(); torch.backends.cudnn.benchmark=True
    M=[Multi(a.start).cuda() for _ in(0,1)]; E=[Multi(a.start).cuda() for _ in(0,1)]; V=Perceptual().cuda(); O=[torch.optim.AdamW(m.parameters(),2e-4,betas=(.9,.99),weight_decay=0) for m in M]; sc=[torch.amp.GradScaler() for _ in M]
    m=mod(); S=m.Source('test'); r=random.Random(9); t=[pack(S.get(r)) for _ in range(96)]; t=[torch.stack(x) for x in zip(*t)]; mv=(t[2][:,4]-t[2][:,3]).norm(dim=-1).mean((1,2)); print('test clips',len(mv),'median motion %.1f'%mv.median(),flush=True)
    @torch.no_grad()
    def score():
        P=[[],[]]; Q=[[],[]]
        for i in range(0,96,12):
            cur,f,ft,ok=prep([x[i:i+12] for x in t],False)
            for k in(0,1):
                with torch.amp.autocast('cuda'): o=E[k](cur,ft if k==0 else None).float().clamp(0,1); Q[k].append(V(o,f).item())
                P[k]+=(-10*torch.log10(((o-f)**2).mean((1,2,3)))).tolist()
        d=np.array(P[0])-np.array(P[1]); return f'combined PSNR {np.mean(P[0]):.2f} perceptual {np.mean(Q[0]):.3f} | single {np.mean(P[1]):.2f} {np.mean(Q[1]):.3f} | better in {(d>0).mean():.0%}, gain {np.median(d):+.2f} dB, slow {d[(mv<3).numpy()].mean():+.2f} fast {d[(mv>=6).numpy()].mean():+.2f}'
    print('start',score(),flush=True); t0=last=None
    for st,b in enumerate(DataLoader(DS(),a.bs,num_workers=9,pin_memory=True,prefetch_factor=3)):
        if t0 is None: t0=last=time.time()
        q=(time.time()-t0)/60/a.minutes
        if q>=1: break
        cur,f,ft,_=prep(b)
        for k in(0,1):
            for g in O[k].param_groups: g['lr']=2e-4*min(1,(st+1)/200)*(1 if q<.6 else .5 if q<.8 else .2)
            with torch.amp.autocast('cuda'): o=M[k](cur,ft if k==0 else None); l=F.l1_loss(o,f)+.3*V(o,f)
            O[k].zero_grad(set_to_none=True); sc[k].scale(l).backward(); sc[k].step(O[k]); sc[k].update()
            with torch.no_grad():
                for x,y in zip(E[k].parameters(),M[k].parameters()): x.lerp_(y,.002 if st>400 else .02)
        if time.time()-last>120: last=time.time(); print(f'{(last-t0)/60:.0f} min, step {st}: {score()}',flush=True); [torch.save(E[k].state_dict(),a.out+('_multi.pth','_single.pth')[k]) for k in(0,1)]
    [torch.save(E[k].state_dict(),a.out+('_multi.pth','_single.pth')[k]) for k in(0,1)]; print('end',st,score(),flush=True); os._exit(0)
