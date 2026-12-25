import sys,time,random,os,argparse,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'D:/neverhood-train/multi'); from mnet2 import *; import importlib.util as u
def mod(): sp=u.spec_from_file_location('mseq3','D:/neverhood-train/multi/seq3.py'); m=u.module_from_spec(sp); sp.loader.exec_module(m); return m
from train import Perceptual
from torch.utils.data import IterableDataset,DataLoader,get_worker_info
T=lambda a:torch.from_numpy(np.ascontiguousarray(a))
def pack(q): L,f,p,ok,i,io=q; return T(L.transpose(0,3,1,2)),T(f.transpose(2,0,1)),T(p),T(ok),T(i),T(io)
class DS(IterableDataset):
    def __iter__(s):
        m=mod(); m.cv2.setNumThreads(1); r=random.Random(time.time_ns()+get_worker_info().id*7919); S=m.Source()
        while 1: yield pack(S.get(r))
def split(b,train=True):
    L,f,p,ok,inv,io=[x.cuda(non_blocking=True) for x in b]; L=L.float()/255; f=f.float()/255; B,N=L.shape[:2]; I=[i for i in range(N) if i!=N//2]; raw=L[:,N//2]; col,p,ok,inv,io=[x[:,I] for x in(L,p,ok,inv,io)]; K=len(I)
    if train:       # estimated motion is never exact, masks miss things, and sometimes frames are missing: fast walks, cuts, the ends of a video
        rnd=lambda:torch.rand(B,1,1,1,device=p.device); s=rnd()[...,None]**2*.5; n=F.interpolate(torch.randn(B*K,2,6,6,device=p.device),size=p.shape[2:4],mode='bicubic').permute(0,2,3,1).view_as(p)*s; p=p+n; inv=inv-n; leak=(rnd()<.3).float(); ok=torch.maximum(ok,leak); io=torch.maximum(io,leak); d=torch.tensor([abs(i-N//2) for i in I],device=p.device).view(1,K,1,1); far=torch.randint(0,N//2+1,(B,1,1,1),device=p.device); far=torch.where(rnd()<.5,torch.full_like(far,N//2),far); keep=((d<=far)&(torch.rand(B,K,1,1,device=p.device)>.4*rnd())).float(); ok=ok*keep; io=io*keep
    return raw,f,col,p,ok,inv,io
if __name__=='__main__':
    A=argparse.ArgumentParser(); A.add_argument('--minutes',type=float); A.add_argument('--start'); A.add_argument('--first'); A.add_argument('--out'); A.add_argument('--bs',type=int,default=12); a=A.parse_args(); torch.backends.cudnn.benchmark=True
    def new(old=False):
        # The new small model, with the branch for the other frames from the last training
        m=Multi(a.start); w=torch.load(a.first,map_location='cpu',weights_only=True); m.load_state_dict(w if old else {k:v for k,v in w.items() if k.startswith('extra.')},strict=old); return m.cuda()
    M,E,Old=new(),new(),new(True); One=load_compact(a.start).cuda(); V=Perceptual().cuda(); O=torch.optim.AdamW(M.parameters(),2e-4,betas=(.9,.99),weight_decay=0); sc=torch.amp.GradScaler()
    m=mod(); S=m.Source('test'); r=random.Random(9); t=[pack(S.get(r)) for _ in range(96)]; t=[torch.stack(x) for x in zip(*t)]; mv=(t[2][:,6]-t[2][:,5]).norm(dim=-1).mean((1,2)); c=slice(2,8)
    @torch.no_grad()
    def score():
        P=[[] for _ in range(4)]; Q=[[] for _ in range(4)]
        for i in range(0,96,12):
            raw,f,col,p,ok,inv,io=split([x[i:i+12] for x in t],False); cur,ft=inputs(raw,col,p,ok,inv,io); c6=tfilter(raw,col[:,c],inv[:,c],io[:,c])
            with torch.amp.autocast('cuda'): R=[E(cur,ft),Old(cur,ft),One(c6),One(raw)]
            for k,o in enumerate(R): o=o.float().clamp(0,1); Q[k].append(V(o,f).item()); P[k]+=(-10*torch.log10(((o-f)**2).mean((1,2,3)))).tolist()
        d=np.array(P[0])-np.array(P[1]); return ' | '.join(f'{n} {np.mean(x):.2f} {np.mean(y):.3f}' for n,x,y in zip(('NEW','last video model','small+filter','small'),P,Q))+f' | beats last in {(d>0).mean():.0%}, slow {d[(mv<3).numpy()].mean():+.2f} fast {d[(mv>=6).numpy()].mean():+.2f}'
    print('start',score(),flush=True); t0=last=None
    for st,b in enumerate(DataLoader(DS(),a.bs,num_workers=7,pin_memory=True,prefetch_factor=3)):
        if t0 is None: t0=last=time.time()
        q=(time.time()-t0)/60/a.minutes
        if q>=1: break
        raw,f,*x=split(b); cur,ft=inputs(raw,*x)
        for g in O.param_groups: g['lr']=2e-4*min(1,(st+1)/200)*(1 if q<.6 else .5 if q<.8 else .2)
        with torch.amp.autocast('cuda'): o=M(cur,ft); l=F.l1_loss(o,f)+.3*V(o,f)
        O.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(O); sc.update()
        with torch.no_grad():
            for x,y in zip(E.parameters(),M.parameters()): x.lerp_(y,.001 if st>1000 else .01)
        if time.time()-last>180: last=time.time(); print(f'{(last-t0)/60:.0f} min, step {st}: {score()}',flush=True); torch.save(E.state_dict(),a.out)
    torch.save(E.state_dict(),a.out); print('end',st,score(),f'{torch.cuda.max_memory_allocated()/2**30:.1f}GB',flush=True); os._exit(0)
