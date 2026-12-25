import torch,torch.nn.functional as F,random,glob,os,sys,time,cv2,numpy as np,argparse
from torch.utils.data import IterableDataset,DataLoader
import synth; from net import *
A=argparse.ArgumentParser(); A.add_argument('--init'); A.add_argument('--out'); A.add_argument('--minutes',type=float); A.add_argument('--gan',type=float,default=0); A.add_argument('--percep',type=float,default=1.); A.add_argument('--lr',type=float,default=2e-4); A.add_argument('--bs',type=int,default=16)
PS=256
class DS(IterableDataset):
    def __iter__(s):
        cv2.setNumThreads(1); w=torch.utils.data.get_worker_info(); r=random.Random(time.time_ns()+w.id*7919); S=sorted(glob.glob('data/synth2/*.png'))[64:]; T=glob.glob('data/ph/*_diff.*')+glob.glob('data/acg/*_Color.jpg'); W=glob.glob('data/wm/*.jpg'); C={}
        def big(f):
            if f not in C:
                a=cv2.imread(f); 
                if a is None: return None
                k=max(.3,PS*1.3/min(a.shape[:2])); a=cv2.resize(a,None,fx=max(k,.55),fy=max(k,.55),interpolation=cv2.INTER_AREA)[...,::-1].copy()
                if len(C)>14: C.pop(next(iter(C)))
                C[f]=a
            return C[f]
        L=[]
        while 1:
            p=r.random()
            if p<.82 or not T: a=cv2.imread(r.choice(S))[...,::-1]
            else:
                if len(L)<1 or r.random()<.12: L=[r.choice(T if (p<.94 or not W) else W) for _ in range(5)]
                a=big(r.choice(L))
                if a is None: L=[]; continue
            y,x=r.randint(0,a.shape[0]-PS),r.randint(0,a.shape[1]-PS); h=a[y:y+PS,x:x+PS]
            if r.random()<.5: h=h[:,::-1]
            if r.random()<.3: h=h[::-1]
            h=np.rot90(h,r.choice([0,0,1,3])).copy()
            if p>=.82 and r.random()<.6: g=h.astype(np.float32).mean(2,keepdims=True); c=np.array(r.choice(synth.CLAY),np.float32); h=np.clip(g/max(g.mean(),20)*c*r.uniform(.7,1.2),0,255).astype(np.uint8)
            if p>=.82: h=cv2.GaussianBlur(cv2.bilateralFilter(h,7,28,3),(0,0),.6)   # keep shapes, drop the grit
            l=synth.degrade(h,r); t=lambda v:torch.from_numpy(v.transpose(2,0,1).copy()).float()/255; yield t(l),t(h)
class VGG(torch.nn.Module):
    def __init__(s):
        super().__init__(); from torchvision.models import vgg19,VGG19_Weights as V; s.f=vgg19(weights=V.DEFAULT).features[:27].eval().requires_grad_(False); s.register_buffer('m',torch.tensor([.485,.456,.406])[None,:,None,None]); s.register_buffer('d',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(s,x):
        x=(x-s.m)/s.d; o=[]
        for i,l in enumerate(s.f):
            if i in(2,7,16,25): x=l(x); o.append(x)
            else: x=l(x) if not isinstance(l,torch.nn.ReLU) else F.relu(x)
        return o
def main():
    a=A.parse_args(); torch.backends.cudnn.benchmark=True; d='cuda'; G=Compact().to(d); k=torch.load(a.init,map_location='cpu'); G.load_state_dict(k.get('params_ema',k.get('params',k))); E=Compact().to(d); E.load_state_dict(G.state_dict())
    V=VGG().to(d); O=torch.optim.AdamW(G.parameters(),a.lr,betas=(.9,.99),weight_decay=0); Dn=Disc().to(d) if a.gan else None; Od=torch.optim.AdamW(Dn.parameters(),1e-4,betas=(.9,.99)) if a.gan else None; sc=torch.amp.GradScaler()
    v=[]; r=random.Random(1)
    for f in sorted(glob.glob('data/synth2/*.png'))[:64]: h=cv2.imread(f)[:256,:256,::-1].copy(); v.append((synth.degrade(h,r),h))
    vl,vh=[torch.stack([torch.from_numpy(q[i].transpose(2,0,1).copy()).float()/255 for q in v]).to(d) for i in(0,1)]
    def val():
        with torch.no_grad(),torch.amp.autocast('cuda'): o=torch.cat([E(x) for x in vl.split(16)]).float().clamp(0,1); p=np.mean([sum(F.l1_loss(q,z).item() for q,z in zip(V(x),V(y))) for x,y in zip(o.split(16),vh.split(16))])
        return 'PSNR %.2f percep %.3f'%((-10*torch.log10(((o-vh)**2).mean((1,2,3)))).mean().item(),p)
    print('start',val(),flush=True); t0=time.time(); n=0; tl=t0; m=np.zeros(4); W=[.1,.1,.5,1.]
    for l,h in DataLoader(DS(),batch_size=a.bs,num_workers=9,pin_memory=True,persistent_workers=True,prefetch_factor=4):
        l,h=l.to(d,non_blocking=True),h.to(d,non_blocking=True); q=(time.time()-t0)/60/a.minutes
        if q>=1: break
        for g in O.param_groups: g['lr']=a.lr*min(1,(n+1)/200)*(1 if q<.6 else .5 if q<.8 else .2)
        with torch.amp.autocast('cuda'):
            o=G(l); L1=F.l1_loss(o,h); P=sum(w*F.l1_loss(x,y) for w,x,y in zip(W,V(o),V(h))); T=L1+a.percep*P*.5; ga=torch.zeros((),device=d)
            if a.gan: Dn.requires_grad_(False); ga=F.softplus(-Dn(o)).mean(); T=T+a.gan*ga
        O.zero_grad(set_to_none=True); sc.scale(T).backward(); sc.step(O)
        if a.gan:
            Dn.requires_grad_(True)
            with torch.amp.autocast('cuda'): ld=F.softplus(-Dn(h)).mean()+F.softplus(Dn(o.detach())).mean()
            Od.zero_grad(set_to_none=True); sc.scale(ld).backward(); sc.step(Od); m[3]+=ld.item()
        sc.update(); n+=1; m[:3]+=[L1.item(),P.item(),ga.item()]
        with torch.no_grad():
            for x,y in zip(E.parameters(),G.parameters()): x.lerp_(y,min(.001,1) if n>500 else .02)
        if time.time()-tl>60: print(f'{(time.time()-t0)/60:.1f} min it {n}',np.round(m/n if 0 else m/max(1,n-getattr(main,"k",0)),4),val(),f'{torch.cuda.max_memory_allocated()/2**30:.1f}GB',flush=True); main.k=n; m[:]=0; tl=time.time(); torch.save({'params':E.state_dict()},a.out)
    torch.save({'params':E.state_dict()},a.out); print('end it',n,val(),flush=True); os._exit(0)
if __name__=='__main__': main()
