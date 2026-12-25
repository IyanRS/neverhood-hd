import sys,time,random,os,glob,argparse,numpy as np,cv2,torch,torch.nn.functional as F
sys.path.insert(0,'D:/neverhood-train/tex'); from tnet import *; from train import Perceptual,Discriminator,to_tensor,SIZE; from scenes import degrade,smudges
from torch.utils.data import IterableDataset,DataLoader,get_worker_info
D='D:/neverhood-train/data5/'
def one(p,r,test=False):
    a=cv2.imread(p,-1); s=a[...,3] if a.shape[2]==4 else np.full(a.shape[:2],128,np.uint8); a=np.dstack([a[...,2::-1],s]); y,x=(0,0) if test else (r.randint(0,a.shape[0]-SIZE),r.randint(0,a.shape[1]-SIZE)); a=a[y:y+SIZE,x:x+SIZE]
    if not test:
        if r.random()<.5: a=a[:,::-1]
        a=np.rot90(a,r.choice([0,0,1,3]))
    a=a.copy(); im=a[...,:3].copy()
    if r.random()<.4: im=smudges(im,r)
    return to_tensor(degrade(im,r,.3)),to_tensor(im),torch.from_numpy((a[...,3].astype(np.float32)-128)/40)[None]
class DS(IterableDataset):
    def __init__(s): s.a=[sorted(glob.glob(q))[48:] for q in(D+'sculpted/*.png',D+'rooms/*.png','D:/neverhood-train/data3/scenes/*.png')]
    def __iter__(s):
        cv2.setNumThreads(1); r=random.Random(time.time_ns()+get_worker_info().id*7919); w=[.45,.45 if len(s.a[1])>500 else 0,.1]
        while 1: yield one(r.choice(r.choices(s.a,w)[0]),r)
if __name__=='__main__':
    A=argparse.ArgumentParser(); A.add_argument('--minutes',type=float); A.add_argument('--start',default='D:/neverhood-train/runs/d6.pth'); A.add_argument('--first'); A.add_argument('--out'); A.add_argument('--judge',type=float,default=.05); a=A.parse_args(); torch.backends.cudnn.benchmark=True
    def new():
        m=Lit(a.start)
        if a.first: m.load_state_dict(torch.load(a.first,map_location='cpu',weights_only=True))
        return m.cuda()
    M,E=new(),new(); V=Perceptual().cuda(); O=torch.optim.AdamW([p for p in M.parameters() if p.requires_grad],5e-4,betas=(.9,.99),weight_decay=0); sc=torch.amp.GradScaler(); J=Discriminator().cuda(); JO=torch.optim.AdamW(J.parameters(),1e-4,betas=(.9,.99))
    jp=(a.first or a.start)+'.judge'
    if os.path.exists(jp): J.load_state_dict(torch.load(jp,weights_only=True))
    r=random.Random(3); T={k:[torch.stack(q) for q in zip(*[one(p,r,True) for p in sorted(glob.glob(D+k+'/*.png'))[:48]])] for k in('sculpted','rooms') if len(glob.glob(D+k+'/*.png'))>=48}
    hp=lambda x:x-F.avg_pool2d(F.pad(x,(4,4,4,4),mode='replicate'),9,1)
    @torch.no_grad()
    def score():
        o=[]
        for k,(x,f,s) in T.items():
            q=[]
            for i in range(0,48,16):
                X,Y,S=x[i:i+16].cuda(),f[i:i+16].cuda(),s[i:i+16].cuda()
                with torch.amp.autocast('cuda'): R=E(X,S)
                R=R.float().clamp(0,1); g=lambda t:hp(t.mean(1,keepdim=True)); q.append([-10*torch.log10(((R-Y)**2).mean((1,2,3))).mean().item(),V(R,Y).item(),(g(R).std()/g(Y).std()).item()*100,torch.corrcoef(torch.stack([g(R).flatten(),g(Y).flatten()]))[0,1].item()])
            q=np.mean(q,0); o.append(f'{k}: PSNR {q[0]:.2f}, perceptual {q[1]:.3f}, texture {q[2]:.0f}% right {q[3]:.2f}')
        return ' | '.join(o)
    def save():
        for p,s in((a.out,E.state_dict()),(a.out+'.judge',J.state_dict())): torch.save(s,p+'.new'); os.replace(p+'.new',p)
    print('Start',score(),flush=True); t0=last=None
    for st,b in enumerate(DataLoader(DS(),16,num_workers=6,pin_memory=True,prefetch_factor=4)):
        if t0 is None: t0=last=time.time()
        q=(time.time()-t0)/60/a.minutes
        if q>=1: break
        x,f,s=[v.cuda(non_blocking=True) for v in b]
        for g in O.param_groups: g['lr']=6e-4*min(1,(st+1)/200)*(1 if q<.6 else .5 if q<.8 else .2)
        with torch.amp.autocast('cuda'): R=M(x,s); J.requires_grad_(False); l=F.l1_loss(R,f)+.3*V(R,f)+a.judge*F.softplus(-J(R,x)).mean()
        O.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(O); J.requires_grad_(True)
        with torch.amp.autocast('cuda'): j=F.softplus(-J(f,x)).mean()+F.softplus(J(R.detach(),x)).mean()
        JO.zero_grad(set_to_none=True); sc.scale(j).backward(); sc.step(JO); sc.update()
        with torch.no_grad():
            for u,v in zip(E.parameters(),M.parameters()): u.lerp_(v,.001 if st>500 else .02)
        if time.time()-last>60: last=time.time(); print(f'{(last-t0)/60:.0f} min, step {st}: {score()}',flush=True); save()
    save(); print('End',st,score(),flush=True); os._exit(0)
