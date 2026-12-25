import sys; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import os; os.environ['TORCH_HOME']='D:/neverhood-train/models'
import torch,json,random,time,numpy as np,cv2,importlib.util as u; from torchvision.models.optical_flow import raft_small,Raft_Small_Weights as W; from survey import frames,O; import track
N=raft_small(weights=W.DEFAULT).cuda().eval(); T=lambda a:torch.from_numpy(cv2.GaussianBlur(a,(0,0),.8)[...,::-1].copy()).permute(2,0,1)[None].cuda().float()/127.5-1
@torch.no_grad()
def fl(a,b): f=N(T(a),T(b),num_flow_updates=16)[-1][0].permute(1,2,0).cpu().numpy(); xx,yy=track.grid(*a.shape[:2]); return xx+f[...,0],yy+f[...,1]
K=[]
for i in range(60):
    sp=u.spec_from_file_location('mseq','D:/neverhood-train/multi/seq.py'); m=u.module_from_spec(sp); sp.loader.exec_module(m); m.S=224; r=random.Random(i); s=m.Source('test'); F=s.tex+s.film; a=cv2.imread(r.choice(F))[...,::-1]; k=max(1.,1500/min(a.shape[:2])); a=np.ascontiguousarray(cv2.resize(a,None,fx=k,fy=k,interpolation=1)); L,f,p,ok=m.clip(a,None,r)
    for j in(2,1,0,5):
        A,B=L[j][...,::-1].copy(),L[3][...,::-1].copy(); G=p[j]; v=(G[...,0]>4)&(G[...,0]<219)&(G[...,1]>4)&(G[...,1]<219)
        if v.mean()<.2: continue
        t=time.time(); x,y=fl(A,B); rx,ry=fl(B,A); t=time.time()-t; o=track.trust(A,B,x,y,rx,ry); e=np.hypot(x-G[...,0],y-G[...,1]); q=o&v; xx,yy=track.grid(224,224); K.append((np.median(np.hypot(G[...,0]-xx,G[...,1]-yy)[v]),np.median(e[v]),(e[v]<1).mean(),np.median(e[q]) if q.any() else 9,(e[q]>1).mean() if q.any() else 1,q.sum()/v.sum(),t))
K=np.array(K)
for lo,hi in((0,6),(6,20),(20,80)): s=K[(K[:,0]>=lo)&(K[:,0]<hi)]; print(f'{lo:2d}-{hi}px neural   n={len(s)}',np.median(s[:,1]).round(3),*s[:,2:].mean(0).round(3))
G=[json.loads(l) for l in open(O+'/survey.jsonl')]; G=sorted((r for r in G if r['ok'] and r['src']=='t' and r['static']>=.85 and r['motion']>=8),key=lambda r:r['motion']); G=[G[int(i)] for i in np.linspace(0,len(G)-1,45)]; R={1:[],2:[],3:[]}
for v in G:
    F=frames(v); k=len(F)//2
    for d in(1,2,3):
        if k+d<len(F): x,y=fl(F[k+d],F[k]); rx,ry=fl(F[k],F[k+d]); R[d].append(track.trust(F[k+d],F[k],x,y,rx,ry).mean())
print('neural  ',[round(float(np.mean(R[d])),3) for d in R],'| >30% at 2:',sum(q>.3 for q in R[2]))
