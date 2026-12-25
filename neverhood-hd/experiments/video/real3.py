import sys,os,json,time; S0=sys.argv[1]; os.chdir(S0); sys.path[:0]=[S0,'D:/neverhood-train/multi']; sys.argv=['x']
import torch,numpy as np,cv2; from survey import frames,pair,O; import acc; from mnet import *
R='D:/neverhood-train/runs/'; P='D:/neverhood-hd/repo/neverhood-hd/models/neverhood-x4.pth'
def net(p): m=Multi(P); m.load_state_dict(torch.load(p,map_location='cpu')); return m.cuda().eval()
M,T=net(R+'m1_multi.pth'),net(R+'m1_single.pth'); C=load_compact(P).cuda().eval(); D=cv2.DISOpticalFlow_create(2); t=lambda a:torch.from_numpy(np.ascontiguousarray(a)).cuda()
img=lambda o:(o[0].float().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[...,::-1].copy()
import track; from concurrent.futures import ThreadPoolExecutor
def samples(F,k,new):
    J=[j for j in range(k-3,k+4) if j!=k and 0<=j<len(F)]; X=[]
    for j in J:
        if new: x,y,ok=track.track(F[j],F[k])
        else:
            x,y,ok=acc.flow(F[j],F[k]); q=pair(D,F[j],F[k])
            if q: ok=ok&~(cv2.dilate(q[3].astype(np.uint8),np.ones((3,3),np.uint8))>0)
        X.append((np.dstack([x,y]),ok))
    return J,X
@torch.no_grad()
def multi(F,k,new,filt=False):
    J,X=samples(F,k,new); c0=tf2(F,k,X,J) if filt else F[k]; cur=t(c0[...,::-1]).permute(2,0,1)[None].float()/255; col=torch.stack([t(F[j][...,::-1]).permute(2,0,1).float()/255 for j in J])[None]; pos=torch.stack([t(x[0]).float() for x in X])[None]; ok=torch.stack([t(x[1]).float() for x in X])[None]
    with torch.amp.autocast('cuda'): return (img(M(cur,features(cur,col,pos,ok))),float(ok.mean())) if not filt else (img(M(cur,features(cur,col,pos,ok))),one(c0))
@torch.no_grad()
def one(a):
    with torch.amp.autocast('cuda'): return img(C(t(a[...,::-1]).permute(2,0,1)[None].float()/255))
def tf2(F,i,X,J):
    """the temporal filter, with the new tracking"""
    H,W=F[i].shape[:2]; b=lambda a:cv2.GaussianBlur(a,(0,0),1.2).astype(np.float32); n=F[i].astype(np.float32); w=np.ones((H,W,1),np.float32); B=b(F[i])
    for j in J:
        x,y,ok=track.track(F[i],F[j],'both'); q=cv2.remap(F[j],x,y,cv2.INTER_CUBIC,borderMode=1).astype(np.float32); e=np.exp(-((cv2.remap(b(F[j]),x,y,1,borderMode=1)-B)**2).sum(2,keepdims=True)/(2*14**2))*cv2.GaussianBlur(ok.astype(np.float32),(0,0),.8)[...,None]; n+=e*q; w+=e
    return np.clip(n/w,0,255).round().astype(np.uint8)
def tfilter(F,i,R=3):
    H,W=F[i].shape[:2]; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); s=lambda a:cv2.GaussianBlur(cv2.cvtColor(a,6),(0,0),1.2); b=lambda a:cv2.GaussianBlur(a,(0,0),1.2).astype(np.float32); n=F[i].astype(np.float32); w=np.ones((H,W,1),np.float32)
    for j in range(max(0,i-R),min(len(F),i+R+1)):
        if j==i: continue
        f=D.calc(s(F[i]),s(F[j]),None); x,y=xx+f[...,0],yy+f[...,1]; q=cv2.remap(F[j],x,y,cv2.INTER_CUBIC,borderMode=1).astype(np.float32); e=np.exp(-((cv2.remap(b(F[j]),x,y,1,borderMode=1)-b(F[i]))**2).sum(2,keepdims=True)/(2*14**2)); n+=e*q; w+=e
    return (n/w).round().astype(np.uint8)
if __name__=='__main__':
    L={v['id']:v for v in json.load(open(O+'/list.json'))}; V={r['id']:r for r in map(json.loads,open(O+'/survey.jsonl'))}; G=lambda a:cv2.cvtColor(a,6).astype(np.float32); rows=[]; A=[]
    slow=['000A8249','002A10A1','20188181','000C4145']; fast=['04088A09','000B0A05','200A2241','00010505','004A8183','0008C000','400800A1','00180100']
    for h in slow+fast:
        F=frames(L[h]); k=len(F)//2; K=list(range(k-3,k+4)); U=[]
        for i in K: n,cn=multi(F,i,1); b2,f2=multi(F,i,1,True); U.append((one(F[i]),one(tfilter(F,i)),f2,b2,cn,cn))
        Y,X=np.mgrid[0:960,0:1280].astype(np.float32); B=[cv2.resize(F[i],(1280,960),interpolation=2) for i in K]; fl=[]
        for i in range(1,7): x,y,ok=track.track(F[K[i]],F[K[i-1]],'both'); up=lambda a:cv2.resize(a,(1280,960),interpolation=1); fl.append(((up(x)+.5)*4-.5,(up(y)+.5)*4-.5,cv2.resize(ok.astype(np.uint8),(1280,960),interpolation=0)>0))
        e=[np.mean([np.abs(G(U[i][m])-cv2.remap(G(U[i-1][m]),fl[i-1][0],fl[i-1][1],1))[fl[i-1][2]].mean() for i in range(1,7)]) for m in range(4)]; q=[G(U[3][m]) for m in range(4)]; d=[(cv2.GaussianBlur(z,(0,0),1)-cv2.GaussianBlur(z,(0,0),5)).std() for z in q]; A.append((h in fast,U[3][4],U[3][5],*e,*d))
        print(f"{h} {V[h]['motion']:.0f}px usable old {U[3][4]:.0%} new {U[3][5]:.0%} | flicker: current {e[0]:.2f} +filter {e[1]:.2f} +new filter {e[2]:.2f} both {e[3]:.2f} | detail {d[0]:.2f} {d[1]:.2f} {d[2]:.2f} {d[3]:.2f}",flush=True)
        hf=cv2.blur(np.abs(q[3]-q[1]),(300,220)); hf[:120]=0; hf[-120:]=0; hf[:,:160]=0; hf[:,-160:]=0; cy,cx=np.unravel_index(hf.argmax(),hf.shape); c=lambda a:a[cy-105:cy+105,cx-155:cx+155]; rows.append((h,np.hstack([cv2.copyMakeBorder(c(a),2,2,2,2,0) for a in(cv2.resize(F[k],None,fx=4,fy=4,interpolation=0),U[3][0],U[3][1],U[3][2],U[3][3])])))
    A=np.array(A,float)
    for n,s in(('slow',A[A[:,0]==0]),('fast',A[A[:,0]==1])): print(n,'usable',s[:,1:3].mean(0).round(2),'flicker',s[:,3:7].mean(0).round(2),'detail relative to current',(s[:,7:]/s[:,7:8]).mean(0).round(3))
    for n,S in(('out/both1.png',[r for h,r in rows if h in('002A10A1','000A8249','04088A09')]),('out/both2.png',[r for h,r in rows if h in('00010505','000B0A05','0008C000','400800A1')])):
        for j,x in enumerate(('Original','Current','+ temporal filter','+ filter, new tracking','Filter + combined')): cv2.putText(S[0],x,(j*314+6,22),0,.6,(255,255,255),2)
        cv2.imwrite(n,np.vstack(S))
