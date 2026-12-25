"""Current model, small + filter, first trial + filter, and the longer trained combined-frames model (m2) on whole clips."""
import sys,os,json; sys.path.insert(0,'D:/neverhood-train/multi'); S0=sys.argv[1]
import clip,track,numpy as np,cv2,torch,time; from mnet2 import *
Rr='D:/neverhood-train/runs/'; P='D:/neverhood-hd/repo/neverhood-hd/models/neverhood-x4.pth'
def net(p): m=Multi(P); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); return m.cuda().eval()
One,M1,M2=load_compact(P).cuda().eval(),net(Rr+'m1_multi.pth'),net(Rr+'m2.pth'); G=lambda a:cv2.cvtColor(a,6).astype(np.float32); T=lambda a:torch.from_numpy(np.ascontiguousarray(a)).cuda()
img=lambda o:(o[0].float().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[...,::-1].copy()
N=['current','small+filter','first trial','m2']
@torch.no_grad()
def run(F,Z,k):
    raw=T(F[k][...,::-1]).permute(2,0,1)[None].float()/255; H,W=F[k].shape[:2]; J=[j for j in range(k-5,k+6) if j!=k]; col=[];pos=[];ok=[];inv=[];iok=[]; z0=np.zeros((H,W),np.float32); zp=np.zeros((H,W,2),np.float32)
    for j in J:
        have=0<=j<len(F) and f'f{j}' in Z[k]; c=F[j] if have else F[k]; a=Z[k][f'f{j}'].transpose(1,2,0)/64. if have else zp; m=Z[k][f'm{j}'] if have else z0; b=Z[j][f'f{k}'].transpose(1,2,0)/64. if have else zp; n=Z[j][f'm{k}'] if have else z0
        col.append(T(c[...,::-1]).permute(2,0,1).float()/255); inv.append(T(a).float()); iok.append(T(m>0).float()); pos.append(T(b).float()); ok.append(T(n>=2).float())
    col,pos,ok,inv,iok=[torch.stack(q)[None] for q in(col,pos,ok,inv,iok)]; s=slice(2,8); f6=tfilter(raw,col[:,s],inv[:,s],iok[:,s]); cur,ft=inputs(raw,col,pos,ok,inv,iok)
    with torch.amp.autocast('cuda'): return [img(o) for o in(One(raw),One(f6),M1(f6,features(f6,col[:,s],pos[:,s],ok[:,s])),M2(cur,ft))]
def main():
    X=json.load(open(clip.C+'/list.json')); os.makedirs(clip.C+'/out',exist_ok=True); A=[]
    for h,a,b in X:
        F=clip.load(h,a,b); n=len(F); Z=[dict(np.load(f'{clip.C}/{h}_{k}.npz')) for k in range(n)]; prev=None; fl=[];de=[];gh=[]; vw=cv2.VideoWriter(f'{clip.C}/out/{h}.avi',cv2.VideoWriter_fourcc(*'MJPG'),12,(1280,960)); vw.set(cv2.VIDEOWRITER_PROP_QUALITY,95); worst=[]
        for k in range(n):
            U=run(F,Z,k); H,W=F[k].shape[:2]; g=[G(u) for u in U]; de.append([(cv2.GaussianBlur(z,(0,0),1)-cv2.GaussianBlur(z,(0,0),5)).std() for z in g]); o=cv2.GaussianBlur(F[k].astype(np.float32),(0,0),2)
            D=[np.abs(cv2.GaussianBlur(cv2.resize(u,(W,H),interpolation=3).astype(np.float32),(0,0),2)-o).max(2) for u in U]; gh.append([float((d>12).mean()*100) for d in D]); q=cv2.blur(np.maximum(D[3]-D[0],0),(15,15)); cy,cx=np.unravel_index(q.argmax(),q.shape); worst.append((float(q.max()),k,cx,cy,U))
            worst=sorted(worst,key=lambda w:-w[0])[:2]
            if prev and f'f{k-1}' in Z[k]:
                up=lambda v:cv2.resize(v,(W*4,H*4),interpolation=1); x,y=Z[k][f'f{k-1}'].astype(np.float32)/64; x,y=(up(x)+.5)*4-.5,(up(y)+.5)*4-.5; ok=cv2.resize(Z[k][f'm{k-1}'],(W*4,H*4),interpolation=0)>0
                if ok.mean()>.05: fl.append([np.abs(c-cv2.remap(p,x,y,1))[ok].mean() for c,p in zip(g,prev)])
            prev=g; s=np.zeros((960,1280,3),np.uint8)
            for i,u in enumerate((cv2.resize(F[k],None,fx=4,fy=4,interpolation=0),U[0],U[1],U[3])): v=cv2.resize(u,(640,480),interpolation=3)[:480]; cv2.putText(v,('Original','Current','Filter only','Combined')[i],(8,24),0,.7,(255,255,255),2); s[i//2*480:i//2*480+480,i%2*640:i%2*640+640]=v
            vw.write(s)
            if k==n//2: cv2.imwrite(f'{clip.C}/out/{h}_mid.png',np.hstack([cv2.resize(F[k],None,fx=4,fy=4,interpolation=0)]+U))
        vw.release(); A.append((clip.W.count(h),np.mean(fl,0) if fl else np.full(4,np.nan),np.mean(de,0),np.mean(gh,0)))
        for w,k,cx,cy,U in worst[:1]:
            cx=int(np.clip(cx,40,F[k].shape[1]-40)); cy=int(np.clip(cy,28,F[k].shape[0]-28)); c=lambda u:u[cy*4-110:cy*4+110,cx*4-155:cx*4+155]; row=np.hstack([cv2.copyMakeBorder(c(u),1,1,1,1,0) for u in(cv2.resize(F[k],None,fx=4,fy=4,interpolation=0),*U)]); cv2.putText(row,f'{h} {k} dev {w:.0f}',(6,20),0,.6,(255,255,255),2); cv2.imwrite(f'{clip.C}/out/{h}_worst.png',row)
        r=A[-1]; print(h,n,'flicker',r[1].round(2),'detail',r[2].round(2),'% off',r[3].round(2),'worst',round(worst[0][0],1),flush=True)
    for t,s in(('walks',[r for r in A if r[0]]),('cutscenes',[r for r in A if not r[0]])): f=np.array([r[1] for r in s]); d=np.array([r[2] for r in s]); print(t,N,'flicker/current',np.nanmean(f/f[:,:1],0).round(3),'detail/current',(d/d[:,:1]).mean(0).round(3),'% off',np.mean([r[3] for r in s],0).round(3))
main()
