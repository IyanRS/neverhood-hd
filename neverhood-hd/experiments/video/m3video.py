"""Runs a whole video of the game through m3 and writes PNG files: m3video.py HASH"""
import sys,os,time; H=os.path.expanduser('~/Projects/'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,H+'neverhood-hd/repo/neverhood-hd/tools')
import numpy as np,cv2,torch,tracking,video
from mnet2 import *
import blb; name=sys.argv[1]; D=H+f'neverhood-hd/cutscenes/{name}/'; os.makedirs(D+'png',exist_ok=True);
try: open(D+'taken','x').close()  # Another run has it already
except FileExistsError: print('done by another run'); sys.exit()
open(D+'v.smk','wb').write(blb.Game(H+'neverhood-hd/original').load(int(name,16))[1]); P=H+'neverhood-hd/repo/neverhood-hd/models/neverhood-x4.pth'
m=Multi(P); m.load_state_dict(torch.load(os.path.dirname(os.path.abspath(__file__))+'/../models/m3.pth',map_location='cpu',weights_only=True)); m=m.cuda().eval()
T=lambda a:torch.from_numpy(np.ascontiguousarray(a)).cuda()
lo,rate=video.read_video(D+'v.smk'); old=cv2.VideoCapture(H+f'neverhood-hd/game-all/hd/videos/{name}.avi'); assert int(old.get(7))==len(lo)
cuts=[0,*video.find_cuts(lo),len(lo)]; np.save(D+'lo.npy',np.stack(lo)); np.save(D+'cuts.npy',cuts); print(len(lo),'frames',rate,'fps cuts',cuts[1:-1],flush=True); R=5; CUR=np.zeros_like(np.stack(lo)); t0=time.time()
def frames():
    n=0
    for s,e in zip(cuts,cuts[1:]):
        X=lo[s:e]; t=tracking.Tracker(X); Q={}
        def way(a,b):
            if (a,b) not in Q: x,y,ok=t.track(a,b,False); Q[a,b]=(np.stack([x,y],-1).clip(-250,900),ok.astype(np.float32)+t.camera_only(x,y,ok))
            return Q[a,b]
        for k in range(len(X)):
            h,W=X[k].shape[:2]; z0=np.zeros((h,W),np.float32); zp=np.zeros((h,W,2),np.float32); C=[[],[],[],[],[]]; lit=X[k].max(2)>24; lit=lit if lit.any() else ~lit
            for j in [k+d for d in range(-R,R+1) if d]:
                have=0<=j<len(X) and way(k,j)[1][lit].astype(bool).mean()>=.5; c=X[j] if have else X[k]; p,q=way(k,j) if have else (zp,z0); r,g=way(j,k) if have else (zp,z0)
                for l,v in zip(C,(T(c[...,::-1]).permute(2,0,1).float()/255,T(r).float(),T(g>=2).float(),T(p).float(),T(q>0).float())): l.append(v)
            with torch.no_grad():
                col,pos,ok,inv,iok=[torch.stack(q)[None] for q in C]; raw=T(X[k][...,::-1]).permute(2,0,1)[None].float()/255; cur,ft=inputs(raw,col,pos,ok,inv,iok)
                with torch.amp.autocast('cuda'): o=m(cur,ft)
            u=(o[0].float().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[...,::-1].copy()
            for q in [q for q in Q if min(q)<=k-R]: del Q[q]
            t.forget(k+1-R); cv2.imwrite(f'{D}png/{s+k:04d}.png',u,[cv2.IMWRITE_PNG_COMPRESSION,1]); CUR[s+k]=(cur[0].clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[...,::-1]
            n+=1
            if n%200==0: print(n,f'{time.time()-t0:.0f} s',flush=True)
            yield 0
for _ in frames(): pass
np.save(D+'cur.npy',CUR)
print('done',f'{time.time()-t0:.0f} s')
