import sys,os,json,time; S0=sys.argv[1]; os.chdir(S0); sys.path[:0]=[S0,'D:/neverhood-train/multi']; sys.argv=['x']
import torch,numpy as np,cv2; from survey import frames,pair,O; import acc; from mnet import *
R='D:/neverhood-train/runs/'; P='D:/neverhood-hd/repo/neverhood-hd/models/neverhood-x4.pth'
def net(p): m=Multi(P); m.load_state_dict(torch.load(p,map_location='cpu')); return m.cuda().eval()
M,T=net(R+'m1_multi.pth'),net(R+'m1_single.pth'); C=load_compact(P).cuda().eval(); D=cv2.DISOpticalFlow_create(2); t=lambda a:torch.from_numpy(np.ascontiguousarray(a)).cuda()
img=lambda o:(o[0].float().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[...,::-1].copy()
@torch.no_grad()
def run(F,k,masks=True):
    H,W=F[k].shape[:2]; J=[j for j in range(k-3,k+4) if j!=k and 0<=j<len(F)]; X=[]; 
    for j in J:
        x,y,ok=acc.flow(F[j],F[k])
        if masks:
            q=pair(D,F[j],F[k])
            if q: ok=ok&~(cv2.dilate(q[3].astype(np.uint8),np.ones((3,3),np.uint8))>0)
        X.append((np.dstack([x,y]),ok))
    cur=t(F[k][...,::-1]).permute(2,0,1)[None].float()/255; col=torch.stack([t(F[j][...,::-1]).permute(2,0,1).float()/255 for j in J])[None]; pos=torch.stack([t(x[0]).float() for x in X])[None]; ok=torch.stack([t(x[1]).float() for x in X])[None]
    with torch.amp.autocast('cuda'): f=features(cur,col,pos,ok); return img(M(cur,f)),img(T(cur,None)),img(C(cur)),float(ok.mean())
if __name__=='__main__':
    L={v['id']:v for v in json.load(open(O+'/list.json'))}; rows=[]; G=lambda a:cv2.cvtColor(a,6).astype(np.float32)
    for h in('000A8249','002A10A1','04088A09','000B0A05','20188181','200A2241','000C4145'):
        F=frames(L[h]); k=len(F)//2; K=range(k-3,k+4); U=[run(F,i) for i in K]; Y,X=np.mgrid[0:960,0:1280].astype(np.float32); B=[cv2.GaussianBlur(G(cv2.resize(F[i],(1280,960),interpolation=2)),(0,0),2.5).astype(np.uint8) for i in K]; fl=[D.calc(B[i],B[i-1],None) for i in range(1,7)]
        e=[np.mean([np.abs(G(U[i][m])-cv2.remap(G(U[i-1][m]),X+fl[i-1][...,0],Y+fl[i-1][...,1],1))[60:-60,60:-60].mean() for i in range(1,7)]) for m in(0,1,2)]; q=[G(U[3][m]) for m in(0,1,2)]; d=[(cv2.GaussianBlur(z,(0,0),1)-cv2.GaussianBlur(z,(0,0),5)).std() for z in q]
        print(f'{h} usable {U[3][3]:.0%} | flicker combined {e[0]:.2f} twin {e[1]:.2f} current {e[2]:.2f} | detail {d[0]:.2f} {d[1]:.2f} {d[2]:.2f}',flush=True)
        z=q[0]; hf=cv2.blur(np.abs(q[0]-q[1]),(300,220)); hf[:120]=0; hf[-120:]=0; hf[:,:160]=0; hf[:,-160:]=0; cy,cx=np.unravel_index(hf.argmax(),hf.shape); c=lambda a:a[cy-110:cy+110,cx-155:cx+155]
        rows.append(np.hstack([cv2.copyMakeBorder(c(a),2,2,2,2,0) for a in(cv2.resize(F[k],None,fx=4,fy=4,interpolation=0),U[3][2],U[3][1],U[3][0])])); cv2.imwrite(f'out/multi_{h}.png',U[3][0])
    for j,n in enumerate(('Original','Current model','Twin, one frame','Combined frames')): cv2.putText(rows[0],n,(j*314+8,24),0,.7,(255,255,255),2)
    cv2.imwrite('out/multi1.png',np.vstack(rows[:4])); cv2.imwrite('out/multi2.png',np.vstack(rows[4:]))
