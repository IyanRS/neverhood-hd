from acc import *
sys.path.insert(0,'D:/neverhood-train'); from net import Compact
k_=torch.load('D:/neverhood-train/runs/s2.pth',map_location='cpu'); m=Compact().to(dev).eval(); m.load_state_dict(k_.get('params_ema',k_.get('params',k_)))
@torch.no_grad()
def net(b): a=torch.from_numpy(np.clip(b,0,255)[...,::-1].copy()).float().to(dev).permute(2,0,1)[None]/255; return (m(F.pad(a,(8,)*4,mode='replicate'))[0,:,32:-32,32:-32].clamp(0,1)*255).permute(1,2,0).cpu().numpy()[...,::-1]
def lab(i,t): i=np.clip(i,0,255).astype(np.uint8).copy(); cv2.putText(i,t,(8,26),0,.75,(0,0,0),4); cv2.putText(i,t,(8,26),0,.75,(255,255,255),2); return i
B={'04088A09':((95,35),(175,95)),'002A10A1':((60,60),(180,110)),'000C4145':((40,30),(150,75))}
for h,bs in B.items():
    Fr=[cv2.imread(x) for x in sorted(glob.glob(f'acc/{h}/*.png'))]; k=11; full=np.ones((H,W),bool); S=[(Fr[k],xx,yy,full)]+[(Fr[j],*flow(Fr[j],Fr[k])) for j in range(k-7,k+8) if j!=k]
    X,P=solve(S,4,6e-4,200); X=X[0].permute(1,2,0).cpu().numpy()*255; P1=solve(S,1,3e-4)[1]
    up4=cv2.resize(Fr[k],None,fx=4,fy=4,interpolation=0); a=net(P1.astype(np.float32)); b=net(P.astype(np.float32)); res=X-cv2.resize(cv2.resize(X,(W,H),interpolation=cv2.INTER_AREA),(W*4,H*4),interpolation=2); cc=b
    R=[]
    for x,y in bs: R.append(np.hstack([lab(i[y*4:(y+75)*4,x*4:(x+100)*4],t) for i,t in((up4,'original'),(X,'15 frames, no AI'),(net(Fr[k].astype(np.float32)),'AI, 1 frame'),(b,'15 frames, then AI'))]))
    cv2.imwrite(f'out/acc_{h}.png',np.vstack(R)); hf=lambda i:np.std(i.mean(2)-cv2.GaussianBlur(i.mean(2).astype(np.float32),(0,0),3)); print(h,'coverage samples/pixel %.1f'%(sum(s[3].mean() for s in S)))
