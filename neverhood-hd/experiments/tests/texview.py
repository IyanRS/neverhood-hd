"""Rooms with the texture-map model: original | d6 | textured, and the reference for the two rooms he has. usage: texview.py MODEL [AMOUNT]"""
import sys; A=sys.argv[1:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
sys.path.insert(0,'D:/neverhood-train/tex'); sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import tnet,sculpt,random,json; from scenes import height_maps
g=game(); m0=model('D:/neverhood-train/runs/d6.pth'); m=(tnet.load_lit if A[0][0]=='l' else tnet.load)(f'D:/neverhood-train/runs/{A[0]}.pth'); K=float(A[1]) if len(A)>1 else 1.; maps=height_maps('D:/neverhood-train/data3'); P=2.25
def room(h): d,C=blb.bitmap(g.load(h)[1])[:2]; return np.ascontiguousarray(np.asarray(C)[d][...,::-1].astype(np.uint8))
def skins(H,W,seed=1):
    """A skin as large as the room, from pieces of the size used in training"""
    r=random.Random(seed); n=1024; out=np.zeros((H,W),np.float32); w=np.zeros((H,W),np.float32); ramp=np.minimum(np.arange(n)+1,np.arange(n)[::-1]+1)/160.; ramp=np.clip(ramp,0,1); q=(ramp[:,None]*ramp[None]).astype(np.float32); S=n-160
    for y in range(-160,H,S):
        for x in range(-160,W,S):
            t=sculpt.skin(maps,int(n*1.5),r); t=(sculpt.fine_part(t/ (np.sqrt((cv2.Sobel(t,5,1,0)**2+cv2.Sobel(t,5,0,1)**2).mean())/8)*.16,n).astype(np.float32)-128)/40; y0,x0=max(0,y),max(0,x); y1,x1=min(H,y+n),min(W,x+n); s=np.s_[y0-y:y1-y,x0-x:x1-x]; out[y0:y1,x0:x1]+=t[s]*q[s]; w[y0:y1,x0:x1]+=q[s]
    return out/np.maximum(w,1e-3)
def run2(o,sk):
    H,W=o.shape[:2]; pad=lambda a,p:np.pad(a,((p,p),(p,p))+((0,0),)*(a.ndim-2),'reflect'); x=torch.from_numpy(pad(o,8)[...,::-1].copy().transpose(2,0,1)[None]).float().cuda()/255; s=torch.from_numpy(pad(sk,32).copy())[None,None].float().cuda()
    with torch.no_grad(),torch.amp.autocast('cuda'): y=m(x,s)
    return (y[0].float().clamp(0,1).cpu().numpy().transpose(1,2,0)[32:-32,32:-32,::-1]*255).round().astype(np.uint8)
def newskin(H,W,seed=1):
    import clayskin; f=clayskin.fine(clayskin.clayskin(H,W,seed)); return f/np.hypot(cv2.Sobel(f,5,1,0)/8,cv2.Sobel(f,5,0,1)/8).std()*.1
if __name__=='__main__':
    H=json.load(open('out/hisalign.json')); D='D:/neverhood-scratch/images/'; import clayskin; rows=[]; gy=lambda a:cv2.cvtColor(np.ascontiguousarray(a),6).astype(np.float32)
    for h,n,R in((0x4086520E,'12',[(330,180,150,110),(110,60,150,110),(215,250,150,110)]),(0x50C03005,'13',[(200,200,150,110),(270,330,150,110)]),(0x12002235,None,[(20,130,150,110)])):
        o=room(h); a,b=run(m0,o)[:1920,:2560],None; b=run2(o,clayskin.fitted(a,o)*K); print('%08X fine detail d6 %.2f, textured %.2f | shift %.2f'%(h,*[np.std(gy(z)-cv2.GaussianBlur(gy(z),(0,0),2)) for z in(a,b)],np.abs(cv2.resize(b,(640,480),interpolation=3).astype(float)-cv2.GaussianBlur(o,(0,0),.01)).mean())); I=[cv2.resize(o,(1440,1080),interpolation=0),cv2.resize(a,(1440,1080),interpolation=3),cv2.resize(b,(1440,1080),interpolation=3)]
        I.append(cv2.warpAffine(cv2.imread(D+n+'.webp'),(np.diag([P,P,1])@np.array(H[n][1]))[:2],(1440,1080),flags=2) if n else np.zeros_like(I[0]))
        for x,y,w,hh in R: c=np.s_[int(y*P):int((y+hh)*P),int(x*P):int((x+w)*P)]; rows.append(np.hstack([cv2.copyMakeBorder(cv2.resize(i[c],(560,410),interpolation=2),2,2,2,2,0) for i in I]))
        if n=='12': cv2.imwrite('out/tex_room_%s_%g_%g.png'%(A[0],K,clayskin.BIG),cv2.resize(b,(1280,960),interpolation=3))
    cv2.imwrite('out/texview_%s_%g_%g.png'%(A[0],K,clayskin.BIG),np.vstack(rows))
