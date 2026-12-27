"""The same as finish.py, on the graphics card: averages the frames around each one, upscales the average, brings back real detail and keeps still what stands still.
gpu.py HASH [first-last,...] writes OUT/NNNN.jpg. The options are finish.py's (OUT, LAST=1, SOFTLEAK, STALE...), and:
LINES=real  frames are only lined up where the camera really moves (all: like finish.py, for every pair of frames)
KEEP=1      also writes the averages to ref/, which LAST=1 and the checks read
Only finding out how the camera moved, and reading and writing pictures, is still done by the processor (THREADS)."""
import sys,os,time,cv2,numpy as np,torch,torch.nn.functional as F; from concurrent.futures import ThreadPoolExecutor; from functools import lru_cache
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from finish import R,OUT,REACH,TOL,NEAR,HOLD,LEAK,SOFTLEAK,STEADY,STALE,CORNERS,motion,f32,B
assert HOLD=='fresh'
LINES=os.environ.get('LINES','real'); KEEP=int(os.environ.get('KEEP',1)); THREADS=int(os.environ.get('THREADS',6)); REAL=.96; BATCH=8; MARKS=float(os.environ.get('MARKS',.9)); SPANS=(1,5,15); dev='cuda'; H,W=240,320
up8=lambda a:torch.from_numpy(np.ascontiguousarray(a)).to(dev,non_blocking=True)
pic=lambda a:up8(a).permute(2,0,1)[None].float()  # height, width, color -> 1, color, height, width

# The same filters as OpenCV's, with the same kernels and borders
@lru_cache(None)
def kernel(s): n=int(round(s*8+1))|1; return torch.from_numpy(cv2.getGaussianKernel(n,s,cv2.CV_32F)[:,0]).to(dev)
def blur(z,s):
    k=kernel(s); r=len(k)//2; b,c,h,w=z.shape; z=z.reshape(b*c,1,h,w); z=F.conv2d(F.pad(z,(r,r,0,0),mode='reflect'),k.view(1,1,1,-1)); return F.conv2d(F.pad(z,(0,0,r,r),mode='reflect'),k.view(1,1,-1,1)).view(b,c,h,w)
area=lambda z,n:F.avg_pool2d(z,n)
linear=lambda z,n:F.interpolate(z,scale_factor=n,mode='bilinear',align_corners=False)
cubic=lambda z,n:F.interpolate(z,scale_factor=n,mode='bicubic',align_corners=False)
top=lambda z:z.amax(1,keepdim=True)
def dilate(z,n,ellipse=True):
    if not ellipse: return F.max_pool2d(z,n,1,n//2)
    r=n//2; h,w=z.shape[2:]; p=F.pad(z,(0,0,r,r),value=-1e9); out=None
    for i,row in enumerate(cv2.getStructuringElement(2,(n,n))):  # every row of the ellipse is a maximum over its width
        m=int(row.sum()); q=F.max_pool2d(p[:,:,i:i+h],(1,m),1,(0,m//2)); out=q if out is None else torch.maximum(out,q)
    return out
erode3=lambda z:-F.max_pool2d(-z,3,1,1)
def sobel(z):
    k=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32,device=dev); b,c,h,w=z.shape; q=F.pad(z.reshape(b*c,1,h,w),(1,1,1,1),mode='reflect'); return F.conv2d(q,torch.stack([k,k.T])[:,None]).view(b,c,2,h,w)
def lanczos(z,M):
    """Moves pictures by the homographies M (as cv2.warpPerspective does with INTER_LANCZOS4 and BORDER_REPLICATE), and says where there was a picture"""
    n=len(z); I=torch.linalg.inv(torch.from_numpy(np.stack(M)).to(dev)); y,x=torch.meshgrid(torch.arange(H,device=dev,dtype=torch.float64),torch.arange(W,device=dev,dtype=torch.float64),indexing='ij'); g=torch.stack([x,y,torch.ones_like(x)]).view(3,-1); p=I@g; p=(p[:,:2]/p[:,2:]).float().clamp(-1e4,1e4); x,y=p[:,0],p[:,1]
    def weights(v): f=v-v.floor(); d=f[...,None]-torch.arange(-3,5,device=dev); w=torch.sinc(d)*torch.sinc(d/4); return w/w.sum(-1,keepdim=True)
    wx,wy=weights(x),weights(y); x0,y0=x.floor().int(),y.floor().int(); flat=z.permute(0,2,3,1).reshape(-1,3); first=torch.arange(n,device=dev,dtype=torch.int32)[:,None]*(H*W); out=torch.zeros(n*H*W,3,device=dev); X=[(x0+j-3).clamp(0,W-1)+first for j in range(8)]
    for i in range(8):
        yi=(y0+i-3).clamp(0,H-1)*W; row=torch.zeros_like(out)
        for j in range(8): row.addcmul_(flat.index_select(0,(yi+X[j]).view(-1)),wx[...,j].reshape(-1,1))
        out.addcmul_(row,wy[...,i].reshape(-1,1))
    out=out.view(n,H,W,3).permute(0,3,1,2)
    inside=((x+1).clamp(0,1)*(W-x).clamp(0,1)*(y+1).clamp(0,1)*(H-y).clamp(0,1)).view(n,1,H,W)
    return out.clamp(0,255),inside

class Lines:
    """Finds how the camera moved between two frames of a shot. Only asked for near places where it really moves"""
    def __init__(s,X,pool):
        s.X,s.n,s.Q=X,len(X),{}; s.near=np.ones(s.n,bool)
        if LINES!='real': return
        J=[(k+g,k) for g in SPANS for k in range(s.n-g)]; moves=np.zeros(s.n,bool)
        for (j,k),r in zip(J,pool.map(lambda p:s.find(*p),J)):
            if r is not None: moves[k:j+1]=True
        s.near=np.array([moves[max(0,k-REACH):k+REACH+1].any() for k in range(s.n)])
    def find(s,j,k):
        """The homography from frame j to k, or None if nothing has to move. Measured once for both directions"""
        if (j,k) in s.Q: return s.Q[j,k]
        if j<k and LINES=='real': M=s.find(k,j); s.Q[j,k]=M=None if M is None else np.linalg.inv(M); return M
        r=None
        if not np.array_equal(s.X[j],s.X[k]):
            M,share=motion(s.X[j],s.X[k])
            if M is not None and share>=.5 and .2<np.abs(cv2.perspectiveTransform(CORNERS,M)-CORNERS).max()<40:
                r=M
                if LINES=='real':  # moving the frame has to explain the difference, or it is noise
                    p,q=B(f32(s.X[j]),1.2),B(f32(s.X[k]),1.2); e=lambda z:float(np.abs(z-q)[8:-8,8:-8].mean()); r=M if e(cv2.warpPerspective(p,M,(W,H),borderMode=cv2.BORDER_REPLICATE))<REAL*e(p) else None
        s.Q[j,k]=r; return r
    def later(s,k): return [s.find(j,k) for j in range(k+1,min(s.n,k+REACH+1))] if s.near[max(0,k):k+REACH+1].any() else None
    def around(s,k): return {j:s.find(j,k) for j in range(max(0,k-REACH),min(s.n,k+REACH+1)) if j!=k} if s.near[k] else {}

def averages(X,pool):
    """For every frame of a shot: the average of all the frames around it which show the same, how sure it is, and where the frames of m3 were more than copies"""
    n=len(X); L=Lines(X,pool); G=up8(X).permute(0,3,1,2); S=torch.cat([blur(G[i:i+64].float(),1.2) for i in range(0,n,64)]); one=torch.ones(1,1,H,W,device=dev)
    N=torch.cat([one]+[(blur((G[i:i+64]!=G[i-1:i-1+len(G[i:i+64])]).any(1,keepdim=True).float(),2)/.6).clamp(0,1) for i in range(1,n,64)]) if n>1 else one
    if LINES=='real': list(pool.map(L.later,range(n)))
    for k,A in enumerate(pool.map(L.around,range(n))):
        js=[j for j in range(max(0,k-REACH),min(n,k+REACH+1)) if j!=k]; c=G[k:k+1].float(); t,w,v=c,one,one
        if js:
            x=G[js].float(); s=S[js]; ok=torch.ones(len(js),1,H,W,device=dev); m=[i for i,j in enumerate(js) if A.get(j) is not None]
            if m: x[m],ok[m]=lanczos(x[m],[A[js[i]] for i in m]); s=s.clone(); s[m]=blur(x[m],1.2)
            e=S[k:k+1]-s; near=(e.abs().amax(1,keepdim=True)<14).float(); q=area(near,16); light=linear(area(e*near,16)/q.clamp(min=.05)*(q*2).clamp(0,1),16)  # the light may have changed
            e=e-light; q=torch.exp(-(e**2).sum(1,keepdim=True)/(2*TOL*TOL)); q=torch.minimum(q,blur(erode3(q),1.5))*ok  # no hard step where they stop being alike
            t=c+((x+light)*q).sum(0,keepdim=True); w=one+q.sum(0,keepdim=True); v=one+(q*N[[j+1 if j<k else j for j in js]]).sum(0,keepdim=True)
        near=N[max(1,k-4):k+6]; multi=((blur(near.mean(0,keepdim=True),2)-.2)/.4).clamp(0,1) if len(near) else one*0
        yield (t/w).clamp(0,255).round(),(((blur(v,1.5)-3)/5).clamp(0,1)*255).floor(),(multi*255).floor()

def detail(hd,ref,k,s=.7,t=1.5):
    r=blur(ref-area(hd,4),s); e=blur(top(r**2),3); return hd+cubic(r*(k*e/(e+t*t)),4)
def outlines(ref): e=top((sobel(blur(ref,1.))**2).sum(2)).sqrt()/8; return linear(blur(dilate(((e-5)/7).clamp(0,1),5,False),1.),4)
change=lambda z,s:blur(top(blur(z,s).abs()),.8)
fine=lambda z:(lambda q:blur((q-blur(q,2.5)).abs().mean(1,keepdim=True),3))(area(z,2))
class Hold:
    """carry.py for a picture that stays in its place: keeps the HD picture, adjusts its light, and only redraws what really changed"""
    def __init__(s,leak): s.leak=leak; s.ref=None
    def __call__(s,cur,new,cut):
        if s.ref is None or cut: s.held,s.ref,s.more=new.clone(),cur.clone(),0; return new
        d=cur-s.ref; m=top(cur); w=(1-((change(d,1.2)-9)/6).clamp(0,1))*(m>30); bw=blur(w,6); light=blur(d*w,6)/bw.clamp(min=.05)*((bw-.2)/.3).clamp(0,1); light=light.sign()*(light.abs()-.2).clamp(min=0)*(m/40).clamp(0,1)
        ch=change(d-light,1.2); a=((ch-2.5)/3.5).clamp(0,1)
        if NEAR: a=torch.maximum(a,(blur(dilate((ch>12).float(),2*NEAR+1),2)*1.5).clamp(0,1))  # next to something that moves, nothing old is kept: its old edge would show
        if STALE: s.more=.85*s.more+.15*(fine(s.held)-fine(new)); a=torch.maximum(a,STALE*((area(s.more,2)-MARKS)/.5).clamp(0,1))  # marks which the fresh picture hasn't had for a while are leftovers
        a=blur(dilate(a,7),1.2); a=torch.where(a<.004,0,a); a=a if SOFTLEAK else a.clamp(min=s.leak); U=linear(a,4); out=s.held+linear(light,4); out=out+(new-out)*U
        keep=light*(1-a); s.held=s.held+linear(keep,4); s.held=s.held+(new-s.held)*U; s.ref=s.ref+keep; s.ref=s.ref+(cur-s.ref)*a
        if s.leak and SOFTLEAK:
            off=lambda z:z.sign()*(z.abs()-1).clamp(min=0)*(s.leak*(1-a)); e=linear(off(blur(area(new-out,4),1.5)),4); out=out+e; s.held=s.held+e; s.ref=s.ref+off(blur(cur-s.ref,1.5))
        return out

def camera(refs,pool):
    """finish.py's camera(), with the frames looked at at the same time: where the camera really moves"""
    def one(i):
        M,share=motion(refs[i-1],refs[i])
        if M is None or share<.5: return 0.,1.
        p,q=B(f32(refs[i-1]),1.2),B(f32(refs[i]),1.2); e=lambda k:float(np.abs(k-q)[8:-8,8:-8].mean()); return np.abs(cv2.perspectiveTransform(CORNERS,M)-CORNERS).max(),min(e(cv2.warpPerspective(p,M,(W,H),borderMode=cv2.BORDER_REPLICATE))/max(e(p),1e-3),2)
    r=[(0.,1.),*pool.map(one,range(1,len(refs)))]; d,left=np.array([z[0] for z in r]),np.array([z[1] for z in r]); mid=lambda v:np.array([np.median(np.pad(v,STEADY,mode='edge')[i:i+2*STEADY+1]) for i in range(len(v))]); return (d>.3)&(d<40)&(mid(d)>.3)&(mid(left)<.96)

if __name__=='__main__':
    from mnet import load_compact; cv2.setNumThreads(1); name=sys.argv[1]; D=f'{R}cutscenes/{name}/'; cuts=np.load(D+'cuts.npy').tolist(); J=list(zip(cuts,cuts[1:])); last=bool(os.environ.get('LAST'))
    if len(sys.argv)>2: J=[tuple(map(int,s.split('-'))) for s in sys.argv[2].split(',')]
    [os.makedirs(D+q,exist_ok=True) for q in('ref/in','ref/up','ref/sure','ref/multi',OUT)]; t0=time.time(); T={'averaging':0.,'upscaling':0.,'last step':0.}; done=0
    net=None if last else load_compact(R+'repo/neverhood-hd/models/neverhood-x4.pth').to(dev,memory_format=torch.channels_last).eval(); cur=np.load(D+'cur.npy',mmap_mode='r'); PNG=[cv2.IMWRITE_PNG_COMPRESSION,1]; hwc=lambda z:z[0].byte().permute(1,2,0).cpu().numpy()
    def upscaled(ref):
        p=F.pad(ref/255,(10,10,10,10),mode='reflect').flip(1).contiguous(memory_format=torch.channels_last)  # mirrored edges, like the upscaler does
        with torch.autocast('cuda',dtype=torch.float16): p=net(p)
        return (p[:,:,40:-40,40:-40].float().flip(1).clamp(0,1)*255).round()
    with ThreadPoolExecutor(THREADS) as pool,ThreadPoolExecutor(THREADS) as files,torch.inference_mode():
        def clock(k,t): torch.cuda.synchronize(); T[k]+=time.time()-t
        for a,b in J:
            t=time.time(); wait=[]
            if last: A=[tuple(pic(z) if z.ndim==3 else up8(z)[None,None].float() for z in(cv2.imread(f'{D}ref/{q}/{i:04d}.png',f) for q,f in(('in',1),('sure',0),('multi',0)))) for i in range(a,b)]
            else: A=list(averages(np.array(cur[a:b]),pool))
            refs=[hwc(z[0]) for z in A]
            if KEEP and not last: wait+=[files.submit(cv2.imwrite,f'{D}ref/{q}/{i+a:04d}.png',z,PNG) for i,r in enumerate(A) for q,z in(('in',refs[i]),('sure',r[1][0,0].byte().cpu().numpy()),('multi',r[2][0,0].byte().cpu().numpy()))]
            clock('averaging',t); t=time.time(); moves=camera(refs,pool); hold=Hold(LEAK if b-a>250 else 0); ahead={}; ups={}
            for i in range(a,b):
                for j in range(i,min(b,i+12)):
                    if j not in ahead: ahead[j]=(files.submit(cv2.imread,f'{D}png/{j:04d}.png'),files.submit(cv2.imread,f'{D}ref/up/{j:04d}.png') if last else None)
                p,u=ahead.pop(i); ref,k,m=A[i-a]
                if not last and i not in ups: ups.update(zip(range(i,b),upscaled(torch.cat([z[0] for z in A[i-a:i-a+BATCH]])).split(1)))
                A[i-a]=None; k,m=k/255,linear(m/255,4); single=pic(u.result()) if last else ups.pop(i); E=1-(1-outlines(ref))*m; new=detail(pic(p.result()),ref,k)*(1-E)+detail(single,ref,k)*E
                wait.append(files.submit(cv2.imwrite,f'{D}{OUT}/{i:04d}.jpg',hwc(hold(ref,new,i==a or bool(moves[i-a])).clamp(0,255)),[cv2.IMWRITE_JPEG_QUALITY,95]))
                if KEEP and not last: wait.append(files.submit(cv2.imwrite,f'{D}ref/up/{i:04d}.png',hwc(single),PNG))
                while len(wait)>40: assert wait.pop(0).result()
            assert all(w.result() for w in wait); clock('last step',t); done+=b-a; print(f'{a}-{b} {time.time()-t0:.0f} s, {done/(time.time()-t0):.1f} frames/s',flush=True)
    print('done',f'{done} frames in {time.time()-t0:.0f} s,',', '.join(f'{k} {1000*v/done:.0f} ms' for k,v in T.items() if v),f'per frame, {torch.cuda.max_memory_allocated()/1e9:.1f} GB of the graphics card')
