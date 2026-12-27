"""Finishes a video from m3video.py: brings back real detail, and keeps still what stands still.
finish.py HASH [first-last,...] writes out/NNNN.jpg, all scenes at the same time"""
import sys,os,cv2,numpy as np; from concurrent.futures import ProcessPoolExecutor; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/intro')
from carry import Carry,change; from grain import core
R=os.path.expanduser('~/Projects/neverhood-hd/'); f32=lambda z:z.astype(np.float32); B=lambda z,s:cv2.GaussianBlur(z,(0,0),s)
OUT=os.environ.get('OUT','out'); REACH=15; TOL=3; SOFT=int(os.environ.get('SOFT',1)); NEAR=int(os.environ.get('NEAR',10)); HOLD=os.environ.get('HOLD','fresh'); LEAK=float(os.environ.get('LEAK',.03)); SOFTLEAK=bool(int(os.environ.get('SOFTLEAK',1))); STEADY=int(os.environ.get('STEADY',3)); STALE=float(os.environ.get('STALE',.12))
def news(X):
    """How much of each frame was redrawn since the one before it, around each place. Smacker copies what doesn't change, and copies bring no new information"""
    return [np.ones(X.shape[1:3],np.float32)]+[np.clip(B((X[j]!=X[j-1]).any(2).astype(np.float32),2)/.6,0,1) for j in range(1,len(X))]
CORNERS=np.array([[[40,30],[280,30],[280,210],[40,210]]],np.float64)
def line_up(X,k,reach=REACH):
    """When the camera moves: moves the frames around frame k onto it. Returns them, and where each one has something to show (None: it didn't have to move)"""
    Y,V=list(X),[None]*len(X)
    for j in range(max(0,k-reach),min(len(X),k+reach+1)):
        if j==k or np.array_equal(X[j],X[k]): continue
        M,share=motion(X[j],X[k])
        if M is None or share<.5: continue
        d=np.abs(cv2.perspectiveTransform(CORNERS,M)-CORNERS).max()
        if .2<d<40: Y[j]=np.clip(cv2.warpPerspective(f32(X[j]),M,(320,240),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE),0,255); V[j]=cv2.warpPerspective(np.ones((240,320),np.float32),M,(320,240))
    return Y,V
def gather(X,S,N,k,reach=REACH,V=None):
    """Averages a frame with all the frames around it which show the same at the same place, and counts how many of them were really new"""
    c,sc=f32(X[k]),S[k]; t=c.copy(); w=np.ones(c.shape[:2],np.float32); v=w.copy(); small=lambda z:cv2.resize(z,(20,15),interpolation=3)
    for j in range(max(0,k-reach),min(len(X),k+reach+1)):
        if j==k: continue
        e=sc-S[j]; near=(np.abs(e).max(2)<14).astype(np.float32); n=small(near); light=cv2.resize(small(e*near[...,None])/np.maximum(n,.05)[...,None]*np.clip(n*2,0,1)[...,None],c.shape[1::-1],interpolation=1)  # the light may have changed
        e=e-light; q=np.exp(-(e**2).sum(2)/(2*TOL*TOL)); q=np.minimum(q,B(cv2.erode(q,np.ones((3,3))),1.5)) if SOFT else q  # no hard step where they stop being alike
        if V is not None and V[j] is not None: q=q*V[j]
        t+=(X[j]+light)*q[...,None]; w+=q; v+=q*(N[j+1] if j<k else N[j])
    return t/w[...,None],v
def detail(hd,ref,s=.7,t=1.5,k=1.):
    """Adds back what the picture lacks compared to the clean original: only its soft part, and only where it stands out"""
    r=B(ref-cv2.resize(f32(hd),ref.shape[1::-1],interpolation=3),s); e=B((r**2).max(2),3); r=r*(k*e/(e+t*t))[...,None]; return f32(hd)+cv2.resize(r,hd.shape[1::-1],interpolation=2)
def motion(a,b):
    """How the whole picture moved, and how much of it follows that"""
    g=lambda z:cv2.cvtColor(np.clip(B(f32(z),1),0,255).astype(np.uint8),6); f=cv2.DISOpticalFlow_create(1).calc(g(a),g(b),None); h,w=f.shape[:2]; yy,xx=np.mgrid[4:h-4:6,4:w-4:6]; p=np.stack([xx,yy],-1).reshape(-1,2).astype(np.float32); q=p+f[yy,xx].reshape(-1,2); lit=b[yy,xx].max(-1).ravel()>30
    if lit.sum()<100: return None,0
    M,ok=cv2.findHomography(p[lit],q[lit],cv2.RANSAC,.7); return (M,float(ok.mean())) if M is not None else (None,0)
def camera(refs):
    """How the camera moved before each frame, and if it really did. A real move goes on for several frames, and moving the last frame along explains the difference.
    Otherwise it is a measuring mistake or the light changing, and starting afresh for those makes a still scene shimmer"""
    G=[(None,0)]; d=[0.]; left=[1.]; last=None
    for z in refs:
        if last is not None:
            M,share=motion(last,z); ok=M is not None and share>=.5; G.append((M,share)); d.append(np.abs(cv2.perspectiveTransform(CORNERS,M)-CORNERS).max() if ok else 0); p,q=B(last,1.2),B(z,1.2); e=lambda k:float(np.abs(k-q)[8:-8,8:-8].mean())
            left.append(min(e(cv2.warpPerspective(p,M,(320,240),borderMode=cv2.BORDER_REPLICATE))/max(e(p),1e-3),2) if ok else 1.)
        last=z
    mid=lambda v:np.array([np.median(np.pad(v,STEADY,mode='edge')[i:i+2*STEADY+1]) for i in range(len(v))]); d=np.array(d); return G,(d>.3)&(d<40)&(mid(d)>.3)&(mid(left)<.96)
def outlines(ref):
    """Where the strong outlines are. m3 takes their pixels for real steps, the model for single pictures draws them clean"""
    s=B(ref,1.); e=np.sqrt(sum(cv2.Sobel(s,5,*q)**2 for q in((1,0),(0,1))).max(2))/8; E=B(cv2.dilate(np.clip((e-5)/7,0,1),np.ones((5,5))),1.); return cv2.resize(E,(1280,960),interpolation=1)[...,None]
def average(v):
    cv2.setNumThreads(1); name,a,b,s,e=v; D=f'{R}cutscenes/{name}/'; o=max(a,s-REACH); X=np.array(np.load(D+'cur.npy',mmap_mode='r')[o:min(b,e+REACH)]); S=[B(f32(z),1.2) for z in X]; N=news(X)
    for i in range(s,e):
        Y,V=line_up(X,i-o); T=[S[j] if V[j] is None else B(f32(Y[j]),1.2) for j in range(len(X))]; ref,w=gather(Y,T,N,i-o,V=V); near=N[max(1,i-o-4):i-o+6]; m=np.clip((B(np.mean(near,0),2)-.2)/.4,0,1) if near else w*0; cv2.imwrite(f'{D}ref/multi/{i:04d}.png',(m*255).astype(np.uint8))  # m3 looks at 5 frames each way, and takes the dots for real when they are all copies
        cv2.imwrite(f'{D}ref/in/{i:04d}.png',np.clip(ref,0,255).round().astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(f'{D}ref/sure/{i:04d}.png',(np.clip((B(w,1.5)-3)/5,0,1)*255).astype(np.uint8))  # Without enough frames, the original's dots are still in there
def scene(v):
    cv2.setNumThreads(1); name,a,b=v; D=f'{R}cutscenes/{name}/'; C=Carry(move=HOLD=='follow',dead=.2,near=NEAR,leak=LEAK if b-a>250 else 0,soft=SOFTLEAK,stale=STALE); G,moves=camera(f32(cv2.imread(f'{D}ref/in/{i:04d}.png')) for i in range(a,b))
    for i in range(a,b):
        ref=f32(cv2.imread(f'{D}ref/in/{i:04d}.png')); E=outlines(ref); m=cv2.resize(cv2.imread(f'{D}ref/multi/{i:04d}.png',0)/np.float32(255),(1280,960),interpolation=1)[...,None]; E=1-(1-E)*m; k=cv2.imread(f'{D}ref/sure/{i:04d}.png',0)/np.float32(255); hd=detail(cv2.imread(f'{D}png/{i:04d}.png'),ref,k=k)*(1-E)+detail(cv2.imread(f'{D}ref/up/{i:04d}.png'),ref,k=k)*E
        M,share=G[i-a]; moving=HOLD=='fresh' and moves[i-a]
        cv2.imwrite(f'{D}{OUT}/{i:04d}.jpg',np.clip(C(ref,hd,i==a or moving,M,share),0,255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,95])
    return a,b
if __name__=='__main__':
    import argparse,time,shutil; sys.path.insert(0,R+'repo/neverhood-hd/tools'); from bake import upscale; t0=time.time(); say=lambda s:print(s,f'{time.time()-t0:.0f} s',flush=True)
    name=sys.argv[1]; D=f'{R}cutscenes/{name}/'; cuts=np.load(D+'cuts.npy').tolist(); J=list(zip(cuts,cuts[1:]))
    if len(sys.argv)>2: J=[tuple(map(int,s.split('-'))) for s in sys.argv[2].split(',')]
    [os.makedirs(D+q,exist_ok=True) for q in('ref/in','ref/up','ref/sure','ref/multi',OUT)]
    with ProcessPoolExecutor(int(os.environ.get('N',10))) as x:
        if not os.environ.get('LAST'):  # LAST=1: only the last step
            list(x.map(average,[(name,a,b,s,min(b,s+20)) for a,b in J for s in range(a,b,20)])); say('averaged')
            for z in (f'{D}ref/up/{i:04d}.png' for a,b in J for i in range(a,b)):  # upscale() skips what is there, and these are of an older average
                if os.path.exists(z): os.remove(z)
            import fcntl; lock=open(R+'cutscenes/gpu.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX)  # one video at a time on the graphics card
            upscale(D+'ref',argparse.Namespace(upscaler=R+'upscaler/realesrgan-ncnn-vulkan',models=R+'repo/neverhood-hd/models'),'neverhood-x4',[f'{i:04d}' for a,b in J for i in range(a,b)]); lock.close(); say('upscaled')
        list(x.map(scene,[(name,a,b) for a,b in sorted(J,key=lambda j:j[0]-j[1])])); say('done')
