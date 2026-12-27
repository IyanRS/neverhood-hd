"""How the logo moves from frame to frame: one movement (homography) for the whole piece, refined below a pixel"""
import sys,os; from hold import *; sys.path.insert(0,R+'repo/neverhood-hd/tools'); import tracking
gray=lambda z,q:cv2.GaussianBlur(cv2.cvtColor(z,6),(0,0),q).astype(np.float32)
MODE=int(os.environ.get('MODE','3')); Q=np.array([[[80,60],[240,60],[240,180],[80,180]]],np.float64)
def solid(p,c):
    """Homography from frame p to frame c, the share of tracked points which follow it, and how sure the fit is"""
    if np.array_equal(p,c): return np.eye(3),1.,1.
    t=tracking.Tracker([p.copy(),c.copy()]); x,y,ok=t.track(0,1,False); ok=ok&(p.max(2)>40); i,j=np.nonzero(ok)
    if len(i)<1500: return None,0,0
    r=np.random.RandomState(0).choice(len(i),min(4000,len(i)),False); i,j=i[r],j[r]; H,u=cv2.findHomography(np.stack([j,i],1).astype(np.float32),np.stack([x[i,j],y[i,j]],1),cv2.RANSAC,.7,maxIters=2000)
    if H is None: return None,0,0
    if MODE!=3: H=np.vstack([cv2.estimateAffine2D(np.stack([j,i],1).astype(np.float32),np.stack([x[i,j],y[i,j]],1),ransacReprojThreshold=.7)[0],[0,0,1]])
    m=((cv2.warpPerspective((p.max(2)>40).astype(np.uint8),H,(320,240))>0)&(c.max(2)>40)).astype(np.uint8)
    try: s,W=cv2.findTransformECC(gray(p,1),gray(c,1),(H if MODE==3 else H[:2]).astype(np.float32),MODE,(3,40,1e-5),m,3); G=np.vstack([W,[0,0,1]]) if MODE!=3 else W; good=np.abs(cv2.perspectiveTransform(Q,G.astype(np.float64))-cv2.perspectiveTransform(Q,H)).max()<2; H=G.astype(np.float64) if good else H; s=s if good else -1
    except cv2.error: s=0
    return H,float(u.mean()),float(s)
def job(v):
    cv2.setNumThreads(1); S,k=v; lo=np.load(S+'/lo.npy',mmap_mode='r')
    return (k,*solid(np.array(lo[k-1]),np.array(lo[k])))
if __name__=='__main__':
    S=sys.argv[1]; lo=np.load(S+'/lo.npy',mmap_mode='r'); K=[k for k in range(1,len(lo)) if k not in CUTS]
    with ProcessPoolExecutor(8) as x: T=list(x.map(job,[(S,k) for k in K],chunksize=16))
    M=np.full((len(lo),3,3),np.nan); q=np.zeros((len(lo),3))
    for k,H,u,s in T:
        if H is None: continue
        M[k]=H; mv=np.array([[80,60],[240,60],[240,180],[80,180]],np.float32)[None]; d=np.linalg.norm(cv2.perspectiveTransform(mv,H)[0]-mv[0],axis=1).mean(); q[k]=u,s,d
    np.savez(S+f'/rigid{MODE}.npz',M=M,q=q)
    # what's left of the change once the movement is taken out
    for a,b in((158,320),(320,430),(430,560),(560,660),(660,787),(787,957)):
        r=[]
        for k in range(a+1,b):
            if np.isnan(M[k,0,0]) or q[k,2]<.15: continue
            p,c=lo[k-1].astype(np.float32),lo[k].astype(np.float32); w=cv2.warpPerspective(p,M[k],(320,240),flags=2); lit=(cv2.erode((lo[k].max(2)>40).astype(np.uint8),np.ones((5,5),np.uint8))>0); r.append([(change(c,p,1.2)[lit]>4).mean(),(change(c,w,1.2)[lit]>4).mean(),q[k,2],np.degrees(np.arctan2(M[k,1,0],M[k,0,0])),q[k,0]])
        if r: r=np.array(r); print(f'{a}-{b}: {len(r)} moving frames, by {r[:,2].mean():.1f} px (max {r[:,2].max():.1f}), turns up to {np.abs(r[:,3]).max():.1f} degrees, follows one movement {r[:,4].mean():.0%} | changed before {r[:,0].mean():.0%}, with the movement taken out {r[:,1].mean():.0%}')
    print('refinement refused',int((q[:,1]<=0).sum()),'no movement found',[k for k in K if np.isnan(M[k,0,0])])
