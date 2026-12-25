from blur2 import *
cv2.setNumThreads(1)
def prof(q):
    """average brightness across strong clean edges, 0 = dark side, 1 = bright side"""
    q=q.astype(np.float32)@np.float32([.3,.6,.1]); s=cv2.GaussianBlur(q,(0,0),1.2); gx=cv2.Sobel(s,5,1,0)/8; gy=cv2.Sobel(s,5,0,1)/8; m=np.hypot(gx,gy); H,W=m.shape
    if min(H,W)<48: return []
    k=np.argsort(-m[16:-16,16:-16].ravel())[:4000]; used=np.zeros_like(m,bool); out=[]; t=np.arange(-9,9.01,.5); u=np.arange(-4,4.01,.5)
    for i in k:
        y,x=divmod(int(i),W-32); y+=16; x+=16
        if used[y,x] or m[y,x]<6: continue
        used[max(0,y-6):y+7,max(0,x-6):x+7]=1; a=np.arctan2(gy[y,x],gx[y,x]); X=(x+t[None]*np.cos(a)-u[:,None]*np.sin(a)).astype(np.float32); Y=(y+t[None]*np.sin(a)+u[:,None]*np.cos(a)).astype(np.float32); P=cv2.remap(q,X,Y,1); p=P.mean(0); lo,hi=p[:9].mean(),p[-9:].mean()
        if hi-lo<35 or p[:9].std()>.05*(hi-lo) or p[-9:].std()>.05*(hi-lo): continue   # both sides must be flat further away
        out.append((p-lo)/(hi-lo))
    return out
def sharp(z,s,a): return z+(z-cv2.GaussianBlur(z,(0,0),s))*a
def work(t):
    try:
        if t[0]=='r':
            g=game(); d,C=blb.bitmap(g.load(t[1])[1])[:2]; d=np.asarray(d)
            if d.shape[0]<440 or d.shape[1]<600 or len(np.unique(d))<60: return 'GAME',[]
            return 'GAME',prof(np.asarray(C)[d][...,:3])
        z=cv2.imread(t[1])[...,::-1].astype(np.float32); s=cv2.resize(z,None,fx=.25,fy=.25,interpolation=3)
        if t[2]: big=cv2.resize(z,None,fx=.6,fy=.6,interpolation=3); s=cv2.resize(np.clip(sharp(big,1.2,t[2]),0,255),(s.shape[1],s.shape[0]),interpolation=3)   # sharpened at the camera's size, then shrunk to the game's
        s=np.clip(s+np.random.RandomState(1).randn(*s.shape)*2,0,255).astype(np.float32); pal=cv2.kmeans(s.reshape(-1,3),96,None,(3,5,1.),1,cv2.KMEANS_RANDOM_CENTERS)[2]; return f'training, camera sharpening {t[2]}',prof(dith(s,np.clip(pal,0,255)))
    except Exception: return 'error',[]
if __name__=='__main__':
    from multiprocessing import Pool
    T=time.time(); g=game(); E=list(g.entries); random.Random(4).shuffle(E); F=sorted(glob.glob('D:/neverhood-train/data3/scenes/*.png'))[:400]; J=[('r',h) for h in E[:900]]+[('t',f,b) for f in F for b in(0,1.,2.)]; random.Random(2).shuffle(J); p=Pool(3); R={}
    for k,w in p.imap_unordered(work,J,chunksize=4):
        R.setdefault(k,[]).extend(w)
        if time.time()-T>65: break
    p.terminate(); t=np.arange(-9,9.01,.5); print('average edge at distance (px):',[-4,-3,-2,-1.5,-1,0,1,1.5,2,3,4])
    for k in sorted(R):
        if not R[k]: continue
        A=np.array(R[k]); v=A.mean(0); e=A.std(0)/np.sqrt(len(A)); dk=A[:,(t>=-4)&(t<=-1.5)].min(1); br=A[:,(t>=1.5)&(t<=4)].max(1); print(f'{k:34s} {len(A):4d} edges',[round(float(v[np.abs(t-x).argmin()]),3) for x in(-4,-3,-2,-1.5,-1,0,1,1.5,2,3,4)],'+-%.3f'%e.max(),'| dips below dark %.3f, rises over bright %.3f'%(-np.median(dk),np.median(br)-1))
    sys.stdout.flush(); os._exit(0)
