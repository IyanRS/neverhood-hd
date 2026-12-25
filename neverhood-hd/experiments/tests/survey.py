"""For every video: does a single camera movement through a still set explain what happens? CPU only, low priority."""
import json,subprocess,sys,os,numpy as np,cv2,time
from concurrent.futures import ProcessPoolExecutor
O='D:/neverhood-train/gamevid'
def frames(v):
    p=subprocess.run(['ffmpeg','-v','error','-threads','1','-i',f"{O}/{v['id']}.smk",'-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout; k=v['w']*v['h']*3; return np.frombuffer(p,np.uint8)[:len(p)//k*k].reshape(-1,v['h'],v['w'],3)
g=lambda a,s:cv2.GaussianBlur(cv2.cvtColor(a,6),(0,0),s)
def fund(p,t):
    for m in (cv2.USAC_MAGSAC,cv2.FM_RANSAC):      # MAGSAC sometimes fails inside OpenCV
        try: return cv2.findFundamentalMat(p,t,m,.5,.999,2000)
        except cv2.error: pass
    return None,None
def pair(D,a,b):
    """Masks for a against b: static (fits the camera), moving, unknown (no reliable match)"""
    H,W=a.shape[:2]; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); A,B=g(a,1.2),g(b,1.2); f=D.calc(A,B,None); r=D.calc(B,A,None); mx,my=xx+f[...,0],yy+f[...,1]; q=cv2.remap(r,mx,my,1)
    inside=(mx>2)&(mx<W-3)&(my>2)&(my<H-3); match=inside&(np.abs(f+q).max(2)<.7); look=np.abs(cv2.remap(g(b,1.8).astype(np.float32),mx,my,1)-g(a,1.8)); gx,gy=cv2.Sobel(A,5,1,0),cv2.Sobel(A,5,0,1); tex=cv2.GaussianBlur(np.hypot(gx,gy),(0,0),3)>7
    m=np.hypot(f[...,0],f[...,1]); mot=float(np.median(m[tex])) if tex.sum()>500 else 0.
    P=np.argwhere(match&tex&(look<10))
    if len(P)<300: return None
    P=P[np.random.RandomState(0).choice(len(P),min(len(P),2500),replace=False)]; p=np.float32([(x,y) for y,x in P]); t=np.float32([(mx[y,x],my[y,x]) for y,x in P])
    if mot<.12 and np.percentile(m[tex],60)<.2: geo=m<.5; kind='still'                                    # camera doesn't move
    else:
        kind='moves'; Hm,ih=cv2.findHomography(p,t,cv2.RANSAC,.8); F,iF=fund(p,t); eh=ef=0
        if Hm is not None: z=Hm@np.stack([xx.ravel(),yy.ravel(),np.ones(H*W)]); eH=np.hypot(z[0]/z[2]-mx.ravel(),z[1]/z[2]-my.ravel()).reshape(H,W); eh=ih.mean()
        if F is not None and F.shape==(3,3):
            X=np.stack([xx.ravel(),yy.ravel(),np.ones(H*W)]); Y=np.stack([mx.ravel(),my.ravel(),np.ones(H*W)]); l=F@X; l2=F.T@Y; eF=np.abs((Y*l).sum(0))/np.sqrt(l[0]**2+l[1]**2+l2[0]**2+l2[1]**2+1e-9); eF=eF.reshape(H,W); ef=iF.mean()
        if Hm is None and F is None: return None
        geo=(eH<1.0) if (Hm is not None and (F is None or eh>.92*ef)) else (eF<.7)
    known=match&tex; stat=known&geo&(look<9); mov=known&~stat; mov|=tex&inside&~match&(look>14)
    return kind,mot,stat,mov,tex
def one(v):
    try:
        cv2.setNumThreads(1)
        if sys.platform=='win32': import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
        Fr=frames(v); n=len(Fr)
        if n<12: return None
        D=cv2.DISOpticalFlow_create(2); K=np.unique(np.linspace(3,n-4,6 if v['src']=='t' else 14).astype(int)); R=[]
        for k in K:
            if np.abs(Fr[k].astype(int)-Fr[k+1]).max()==0 and k+2<n: j=k+2
            else: j=k+1
            hist=np.abs(cv2.resize(g(Fr[k],2),(16,12),interpolation=3).astype(int)-cv2.resize(g(Fr[j],2),(16,12),interpolation=3)).mean()
            if hist>30: continue
            r=pair(D,Fr[k],Fr[j])
            if r is None: continue
            kind,mot,s,m,tx=r; c=max(1,(s|m).sum()); R.append((kind=='moves',mot,float(s.sum()/c),float(s.mean()/max(tx.mean(),.01)),int(k)))
        if not R: return dict(v,ok=False)
        a=np.array([[float(x) for x in r] for r in R]); mv=a[:,0]>0; return dict(v,ok=True,n=n,moving_share=float(mv.mean()),motion=float(np.median(a[mv,1])) if mv.any() else 0.,static=float(np.mean(a[mv,2])) if mv.any() else float(np.mean(a[:,2])),usable=float(np.mean(a[mv,3])) if mv.any() else 0.,pairs=R)
    except Exception as e: return dict(v,ok=False,err=str(e)[:100])
if __name__=='__main__':
    L=[v for v in json.load(open(O+'/list.json')) if v['n']>=12]; t=time.time()
    S0=O+'/survey.jsonl'; R=[json.loads(x) for x in open(S0)] if os.path.exists(S0) else []; have={x['id'] for x in R}; L=sorted((v for v in L if v['id'] not in have),key=lambda v:(v['src']!='t',v['n']))
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(3) as ex, open(S0,'a') as out:
        for q in as_completed([ex.submit(one,v) for v in L]):
            x=q.result()
            if x: R.append(x); out.write(json.dumps(x)+'\n'); out.flush()
    json.dump(R,open(O+'/survey.json','w')); G=[r for r in R if r['ok']]; print(len(R),'videos',len(G),'measured',round(time.time()-t),'s errors',{r.get('err') for r in R if not r['ok']})
    for s,n in(('t','walks/turns'),('c','cutscenes')):
        S=[r for r in G if r['src']==s]; print(n,len(S),'| camera moves in most of it:',sum(r['moving_share']>.6 for r in S),'| of those, >=85% still set:',sum(r['moving_share']>.6 and r['static']>=.85 for r in S),'| 60-85%:',sum(r['moving_share']>.6 and .6<=r['static']<.85 for r in S),'| <60%:',sum(r['moving_share']>.6 and r['static']<.6 for r in S))
        M=[r for r in S if r['moving_share']>.6]; print('   motion px/frame quartiles',np.percentile([r['motion'] for r in M],[10,25,50,75,90]).round(2) if M else '-','| frames in good ones',sum(r['n'] for r in M if r['static']>=.85),'of',sum(r['n'] for r in S))
