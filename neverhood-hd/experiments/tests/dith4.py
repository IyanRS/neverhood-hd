exec(open('dith3.py').read().split("g=game()")[0]); import random,time
g=game(); T0=time.time()
def bayer(n): return np.array([[0]]) if n==1 else np.block([[4*bayer(n//2),4*bayer(n//2)+2],[4*bayer(n//2)+3,4*bayer(n//2)+1]])
def fit(d,C):
    c=hdclean(d,C); d=np.ascontiguousarray(d[:300]); c=np.ascontiguousarray(c[:300]); ok=okmask(c)
    if ok.mean()<.08: return None
    u=np.unique(d); a,va=stat(d,c,ok,C); J=[(n,sg,am) for n in KS for sg in(0,2,4,7) for am in((1.,.7,.4) if n!='none' else (1.,))]+[(f'ordered {b}',sg,am) for b in(2,4,8) for sg in(0,2) for am in(16,32)]
    def one(q):
        n,sg,am=q; i=c+np.random.RandomState(5).randn(*c.shape).astype(np.float32)*sg
        if n[:3]=='ord': b=int(n[-1]); B=(bayer(b)+.5)/b**2-.5; i=i+np.tile(B,(c.shape[0]//b+1,c.shape[1]//b+1))[:c.shape[0],:c.shape[1],None].astype(np.float32)*am; k=[]
        else: k=[(x,y,w*am) for x,y,w in KS[n]]
        o=u[go(i,C[u],k,0)]; b,vb=stat(o,c,ok,C); return float(np.sqrt(((a-b)**2).mean())+.3*abs(np.log(vb/va)))
    with ThreadPoolExecutor(10) as ex: R=list(ex.map(one,J))
    best={}
    for x,(n,s,am) in sorted(zip(R,J)): best.setdefault(n,(x,s,am))
    return a,va,ok.mean(),best
H=[0x4086520E,0x2800E011]; ents=list(g.entries); random.Random(4).shuffle(ents); n=0
for h in H+ents:
    if time.time()-T0>85 or n>=16: break
    try:
        d,C=blb.bitmap(g.load(h)[1])[:2]; d=np.ascontiguousarray(d); 
        if h in H and n>=2: continue
        if d.shape[0]<440 or d.shape[1]<600 or C is None or len(np.unique(d))<60: continue
        r=fit(d[:480,:640],np.asarray(C)[:,:3].astype(np.float32))
    except Exception as e: continue
    if r is None: continue
    n+=1; a,va,ok,b=r; B=sorted(b.items(),key=lambda t:t[1][0]); print(f'{h:08X} colors {len(np.unique(d)):3d} smooth {100*ok:.0f}% dots {va:4.1f} | right {a[0]:+.2f} below {a[6]:+.2f} diag {a[5]:+.2f} {a[7]:+.2f} 2below {a[13]:+.2f} |',' | '.join(f'{k} {x:.3f} (noise {s}, {am})' for k,(x,s,am) in B[:3]),'| FS %.3f none %.3f'%(b['Floyd-Steinberg'][0],b['none'][0]),flush=True)
