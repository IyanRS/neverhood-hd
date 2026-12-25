import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0]); from concurrent.futures import ThreadPoolExecutor
import ctypes; D=ctypes.CDLL(os.path.abspath('dt/pred.dll')); P=lambda a:a.ctypes.data_as(ctypes.c_void_p)
exec('def K'+open('dith2.py').read().split('if __name__')[0].split('def K',1)[1])
m=model('D:/neverhood-train/runs/s7.pth')
def hdclean(d,C): return cv2.resize(run(m,np.ascontiguousarray(C[d][...,::-1].astype(np.uint8)))[...,::-1].astype(np.float32),(d.shape[1],d.shape[0]),interpolation=cv2.INTER_AREA)
W=np.float32([.3,.6,.1])
def okmask(c):
    g=cv2.GaussianBlur(c@W,(0,0),2); k=np.hypot(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1))/8<1.2; k=cv2.erode(k.astype(np.uint8),np.ones((3,3)))>0; k[:8]=k[-8:]=0; k[:,:8]=k[:,-8:]=0; return k
def stat(o,c,ok,C):
    """how neighboring dots depend on each other: the fingerprint"""
    e=C[o]-c; e=e-cv2.GaussianBlur(e,(0,0),3); ys,xs=np.nonzero(ok); v=(e[ys,xs]**2).sum(1).mean(); return np.array([(e[ys,xs]*e[ys+dy,xs+dx]).sum(1).mean()/v for dy in range(4) for dx in range(-3,4) if dy or dx>0]),np.sqrt(v)
def variants():
    for n in KS:
        for f in FL:
            for s in(0,1):
                if n=='none' and (f!='normal' or s): continue
                yield n,f,s
def follow(d,C,c,ok):
    u=np.unique(d); lut=np.zeros(256,np.uint8); lut[u]=np.arange(len(u)); r=lut[d]; J=list(variants())
    def one(j): F=FL[j[1]]; return float((F(go(F(c),C[u],KS[j[0]],j[2],leak=.95,lim=40,real=F(r)))==r)[ok].mean())
    with ThreadPoolExecutor(10) as ex: R=list(ex.map(one,J))
    return sorted(zip([100*x for x in R],J),reverse=True)
def finger(d,C,c,ok):
    u=np.unique(d); a,va=stat(d,c,ok,C); J=[(j,n,am) for j in variants() for n in(0,2,4,7) for am in(1.,.75)]
    def one(q):
        (n,f,s),sg,am=q; F=FL[f]; k=[(x,y,w*am) for x,y,w in KS[n]]; i=c+np.random.RandomState(5).randn(*c.shape).astype(np.float32)*sg; o=u[F(go(F(i),C[u],k,s))]; b,vb=stat(o,c,ok,C); return float(np.sqrt(((a-b)**2).mean())+.3*abs(np.log(vb/va)))
    with ThreadPoolExecutor(10) as ex: R=list(ex.map(one,J))
    return sorted(zip(R,J),key=lambda t:t[0]),a,va
def report(d,C,crop=None):
    c=hdclean(d,C); 
    if crop: d,c=d[crop],c[crop]; d=np.ascontiguousarray(d); c=np.ascontiguousarray(c)
    ok=okmask(c); A=follow(d,C,c,ok); no=[x for x,j in A if j[0]=='none'][0]; nm=lambda j:f'{j[0]}, {j[1]}{", zigzag" if j[2] else ""}'; print('   follow  : without %.1f%% |'%no,' | '.join(f'{nm(j)} {x:.1f}%' for x,j in A[:4])); B,a,va=finger(d,C,c,ok); print('   pattern :',' | '.join(f'{nm(j)}, noise {n}, amount {am}: {x:.3f}' for x,(j,n,am) in B[:4]),'| none %.3f'%min(x for x,q in B if q[0][0]=='none')); print('   dots: strength %.1f, right %.2f, below %.2f, below right %.2f, below left %.2f, 2 right %.2f, 2 below %.2f'%(va,a[0],a[6],a[7],a[5],a[1],a[13]),flush=True)
g=game()
if __name__=='__main__':
    d,C=blb.bitmap(g.load(0x4086520E)[1])[:2]; d,C=np.asarray(d),np.asarray(C)[:,:3].astype(np.float32); hd=hdclean(d,C); u=np.unique(d); cr=np.s_[0:300,0:640]; print('CHECK, dithered by me with noise 3:')
    for n,f,s in(('Floyd-Steinberg','normal',0),('Floyd-Steinberg','bottom up',1),('Stucki','normal',0),('Sierra lite','right to left',0)):
        F=FL[f]; o=np.ascontiguousarray(u[F(go(F(hd+np.random.RandomState(1).randn(*hd.shape).astype(np.float32)*3),C[u],KS[n],s))]).astype(np.uint8); print('  true:',n,f,'zigzag' if s else ''); report(o,C,cr)
    print('GAME')
    for h in(0x4086520E,0x12C23307,0x50C03005,0x2800E011): d,C=blb.bitmap(g.load(h)[1])[:2]; print(f'  {h:08X}'); report(np.ascontiguousarray(d),np.asarray(C)[:,:3].astype(np.float32),cr)
