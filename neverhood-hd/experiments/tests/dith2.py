from lib import *
import ctypes
from concurrent.futures import ThreadPoolExecutor
D=ctypes.CDLL(os.path.abspath('dt/pred.dll')); P=lambda a:a.ctypes.data_as(ctypes.c_void_p)
def K(rows,div): return [(x,y,w/div) for y,r in enumerate(rows) for x,w in r]
KS={'none':[],'Floyd-Steinberg':K([[(1,7)],[(-1,3),(0,5),(1,1)]],16),'false FS':K([[(1,3)],[(0,3),(1,2)]],8),'Jarvis-Judice-Ninke':K([[(1,7),(2,5)],[(-2,3),(-1,5),(0,7),(1,5),(2,3)],[(-2,1),(-1,3),(0,5),(1,3),(2,1)]],48),'Stucki':K([[(1,8),(2,4)],[(-2,2),(-1,4),(0,8),(1,4),(2,2)],[(-2,1),(-1,2),(0,4),(1,2),(2,1)]],42),'Burkes':K([[(1,8),(2,4)],[(-2,2),(-1,4),(0,8),(1,4),(2,2)]],32),'Atkinson':K([[(1,1),(2,1)],[(-1,1),(0,1),(1,1)],[(0,1)]],8),'Sierra':K([[(1,5),(2,3)],[(-2,2),(-1,4),(0,5),(1,4),(2,2)],[(-1,2),(0,3),(1,2)]],32),'Sierra lite':K([[(1,2)],[(-1,1),(0,1)]],4),'only right':K([[(1,1)]],1),'right and down':K([[(1,1)],[(0,1)]],2)}
def go(img,pal,k,serp=0,met=(1,1,1),leak=1.,lim=1e9,real=None):
    h,w=img.shape[:2]; img=np.ascontiguousarray(img,np.float32); pal=np.ascontiguousarray(pal,np.float32); out=np.zeros((h,w),np.uint8); kx=np.array([a[0] for a in k]+[0],np.int32); ky=np.array([a[1] for a in k]+[0],np.int32); kw=np.array([a[2] for a in k]+[0],np.float32); m=np.array(met,np.float32); real=None if real is None else np.ascontiguousarray(real,np.uint8)
    D.run(P(img),w,h,P(pal),len(pal),P(kx),P(ky),P(kw),len(k),serp,P(m),ctypes.c_float(leak),ctypes.c_float(lim),None if real is None else P(real),P(out)); return out
def clean(d,C): z=C[d].astype(np.float32); return cv2.GaussianBlur(z,(0,0),1.6)
FL={'normal':lambda a:a,'right to left':lambda a:a[:,::-1],'bottom up':lambda a:a[::-1],'both':lambda a:a[::-1,::-1]}
def test(d,C,show=5):
    u=np.unique(d); lut=np.zeros(256,np.uint8); lut[u]=np.arange(len(u)); r=lut[d]; pal=C[u].astype(np.float32); c=clean(d,C); g=cv2.GaussianBlur(c@np.float32([.3,.6,.1]),(0,0),2); ok=np.hypot(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1))/8<2; ok[:6]=ok[-6:]=0; ok[:,:6]=ok[:,-6:]=0; J=[]
    for n,k in KS.items():
        for f in FL:
            for s in(0,1):
                if n=='none' and (f!='normal' or s): continue
                J.append((n,f,s))
    def one(j): n,f,s=j; F=FL[f]; o=go(F(c),pal,KS[n],s,leak=.92,lim=40,real=F(r)); return float((F(o)==r)[ok].mean())
    with ThreadPoolExecutor(12) as ex: R=list(ex.map(one,J))
    Z=sorted(zip(R,J),reverse=True); print('  no method %.1f%%'%(100*[x for x,j in Z if j[0]=='none'][0]),'|',', '.join(f'{j[0]} {j[1]}{" zigzag" if j[2] else ""} {100*x:.1f}%' for x,j in Z[:show])); return Z
if __name__=='__main__':
    g=game(); d,C=blb.bitmap(g.load(0x4086520E)[1])[:2]; d,C=np.asarray(d),np.asarray(C)[:,:3].astype(np.float32); hd=cv2.resize(cv2.imread('out/room_s7.png')[...,::-1],(640,480),interpolation=cv2.INTER_AREA).astype(np.float32); u=np.unique(d); print('CHECK OF THE METHOD, on pictures I dithered myself:')
    for n,f,s in(('Floyd-Steinberg','normal',0),('Floyd-Steinberg','bottom up',1),('Stucki','normal',0),('Sierra lite','right to left',0)):
        F=FL[f]; o=F(go(F(hd+np.random.RandomState(1).randn(*hd.shape)*1.5),C[u],KS[n],s)); print(' true:',n,f,'zigzag' if s else ''); test(u[o],C,3)
    print('THE GAME:')
    for h in(0x4086520E,0x12C23307,0x50C03005,0x2800E011): d,C=blb.bitmap(g.load(h)[1])[:2]; print(f' {h:08X}'); test(np.asarray(d),np.asarray(C)[:,:3].astype(np.float32),5)
