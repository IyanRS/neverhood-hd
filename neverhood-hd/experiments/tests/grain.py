from lib import *
import subprocess
g=game(); m,C=blb.bitmap(g.load(bake.ROOM)[1]); a=np.ascontiguousarray(C[m][...,::-1])
def dd(a,r,s,t,gb): return bake.dedither(a,r,s,t,gb)
def dir_(a):  # average only across the dots, along the locally smoothest direction kept by a wider guide
    return bake.dedither(bake.dedither(a,1,.9,12,1.2),1,.9,7,.9)
V={'now':cv2.addWeighted(a,.5,dd(a,1,.9,7,.9),.5,0),'full':dd(a,1,.9,7,.9),'wide':dd(a,2,1.1,6,1.1),'two':dir_(a),'wide85':cv2.addWeighted(a,.15,dd(a,2,1.1,7,1.2),.85,0)}
shutil.rmtree('gi',ignore_errors=True); os.makedirs('gi')
for k,v in V.items(): cv2.imwrite(f'gi/{k}.png',v)
# temporal: motion compensated average of neighbouring video frames before upscaling
shutil.rmtree('tv',ignore_errors=True); os.makedirs('tv/raw'); subprocess.run(['ffmpeg','-v','error','-y','-ss','2','-i','out/vid/000C4145.smk','-frames:v','20','tv/raw/%02d.png'],check=True)
F=[cv2.imread(f'tv/raw/{i:02d}.png') for i in range(1,21)]; S=[cv2.GaussianBlur(cv2.cvtColor(f,6),(0,0),1.2) for f in F]; D=cv2.DISOpticalFlow_create(2); H,W=S[0].shape; yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
B=[cv2.GaussianBlur(f,(0,0),1.2).astype(np.float32) for f in F]
def tmp(i,R=3):
    n=F[i].astype(np.float32); w=np.ones((H,W,1),np.float32)
    for j in range(max(0,i-R),min(len(F),i+R+1)):
        if j==i: continue
        f=D.calc(S[i],S[j],None); mx,my=xx+f[...,0],yy+f[...,1]; q=cv2.remap(F[j],mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); qb=cv2.remap(B[j],mx,my,1,borderMode=cv2.BORDER_REPLICATE)
        e=np.exp(-((qb-B[i])**2).sum(2,keepdims=True)/(2*14**2)); n+=e*q; w+=e
    return (n/w).round().astype(np.uint8)
t=time.time(); TT=[tmp(i) for i in range(20)]; print('temporal filter %.3f s/frame'%((time.time()-t)/20))
os.makedirs('tv/tmp'); os.makedirs('tv/light')
for i in range(20): cv2.imwrite(f'tv/tmp/{i+1:02d}.png',TT[i]); cv2.imwrite(f'tv/light/{i+1:02d}.png',bake.soften(F[i]))
print('gpu',round(up('gi','go'),1))
for v in('raw','light','tmp'): print(v,round(up(f'tv/{v}',f'tv/{v}_up'),1))
shutil.rmtree('tv/fast_up',ignore_errors=True); up('tv/tmp','tv/fast_up','realesr-animevideov3','dl/esr/models')
near=cv2.resize(a,None,fx=4,fy=4,interpolation=0); O=[near]+[cv2.imread(f'go/{k}.png') for k in V]
c=lambda i,x,y,w,h:i[y*4:(y+h)*4,x*4:(x+w)*4]
rows=[np.hstack([c(o,*b) for o in O]) for b in((297,172,80,75),(120,235,80,60),(330,240,80,60))]
for j,k in enumerate(['original']+list(V)): cv2.putText(rows[0],k,(j*320+6,24),0,.7,(255,255,255),2)
cv2.imwrite('out/grain.png',np.vstack(rows))
# flicker
G=lambda x:cv2.cvtColor(x,6).astype(np.float32); fl=[]; Y,X=np.mgrid[0:960,0:1280].astype(np.float32)
for i in range(1,20):
    f=D.calc(cv2.GaussianBlur(G(cv2.resize(TT[i],(1280,960),interpolation=2)),(0,0),2).astype(np.uint8),cv2.GaussianBlur(G(cv2.resize(TT[i-1],(1280,960),interpolation=2)),(0,0),2).astype(np.uint8),None); fl.append((X+f[...,0],Y+f[...,1]))
for v in('plain','raw_up','light_up','tmp_up','fast_up'):
    U=[cv2.resize(F[i],(1280,960),interpolation=2) if v=='plain' else cv2.imread(f'tv/{v}/{i+1:02d}.png') for i in range(20)]
    e=np.mean([np.abs(G(U[i])-cv2.remap(G(U[i-1]),*fl[i-1],1))[40:-40,40:-40].mean() for i in range(1,20)]); q=G(U[10]); print(f'{v:9s} flicker {e:.2f}  mid detail {(cv2.GaussianBlur(q,(0,0),1.5)-cv2.GaussianBlur(q,(0,0),6)).std():.2f}')
k=[c(cv2.imread(f'tv/{v}/11.png'),*b) if v!='o' else c(cv2.resize(F[10],None,fx=4,fy=4,interpolation=0),*b) for b in((40,20,120,85),(150,70,120,85)) for v in('o','light_up','tmp_up','fast_up')]
cv2.imwrite('out/temporal.png',np.vstack([np.hstack(k[:4]),np.hstack(k[4:])]))
