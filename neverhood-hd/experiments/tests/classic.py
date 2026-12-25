import cv2,numpy as np,os,time
os.makedirs('out/up',exist_ok=True)
def ded(a):  # edge-aware removal of palette dithering
    g=cv2.fastNlMeansDenoisingColored(a,None,4,8,3,15)
    return g
def up(a,n=4): return cv2.resize(a,None,fx=n,fy=n,interpolation=cv2.INTER_LANCZOS4)
def sharp(a,s,k): 
    f=a.astype(np.float32); return np.clip(f+k*(f-cv2.GaussianBlur(f,(0,0),s)),0,255).astype(np.uint8)
import subprocess
subprocess.run(['ffmpeg','-v','error','-y','-ss','2','-i','out/vid/000C4145.smk','-frames:v','1','out/vid/frame.png'],check=True)
k=cv2.imread('out/klay/5B20C814_40.png',-1); m=k[...,3]>0
green=(k[...,1]>200)&(k[...,0]<60)&(k[...,2]<60); print('shadow px',green.sum())
k[green,3]=0; bg=cv2.imread('out/room/bg.png')
# composite Klaymen in the room, shadow darkened, for a like-for-like scene
s=bg.copy(); H,W=k.shape[:2]; x,y=430,462-H; r=s[y:y+H,x:x+W]; r[green]=(r[green]*.55).astype(np.uint8); r[k[...,3]>0]=k[k[...,3]>0][:,:3]
cv2.imwrite('out/up/scene_src.png',s); cv2.imwrite('out/up/video_src.png',cv2.imread('out/vid/frame.png'))
for n in('scene','video'):
    a=cv2.imread(f'out/up/{n}_src.png'); t=time.time()
    cv2.imwrite(f'out/up/{n}_nearest.png',cv2.resize(a,None,fx=4,fy=4,interpolation=0))
    cv2.imwrite(f'out/up/{n}_lanczos.png',up(a))
    cv2.imwrite(f'out/up/{n}_dedither.png',sharp(up(ded(a)),2.5,.9)); print(n,a.shape,round(time.time()-t,2))
def crop(n,b,ms=('nearest','lanczos','dedither')):
    x,y,w,h=[v*4 for v in b]; return np.hstack([cv2.copyMakeBorder(cv2.imread(f'out/up/{n}_{q}.png')[y:y+h,x:x+w],4,4,4,4,0) for q in ms])
R=[crop('scene',(300,170,130,90)),crop('scene',(455,300,130,90)),crop('video',(150,70,130,90))]
cv2.imwrite('out/compare_classic.png',np.vstack(R))
