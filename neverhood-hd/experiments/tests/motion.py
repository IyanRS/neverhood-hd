import cv2,os,subprocess,time,shutil,glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import distance_transform_edt as edt
from dedither import dedither
N=24
def light(a): return cv2.addWeighted(a,.5,dedither(a,r=1,ss=.9,sr=7,it=1),.5,0)
def split(p):
    k=cv2.imread(p,-1); g=(k[...,1]>200)&(k[...,0]<60)&(k[...,2]<60); m=(k[...,3]>0)&~g
    k=cv2.copyMakeBorder(k,8,8,8,8,0); m=np.pad(m,8); g=np.pad(g,8)
    ix=edt(~m,return_indices=True)[1]; return k[...,:3][ix[0],ix[1]],m,g   # extend edge colours outward: no halo
def ups(m): return np.clip((cv2.resize(cv2.GaussianBlur(m.astype(np.float32),(0,0),.7),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)-.5)*3+.5,0,1)[...,None]
M={'esrgan':('realesrgan-x4plus','dl/esr/models'),'nomos':('4xNomos8kSC','dl/models')}
def main():
    shutil.rmtree('out/mo',ignore_errors=True)
    for v in('raw','light'): os.makedirs(f'out/mo/in_{v}')
    subprocess.run(['ffmpeg','-v','error','-y','-ss','2','-i','out/vid/000C4145.smk','-frames:v',str(N),'out/mo/v_%02d.png'],check=True)
    src={f'v_{i:02d}':cv2.imread(f'out/mo/v_{i+1:02d}.png') for i in range(N)}
    ks=[split(f'out/klay/5B20C814_{i:02d}.png') for i in range(30,30+N)]
    src|={f'k_{i:02d}':k[0] for i,k in enumerate(ks)}; src['bg']=cv2.imread('out/room/bg.png'); src['still']=cv2.imread('out/up/scene_src.png')
    with ProcessPoolExecutor(6) as ex: li=dict(zip(src,ex.map(light,src.values())))
    for n in src: cv2.imwrite(f'out/mo/in_raw/{n}.png',src[n]); cv2.imwrite(f'out/mo/in_light/{n}.png',li[n])
    for m,(n,d) in M.items():
        for v in('raw','light'):
            t=time.time(); o=os.path.abspath(f'out/mo/{m}_{v}'); os.makedirs(o)
            subprocess.run([os.path.abspath('dl/esr/realesrgan-ncnn-vulkan.exe'),'-i',os.path.abspath(f'out/mo/in_{v}'),'-o',o,'-n',n,'-m',os.path.abspath(d),'-s','4','-t','256'],capture_output=True,check=True); print(m,v,round(time.time()-t,1),'s',len(os.listdir(o)))
    G=lambda a:cv2.cvtColor(a,6).astype(np.float32)
    cols={'smooth':{n:cv2.resize(a,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for n,a in src.items()}}
    for m in M:
        for v in('raw','light'): cols[f'{m}_{v}']={n:cv2.imread(f'out/mo/{m}_{v}/{n}.png') for n in src}
    H,W=960,1280; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); fl=[]
    for i in range(1,N):
        a,b=[cv2.GaussianBlur(cv2.cvtColor(cols['smooth'][f'v_{j:02d}'],6),(0,0),3) for j in(i,i-1)]; fl.append(cv2.calcOpticalFlowFarneback(a,b,None,.5,4,31,3,7,1.5,0))
    print('flicker = frame-to-frame change; texture = fine detail strength (video | Klaymen parts where source is unchanged)')
    for c,s in cols.items():
        w=[np.abs(G(s[f'v_{i:02d}'])-cv2.remap(G(s[f'v_{i-1:02d}']),xx+fl[i-1][...,0],yy+fl[i-1][...,1],1))[40:-40,40:-40].mean() for i in range(1,N)]
        k=[]
        for i in range(1,N):
            A,B=ks[i],ks[i-1]
            if A[0].shape!=B[0].shape: continue
            st=cv2.erode((np.abs(A[0].astype(int)-B[0]).max(2)==0).astype(np.uint8)*(A[1]&B[1]).astype(np.uint8),np.ones((5,5)))
            st=cv2.resize(st,None,fx=4,fy=4,interpolation=0)>0
            if st.sum()>500: k.append(np.abs(G(s[f'k_{i:02d}'])-G(s[f'k_{i-1:02d}']))[st].mean())
        hf=lambda a:(G(a)-cv2.GaussianBlur(G(a),(0,0),2)).std()
        print(f'{c:13s} video flicker {np.mean(w):.2f} texture {np.mean([hf(s[f"v_{i:02d}"]) for i in range(0,N,6)]):.2f} | klaymen still-area flicker {np.mean(k) if k else -1:.2f} (n={len(k)}) | room texture {hf(s["bg"]):.2f}')
    names=list(cols); x0,y0=1560,1000
    vw={t:subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',sz,'-r','12','-i','-','-vf','format=yuv420p','-crf','14',f'out/{t}.mp4'],stdin=subprocess.PIPE) for t,sz in(('klaymen_motion','1920x740'),('video_motion','1920x480'))}
    for rep in range(3):
        for i in range(N):
            R=[];V=[]
            for c in('smooth','esrgan_light','nomos_light'):
                f=cols[c][f'k_{i:02d}'].astype(np.float32); a,g=ups(ks[i][1]),ups(ks[i][2]); h,w=f.shape[:2]
                B=cols[c]['bg'][1880-740:1880,1500:2140].astype(np.float32); y=740-h-10;x=(640-w)//2; ys=max(0,-y); r=B[y+ys:y+h,x:x+w]
                r[:]=(r*(1-.45*g[ys:]))*(1-a[ys:])+f[ys:]*a[ys:]; R.append(B.astype(np.uint8)); V.append(cv2.resize(cols[c][f'v_{i:02d}'],(640,480),interpolation=3))
            A=np.hstack(R); vw['klaymen_motion'].stdin.write(A.tobytes()); vw['video_motion'].stdin.write(np.hstack(V).tobytes())
            if rep==0 and i==10: cv2.imwrite('out/mo_k.png',A)
    for p in vw.values(): p.stdin.close(); p.wait()
    def cr(a,b): x,y,w,h=[4*q for q in b]; return cv2.copyMakeBorder(a[y:y+h,x:x+w],3,3,3,3,0)
    near=cv2.resize(src['still'],None,fx=4,fy=4,interpolation=0)
    cv2.imwrite('out/cmp_light.png',np.vstack([np.hstack([cr(near,b)]+[cr(cols[c]['still'],b) for c in('esrgan_light','nomos_raw','nomos_light')]) for b in((300,170,130,90),(455,300,130,90),(130,200,130,90))]))
if __name__=='__main__': main()
