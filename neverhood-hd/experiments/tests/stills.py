import cv2,os,subprocess,time,shutil,numpy as np
from dedither import dedither
shutil.rmtree('out/in',ignore_errors=True); os.makedirs('out/in')
for n in('scene','video'):
    a=cv2.imread(f'out/up/{n}_src.png'); cv2.imwrite(f'out/in/{n}_raw.png',a); cv2.imwrite(f'out/in/{n}_dd.png',dedither(a))
E_='dl/esr/realesrgan-ncnn-vulkan.exe'
for m,d in(('realesrgan-x4plus','dl/esr/models'),('4xNomos8kSC','dl/models'),('4xLSDIRplusC','dl/models')):
    o=f'out/ai_{m}'; os.makedirs(o,exist_ok=True); t=time.time()
    r=subprocess.run([os.path.abspath(E_),'-i',os.path.abspath('out/in'),'-o',os.path.abspath(o),'-n',m,'-m',os.path.abspath(d),'-s','4','-t','256','-f','png'],capture_output=True,text=True)
    print(m,r.returncode,round(time.time()-t,1),'s',os.listdir(o),[l for l in r.stderr.splitlines() if '%' not in l][:3])
def L(p): return cv2.imread(p)
for n,bs in(('scene',[(300,170,130,90),(455,300,130,90),(130,200,130,90)]),('video',[(150,70,130,90),(40,40,130,90)])):
  for v in('raw','dd'):
    ims=[cv2.resize(L(f'out/up/{n}_src.png'),None,fx=4,fy=4,interpolation=0)]+[L(f'out/ai_{m}/{n}_{v}.png') for m in('realesrgan-x4plus','4xNomos8kSC','4xLSDIRplusC')]
    R=[np.hstack([cv2.copyMakeBorder(i[y*4:(y+h)*4,x*4:(x+w)*4],3,3,3,3,0) for i in ims]) for x,y,w,h in bs]
    cv2.imwrite(f'out/cmp_{n}_{v}.png',np.vstack(R))
