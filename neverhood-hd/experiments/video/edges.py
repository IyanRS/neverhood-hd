"""Tries where the outlines should come from. edges.py OUT"""
import sys,shutil,argparse; from finish import *; sys.path.insert(0,R+'repo/neverhood-hd/tools'); from bake import upscale; D=R+'cutscenes/30090001/'
I=[87,320,465,630,930,1046,1280,1400,1550]; CROP={465:(125,0),1046:(200,40),87:(60,0),320:(150,20),1280:(60,90),1400:(100,60)}
def jag(z,o):
    """At the strong outlines of the original: change along the outline (jagged) and across it (sharp)"""
    g=cv2.cvtColor(np.clip(z,0,255).astype(np.uint8),6).astype(np.float32); s=cv2.cvtColor(cv2.resize(o,(1280,960),interpolation=2),6).astype(np.float32); s=B(s,6); sx,sy=cv2.Sobel(s,5,1,0),cv2.Sobel(s,5,0,1); a,b_,c=B(sx*sx,8),B(sx*sy,8),B(sy*sy,8); th=.5*np.arctan2(2*b_,a-c); nx,ny=np.cos(th),np.sin(th); co=np.sqrt((a-c)**2+4*b_*b_)/(a+c+1); M=(np.hypot(sx,sy)>18)&(co>.9)
    g=B(g,.8); gx,gy=cv2.Sobel(g,5,1,0)/8,cv2.Sobel(g,5,0,1)/8; return np.abs(-gx*ny+gy*nx)[M].mean(),(np.abs(gx*nx+gy*ny)[M]**2).mean()**.5
def one(i):
    cv2.setNumThreads(1); c=np.load(D+'cuts.npy'); a=max(x for x in c if x<=i); b=min(x for x in c if x>i); a2,b2=max(a,i-REACH),min(b,i+REACH+1); X=np.array(np.load(D+'cur.npy',mmap_mode='r')[a2:b2]); S=[B(f32(z),1.2) for z in X]; k=i-a2; ref,_=gather(X,S,k); return i,X[k],ref
if __name__=='__main__':
    W=sys.argv[1]+'/edges'; shutil.rmtree(W,ignore_errors=True); os.makedirs(W+'/in'); os.makedirs(W+'/up')
    with ProcessPoolExecutor(9) as x: J=list(x.map(one,I))
    for i,c,r in J: cv2.imwrite(f'{W}/in/{i}_cur.png',c); cv2.imwrite(f'{W}/in/{i}_ref.png',np.clip(r,0,255).round().astype(np.uint8))
    upscale(W,argparse.Namespace(upscaler=R+'upscaler/realesrgan-ncnn-vulkan',models=R+'repo/neverhood-hd/models'),'neverhood-x4',[f'{i}_{n}' for i in I for n in('cur','ref')]); rows=[]; Tt={}
    lo=np.load(D+'lo.npy',mmap_mode='r')
    for i,c,r in J:
        V=cv2.VideoCapture(R+'game-all/hd/videos/30090001.avi'); [V.grab() for _ in range(i+1)]; old=V.retrieve()[1]; m=cv2.imread(f'{D}png/{i:04d}.png'); hc,hr=[cv2.imread(f'{W}/up/{i}_{n}.png') for n in('cur','ref')]; s=B(f32(r),1.); e=np.sqrt(sum(cv2.Sobel(s,5,*q)**2 for q in((1,0),(0,1))).max(2))/8
        E=np.clip((e-5)/7,0,1); E=B(cv2.dilate(E,np.ones((3,3))),1.); E=cv2.resize(E,(1280,960),interpolation=1)[...,None]; md=detail(m,r); fu=md*(1-E)+detail(hr,r)*E
        Z={'before':old,'m3 (after)':md,'x4 on cur':hc,'x4 on ref':hr,'x4 outlines':fu}
        for n,z in Z.items(): Tt.setdefault(n,[]).append(jag(z,np.array(lo[i])))
        if i in CROP:
            x,y=CROP[i]; row=[np.clip(z,0,255).astype(np.uint8)[y*4:y*4+600,x*4:x*4+480].copy() for z in (np.array(lo[i]).repeat(4,0).repeat(4,1),*Z.values(),np.repeat(E*255,3,2))]
            for z,n in zip(row,('original',*Z,'mask')): cv2.putText(z,f'{n} {i}',(6,22),0,.7,(0,255,255),2)
            rows.append(np.hstack(row))
    for n,v in Tt.items(): print(f'{n:12s} jagged {np.mean(v,0)[0]:.2f} sharp {np.mean(v,0)[1]:.2f}')
    cv2.imwrite(sys.argv[1]+'/edges1.jpg',np.vstack(rows[:3])); cv2.imwrite(sys.argv[1]+'/edges2.jpg',np.vstack(rows[3:]))
