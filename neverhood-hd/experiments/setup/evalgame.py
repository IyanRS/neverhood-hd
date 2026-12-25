import sys,os,time,glob
SCR=sys.argv[1]; sys.path[:0]=[SCR]; os.chdir(SCR)
import torch,numpy as np,cv2
sys.path.insert(0,'D:/neverhood-train'); sys.path.append('D:/neverhood-hd/repo/neverhood-hd/training'); import network as _n; from lib import *
def model(p):
    m=_n.load_compact(p).cuda().eval(); return m.half().to(memory_format=torch.channels_last)
@torch.no_grad()
def run(m,bgr,pad=8):
    a=cv2.copyMakeBorder(bgr,pad,pad,pad,pad,cv2.BORDER_REPLICATE)[...,::-1].copy(); x=torch.from_numpy(a).cuda().permute(2,0,1)[None].half()/255; o=(m(x)[0].float().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[...,::-1]; q=pad*4; return o[q:-q,q:-q].copy()
if __name__=='__main__':
    tag,ck=sys.argv[2],sys.argv[3]; g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); ix=index(); m=model(ck); room=np.ascontiguousarray(C[blb.bitmap(g.load(bake.ROOM)[1])[0]][...,::-1]); hd=run(m,room); cv2.imwrite(f'out/ft_{tag}_room.png',hd); cur=flat(L(ix[bake.ROOM,0])); n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0)
    c=lambda i,x,y,w,h:i[y*4:(y+h)*4,x*4:(x+w)*4]; O=[n4(room),cur,hd]
    cv2.imwrite(f'out/ft_{tag}_a.png',np.vstack([np.hstack([c(o,*b) for o in O]) for b in((290,172,150,85),(110,225,150,85))]))
    R=[]
    for h,f in((0x40A0C034,10),(0x40A0C034,12),(0x5420E254,0),(0x5B20C814,40),(0x5B20C814,4),(0xD122C137,70)):
        p=blb.animation(g.load(h)[1],h)[f]; s=np.pad(bake.body(p),8); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); i=bake.fill_outside(bake.clean_outline(i,np.pad(p,8)),s); u=run(m,i)[32:-32,32:-32]; al=bake.smooth_outline(bake.body(p))[...,None]; u=(u*al+np.array((110,80,160))*(1-al)).astype(np.uint8)
        a=n4(np.where((p>0)[...,None],C[p][...,::-1],(110,80,160)).astype(np.uint8)); y0=np.flatnonzero(s.any(1))[0]-8; x0=max(0,min(int(np.flatnonzero(s[y0+8:y0+20].any(0)).mean())-8-12,p.shape[1]-26)); k=np.s_[y0*4:(y0+40)*4,x0*4:(x0+26)*4]
        R.append(np.hstack([cv2.copyMakeBorder(cv2.resize(z[k],(208,320),interpolation=2 if j else 0),2,2,2,2,0) for j,z in enumerate((a,flat(L(ix[h,f])),u))]))
    cv2.imwrite(f'out/ft_{tag}_k.png',np.vstack([np.hstack(R[:3]),np.hstack(R[3:])]))
    F=[cv2.imread(f'tv/raw/{i:02d}.png') for i in range(1,21)]; TT=[cv2.imread(f'tv/tmp/{i:02d}.png') for i in range(1,21)]; [run(m,F[0]) for _ in range(3)]; torch.cuda.synchronize(); t=time.time(); U=[run(m,f) for f in F]; dt=(time.time()-t)/20; Ut=[run(m,f) for f in TT]
    G=lambda x:cv2.cvtColor(x,6).astype(np.float32); D=cv2.DISOpticalFlow_create(2); Y,X=np.mgrid[0:960,0:1280].astype(np.float32); B=[cv2.GaussianBlur(G(cv2.resize(x,(1280,960),interpolation=2)),(0,0),2).astype(np.uint8) for x in TT]; fl=[(lambda f:(X+f[...,0],Y+f[...,1]))(D.calc(B[i],B[i-1],None)) for i in range(1,20)]
    cu=[cv2.imread(f'tv/light_up/{i:02d}.png') for i in range(1,21)]; ct=[cv2.imread(f'tv/tmp_up/{i:02d}.png') for i in range(1,21)]
    for n,u in(('current',cu),('current+temporal',ct),(tag,U),(tag+'+temporal',Ut)): q=G(u[10]); print(f'{n:22s} flicker %.2f detail %.2f'%(np.mean([np.abs(G(u[i])-cv2.remap(G(u[i-1]),*fl[i-1],1))[40:-40,40:-40].mean() for i in range(1,20)]),(cv2.GaussianBlur(q,(0,0),1.)-cv2.GaussianBlur(q,(0,0),6)).std()))
    print('speed %.3f s per 320x240 frame'%dt); cv2.imwrite(f'out/ft_{tag}_v.png',np.vstack([np.hstack([c(z,*b) for z in(n4(F[10]),ct[10],U[10],Ut[10])]) for b in((40,20,120,85),(150,70,120,85))]))
