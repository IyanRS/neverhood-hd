"""The skin laid over calm clay: pressed flakes and creases in patches with calm clay between them. No even noise."""
import sys,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import numpy as np,cv2
import os; CALM=float(os.environ.get('CALM','.38')); BIG=float(os.environ.get('BIG','1'))
def smooth(H,W,size,rs):
    h,w=int(H/size)+4,int(W/size)+4; a=cv2.resize(rs.randn(h,w).astype(np.float32),(int(w*size),int(h*size)),interpolation=cv2.INTER_CUBIC)[int(size):int(size)+H,int(size):int(size)+W]; return a/a.std()
def flakes(H,W,rs,count,size,flow,busy,messy,xx,yy):
    out=np.zeros((H,W),np.float32)
    for _ in range(count):
        x,y=rs.randint(W),rs.randint(H)
        if rs.rand()>busy[y,x]: continue
        long=size*np.exp(rs.randn()*.45); wide=long*rs.uniform(.25,.7); an=flow[y,x]+rs.randn()*messy; bend=rs.randn()*.45/long; q=int(long*1.7+wide*2.5); p=np.s_[max(0,y-q):y+q,max(0,x-q):x+q]; dx,dy=xx[p]-x,yy[p]-y
        u=dx*np.cos(an)+dy*np.sin(an); wob=rs.uniform(.06,.16)*wide*np.sin(u/long*rs.uniform(3,7)+rs.uniform(0,6)); v=dy*np.cos(an)-dx*np.sin(an)-bend*u*u-wob
        crisp=rs.uniform(.7,1.3); f=np.where(v>0,np.exp(-(np.maximum(v,0)/wide)**1.3),np.exp(-(v/crisp)**2))*np.clip(1.25-(np.abs(u)/long)**2.2,0,1)
        f=f*np.clip((q-np.hypot(dx,dy))/(q*.25),0,1)
        # A new flake lies on the ones below it, so they don't add up to noise
        t=out[p]; h=f*rs.uniform(.5,1.2)*size**.55*.32; out[p]=t*(1-.5*np.clip(f*2,0,1))+h if rs.rand()<.8 else t-h*.6
    return out
def layers(H,W,rs,size,flow,busy,xx,yy,count):
    """Thin layers of clay with torn edges. An edge is crisp in some places and pressed flat in others."""
    out=np.zeros((H,W),np.float32); stretch=1.9
    for _ in range(count):
        an=rs.uniform(-.5,.5)+flow.mean(); wx=xx+smooth(H,W,size*1.2,rs)*size*.35+smooth(H,W,size*.3,rs)*size*.07; wy=yy+smooth(H,W,size*1.2,rs)*size*.35+smooth(H,W,size*.3,rs)*size*.07
        u=(wx*np.cos(an)+wy*np.sin(an))/stretch; v=wy*np.cos(an)-wx*np.sin(an); n=int(np.hypot(H,W)*1.3)+200; a=cv2.remap(smooth(n,n,size,rs),(u-u.min()+40).astype(np.float32),(v-v.min()+40).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        gx,gy=cv2.Sobel(a,5,1,0)/8,cv2.Sobel(a,5,0,1)/8; d=(a-rs.uniform(-.7,.7))/np.maximum(np.hypot(gx,gy),.35/size)
        step=np.where(d>0,np.exp(-d/(size*.35)),np.exp(-(d/.9)**2)); here=np.clip(smooth(H,W,size*.55,rs)*.8+(busy-.6)*1.2,0,1.3)
        out+=step*here*size**.5*.3
    return out
def clayskin(H,W,seed=1,dense=1.):
    rs=np.random.RandomState(seed); yy,xx=np.mgrid[0:H,0:W].astype(np.float32); flow=smooth(H,W,520,rs)*.8+.5; busy=np.clip(CALM+.42*smooth(H,W,230,rs)+.2*smooth(H,W,80,rs),.04,1)
    A=H*W/1e4; big=flakes(H,W,rs,int(A*.4*dense/BIG**2),22*BIG,flow,busy,.5,xx,yy); mid=flakes(H,W,rs,int(A*3*dense/BIG**2),12*BIG,flow,busy,.7,xx,yy); small=flakes(H,W,rs,int(A*8*dense/BIG**2),6*BIG,flow,busy,.9,xx,yy)
    h=layers(H,W,rs,60*BIG,flow,busy,xx,yy,2)+layers(H,W,rs,30*BIG,flow,busy,xx,yy,3)+layers(H,W,rs,16*BIG,flow,busy,xx,yy,3)+.7*(big+mid+small)+smooth(H,W,42,rs)*.35
    return cv2.GaussianBlur(h,(0,0),.7)
def fine(h,size=30): return h-cv2.GaussianBlur(h,(0,0),size/2)
def fitted(picture,original,seed=1):
    """A skin for a finished room (BGR, 4x) and its original. Every object gets its own creases, and they fade near edges and where the clay already has detail."""
    H,W=picture.shape[:2]; small=cv2.bilateralFilter(cv2.GaussianBlur(original,(0,0),1.5),9,30,6); lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB).astype(np.float32); f=np.dstack([lab[...,0]*.25,lab[...,1:]*1.5]).reshape(-1,3)
    cv2.setRNGSeed(1); K=4; _,l,_=cv2.kmeans(f,K,None,(3,20,.5),3,cv2.KMEANS_PP_CENTERS); l=l.reshape(small.shape[:2]).astype(np.uint8); l=cv2.medianBlur(l,9); out=np.zeros((H,W),np.float32)
    for k in range(K):
        m=(l==k).astype(np.uint8); d=cv2.distanceTransform(cv2.copyMakeBorder(m,1,1,1,1,cv2.BORDER_REPLICATE),cv2.DIST_L2,5)[1:-1,1:-1]
        if m.any(): out+=fine(clayskin(H,W,seed*10+k))*np.clip(cv2.resize(d,(W,H),interpolation=cv2.INTER_LINEAR)/3.5,0,1)
    out/=np.hypot(cv2.Sobel(out,5,1,0)/8,cv2.Sobel(out,5,0,1)/8).std()/.1
    g=cv2.cvtColor(picture,6).astype(np.float32); detail=np.sqrt(cv2.GaussianBlur((g-cv2.GaussianBlur(g,(0,0),8))**2,(0,0),14))/(cv2.GaussianBlur(g,(0,0),14)+12)
    return out*np.clip(1.25-detail/.09,.12,1)
if __name__=='__main__':
    import time; t=time.time(); h=clayskin(960,1280); f=fine(h); gx,gy=cv2.Sobel(f,5,1,0)/8,cv2.Sobel(f,5,0,1)/8; print(round(time.time()-t,1),'s, slope',np.hypot(gx,gy).std()); g=np.clip(1+1.1*(-gx*.6-gy*.8),0,2); im=np.uint8(np.clip(np.array([140,120,235])*g[...,None]*.9,0,255)); cv2.imwrite(sys.argv[1],im)
