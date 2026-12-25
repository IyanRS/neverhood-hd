exec(open('hp2.py').read().split("V={'Now'")[0].replace('import *; from','import *\nfrom'))
def follow(mask,far=1.8,near=.9,lo=45,hi=80,reach=3):
    P=4; m=np.pad(mask,P).astype(np.uint8); H,W=m.shape; Z=8; SS=4      # step along the outline: 1/8 pixel
    big=m.repeat(Z,0).repeat(Z,1); cs,_=cv2.findContours(big,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); F=[]
    for c in cs:
        q=c[:,0].astype(np.float64); d=np.hypot(*(np.roll(q,-1,0)-q).T); s=np.r_[0,np.cumsum(d)]; n=max(8,int(s[-1])); t=np.linspace(0,s[-1],n,endpoint=False); q=np.stack([np.interp(t,s,np.r_[q[:,i],q[0,i]]) for i in(0,1)],1)
        f=np.fft.fftfreq(n)[:,None]; sm=lambda a,sg:np.fft.ifft(np.fft.fft(a,axis=0)*np.exp(-2*(np.pi*f*sg*Z)**2),axis=0).real
        if n<Z*14: F.append(sm(q,.5)); continue          # tiny
        a=sm(q,.8); r=int(reach*Z); u,v=a-np.roll(a,r,0),np.roll(a,-r,0)-a; ang=np.degrees(np.abs(np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(1)))); w=np.clip((ang-lo)/(hi-lo),0,1)[:,None]; w=np.clip(sm(w,.7),0,1); F.append(sm(q,far)*(1-w)+sm(q,near)*w)
    out=np.zeros((H*4*SS,W*4*SS),np.uint8); k=4*SS/Z; cv2.fillPoly(out,[np.round(((x+.5)*k-.5)*16).astype(np.int32) for x in F],255,shift=4); out=cv2.resize(out,(W*4,H*4),interpolation=cv2.INTER_AREA).astype(np.float32)/255; out=cv2.GaussianBlur(out,(0,0),.6); return out[P*4:-P*4,P*4:-P*4]
V={'Now':lambda k:bake.smooth_outline(k),'near .9':lambda k:follow(k),'near .6':lambda k:follow(k,1.8,.6),'far 2.5':lambda k:follow(k,2.5,.7)}
src=open('hp2.py').read(); exec("R=[]; Q=[]"+src.split("R=[]; Q=[]")[1].replace("up=cv2.imread(f'D:/neverhood-train/s7work/up/x.png'); ",'').replace('hp2','hp3'))
