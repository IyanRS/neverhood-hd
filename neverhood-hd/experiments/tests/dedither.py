import numpy as np,cv2
def dedither(a,r=2,ss=1.3,sr=9.0,g=0.9,it=2):
    """Joint bilateral: weights come from a blurred guide, so 1px dot patterns average out but edges stay."""
    f=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(np.float32); out=f
    for _ in range(it):
        G=cv2.GaussianBlur(out,(0,0),g); P=cv2.copyMakeBorder(out,r,r,r,r,cv2.BORDER_REFLECT); Q=cv2.copyMakeBorder(G,r,r,r,r,cv2.BORDER_REFLECT)
        num=np.zeros_like(f);den=np.zeros(f.shape[:2]+(1,),np.float32);H,W=f.shape[:2]
        for dy in range(-r,r+1):
            for dx in range(-r,r+1):
                q=Q[r+dy:r+dy+H,r+dx:r+dx+W];p=P[r+dy:r+dy+H,r+dx:r+dx+W]
                w=np.exp(-(dx*dx+dy*dy)/(2*ss*ss)-((q-G)**2).sum(2,keepdims=True)/(2*sr*sr)); num+=w*p;den+=w
        out=num/den
    return cv2.cvtColor(np.clip(out,0,255).round().astype(np.uint8),cv2.COLOR_LAB2BGR)
