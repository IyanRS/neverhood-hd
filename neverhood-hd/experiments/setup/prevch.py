import sys,time; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training')
import cv2,numpy as np,characters as c; from scenes import height_maps
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); m=height_maps('data3'); s=int(sys.argv[2]); t=time.time(); W=[]
for i in range(18):
    im,a=c.picture(m,s+i); a=a[...,None]/255.; W.append((im[...,::-1]*a+np.array((110,80,160))*(1-a)).astype(np.uint8)[::1,::1])
print('%.2f s each'%((time.time()-t)/18)); o=np.vstack([np.hstack(W[k:k+6]) for k in(0,6,12)]); cv2.imwrite(sys.argv[1],cv2.resize(o,None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA))
