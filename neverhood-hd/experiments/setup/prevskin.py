import sys,time,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training')
import cv2,numpy as np,sculpt; from scenes import height_maps
cv2.setNumThreads(4); m=height_maps('data3'); s=int(sys.argv[2]); t=time.time(); W=[]; V=[]; g=lambda a:cv2.cvtColor(np.ascontiguousarray(a),6).astype(np.float32); bl=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
for i in range(12):
    im=cv2.resize(sculpt.render(m,576,random.Random(s+i+900000),1.0),(384,384),interpolation=3); f=g(im); c=np.sqrt(bl((bl(f,2)-bl(f,10))**2,8)); V.append(((f-bl(f,2))/(bl(f,8)+4))[c<np.median(c)].std()*100); W.append(im[...,::-1])
print('%.2f s each'%((time.time()-t)/12),'fine texture in the calm half',np.round(V,1)); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(W[k:k+4]) for k in(0,4,8)]))
