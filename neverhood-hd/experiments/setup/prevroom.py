import sys,time,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training')
import cv2,numpy as np,rooms; from scenes import height_maps; from concurrent.futures import ProcessPoolExecutor
def one(s):
    cv2.setNumThreads(1); m=height_maps('D:/neverhood-train/data3'); t=time.time(); im=rooms.render(m,576,random.Random(s+1700000)); return cv2.resize(im,(384,384),interpolation=3)[...,::-1],time.time()-t
if __name__=='__main__':
    s=int(sys.argv[2])
    with ProcessPoolExecutor(6) as p: q=list(p.map(one,range(s,s+16)))
    print('%.1f s each'%np.mean([x[1] for x in q])); W=[x[0] for x in q]; cv2.imwrite(sys.argv[1],cv2.resize(np.vstack([np.hstack(W[k:k+4]) for k in(0,4,8,12)]),None,fx=.95,fy=.95,interpolation=3))
