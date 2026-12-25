from lib import *
import random,glob; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
r=random.Random(9); F=sorted(glob.glob('D:/neverhood-train/data3/sculpted/*.png')); T=[]; v=[]
for q in r.sample(F,400):
    c=cv2.imread(q)[:256,:256,::-1].copy(); s=scenes.degrade(c,r,.4); f=s.astype(np.float32); E=np.linalg.norm(f-cv2.GaussianBlur(f,(0,0),2),axis=2); v.append(cv2.blur(E,(32,32))[16:-16,16:-16].max()); T.append((v[-1],s))
v=np.array(v); print('harshest 32 px part 10/50/90/99%%: %s, more than 40: %.1f%%'%(np.percentile(v,[10,50,90,99]).round(1),100*np.mean(v>40)))
T.sort(key=lambda t:-t[0]); cv2.imwrite('out/harsh.png',np.hstack([cv2.resize(T[k][1][...,::-1].astype(np.uint8),None,fx=5,fy=5,interpolation=0) for k in(0,3,7,12,20,30)]))
