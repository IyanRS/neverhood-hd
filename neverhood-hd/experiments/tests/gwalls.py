from lib import *
import random
g=game(); E=list(g.entries); random.Random(4).shuffle(E); R=[];n=0
for h in [0x4086520E]+E:
    if n>=15: break
    try: d,C=blb.bitmap(g.load(h)[1])[:2]
    except Exception: continue
    d=np.asarray(d)
    if d.ndim!=2 or C is None or d.shape[0]<440 or d.shape[1]<600 or len(np.unique(d))<60: continue
    o=np.ascontiguousarray(np.asarray(C)[d][:480,:640,2::-1]).astype(np.uint8); q=cv2.GaussianBlur(o,(0,0),.7); e=cv2.blur(np.abs(cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(o,6).astype(np.float32),(0,0),1.5),5)),(75,75))[40:-40,40:-40]; y,x=np.unravel_index(e.argmax(),e.shape); y=min(y,400); x=min(x,560); R.append(cv2.resize(q[y:y+75,x:x+75],(300,300),interpolation=2)); n+=1
cv2.imwrite('out/gwalls.png',np.vstack([np.hstack(R[i:i+5]) for i in(0,5,10)]))
