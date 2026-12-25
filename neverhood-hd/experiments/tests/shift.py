from lib import *
g=game(); m,C=blb.bitmap(g.load(bake.ROOM)[1]); a=np.ascontiguousarray(C[m][...,::-1]); ix=index(); o=cv2.cvtColor(cv2.resize(a,None,fx=4,fy=4,interpolation=0),6).astype(np.float32); W=cv2.createHanningWindow((640,640),5)
def meas(hd,n):
    h=cv2.cvtColor(hd,6).astype(np.float32); R=[]
    for y in range(0,1920-640+1,320):
        for x in range(0,2560-640+1,320):
            b=lambda z:cv2.GaussianBlur(z,(0,0),4)[y:y+640,x:x+640]; p,q=b(o),b(h)
            if p.std()<8: continue
            R.append(cv2.phaseCorrelate(p-p.mean(),q-q.mean(),W)[0])
    R=np.array(R); print(f'{n:28s} shift in HD pixels: right {np.median(R[:,0]):+.2f} down {np.median(R[:,1]):+.2f}  (1 original pixel = 4) spread {R.std(0).round(2)}')
meas(L(ix[bake.ROOM,0])[...,:3],'installed art'); meas(cv2.resize(a,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),'plain enlargement'); 
for d in('D:/neverhood-hd/game/hd-small1','D:/neverhood-hd/game/hd-heavy'):
    if os.path.exists(d): meas(L(index(d)[bake.ROOM,0],d)[...,:3],d)
