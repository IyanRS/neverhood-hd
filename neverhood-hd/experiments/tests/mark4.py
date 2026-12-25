from lib import *
g=game(); d,C=blb.bitmap(g.load(bake.ROOM)[1])[:2]; o=np.ascontiguousarray(C[d][...,::-1]).copy(); n=cv2.imread('out/room_s7.png').astype(np.float32); t=cv2.imread('out/r_Two_models.png').astype(np.float32)
G=lambda z:cv2.cvtColor(z.astype(np.float32),6); hp=lambda q:q-cv2.GaussianBlur(q,(0,0),3)
def lines(n,t):
    """takes what the second model draws only where it forms lines and edges, not where it's grain without a direction"""
    l=np.log(cv2.GaussianBlur(G(t),(0,0),1.0)+20); gx,gy=cv2.Sobel(l,5,1,0)/8,cv2.Sobel(l,5,0,1)/8; b=lambda z:cv2.GaussianBlur(z,(0,0),4)
    a,c,m=b(gx*gx),b(gy*gy),b(gx*gy); D=np.sqrt((a-c)**2+4*m*m); big=(a+c+D)/2; small=(a+c-D)/2
    coh=(np.sqrt(big)-np.sqrt(np.maximum(small,0)))      # strength of the common direction above the grain
    k=np.clip((coh-.0022)/.0045,0,1); k=cv2.GaussianBlur(k,(0,0),2)[...,None]
    soft=cv2.bilateralFilter(t,9,9,3)                      # the rest of its grain
    q=n+(soft-n)*k; e=cv2.GaussianBlur(cv2.resize(n-q,(640,480),interpolation=3),(0,0),2); return np.clip(q+cv2.resize(e,(2560,1920),interpolation=2),0,255).astype(np.uint8),k[...,0]
v,k=lines(n,t); cv2.imwrite('out/room_two.png',v); print('used on %.0f%% of the room'%(100*(k>.5).mean()))
for s,z in(('Now',n),('Two models',t),('Without grain',v)): q=hp(G(z)); print(f'{s:14s} grain: flat wall {q[1230:1350,1700:1850].std():.2f}, dark wall {q[300:420,100:250].std():.2f}, window frame {q[1060:1180,1190:1280].std():.2f} | folds {q[1200:1360,870:1000].std():.2f}')
R=[]
for y,x in((1040,870),(1040,480),(300,60),(720,2060)): c=np.s_[y:y+320,x:x+440]; R.append(np.hstack([cv2.copyMakeBorder(z[c].astype(np.uint8),2,2,2,2,0) for z in(cv2.resize(o,None,fx=4,fy=4,interpolation=0),n,t,v)]))
for j,s in enumerate(('Original','Now','Two models','Two models, no grain')): cv2.putText(R[0],s,(j*444+10,30),0,.85,(255,255,255),2)
cv2.imwrite('out/mark4.png',np.vstack(R)); cv2.imwrite('out/room-now-vs-two.png',np.hstack([z[640:1640,480:1440].astype(np.uint8) for z in(n,v)]))
