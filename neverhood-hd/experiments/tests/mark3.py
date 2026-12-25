from lib import *
import time
g=game(); d,C=blb.bitmap(g.load(bake.ROOM)[1])[:2]; o=np.ascontiguousarray(C[d][...,::-1]).copy(); one=cv2.imread('out/room_s7.png'); ar=lambda z,k:cv2.resize(z,None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA)
shutil.rmtree('tmpr',ignore_errors=True); os.makedirs('tmpr/in'); pad=lambda z:cv2.copyMakeBorder(z,8,8,8,8,cv2.BORDER_REPLICATE)
cv2.imwrite('tmpr/in/clean.png',pad(ar(one,4))); t=up(os.path.abspath('tmpr/in'),os.path.abspath('tmpr/a'),model='4xNomos8kSC'); print('whole room at the original size: %.0f s'%t)
os.remove('tmpr/in/clean.png'); cv2.imwrite('tmpr/in/mid.png',pad(cv2.resize(one,None,fx=.375,fy=.375,interpolation=3))); t=up(os.path.abspath('tmpr/in'),os.path.abspath('tmpr/b'),model='4xNomos8kSC'); print('1.5 times larger: %.0f s'%t)
A=cv2.imread('tmpr/a/clean.png')[32:-32,32:-32]; B=cv2.resize(cv2.imread('tmpr/b/mid.png')[32:-32,32:-32],(2560,1920),interpolation=3)
def true(z,s=2.0):  # keep the original's light and colors
    e=cv2.GaussianBlur(ar(one,4).astype(np.float32)-ar(z,4).astype(np.float32),(0,0),s); return np.clip(z+cv2.resize(e,(2560,1920),interpolation=3),0,255).astype(np.uint8)
V={'Now':one,'Two models':true(A),'Two models, gentler':true(B)}; V['Half and half']=((V['Two models'].astype(np.float32)+one)/2).astype(np.uint8)
G=lambda z:cv2.cvtColor(z,6).astype(np.float32); hp=lambda q:q-cv2.GaussianBlur(q,(0,0),3)
for k,v in V.items(): cv2.imwrite('out/r_'+k.replace(' ','_').replace(',','')+'.png',v); print(f'{k:22s} grain: flat wall {hp(G(v))[1230:1350,1700:1850].std():.2f}, dark wall {hp(G(v))[300:420,100:250].std():.2f} | difference to the original at its size {np.abs(cv2.GaussianBlur(ar(v,4).astype(np.float32),(0,0),1.5)-cv2.GaussianBlur(o.astype(np.float32),(0,0),1.5)).mean():.2f}')
R=[]
for y,x in((1040,870),(1040,480),(380,900),(720,2060),(1080,1130)): c=np.s_[y:y+320,x:x+440]; R.append(np.hstack([cv2.copyMakeBorder(z[c],2,2,2,2,0) for z in(cv2.resize(o,None,fx=4,fy=4,interpolation=0),V['Now'],V['Two models'],V['Two models, gentler'])]))
for j,s in enumerate(('Original','Now','Two models','Two models, gentler')): cv2.putText(R[0],s,(j*444+10,30),0,.85,(255,255,255),2)
cv2.imwrite('out/mark3.png',np.vstack(R))
