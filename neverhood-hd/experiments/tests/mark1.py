from lib import *
u=cv2.imread('out/room_s7.png'); P=r'D:/neverhood-scratch/images'
t=cv2.imread(P+r'\10.png'); print('attached',t.shape,cv2.imread(P+r'\11.png').shape); best=[]
f=lambda z:cv2.GaussianBlur(z,(0,0),1.5)
for s in np.arange(.25,1.55,.05):
    for z,n in((u,'now'),):
        q=f(cv2.resize(z,None,fx=s,fy=s,interpolation=3)); 
        if q.shape[0]<t.shape[0]: continue
        r=cv2.matchTemplate(q,f(t),cv2.TM_CCOEFF_NORMED); _,v,_,(x,y)=cv2.minMaxLoc(r); best.append((round(v,3),round(float(s),2),x,y))
best.sort(reverse=True); print(best[:4]); v,s,x,y=best[0]; print('in the HD room: x %d-%d, y %d-%d'%(x/s,(x+t.shape[1])/s,y/s,(y+t.shape[0])/s))
