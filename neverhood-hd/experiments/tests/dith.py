from lib import *
import ctypes
D=ctypes.CDLL(os.path.abspath('dith.dll')); g=game(); P=ctypes.c_void_p
def q(clean,pal,mode,amt=1.,serp=0):
    c=np.ascontiguousarray(clean,np.float32); o=np.zeros(c.shape[:2],np.uint8); p=np.ascontiguousarray(pal)
    if mode=='ed': D.ed(c.ctypes.data_as(P),c.shape[1],c.shape[0],p.ctypes.data_as(P),len(p),ctypes.c_float(amt),serp,o.ctypes.data_as(P))
    else: D.ord(c.ctypes.data_as(P),c.shape[1],c.shape[0],p.ctypes.data_as(P),len(p),ctypes.c_float(amt),o.ctypes.data_as(P))
    return pal[o]
def stat(a):
    l=a.astype(np.float32)@np.array([.3,.59,.11],np.float32); r=l-cv2.GaussianBlur(l,(0,0),1.5); v=(r*r).mean()
    s=lambda x,y:(r[max(0,-y):480-max(0,y),max(0,-x):640-max(0,x)]*r[max(0,y):480-max(0,-y),max(0,x):640-max(0,-x)]).mean()/v
    return np.array([np.sqrt(v)/5]+[s(*d) for d in((1,0),(0,1),(1,1),(-1,1),(2,0),(0,2))])
m,C=blb.bitmap(g.load(bake.ROOM)[1]); a=C[m]; pal=C[np.unique(m)].copy(); hd=L(index()[bake.ROOM,0])[...,2::-1].astype(np.float32)
small=cv2.resize(hd,(640,480),interpolation=cv2.INTER_AREA); s=q(small,pal,'ed',1.)
print('real',np.round(stat(a),2),'\nmimic',np.round(stat(s),2)); b=np.s_[170:260,290:430]
cv2.imwrite('out/mimic.png',np.hstack([cv2.resize(i[b][...,::-1].astype(np.uint8),None,fx=6,fy=6,interpolation=0) for i in(a,s)]))
