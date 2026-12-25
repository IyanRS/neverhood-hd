"""Finished art, current set against the new one: outlines, size of the change, and the most changed pictures."""
from concurrent.futures import ThreadPoolExecutor
from lib import *
import cv2,numpy as np
A,B='D:/neverhood-train/hd-brown','D:/neverhood-train/hd-c4'; a,b=index(A),index(B); print('same list:',a.keys()==b.keys(),len(a))
u={}
for k in a: u.setdefault(a[k],k)
def one(k):
    x,y=np.asarray(L(a[k],A)),np.asarray(L(b[k],B))
    if x.shape!=y.shape: return k,-1,0,0,0
    m=x[...,3]>250; d=np.abs(x[...,:3].astype(np.float32)-y[...,:3]).mean(2)
    q=cv2.blur(d*m,(25,25)); return k,float(d[m].mean()) if m.any() else 0,float(np.abs(x[...,3].astype(int)-y[...,3]).max()),float(q.max()),int(m.sum())
R=list(ThreadPoolExecutor(6).map(one,u.values()))
print('other size:',sum(r[1]<0 for r in R),'| outline changed:',sum(r[2]>0 for r in R),'| average change %.2f of 255, most changed picture %.2f'%(np.mean([r[1] for r in R]),max(r[1] for r in R)))
R.sort(key=lambda r:-r[3]); W=[]; seen=set()
for k,m,al,q,n in R:
    if k[0] in seen or n<4000: continue
    seen.add(k[0]); x,y=np.asarray(L(a[k],A)),np.asarray(L(b[k],B)); d=cv2.blur(np.abs(x[...,:3].astype(np.float32)-y[...,:3]).mean(2)*(x[...,3]>250),(25,25)); cy,cx=np.unravel_index(d.argmax(),d.shape)
    def c(z): f=cv2.copyMakeBorder(flat(z),160,160,160,160,cv2.BORDER_CONSTANT,value=(110,80,160)); return f[cy:cy+320,cx:cx+320]
    t=np.hstack([c(x),c(y)]).copy(); cv2.putText(t,'%08X/%d'%k,(4,16),0,.5,(255,255,255),1); W.append(cv2.copyMakeBorder(t,1,1,1,1,0))
    if len(W)==12: break
im=np.vstack([np.hstack(W[i:i+3]) for i in range(0,12,3)]); cv2.imwrite('out/c4art.png',im)
