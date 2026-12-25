import numpy as np,cv2,glob,os
fs=sorted(glob.glob('bake/in/*.png'),key=lambda f:abs(os.path.getsize(f)-45000))[:10]
S=np.zeros((240,1500,3),np.uint8);x=0
for f in fs:
    a=cv2.imread(f);k=np.load(f.replace('in','meta',1).replace('.png','.npz')) if 0 else np.load('bake/meta/'+os.path.basename(f)[:-4]+'.npz'); a=a[8:-8,8:-8].copy();a[~k['a']]=(120,90,90);a[k['s']]=(24,24,53)
    h,w=a.shape[:2]
    if h>240 or x+w>1500: continue
    S[:h,x:x+w]=a;x+=w+4
cv2.imwrite('out/chk.png',S)
a=np.load(f'bake/meta/{os.path.basename(fs[0])[:-4]}.npz')
from nh import *
s,ix=index('s.blb');i,ij=index('i.blb');f0=load(s,ix[0x5420E254]);po=struct.unpack_from('<I',f0,8)[0];kp=pal(f0[po:po+1024])
so=struct.unpack_from('<I',f0,4)[0]
u=set()
from collections import Counter
m=rle(f0[so:],155,155) if 0 else None
P={h:bitmap(load(i,ij[h]))[1] for h in(0x4086520E,0x12C23307,0x50C03005,0x2800E011)}
base=P[0x4086520E]
for h,p in P.items(): print(hex(h),'entries equal to first room:',np.flatnonzero((p==base).all(1)).tolist()[:90], 'equal to anim pal:',int((p==kp).all(1).sum()))
