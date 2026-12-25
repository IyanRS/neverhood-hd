import sys,struct,numpy as np,cv2
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import blb,bake
g=blb.Game("D:/Neverhood"); C=blb.bitmap(g.load(bake.ROOM)[1])[1]
for h in bake.SPRITES:
    d=g.load(h)[1]; f,=struct.unpack_from('<H',d); p=struct.unpack_from('<hh',d,6) if f&4 else None; m=blb.bitmap(d)[0]; print(f'{h:08X}',m.shape[::-1],'pos',p,'flags',f,'opaque %',round((m>0).mean()*100))
for h in bake.ANIMATIONS:
    d=g.load(h)[1]; n,info,so,_=struct.unpack_from('<HHII',d)
    for i in range(n):
        q,c,s=struct.unpack_from('<IHH',d,12+8*i)
        if q==h: print(f'{h:08X}',c,[struct.unpack_from('<hhhh',d,info+s+32*k+6) for k in range(min(c,4))])
# fringe: colours on Klaymen's outline vs. just inside
from collections import Counter
from scipy.ndimage import binary_erosion as er
b=Counter();ins=Counter()
for m in blb.animation(g.load(0x5420E254)[1],0x5420E254)+blb.animation(g.load(0x5B20C814)[1],0x5B20C814)[::6]:
    s=(m>0)&(m!=64); e=er(s); b.update(m[s&~e].tolist()); ins.update(m[er(e)].tolist())
T=sum(b.values());U=sum(ins.values())
for i,c in b.most_common(16): print(i,C[i].tolist(),f'edge {c/T:.1%} inside {ins[i]/U:.1%}')
im=cv2.imread('shots/g34.bmp'); cv2.imwrite('out/d1.png',np.hstack([cv2.resize(im[680:1320,1160:1700],None,fx=1.6,fy=1.6),cv2.resize(im[1350:1760,1340:1610],(674,1024))]))
