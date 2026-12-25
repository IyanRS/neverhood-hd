import sys,numpy as np
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import blb,bake
g=blb.Game("D:/Neverhood"); C=blb.bitmap(g.load(bake.ROOM)[1])[1]
f=lambda h,i:blb.animation(g.load(h)[1],h)[i]
m=f(0x5420E254,0); print(m.shape)
def show(m,y0,y1,x0,x1): print('\n'.join(' '.join(f'{v:2d}' if v else ' .' for v in r[x0:x1]) for r in m[y0:y1]))
print('head'); show(m,0,32,8,38); print('feet'); show(m,m.shape[0]-9,m.shape[0],0,58)
print('pal',{i:C[i].tolist() for i in range(1,64)})
