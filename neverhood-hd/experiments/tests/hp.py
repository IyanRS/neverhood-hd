from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy()
p=blb.animation(g.load(0x5420E254)[1],0x5420E254)[0]; b=bake.body(p); k=bake.body(p,True); y0=np.flatnonzero(b.any(1))[0]; x0=int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-10; q=np.s_[y0+6:y0+30,x0:x0+26]
print('. empty  # solid  F fringe colour kept  x dropped by both  c corner kept'); fr=np.isin(p,bake.FRINGE_COLORS)
for y in range(y0+6,y0+30): print(''.join('.' if p[y,x] in(0,64) else 'x' if not k[y,x] else 'c' if not b[y,x] else 'F' if fr[y,x] else '#' for x in range(x0,x0+26)),' '.join(f'{p[y,x]:2d}' if p[y,x] else ' .' for x in range(x0,x0+26)))
print({int(i):C[i].tolist() for i in np.unique(p[q]) if i}); print('fringe list',{i:C[i].tolist() for i in bake.FRINGE_COLORS})
n4=lambda m:cv2.resize(m.astype(np.uint8)*255,None,fx=16,fy=16,interpolation=0); O=[cv2.resize(C[p][...,::-1][q].astype(np.uint8),None,fx=16,fy=16,interpolation=0)]
for m in(b,k):
    a=bake.smooth_outline(m); a=a[(y0+6)*4:(y0+30)*4,x0*4:(x0+26)*4]; o=O[0].copy(); c=cv2.findContours((cv2.resize(a,None,fx=4,fy=4,interpolation=2)>.5).astype(np.uint8),0,1)[0]; cv2.drawContours(o,c,-1,(0,255,0),2); O.append(o)
cv2.imwrite('out/hp.png',np.hstack(O[1:]))
