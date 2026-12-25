from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy()
p=blb.animation(g.load(0x40A0C034)[1],0x40A0C034)[10]; b=bake.body(p); y0=np.flatnonzero(b.any(1))[0]; x0=int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-12
for y in range(y0,y0+20): print(' '.join(f'{p[y,x]:2d}' if b[y,x] else ('xx' if p[y,x] else ' .') for x in range(x0,x0+22)))
i=bake.clean_outline(np.ascontiguousarray(C[p][...,::-1]),p); lum=(i@np.float32([.114,.587,.299])).astype(int); print()
for y in range(y0,y0+14): print(' '.join(f'{lum[y,x]:3d}' if b[y,x] else '  .' for x in range(x0,x0+22)))
