"""How much art does the whole game have? Unique animation frames and still pictures, in megapixels."""
from lib import *
import collections,time
g=game(); t=time.time(); T=collections.Counter(v[1][0] for v in g.entries.values()); print('entry types:',dict(T)); seen=set(); fr=0; px=0; big=0; stills=0; spx=0
for h,(f,e) in g.entries.items():
    if e[0] not in(2,4): continue
    try: k,d=g.load(h)
    except Exception: continue
    if (k,) in seen: continue
    seen.add((k,))
    if e[0]==2:
        fl,=struct.unpack_from('<H',d)
        if fl&2 and fl&16:
            w,hh=struct.unpack_from('<HH',d,2); stills+=1; spx+=w*hh
    else:
        n,info,sp,_=struct.unpack_from('<HHII',d); off=set()
        for i in range(n):
            _,c,s=struct.unpack_from('<IHH',d,12+8*i)
            for q in range(c):
                p=info+s+32*q; w,hh=struct.unpack_from('<HH',d,p+10); o,=struct.unpack_from('<I',d,p+28)
                if o not in off: off.add(o); fr+=1; px+=(w+16)*(hh+16)
print(f'{fr} unique animation frames, {px/1e6:.0f} Mpx with borders | {stills} still pictures, {spx/1e6:.0f} Mpx | {time.time()-t:.0f} s')
I=index('D:/neverhood-train/hd-c4'); u={v:k for k,v in I.items()}; s=0
for v in list(u)[::20]: a=L(v,'D:/neverhood-train/hd-c4').shape; s+=(a[0]//4+16)*(a[1]//4+16)
print(f'baked set: {len(u)} pictures, {s*20/1e6:.0f} Mpx took about 3.5 min')
