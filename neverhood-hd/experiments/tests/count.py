import sys,struct,hashlib
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import blb,numpy as np
from collections import defaultdict
g=blb.Game("D:/Neverhood"); B=defaultdict(lambda:[0,0]); seen=set(); fr=0; bad=0; done=set()
for h,(f,e) in g.entries.items():
    ty=e[0]
    try:
        if ty==2:
            m=blb.bitmap(g.load(h)[1])[0]
            if m is None: continue
            k=hashlib.md5(m.tobytes()).digest()
            if k in seen: continue
            seen.add(k); t='rooms' if m.shape==(480,640) else 'other pictures'; B[t][0]+=1; B[t][1]+=m.size
        elif ty==4:
            key,d=g.load(h)
            if key in done: continue
            done.add(key); n,info,so,_=struct.unpack_from('<HHII',d)
            for i in range(n):
                q,_,_=struct.unpack_from('<IHH',d,12+8*i)
                for m in blb.animation(d,q):
                    fr+=1; k=hashlib.md5(m.tobytes()).digest()
                    if k in seen: continue
                    seen.add(k); B['animation frames'][0]+=1; B['animation frames'][1]+=m.size
    except Exception as x: bad+=1
print({k:(v[0],round(v[1]/1e6,1)) for k,v in B.items()},'all anim frames',fr,'unreadable',bad)
