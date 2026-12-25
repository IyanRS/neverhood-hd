import struct,sys
D=r"D:/Neverhood"
for f in ['hd.blb','c.blb','m.blb','t.blb']:
    h=open(f'{D}/{f}','rb'); _,_,x,_,n=struct.unpack('<IHHII',h.read(16))
    hs=struct.unpack(f'<{n}I',h.read(4*n)); rs=[struct.unpack('<BBHIIII',h.read(20)) for _ in hs]
    v=[]
    for a,r in zip(hs,rs):
        if r[0]!=10: continue
        h.seek(r[4]); m,w,hh,fr,rate,fl=struct.unpack('<4sIIIiI',h.read(24)); v.append((r[5],f'{a:08X}',m,w,hh,fr,rate,fl))
    v.sort(reverse=True); print(f,len(v)); [print('  ',*q) for q in v[:9]]
    import collections; print('  ',collections.Counter((q[3],q[4],q[7]) for q in v).most_common(6))
    print('total frames',sum(q[5] for q in v))
