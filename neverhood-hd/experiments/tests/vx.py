import struct,os,json
D="D:/Neverhood"; O='D:/neverhood-train/gamevid'; os.makedirs(O,exist_ok=True); R=[]
for f in('t.blb','c.blb'):
    h=open(f'{D}/{f}','rb'); _,_,_,_,n=struct.unpack('<IHHII',h.read(16)); H=struct.unpack(f'<{n}I',h.read(4*n)); E=[struct.unpack('<BBHIIII',h.read(20)) for _ in H]
    for a,e in zip(H,E):
        if e[0]!=10: continue
        h.seek(e[4]); d=h.read(e[5]); w,hh,fr=struct.unpack('<III',d[4:16]); R.append(dict(id=f'{a:08X}',src=f[0],w=w,h=hh,n=fr)); p=f'{O}/{a:08X}.smk'
        if not os.path.exists(p): open(p,'wb').write(d)
json.dump(R,open(O+'/list.json','w')); import collections; print(len(R),collections.Counter((r['src'],r['w'],r['h']) for r in R)); L=sorted(r['n'] for r in R if r['src']=='t'); print('t frames',L[::40],'>=12 frames:',sum(x>=12 for x in L))
