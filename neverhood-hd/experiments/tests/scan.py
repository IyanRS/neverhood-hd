import struct,sys,collections,glob,os
D=sys.argv[1]
for f in sorted(glob.glob(D+'/*.blb')):
    with open(f,'rb') as h:
        id1,id2,ext,fs,n=struct.unpack('<IHHII',h.read(16))
        hs=struct.unpack(f'<{n}I',h.read(4*n)); rec=[struct.unpack('<BBHIIII',h.read(20)) for _ in range(n)]
        c=collections.Counter(); s=collections.Counter()
        for r in rec: c[r[0],r[1]]+=1; s[r[0],r[1]]+=r[5]
        print(os.path.basename(f),hex(id1),id2,fs==os.path.getsize(f),n,{k:(v,s[k]) for k,v in sorted(c.items())})
