import sys,ctypes
sys.path.insert(0,sys.argv[1]); import blb,nh
lib=blb._load_dcl(); n=bad=0; seen={}; dup=[]
for f in('i.blb','s.blb','hd.blb','t.blb','c.blb'):
    h,ix=nh.index(f)
    for a,r in ix.items():
        if a in seen: dup.append((f'{a:08X}',seen[a][0],f,seen[a][1],r[3]))
        seen.setdefault(a,(f,r[3]))
        if r[1]==3:
            h.seek(r[4]); d=h.read(r[5]); o=ctypes.create_string_buffer(r[6]); k=lib.explode(d,len(d),o,r[6]); n+=1
            bad+=not(k==r[6] and o.raw==nh.load(h,r))
print('compared',n,'different',bad,'| in two archives',len(dup),dup[:4])
