import struct,ctypes,os,numpy as np
D=r"D:/Neverhood"
L=ctypes.CDLL(os.path.abspath('dcl.dll'))
def index(f):
    h=open(f'{D}/{f}','rb'); _,_,x,_,n=struct.unpack('<IHHII',h.read(16))
    hs=struct.unpack(f'<{n}I',h.read(4*n)); return h,{a:struct.unpack('<BBHIIII',h.read(20)) for a in hs}
def load(h,r):
    h.seek(r[4]); d=h.read(r[5])
    if r[1]==1: return d
    b=ctypes.create_string_buffer(r[6]); k=L.explode(d,len(d),b,r[6]); assert k==r[6],(k,r)
    return b.raw
def rle(s,w,h):
    a=np.zeros((h,w),np.uint8); y=0;p=0
    while True:
        rows,ch=struct.unpack_from('<HH',s,p);p+=4
        if rows==0: return a
        if ch==0: y+=rows; continue
        for _ in range(rows):
            for _ in range(ch):
                sk,c=struct.unpack_from('<HH',s,p);p+=4
                a[y,sk:sk+c]=np.frombuffer(s,np.uint8,c,p);p+=c
            y+=1
def pal(b): return np.frombuffer(b,np.uint8,1024).reshape(256,4)[:,:3]
def bitmap(d):
    fl=struct.unpack_from('<H',d)[0];p=2;w=h=1;pl=None
    if fl&2: w,h=struct.unpack_from('<HH',d,p);p+=4
    if fl&4: p+=4
    if fl&8: pl=pal(d[p:p+1024]);p+=1024
    if not fl&16: return None,pl
    if fl&1: return rle(d[p:],w,h),pl
    q=(w+3)&~3; return np.frombuffer(d,np.uint8,q*h,p).reshape(h,q)[:,:w],pl
