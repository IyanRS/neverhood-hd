import gzip,struct,sys,numpy as np
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import blb,bake
g=blb.Game("D:/Neverhood"); C=blb.bitmap(g.load(bake.ROOM)[1])[1].astype(float)
def L(o,n):
    d=gzip.open(f'{o}/{n}.hdz').read(); w,h=struct.unpack_from('<HH',d,4); return np.frombuffer(d,np.uint8,offset=8).reshape(h*4,w*4,4).astype(float)
bg=np.array([140,90,200.])
R={}
for o in sys.argv[1:]:
    ix={tuple(l.split()[:2]):l.split()[2] for l in open(o+'/index.txt')}
    for h,r in((0x5B20C814,range(30,54)),(0x5420E254,range(0,3)),(0xD122C137,range(20,44))):
        fr=blb.animation(g.load(h)[1],h); D=[];E=[]
        for i in list(r)[1:]:
            a,b=fr[i],fr[i-1]
            if a.shape!=b.shape: continue
            f=lambda k:(lambda q:q[...,:3]*q[...,3:]/255+bg*(1-q[...,3:]/255))(L(o,ix[f'{h:08X}',str(k)]))
            d=np.abs(f(i)-f(i-1)).mean(2); s=np.kron((a==b),np.ones((4,4)))>0; m=np.kron(((a>0)|(b>0)),np.ones((4,4)))>0
            D.append(d[s&m].mean())
        print(o,f'{h:08X}','shimmer where original pixels are unchanged: %.2f of 255 (%d pairs)'%(np.mean(D) if D else -1,len(D)))
