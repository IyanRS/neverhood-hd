"""Which of the game's pictures have dithering? equal = neighbours with the same color, dots = a pixel between two equal others."""
from lib import *
g=game(); C1=np.asarray(blb.bitmap(g.load(bake.ROOM)[1])[1]).copy(); C2=np.asarray(blb.bitmap(g.load(0x12C23307)[1])[1]).copy()
def m(a,k):
    """a: indices, k: solid pixels"""
    h=k[:,:-2]&k[:,1:-1]&k[:,2:]; l,c,r=a[:,:-2],a[:,1:-1],a[:,2:]; n=h.sum()
    if n<300: return None
    return n,((l==c)&h).sum()/n,((l==r)&(l!=c)&h).sum()/n
def rep(name,F):
    R=[x for x in(m(f,cv2.erode((f>0).astype(np.uint8),np.ones((3,3)))>0) for f in F) if x]
    if not R: return
    n=sum(x[0] for x in R); return n,sum(x[0]*x[1] for x in R)/n,sum(x[0]*x[2] for x in R)/n
print('rooms:'); 
for h in(bake.ROOM,0x12C23307,0x50C03005,0x18800B00,0x0008028D):
    d=blb.bitmap(g.load(h)[1])[0]; print('%08X equal %.2f dots %.3f'%((h,)+m(d,np.ones(d.shape,bool))[1:]))
K=sorted({k[0] for k in index('D:/neverhood-train/hd-c4')}); O=[int(x,16) for x in '00412692 060000A0 06149428 0CA04202 1052370F 152920C4 152C1313 30050A0A 312C8774 31303094 316C4BB4 316E0772 586C1D48 84001117 8420221D 8C2C80D4 9820C913 A85C4011 B2A423B0 B3242310 C8204250'.split()]
for t,L_ in(('first room + Klaymen',K),('second room and others',O)):
    S=[]
    for h in L_:
        try: F=blb.animation(g.load(h)[1],h)
        except Exception: F=[]
        if not F:
            try: b=blb.bitmap(g.load(h)[1])[0]; F=[b] if b is not None else []
            except Exception: F=[]
        x=rep(h,F[::max(1,len(F)//8)]) if F else None
        if x: S.append((x[2],x[1],h,len(F)))
    S.sort(); q=np.array([s[:2] for s in S]); print(t,len(S),'animations; dots 10/50/90%%: %s'%np.percentile(q[:,0],[10,50,90]).round(3)); print('  least dots:',['%08X %.3f/%.2f'%(s[2],s[0],s[1]) for s in S[:6]]); print('  most dots:',['%08X %.3f/%.2f'%(s[2],s[0],s[1]) for s in S[-8:]])
W=[]
def show(h,n,C,size=64):
    f=blb.animation(g.load(h)[1],h); f=f[min(n,len(f)-1)]; k=f>0; im=np.where(k[...,None],C[f][...,::-1],(110,80,160)).astype(np.uint8); e=cv2.blur(cv2.erode(k.astype(np.uint8),np.ones((5,5))).astype(np.float32),(size,size)); y,x=np.unravel_index(e.argmax(),e.shape); y=int(np.clip(y-size//2,0,max(0,f.shape[0]-size))); x=int(np.clip(x-size//2,0,max(0,f.shape[1]-size))); im=im[y:y+size,x:x+size]; im=cv2.copyMakeBorder(im,0,size-im.shape[0],0,size-im.shape[1],0); im=cv2.resize(im,None,fx=6,fy=6,interpolation=0).copy(); cv2.putText(im,'%08X'%h,(5,18),0,.55,(255,255,255),1); W.append(im)
for h,n,C in((0x5B20C814,0,C1),(0x40A0C034,10,C1),(0x1C28C178,21,C1),(0x624C0498,3,C1),(0xA85C4011,4,C2),(0xA85C4011,13,C2),(0x586C1D48,0,C2),(0xC8204250,4,C2)):
    try: show(h,n,C)
    except Exception as e: print('%08X'%h,repr(e))
d=blb.bitmap(g.load(bake.ROOM)[1])[0]; W.append(cv2.resize(C1[d][...,::-1][200:264,200:264].astype(np.uint8),None,fx=6,fy=6,interpolation=0))
W+= [np.zeros_like(W[0])]*(-len(W)%5); cv2.imwrite('out/nodith.png',np.vstack([np.hstack(W[i:i+5]) for i in range(0,len(W),5)]))
