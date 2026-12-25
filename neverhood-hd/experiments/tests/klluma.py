"""Real cut-outs enlarged through the art tool's steps, large: original | models. usage: klbig.py OUT MODEL..."""
import sys; LUMA=True
OUT=sys.argv[1]; N=sys.argv[2:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in N]; C1=np.asarray(blb.bitmap(g.load(bake.ROOM)[1])[1]).copy(); C2=np.asarray(blb.bitmap(g.load(0x12C23307)[1])[1]).copy(); bg=np.array((110,80,160))
def luma(u,o,k):
    v=bake.restore_light(u,o,k); g=((v-u)@np.array([.114,.587,.299],np.float32))[...,None]; return np.clip(u+g,0,255)
def kl(m,p,C,man=True,L=False):
    if man:
        pp=np.pad(p,8); s=bake.body(pp); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); S=bake.find_stem(p,C)
        if S is None: i=bake.clean_outline(i,pp,s)
        else: S=np.pad(S,8); i=np.where(S[...,None],bake.brown_stem(i,pp,S),bake.clean_outline(i,pp,s&~S))
        k=bake.body(p); al=bake.smooth_outline(bake.body(p,True))
    else: pp=np.pad(p,8); s=pp>0; i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge')); k=p>0; al=bake.smooth_outline(k)
    i=np.ascontiguousarray(bake.fill_outside(i,s)).astype(np.uint8); u=(luma if L else bake.restore_light)(run(m,i)[32:-32,32:-32].astype(np.float32),i[8:-8,8:-8].astype(np.float32),k); a=al[...,None]; return np.clip(u*a+bg*(1-a),0,255).astype(np.uint8)
W=[]
for h,n,C,cy,cx,man in((0x1C28C178,21,C1,.25,.15,1),(0x40A0C034,10,C1,.35,.5,1),(0x3A292504,21,C1,.62,.6,1),(0x5B20C814,40,C1,.4,.7,1),(0x00AB8C10,76,C1,.35,.5,1),(0xC8204250,4,C2,.5,.5,0)):
    F=blb.animation(g.load(h)[1],h); p=F[min(n,len(F)-1)]; H,Wd=p.shape; w=64; y=int(np.clip(cy*H-w/2,0,max(0,H-w))); x=int(np.clip(cx*Wd-w/2,0,max(0,Wd-w))); c=np.s_[y*4:(y+w)*4,x*4:(x+w)*4]
    T=[cv2.resize(np.where((p>0)[...,None],C[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0)[c]]+[kl(M[0],p,C,man)[c]]+[kl(M[-1],p,C,man,True)[c]]; T=[cv2.copyMakeBorder(cv2.resize(t,(int(t.shape[1]*1.25),int(t.shape[0]*1.25)),interpolation=2),0,320-int(t.shape[0]*1.25),0,322-int(t.shape[1]*1.25),0) for t in T]; W.append(np.hstack(T))
cv2.imwrite(f'out/{OUT}.png',np.vstack([np.hstack(W[i:i+2]) for i in(0,2,4)]))
