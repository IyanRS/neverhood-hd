"""Regular 4-pixel grid pattern in busy parts, 1.0 = none. usage: grid.py MODEL MODEL..."""
import sys; N=sys.argv[1:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in N]
def grid(u):
    """power at the exact period of 4 pixels against its neighbours, in the busiest 256 px parts"""
    q=cv2.cvtColor(u,6).astype(np.float32); q=q-cv2.GaussianBlur(q,(0,0),3); r=[]; w=np.hanning(256)[:,None]*np.hanning(256)
    P=[q[y:y+256,x:x+256] for y in range(0,q.shape[0]-255,128) for x in range(0,q.shape[1]-255,128)]; P.sort(key=lambda p:-p.std())
    for p in P[:max(4,len(P)//10)]:
        F=np.abs(np.fft.fft2(p*w)); e=[]
        for y,x in((0,64),(64,0),(64,64),(64,192),(0,32),(32,0)):
            k=[F[(y+a)%256,(x+b)%256] for a in range(-6,7) for b in range(-6,7) if max(abs(a),abs(b))>2]; e.append(F[y,x]/np.mean(k))
        r.append(e)
    return np.mean(r,0)
print('room | '+' | '.join(N)+'   (period 4: across, down, diagonals; period 8: across, down)')
for h in (bake.ROOM,0x50C03005,0x12002235,0x18800B00):
    d,C=blb.bitmap(g.load(h)[1])[:2]; o=np.ascontiguousarray(np.asarray(C)[np.asarray(d)][...,:3][...,::-1]).astype(np.uint8)[:480,:640]
    print(f'{h:08X} | '+' | '.join(' '.join(f'{v:.2f}' for v in grid(run(m,o))) for m in M),flush=True)
import scenes,glob,random
for f in ('land/t0_d.jpg','land/t1_d.jpg','land/t2_d.jpg','land/t3_d.jpg'):
    a=cv2.imread(f)[:1024,:1024]; lo=np.ascontiguousarray(scenes.degrade(a[...,::-1].copy(),random.Random(7))[...,::-1])
    print(f[5:7]+' texture | '+' | '.join(' '.join(f'{v:.2f}' for v in grid(run(m,lo))) for m in M),flush=True)
