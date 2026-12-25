import sys,numpy as np,cv2
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import blb,bake
g=blb.Game("D:/Neverhood")
n=w=0;hs=[];bx=0;R=[]
for h in bake.klaymen_animations():
    if h not in g.entries: continue
    for i,m in enumerate(blb.animation(g.load(h)[1],h)):
        s=m==64; n+=1
        if not s.any(): continue
        w+=1; ys=np.flatnonzero(s.any(1)); hs.append(np.ptp(ys)+1); bx+=s[:,0].any() or s[:,-1].any()
        if (h,i) in((0x5420E254,0),(0x5C48C506,6),(0x5B20C814,0),(0x5B20C814,1),(0x5B20C814,2),(0xD122C137,30)): R.append(m)
print('frames',n,'with shadow',w,'height median',np.median(hs),'max',max(hs),'touching side of box',bx)
c=[]
for m in R:
    m=m[-26:]; o=np.full((26,150,3),200,np.uint8); k=o[:m.shape[0],:min(150,m.shape[1])]; mm=m[:,:150]; k[(mm>0)&(mm!=64)]=(150,120,90); k[mm==64]=0; c.append(cv2.resize(o,None,fx=6,fy=6,interpolation=0))
cv2.imwrite('out/sh.png',np.vstack([np.hstack(c[i:i+2]) for i in range(0,len(c)//2*2,2)]))
