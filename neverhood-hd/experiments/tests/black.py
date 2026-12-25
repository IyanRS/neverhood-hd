import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); m,C=blb.bitmap(g.load(0x50C03005)[1]); a=np.ascontiguousarray(C[m][...,::-1]); O=[a]
for n in('s5','s6','s7'):
    o=run(model(f'D:/neverhood-train/runs/{n}.pth'),a); O.append(o);

# where is the original perfectly flat but the new one not
f=cv2.blur((cv2.absdiff(a,cv2.blur(a,(9,9))).max(2)==0).astype(np.float32),(9,9))>.99; F=cv2.resize(f.astype(np.uint8),None,fx=4,fy=4,interpolation=0)>0; print('flat share',f.mean())
if f.any():
    for n,o in zip(('s5','s6','s7'),O[1:]): d=np.abs(o.astype(int)-cv2.resize(a,None,fx=4,fy=4,interpolation=0)).max(2)[F]; print(n,'off by mean',d.mean().round(2),'p99',np.percentile(d,99),'max',d.max())
cv2.imwrite('out/black.png',np.hstack([cv2.resize(np.clip(o.astype(int)*4,0,255).astype(np.uint8),(480,int(480*a.shape[0]/a.shape[1])),interpolation=3) for o in O]))
print('color',np.unique(a[f],axis=0),'where',np.argwhere(f).min(0),np.argwhere(f).max(0))
