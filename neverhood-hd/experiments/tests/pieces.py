from lib import *; g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; o='D:/neverhood-train/hd-edge'; a,b=index(),index(o); R=[]
for h,f,box in((0x04A98C36,0,None),(0x624C0498,0,(0,0,78,70)),(0x624C0498,4,(0,0,90,70)),(0x8C066150,0,(0,70,64,57)),(0x89C03848,0,None)):
    if (h,f) not in a: continue
    x,y=[flat(z,(140,110,235)) for z in(L(a[h,f]),L(b[h,f],o))]
    if box: k=np.s_[box[1]*4:(box[1]+box[3])*4,box[0]*4:(box[0]+box[2])*4]; x,y=x[k],y[k]
    q=360/x.shape[0]; R.append(cv2.resize(np.hstack([x,x[:,:6]*0,y]),None,fx=q,fy=q,interpolation=2))
W=max(r.shape[1] for r in R); cv2.imwrite('out/pieces.png',np.vstack([cv2.copyMakeBorder(r,2,2,0,W-r.shape[1],0) for r in R]))
