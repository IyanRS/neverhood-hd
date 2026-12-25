from lib import *; import time
g=game(); ix=index(); R=[]; t=time.time(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; S=[]
work='D:/neverhood-train/s7work'; os.makedirs('D:/neverhood-train/piecetest',exist_ok=True); n=0
class A: pass
for h,f,px,ctx in bake.room_pieces(g,C):
    item=dict(pixels=px,kind='piece',context=ctx,model=None); n+=1
    # reuse the finished upscaled picture: only the outline changes
    import hashlib
    old=L(ix[h,f]); m=px>0; t0=time.time(); al=bake.straighten_outline(m); dt=time.time()-t0; hd=cv2.resize(m.astype(np.uint8),None,fx=4,fy=4,interpolation=0)>0
    if f==0: S.append((h,old,al,hd)); print(f'{h:08X} {m.shape} area change {(al.sum()-hd.sum())/hd.sum():+.2%} old {(old[...,3].sum()/255-hd.sum())/hd.sum():+.2%} {dt:.2f}s')
print(n,'pieces',round(time.time()-t,1),'s')
for h,old,al,hd in S:
    k=np.hstack([old[...,3],np.zeros((al.shape[0],12),np.uint8)+128,(al*255).astype(np.uint8)]); q=min(500/k.shape[0],520/k.shape[1]); k=cv2.resize(k,None,fx=q,fy=q,interpolation=3); R.append(cv2.copyMakeBorder(k,0,500-k.shape[0],0,530-k.shape[1],0,value=90))
while len(R)%3: R.append(R[0]*0+90)
cv2.imwrite('out/straight.png',np.vstack([np.hstack(R[i:i+3]) for i in range(0,len(R),3)]))
