from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); a,b='D:/neverhood-train/hd-light','D:/neverhood-train/hd-brown'; I=index(b); bg=(110,80,160); W=[]; ns=0; same=0
for n,(h,f) in list({v:k for k,v in I.items()}.items())[::4]:
    try: p=blb.animation(g.load(h)[1],h)[f]
    except Exception: continue
    x,y=L(n,a),L(n,b)
    if x.shape!=y.shape: continue
    d=np.abs(x.astype(int)-y).max(2); S=bake.find_stem(p,C)
    if S is None: same+=d.max()==0; ns+=1; continue
    far=cv2.dilate(S.astype(np.uint8),np.ones((13,13),np.uint8))==0; m=d*far.repeat(4,0).repeat(4,1); W.append((int((m>30).sum()),int(m.max()),n,h,f,m))
W.sort(key=lambda t:-t[0]); print('no stem found:',ns,'of these identical:',same,'| stem:',len(W),'with >30 levels away from it:',sum(w[0]>0 for w in W),'over 20 pixels:',sum(w[0]>20 for w in W)); R=[]
for c,mx,n,h,f,m in W[:6]:
    x,y=L(n,a),L(n,b); cy,cx=np.unravel_index(cv2.blur((m>30).astype(np.float32),(40,40)).argmax(),m.shape); print(f'{h:08X}/{f} {c} px, max {mx} at',cy//4,cx//4,'of',m.shape[0]//4,m.shape[1]//4); q=lambda z:cv2.resize(cv2.copyMakeBorder(flat(z,bg),60,60,60,60,cv2.BORDER_CONSTANT,value=bg)[cy:cy+120,cx:cx+120],(240,240),interpolation=2); R.append(np.hstack([q(x),q(y),np.zeros((240,8,3),np.uint8)]))
cv2.imwrite('out/below2.png',np.vstack([np.hstack(R[:3]),np.hstack(R[3:6])]))
