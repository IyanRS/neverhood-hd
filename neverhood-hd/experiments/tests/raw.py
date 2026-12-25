import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); S,B=[model(f'D:/neverhood-train/runs/{n}.pth') for n in('s5','bigpeek')]; R=[]; n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0); d=lambda z:round(float((lambda q:(cv2.GaussianBlur(q,(0,0),1)-cv2.GaussianBlur(q,(0,0),5)).std())(cv2.cvtColor(z,6).astype(np.float32))),2); T=[]
for h,b in((0x4086520E,(90,240,100,70)),(0x4086520E,(300,175,100,70)),(0x12C23307,(250,170,100,70)),(0x12C23307,(380,60,100,70)),(0x50C03005,(180,300,100,70))):
    m,C=blb.bitmap(g.load(h)[1]); a=np.ascontiguousarray(C[m][...,::-1]); p=bake.dedither(a); half=cv2.addWeighted(a,.5,p,.5,0); O=[run(S,p),run(S,half),run(S,a),run(B,a)]; T.append([d(o) for o in O])
    x,y,w,q=b; k=np.s_[y*4:(y+q)*4,x*4:(x+w)*4]; R.append(np.hstack([cv2.copyMakeBorder(z[k],2,2,2,2,0) for z in(n4(a),*O)]))
print('detail: now, half, no dot removal, bigger without',np.array(T))
for j,s in enumerate(('Original','Now','Half dot removal','No dot removal','Bigger, no dot removal')): cv2.putText(R[0],s,(j*404+8,26),0,.75,(255,255,255),2)
cv2.imwrite('out/raw.png',np.vstack(R))
