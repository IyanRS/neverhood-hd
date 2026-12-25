import sys; A=sys.argv[1:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in A]; R=[]; n4=lambda a:cv2.resize(a,None,fx=4,fy=4,interpolation=0)
for h,b in((0x4086520E,(60,225,110,75)),(0x4086520E,(300,175,110,75)),(0x12C23307,(250,170,110,75)),(0x50C03005,(270,200,110,75))):
    m,C=blb.bitmap(g.load(h)[1]); a=np.ascontiguousarray(C[m][...,::-1]); i=bake.dedither(a); x,y,w,q=b; k=np.s_[y*4:(y+q)*4,x*4:(x+w)*4]; O=[run(m_,i) for m_ in M]; d=[cv2.cvtColor(o,6).astype(np.float32) for o in O]; print(hex(h),'detail',*[round(float((cv2.GaussianBlur(z,(0,0),1)-cv2.GaussianBlur(z,(0,0),5)).std()),2) for z in d],'mean difference',round(float(np.abs(d[0]-d[1]).mean()),2)); R.append(np.hstack([cv2.copyMakeBorder(z[k],2,2,2,2,0) for z in(n4(a),*O)]))
for j,s in enumerate(('Original','Current','Bigger, so far')): cv2.putText(R[0],s,(j*444+8,28),0,.9,(255,255,255),2)
cv2.imwrite('out/bigcrops.png',np.vstack(R))
