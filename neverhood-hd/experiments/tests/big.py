import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); S,B=[model(f'D:/neverhood-train/runs/{n}.pth') for n in('s5','big1')]; R=[]; G=lambda z:cv2.cvtColor(z,6).astype(np.float32); d=lambda q:round(float((cv2.GaussianBlur(q,(0,0),1)-cv2.GaussianBlur(q,(0,0),5)).std()),2)
for h,b in((0x4086520E,(90,240,120,80)),(0x4086520E,(300,175,120,80)),(0x12C23307,(250,170,120,80)),(0x50C03005,(180,300,120,80)),(0x2800E011,(260,200,120,80))):
    m,C=blb.bitmap(g.load(h)[1]); a=np.ascontiguousarray(C[m][...,::-1]); O=[run(S,a),run(B,a)]; q=[G(o) for o in O]; print(f'{h:08X} detail small {d(q[0])} bigger {d(q[1])} | average difference {np.abs(q[0]-q[1]).mean():.2f} of 255'); x,y,w,e=b; k=np.s_[y*4:(y+e)*4,x*4:(x+w)*4]
    R.append(np.hstack([cv2.copyMakeBorder(z[k],2,2,2,2,0) for z in(cv2.resize(a,None,fx=4,fy=4,interpolation=0),*O)]))
for j,s in enumerate(('Original','Small model','Bigger model')): cv2.putText(R[0],s,(j*484+8,28),0,.9,(255,255,255),2)
cv2.imwrite('out/big_rooms.png',np.vstack(R))
