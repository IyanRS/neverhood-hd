import sys; A=['s5','s6','s7']; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in A]; G=lambda z:cv2.cvtColor(z,6).astype(np.float32); hp=lambda q,s:q-cv2.GaussianBlur(q,(0,0),s)
R=[]
for h,b in((0x4086520E,(300,172,100,70)),(0x4086520E,(110,225,100,70)),(0x12C23307,(250,170,100,70)),(0x50C03005,(180,300,100,70)),(0x2800E011,(260,200,100,70))):
    m,C=blb.bitmap(g.load(h)[1]); a=np.ascontiguousarray(C[m][...,::-1]); O=[run(x,a) for x in M]; t=[]
    for o in O:
        q=hp(G(o),2); e=cv2.blur(q*q,(48,48))[::48,::48]; e=np.sqrt(np.maximum(e,0)); t.append((np.percentile(e,15),np.percentile(e,95)))      # flat parts: leftover grain, busy parts: real detail
    print(f'{h:08X}',' | '.join(f'{n}: flat {x[0]:.2f} busy {x[1]:.2f}' for n,x in zip(A,t))); x,y,w,e=b; k=np.s_[y*4:(y+e)*4,x*4:(x+w)*4]; R.append(np.hstack([cv2.copyMakeBorder(z[k],2,2,2,2,0) for z in(cv2.resize(a,None,fx=4,fy=4,interpolation=0),*O)]))
    if len(R)==1: print('window grain',[round(float(hp(G(o),2)[178*4:196*4,335*4:390*4].std()),2) for o in O])
for j,s in enumerate(('Original','Now in the game','Sharper examples','With camera noise')): cv2.putText(R[0],s,(j*404+8,26),0,.8,(255,255,255),2)
cv2.imwrite('out/s7_rooms.png',np.vstack(R))
