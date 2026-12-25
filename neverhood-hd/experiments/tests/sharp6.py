import sys; A=sys.argv[1:] or ['s5','s6']; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); M=[model(f'D:/neverhood-train/runs/{n}.pth') for n in A]; G=lambda z:cv2.cvtColor(z,6).astype(np.float32); bp=lambda q,a,b:float((cv2.GaussianBlur(q,(0,0),a)-cv2.GaussianBlur(q,(0,0),b)).std())
def rows(L,out,fac=1):
    R=[]
    for h,b in L:
        m,C=blb.bitmap(g.load(h)[1]); a=np.ascontiguousarray(C[m][...,::-1]); O=[run(x,a) for x in M]; x,y,w,e=b; k=np.s_[y*4:(y+e)*4,x*4:(x+w)*4]; q=[G(o) for o in O]
        print(f'{h:08X} {b}',' | '.join(f'{n}: fine {bp(z,.6,1.5):.2f} detail {bp(z,1,5):.2f} in crop fine {bp(z[k],.6,1.5):.2f} detail {bp(z[k],1,5):.2f}' for n,z in zip(A,q))); R.append(np.hstack([cv2.copyMakeBorder(z[k],2,2,2,2,0) for z in(cv2.resize(a,None,fx=4,fy=4,interpolation=0),*O)]))
        if h==bake.ROOM: [cv2.imwrite(f'out/room_{n}.png',o) for n,o in zip(A,O)]
    w=b[2]*4+4
    for j,s in enumerate(['Original']+A): cv2.putText(R[0],s,(j*w+8,28),0,.9,(255,255,255),2)
    cv2.imwrite(out,np.vstack(R))
rm=bake.ROOM; rows([(rm,(290,172,120,80)),(rm,(110,225,120,80)),(rm,(400,60,120,80)),(rm,(60,60,120,80))],'out/s6_first.png'); rows([(0x4086520E,(90,240,120,80)),(0x4086520E,(300,175,120,80)),(0x12C23307,(250,170,120,80)),(0x50C03005,(180,300,120,80)),(0x2800E011,(260,200,120,80))],'out/s6_rooms.png')
