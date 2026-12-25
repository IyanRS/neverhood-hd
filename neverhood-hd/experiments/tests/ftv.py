import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1]; r=np.ascontiguousarray(C[blb.bitmap(g.load(bake.ROOM)[1])[0]][...,::-1]); m=model('D:/neverhood-train/runs/s2.pth'); d=bake.dedither
V={'raw':r,'light':d(r),'half two':cv2.addWeighted(r,.4,bake.soften(r,'room'),.6,0),'two':bake.soften(r,'room')}
U={k:run(m,v) for k,v in V.items()}; U['avg raw+two']=cv2.addWeighted(U['raw'],.5,U['two'],.5,0)
c=lambda i,x,y,w,h:i[y*4:(y+h)*4,x*4:(x+w)*4]; R=[np.hstack([c(u,*b) for u in U.values()]) for b in((292,172,95,75),(370,190,95,60),(120,235,95,60))]
for j,k in enumerate(U): cv2.putText(R[0],k,(j*380+6,24),0,.7,(255,255,255),2)
cv2.imwrite('out/ftv.png',np.vstack(R))
