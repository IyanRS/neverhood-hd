from lib import *
g=game()
for h in(0x4086520E,0x12C23307,0x50C03005,0x2800E011):
    d,C=blb.bitmap(g.load(h)[1])[:2]; C=np.asarray(C)[:,:3].astype(np.float32); d=np.asarray(d); L=C@np.float32([.299,.587,.114]); z=L[d]; n=len(np.unique(d)); print(f'{h:08X}',d.shape,'colors used',n,'palette steps mod 4:',np.unique(np.asarray(C,int)%4))
    # neighbor statistics of the dots, in smooth places: remove the picture, keep the dots
    e=z-cv2.GaussianBlur(z,(0,0),2.5); g2=np.hypot(cv2.Sobel(cv2.GaussianBlur(z,(0,0),2.5),5,1,0),cv2.Sobel(cv2.GaussianBlur(z,(0,0),2.5),5,0,1))/8; k=(g2<1.0)&(cv2.blur(e*e,(9,9))>1); k[:4]=k[-4:]=0; k[:,:4]=k[:,-4:]=0; ys,xs=np.nonzero(k); v=(e[ys,xs]**2).mean()
    print('  smooth places %.0f%%, correlation with neighbors (dx -2..2):'%(100*k.mean()))
    for dy in(0,1,2): print('   dy',dy,[round(float((e[ys,xs]*e[ys+dy,xs+dx]).mean()/v),2) for dx in range(-3,4)])
    # an ordered pattern repeats every 2, 4 or 8 pixels
    F=np.zeros((64,64)); c=0
    for y in range(0,d.shape[0]-64,32):
        for x in range(0,d.shape[1]-64,32):
            if k[y:y+64,x:x+64].mean()>.8: w=np.hanning(64)[:,None]*np.hanning(64); F+=np.abs(np.fft.fft2(e[y:y+64,x:x+64]*w))**2; c+=1
    if c: 
        m=np.median(F[F>0]); print('  blocks',c,'strength at period 2,4,8 over the median:',{f'({a},{b})':round(float(F[a,b]/m),1) for a,b in((32,32),(0,32),(32,0),(16,16),(0,16),(16,0),(16,32),(8,8),(32,16))})
