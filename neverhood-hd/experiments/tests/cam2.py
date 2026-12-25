import urllib.request,numpy as np,cv2
b=urllib.request.urlopen(urllib.request.Request('https://upload.wikimedia.org/wikipedia/commons/7/77/Cirsium_eriophorum.jpg',headers={'User-Agent':'photo-metadata-check/1.0'}),timeout=40).read()
i=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)[...,::-1].astype(np.float32); print('size',i.shape,'JPEG tables:',[int(x) for k in [b.find(b'\xff\xdb')] for x in b[k+5:k+13]])
H,W=i.shape[:2]; s=256; w=np.hanning(s)[:,None]*np.hanning(s)
ch={'red':i[...,0],'green':i[...,1],'blue':i[...,2],'red-green':i[...,0]-i[...,1],'blue-green':i[...,2]-i[...,1]}
print('energy by detail size (dB vs 0.05 cycles/px). columns: 0.1 .15 .2 .25 .3 .35 .4 .45 .5')
for n,c in ch.items():
    P=np.zeros((s,s)); 
    for y in range(0,H-s+1,128):
        for x in range(0,W-s+1,128): t=c[y:y+s,x:x+s]; P+=np.abs(np.fft.fft2((t-t.mean())*w))**2
    for d,v in(('across',P[:, :][np.r_[0:6,-5:0]].mean(0)),('down',P[:,np.r_[0:6,-5:0]].mean(1))):
        q=lambda f:v[max(1,int(f*s)-2):int(f*s)+3].mean(); print(f'  {n:10s} {d:6s}',[round(float(10*np.log10(q(f)/q(.05))),1) for f in(.1,.15,.2,.25,.3,.35,.4,.45,.495)]); 
        r=v[8:128]/np.array([np.median(v[max(1,k-6):k+7]) for k in range(8,128)]); k=np.argsort(-r)[:3]; print('      strongest regular patterns: ',[(round(float((a+8)/s),3),round(float(r[a]),1)) for a in k])
# noise: flattest blocks
g=i@np.float32([.3,.6,.1]); B=[]
for y in range(16,H-48,16):
    for x in range(16,W-48,16):
        t=i[y:y+32,x:x+32]; e=t-cv2.GaussianBlur(i[y-8:y+40,x-8:x+40],(0,0),4)[8:40,8:40]; B.append((e.std(),t.mean(),y,x))
B.sort(); B=B[:80]; print('flattest blocks: noise',np.percentile([b[0] for b in B],[5,50,95]).round(2),'brightness',np.percentile([b[1] for b in B],[5,50,95]).round())
E=[(i-cv2.GaussianBlur(i,(0,0),4))[y:y+32,x:x+32] for _,_,y,x in B]
for c,n in enumerate(('red','green','blue')):
    v=np.mean([(e[...,c]**2).mean() for e in E]); print('  ',n,'%.2f'%v**.5,'correlation right 1,2,3:',[round(float(np.mean([(e[:,:-k,c]*e[:,k:,c]).mean() for e in E])/v),2) for k in(1,2,3)],'down:',[round(float(np.mean([(e[:-k,:,c]*e[k:,:,c]).mean() for e in E])/v),2) for k in(1,2,3)])
m=np.abs(cv2.Laplacian(g,5)); m=cv2.blur(m,(300,300)); y,x=np.unravel_index(m[150:-150,150:-150].argmax(),(H-300,W-300)); c=i[y:y+300,x:x+300]; _,_,yy,xx=B[40]; yy=min(yy,H-100); xx=min(xx,W-100); f=i[yy:yy+100,xx:xx+100]
z=lambda t,k:cv2.resize(t,None,fx=k,fy=k,interpolation=0); a=z(c,2); f=np.clip((f-f.mean((0,1)))*5+128,0,255); p=np.hstack([cv2.resize(i,(450,600),interpolation=3),a,z(f,6)]); cv2.imwrite('out/rd175_look.png',np.clip(p,0,255)[...,::-1])
