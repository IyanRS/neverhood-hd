exec(open('dith3.py').read().split("g=game()")[0]); import glob
F=sorted(glob.glob('D:/neverhood-train/data3/scenes/*.png'))[:40]; Q={}
R=np.random.RandomState(1)
for f in F:
    t=cv2.imread(f)[:256,:256,::-1].astype(np.float32); s=cv2.resize(t,(64,64),interpolation=cv2.INTER_AREA); s=s+R.randn(64,64,3).astype(np.float32)*2; pal=cv2.kmeans(s.reshape(-1,3),64,None,(3,8,1.),1,cv2.KMEANS_PP_CENTERS)[2]; pal=np.clip((pal/4).round()*4,0,255)
    for n,k,am in(('exact (Floyd-Steinberg)','Floyd-Steinberg',1),('Floyd-Steinberg 70%','Floyd-Steinberg',.7),('right and down','right and down',1),('right and down 70%','right and down',.7),('Burkes','Burkes',1),('Stucki','Stucki',1),('Atkinson','Atkinson',1),('no dithering','none',1)):
        o=pal[go(np.clip(s,0,255),pal,[(x,y,w*am) for x,y,w in KS[k]])].astype(np.uint8); u=run(m,np.ascontiguousarray(o[...,::-1]))[...,::-1].astype(np.float32); Q.setdefault(n,[]).append(-10*np.log10(((u-t)**2).mean()/65025))
print('how close our model gets to the truth (dB, 0.1 is invisible):',{k:round(float(np.mean(v)),2) for k,v in Q.items()})
