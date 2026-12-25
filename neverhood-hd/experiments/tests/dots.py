import sys,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); from lib import *; import scenes,glob
cv2.setNumThreads(2); K=np.float32([[1,-2,1],[-2,4,-2],[1,-2,1]])/6
def st(p): e=np.abs(cv2.filter2D(p.astype(np.float32),-1,K)).sum(2); return float(np.median(e)),len(np.unique(p.reshape(-1,3),axis=0))   # typical dot strength, number of colours
g=game(); m,C=blb.bitmap(g.load(bake.ROOM)[1]); a=C[m]
for n,(x,y,w,h) in dict(window_top=(312,182,100,24),window_side=(292,250,24,70),wall=(120,260,100,60),floor=(200,440,200,35)).items(): s=st(a[y:y+h,x:x+w]); print(f'first room {n:12s} dots {s[0]:.1f}, {s[1]} colours')
R=[]
for h,(f,e) in list(g.entries.items()):
    if e[0]!=2: continue
    m,C=blb.bitmap(g.load(h)[1])
    if m is None or C is None or m.shape!=(480,640): continue
    b=C[m]; R+=[st(b[y:y+64,x:x+64]) for y in range(16,400,96) for x in range(0,576,96) if b[y:y+64,x:x+64].mean()>25]
r=random.Random(2); T=[]
for f in r.sample(sorted(glob.glob('D:/neverhood-train/data/scenes/*.png')),250): i=cv2.imread(f)[:256,:256,::-1].copy(); T.append(st(scenes.degrade(i,r)))
R,T=np.array(R),np.array(T); q=[25,50,75,90,97]
print('all rooms: patches',len(R),'dot strength',np.percentile(R[:,0],q).round(1),'colours',np.percentile(R[:,1],q).round()); print('training :',len(T),'dot strength',np.percentile(T[:,0],q).round(1),'colours',np.percentile(T[:,1],q).round())
w=st(a[182:206,312:412])[0]; print('as strong as the window top or stronger: rooms %.0f%%, training %.0f%%'%(100*(R[:,0]>=w).mean(),100*(T[:,0]>=w).mean()))
# sharpness of what the model is asked to produce
hf=lambda p:(lambda z:float(np.abs(z-cv2.GaussianBlur(z,(0,0),1)).mean()/max(z.std(),1)*100))(cv2.imread(p,0).astype(np.float32))
for n,p in(('rendered scenes','scenes/*.png'),('film tiles','films/*.png'),('2K textures','ph/*_diff.*')): print('fine detail in targets,',n,round(np.median([hf(x) for x in r.sample(glob.glob('D:/neverhood-train/data/'+p),40)]),2))
