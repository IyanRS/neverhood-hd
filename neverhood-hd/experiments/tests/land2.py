import sys,os,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training')
exec(open('s9cmp.py').read().split("import random; g=game()")[0].replace("NEW=sys.argv[1]; CPU='cpu' in sys.argv;","CPU=True;"))
import scenes,glob; torch.set_num_threads(4)
class R(random.Random):
    """same steps as the training, with the many colors a whole room has"""
    def choice(s,q): return 180 if 180 in q else 1.0 if 0.85 in q else super().choice(q)
O=model('D:/neverhood-train/runs/s7.pth'); G=model('D:/neverhood-train/models/realesr-general-x4v3.pth')
hp=lambda q:cv2.cvtColor(q,6).astype(np.float32)-cv2.GaussianBlur(cv2.cvtColor(q,6).astype(np.float32),(0,0),2)
for f in sorted(glob.glob('land/?.jpg')):
    a=cv2.imread(f); k=1024/a.shape[0]; a=cv2.resize(a,None,fx=k,fy=k,interpolation=3) if k<1 else a; x=(a.shape[1]-1024)//2
    if a.shape[0]<1024 or x<0: print(f,'too small',a.shape); continue
    t=np.ascontiguousarray(a[:1024,x:x+1024]); lo=np.ascontiguousarray(scenes.degrade(t[...,::-1].copy(),R(7))[...,::-1]); u=run(O,lo); v=run(G,lo); b=cv2.resize(lo,(1024,1024),interpolation=2); ps=lambda z:-10*np.log10(((z.astype(np.float32)-t)**2).mean()/65025); s=lambda z:hp(z).std()/hp(t).std()*100
    print(f,'closeness dB: plain enlarging %.1f, general model %.1f, ours %.1f | fine detail strength: enlarging %.0f%%, general %.0f%%, ours %.0f%%'%(ps(b),ps(v),ps(u),s(b),s(v),s(u)),flush=True)
    n=os.path.basename(f)[0]; q=cv2.resize(lo,(1024,1024),interpolation=0); cv2.imwrite(f'land/{n}_all.png',np.hstack([cv2.resize(z,(640,640),interpolation=3 if z is not q else 0) for z in(t,q,u)])); e=cv2.blur(hp(t)**2,(320,320))[160:-160,160:-160]; y,xx=np.unravel_index(e.argmax(),e.shape); cv2.imwrite(f'land/{n}_zoom.png',np.hstack([z[y:y+320,xx:xx+320] for z in(t,q,v,u)])); cv2.imwrite(f'land/{n}_ours.png',u)
