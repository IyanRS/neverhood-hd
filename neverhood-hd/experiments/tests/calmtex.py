"""How much fine texture do calm clay surfaces have: in the truth of the training pictures, and in what the model makes of them? usage: calmtex.py MODEL..."""
import sys; N=sys.argv[1:]; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
import glob,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
M={n:model(f'D:/neverhood-train/runs/{n}.pth') for n in N}; r=random.Random(5); gy=lambda a:cv2.cvtColor(np.ascontiguousarray(a),6).astype(np.float32); bl=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
W=[]
for kind in('sculpted','scenes'):
    F=sorted(glob.glob(f'D:/neverhood-train/data3/{kind}/*.png'))[:40]; R={k:[] for k in['truth']+N}; C={k:[] for k in N}
    for p in F:
        t=cv2.imread(p)[:384,:384]; s=np.ascontiguousarray(scenes.degrade(t[...,::-1].copy(),r,0.)[...,::-1].astype(np.uint8)); f=gy(t); calm=np.sqrt(bl((bl(f,2)-bl(f,10))**2,8))<np.percentile(np.sqrt(bl((bl(f,2)-bl(f,10))**2,8)),50); hp=lambda a:gy(a)-bl(gy(a),2); L=bl(f,8)+4
        R['truth'].append((hp(t)/L)[calm].std()*100); row=[t]
        for n,m in M.items(): o=run(m,s); R[n].append((hp(o)/L)[calm].std()*100); C[n].append(np.corrcoef(hp(o)[calm],hp(t)[calm])[0,1]); row.append(o)
        if len(W)<6 and p in F[:3]: W.append(np.hstack([x[60:320,60:320] for x in row]))
    print(kind,'fine texture in the calm half, % of the light:',{k:round(float(np.median(v)),2) for k,v in R.items()},'| how right:',{k:round(float(np.median(v)),2) for k,v in C.items()})
cv2.imwrite('out/calmtex.png',cv2.resize(np.vstack(W),None,fx=1.2,fy=1.2,interpolation=2))
