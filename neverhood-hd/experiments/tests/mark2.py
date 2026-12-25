import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
import subprocess,shutil
g=game(); d,C=blb.bitmap(g.load(bake.ROOM)[1])[:2]; o=np.ascontiguousarray(C[d][...,::-1]).copy(); X,Y=190,235; o=o[Y:Y+120,X:X+130].copy()   # around the mark
m=model('D:/neverhood-train/runs/s7.pth'); ar=lambda z,k:cv2.resize(z,None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA); one=run(m,o)
R={'Now':one}
R['Twice, averaged']=ar(run(m,one),4)
# ensemble: 8 flips/turns averaged, a different use of averaging
E=[]
for k in range(4):
    for f in(0,1): z=np.rot90(o,k); z=z[:,::-1] if f else z; q=run(m,np.ascontiguousarray(z)); q=q[:,::-1] if f else q; E.append(np.rot90(q,-k).astype(np.float32))
R['8 tries averaged']=np.mean(E,0).round().astype(np.uint8)
# start again from the cleaned picture at the original size: no dots left, so a model may sharpen
clean=ar(one,4); half=ar(one,2)
R['Cleaned, again']=run(m,clean)
R['Half size, again']=ar(run(m,half),2)
shutil.rmtree('tmpm',ignore_errors=True); os.makedirs('tmpm/in'); cv2.imwrite('tmpm/in/clean.png',cv2.copyMakeBorder(clean,8,8,8,8,cv2.BORDER_REPLICATE)); cv2.imwrite('tmpm/in/half.png',cv2.copyMakeBorder(half,8,8,8,8,cv2.BORDER_REPLICATE))
for n in('4xNomos8kSC','4xLSDIRplusC'):
    up(os.path.abspath('tmpm/in'),os.path.abspath('tmpm/'+n),model=n); q=cv2.imread(f'tmpm/{n}/clean.png')[32:-32,32:-32]; R[n[2:]+' on cleaned']=q; q=cv2.imread(f'tmpm/{n}/half.png')[32:-32,32:-32]; R[n[2:]+' on half']=ar(q,2)
np.savez('out/mark.npz',o=o,**{k.replace(' ','_').replace(',',''):v for k,v in R.items()})
G=lambda z:cv2.cvtColor(np.ascontiguousarray(z),6).astype(np.float32)
# profile through the mark towards the lower right, averaged sideways, in the original with its uncertainty
go=G(o); cx,cy=259-X,304-Y; r=np.arange(-9,17); s=np.arange(-3,4)
for ang in(20,45,70):
    a=np.deg2rad(ang); x=(cx+r[None]*np.cos(a)-s[:,None]*np.sin(a)).astype(np.float32); y=(cy+r[None]*np.sin(a)+s[:,None]*np.cos(a)).astype(np.float32); P=cv2.remap(go,x,y,1); H=cv2.remap(G(ar(one,4)),x,y,1).mean(0); print(f'angle {ang}: original',P.mean(0).round().astype(int).tolist(),'+-%.1f'%(P.std(0).mean()/np.sqrt(len(s)))); print('           ours    ',H.round().astype(int).tolist())
for k,v in R.items(): print(f'{k:28s} back at the original size, difference to it after averaging: {np.abs(cv2.GaussianBlur(ar(v,4).astype(np.float32),(0,0),1.5)-cv2.GaussianBlur(o.astype(np.float32),(0,0),1.5))[8:-8,8:-8].mean():.2f}')
c=lambda z:z[(261-Y)*4:(341-Y)*4,(218-X)*4:(302-X)*4]; T=[('Original',cv2.resize(o,None,fx=4,fy=4,interpolation=0)),('Original, dots blurred',cv2.resize(cv2.GaussianBlur(o,(0,0),1.1),None,fx=4,fy=4,interpolation=2))]+list(R.items()); I=[]
for n,z in T: q=cv2.copyMakeBorder(cv2.resize(c(z),None,fx=1.4,fy=1.4,interpolation=2),2,2,2,2,0); cv2.putText(q,n,(8,24),0,.65,(255,255,255),2); I.append(q)
while len(I)%4: I.append(I[0]*0)
cv2.imwrite('out/mark.png',np.vstack([np.hstack(I[i:i+4]) for i in range(0,len(I),4)]))
