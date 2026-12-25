import sys; sys.argv=['x','.']; exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
import importlib; from scipy.ndimage import distance_transform_edt as edt
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); m=model('D:/neverhood-train/runs/s7.pth'); bg=np.array((110,80,160)); P=8
pad=lambda z:np.pad(z,P)
def joint(p,S,brown):
    b=bake.body(p); i=np.ascontiguousarray(np.pad(C[p][...,::-1],((P,P),(P,P),(0,0)),'edge')); q=bake.clean_outline(i,pad(p),pad(b))
    if brown:
        s=pad(S); q=np.where(s[...,None],bake.brown_stem(i,pad(p),s),q)
        # the head's edge must not take its colors from the stem
        h=pad(b&~S); q2=bake.clean_outline(i,np.where(h,pad(p),0),h); q=np.where(h[...,None],q2,q)
    q=bake.fill_outside(q,pad(b)); return bake.restore_light(run(m,np.ascontiguousarray(q))[32:-32,32:-32].astype(np.float32),q[P:-P,P:-P].astype(np.float32),b)
def separate(p,S):
    b=bake.body(p); H=b&~S; out=[]
    for part,st in((H,0),(S,1)):
        i=np.ascontiguousarray(np.pad(C[p][...,::-1],((P,P),(P,P),(0,0)),'edge')); q=np.where(pad(part),pad(p),0); q=bake.brown_stem(i,q,pad(part)) if st else bake.clean_outline(i,q,pad(part)); q=bake.fill_outside(q,pad(part)); out.append(bake.restore_light(run(m,np.ascontiguousarray(q))[32:-32,32:-32].astype(np.float32),q[P:-P,P:-P].astype(np.float32),part))
    n=edt(~b,return_indices=True)[1]; l=bake.enlarge(S[n[0],n[1]].astype(np.float32),.8); l=np.clip((l-.5)*4+.5,0,1)[...,None]; return out[0]*(1-l)+out[1]*l
R=[]
for h,f in((0x40A0C034,10),(0x1C28C178,0),(0x527AC970,61),(0x5B20C814,66),(0x40A0C034,76),(0xD122C137,21),(0x1CD89029,10),(0x5C7080D4,3),(0xF135CC21,9),(0x5C48C506,5),(0x5420E254,0),(0x2838C010,84)):
    A=blb.animation(g.load(h)[1],h)
    if f>=len(A): f=len(A)-1
    p=A[f]; b=bake.body(p); S=bake.find_stem(p,C)
    if S is None: print(hex(h),f,'none'); continue
    a=bake.smooth_outline(bake.body(p,True))[...,None]; T=[cv2.resize(np.where(b[...,None],C[p][...,::-1],bg).astype(np.uint8),None,fx=4,fy=4,interpolation=0)]+[(u*a+bg*(1-a)).astype(np.uint8) for u in(joint(p,S,0),separate(p,S),joint(p,S,1))]
    y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-12,p.shape[1]-24)); c=np.s_[y0*4:(y0+24)*4,x0*4:(x0+24)*4]; t=np.hstack([cv2.copyMakeBorder(cv2.resize(z[c],(230,230),interpolation=2 if j else 0),1,1,1,1,0) for j,z in enumerate(T)]); cv2.putText(t,f'{h>>16:04X}/{f}',(5,224),0,.45,(255,255,255),1); R.append(t)
for k in(0,1):
    for j,s in enumerate(('Original','First version','Separate','Together, brown')): cv2.putText(R[k],s,(j*232+6,20),0,.55,(255,255,255),2)
if len(R)%2: R.append(R[0]*0)
cv2.imwrite('out/stem5.png',np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)]))
