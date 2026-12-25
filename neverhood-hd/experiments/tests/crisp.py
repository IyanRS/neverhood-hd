from lib import *
u=cv2.imread('out/room_s7.png').astype(np.float32); g=game(); d,C=blb.bitmap(g.load(bake.ROOM)[1])[:2]; o=np.ascontiguousarray(C[d][...,::-1]); A=np.load('out/arm.npy')
def crisp(u,k):
    """strengthens relief of 2-12 HD px in the brightness; faint grain and strong outlines stay as they are"""
    l=np.log(cv2.cvtColor(u,6)+8); out=l.copy(); q=l
    for s,w in((2,.7),(4,1),(8,.8),(16,.4)):
        n=cv2.GaussianBlur(l,(0,0),s); b=q-n; q=n; e=np.sqrt(cv2.GaussianBlur(b*b,(0,0),s*2)); t=.004; gain=np.clip((e-t)/(2*t),0,1)*np.clip((.10-e)/.05,0,1); out+=b*gain*w*k
    return np.clip(((u+8)*np.exp(out-l)[...,None])-8,0,255)
G=lambda z:np.log(cv2.cvtColor(np.ascontiguousarray(z).astype(np.uint8),6).astype(np.float32)+8)
def b(t):
    q=G(t); v=[]
    for s in(1,2,4,8): n=cv2.GaussianBlur(q,(0,0),s); v.append(100*(q-n)[12:-12,12:-12].std()); q=n
    return np.array(v).round(1)
V={'Now':u,'Crisper':crisp(u,.6),'Much crisper':crisp(u,1.3)}
for n,(y,x) in {'dents left of window':(520,280),'dents above window':(200,480)}.items(): print(n,{k:b(cv2.resize(v,None,fx=.5,fy=.5,interpolation=3)[y:y+180,x:x+200]).tolist() for k,v in V.items()})
f=lambda z:cv2.cvtColor(z.astype(np.uint8),6).astype(np.float32); print('grain on flat wall',{k:round(float((f(v)-cv2.GaussianBlur(f(v),(0,0),3))[1230:1350,1700:1850].std()),2) for k,v in V.items()})
R=[]
for y,x in((1040,520),(380,900),(720,2060)): c=np.s_[y:y+400,x:x+480]; R.append(np.hstack([cv2.copyMakeBorder(z[c].astype(np.uint8),2,2,2,2,0) for z in(cv2.resize(o,None,fx=4,fy=4,interpolation=0),*V.values())]))
for j,s in enumerate(('Original',*V)): cv2.putText(R[0],s,(j*484+10,32),0,.9,(255,255,255),2)
cv2.imwrite('out/crisp.png',np.vstack(R)); cv2.imwrite('out/crisp-room.png',np.hstack([cv2.resize(V[k].astype(np.uint8),(1280,960),interpolation=3) for k in('Now','Crisper')]))
