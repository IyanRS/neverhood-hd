from lib import *
g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); R=[]
os.makedirs('qe',exist_ok=True); os.makedirs('sw/in',exist_ok=True); os.makedirs('sw/up',exist_ok=True); Is=[]
P=((0x40A0C034,[8,10,12,20]),(0x543CD054,[4,30]),(0x5420E254,[0]),(0x5B20C814,[4,44]),(0x5120E137,[5]),(0xD122C137,[10,70]))
for h,fs in P:
    fr=blb.animation(g.load(h)[1],h)
    for f in fs: Is.append((h,f,dict(name=f'{h:08X}_{f}',pixels=fr[f],kind='klaymen',context=None,model='4xNomos8kSC')))
for h,f,I in Is: I['input']=bake.prepare('sw',C,I)
bake.upscale('sw',types.SimpleNamespace(upscaler=os.path.abspath('dl/esr/realesrgan-ncnn-vulkan.exe'),models=os.path.abspath('dl/models'),model='4xNomos8kSC'),sorted({I['input'] for _,_,I in Is}))
ix=index()
for h,f,I in Is:
    bake.pack('sw','qe',C,I); m=I['pixels']; s=(m>0)&(m!=64); y0=np.flatnonzero(s.any(1))[0]; cx=int(np.flatnonzero(s[y0:y0+12].any(0)).mean()); x0=max(0,min(cx-15,m.shape[1]-32)); w=min(32,m.shape[1])
    a=np.where((m>0)[...,None],C[m][...,::-1],(110,80,160)).astype(np.uint8); c=cv2.imread(f"sw/in/{I['input']}.png")[8:-8,8:-8].copy(); c[~s]=(110,80,160)
    k=np.s_[y0*4:(y0+30)*4,x0*4:(x0+w)*4]; n=lambda i:cv2.resize(i,None,fx=4,fy=4,interpolation=0); o=np.zeros((258,1040,3),np.uint8)
    for j,i in enumerate((n(a),n(c),flat(L(ix[h,f])),flat(L(I['name'],'qe')))): z=cv2.resize(i[k],None,fx=2,fy=2,interpolation=0 if j<2 else 2); o[:z.shape[0],j*260:j*260+z.shape[1]]=z
    cv2.putText(o,I['name'],(4,252),0,.45,(255,255,255)); R.append(o)
    if (h,f)==(0x40A0C034,10): print('\n'.join(' '.join(f'{v:2d}' if v else ' .' for v in r[x0:x0+w]) for r in m[y0:y0+18]))
if len(R)%2: R.append(R[0]*0)
cv2.imwrite('out/stem.png',np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)]))
