from nh import *
from PIL import Image; import os,subprocess,pathlib
os.makedirs('out/room',exist_ok=True); os.makedirs('out/klay',exist_ok=True)
h,ix=index('i.blb')
bg,pl=bitmap(load(h,ix[0x4086520E])); bg=bg.copy()
Image.fromarray(pl[bg]).save('out/room/bg.png')
print('colors used',len(np.unique(bg)))
sh,sx=index('s.blb')
def anim(a):
    d=load(sh,sx[a])if sx[a][1]!=101 else None
    if d is None: print(hex(a),'shared entry',sx[a]);return None
    n,s0,so,po=struct.unpack_from('<HHII',d); 
    for i in range(n):
        q,c,o=struct.unpack_from('<IHH',d,12+8*i)
        if q==a: break
    fr=[]
    for i in range(c):
        v=struct.unpack_from('<IH hhhh hh hhhh I',d[s0+o+32*i:s0+o+32*i+26]+b'\0\0'+d[s0+o+32*i+28:s0+o+32*i+32]) if 0 else None
        b=d[s0+o+32*i:s0+o+32*i+32]; dx,dy,w,hh=struct.unpack_from('<hhhh',b,6); off=struct.unpack_from('<I',b,28)[0]
        fr.append((dx,dy,rle(d[so+off:],w,hh)))
    p=pal(d[po:po+1024]) if po else None
    print(hex(a),c,'frames',[f[2].shape for f in fr[:3]],'palette',p is not None); return fr,p
for a in (0x5420E254,0x1A249001,0x5B20C814,0xD122C137,0x5C48C506):
    r=anim(a) if a in sx else print(hex(a),'missing')
    if not r: continue
    fr,p=r; 
    x0=min(f[0] for f in fr);y0=min(f[1] for f in fr);x1=max(f[0]+f[2].shape[1] for f in fr);y1=max(f[1]+f[2].shape[0] for f in fr)
    q=p if p is not None else pl
    for i,(x,y,m) in enumerate(fr):
        A=np.zeros((y1-y0,x1-x0,4),np.uint8); s=A[y-y0:y-y0+m.shape[0],x-x0:x-x0+m.shape[1]]
        s[...,:3]=q[m]; s[...,3]=(m>0)*255
        Image.fromarray(A).save(f'out/klay/{a:08X}_{i:02d}.png')
def vid(f,a):
    h,ix=index(f); r=ix[a]; h.seek(r[4]); pathlib.Path(f'out/vid/{a:08X}.smk').write_bytes(h.read(r[5]))
vid('t.blb',0x000D0451);vid('t.blb',0x04088A09);vid('t.blb',0x000C4145);vid('c.blb',0x80982841)
ps=[subprocess.Popen(['ffmpeg','-v','error','-y','-i',str(f),'-vf',"select='not(mod(n,24))',scale=320:240,tile=5x1",'-frames:v','1',str(f)[:-4]+'.png']) for f in pathlib.Path('out/vid').glob('*.smk')]
[p.wait() for p in ps]
fs=sorted(pathlib.Path('out/klay').glob('*.png')); ims=[Image.open(f) for f in fs][::4][:24]
S=Image.new('RGB',(1600,1500),(90,90,120)); S.paste(Image.open('out/room/bg.png'),(0,0)); x=650;y=0
for im in ims:
    if x+im.width>1600:x=650;y+=165
    if y<480: S.paste(im,(x,y),im)
    x+=im.width+4
for i,f in enumerate(sorted(pathlib.Path('out/vid').glob('*.png'))): S.paste(Image.open(f),(0,490+i*245))
S.save('out/samples.png')
