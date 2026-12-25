"""Fast loop: pieces + sample Klaymen frames -> composite preview"""
import sys,os,subprocess,numpy as np,cv2,gzip,time,types,shutil,struct
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/tools'); import blb,bake
def main():
    g=blb.Game("D:/Neverhood"); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); W='qwork'; O='qhd'
    for d in('in','up'): os.makedirs(f'{W}/{d}',exist_ok=True)
    shutil.rmtree(O,ignore_errors=True); os.makedirs(O); M='4xNomos8kSC'; I=[]
    def add(n,p,k,c=None): I.append(dict(name=n,pixels=p,kind=k,context=c,model=M))
    add('room',blb.bitmap(g.load(bake.ROOM)[1])[0],'room')
    for h,f,p,c in bake.room_pieces(g,C): add(f'{h:08X}_{f}',p,'piece',c)
    for h,fs in((0x5420E254,[0]),(0x5B20C814,[10,40]),(0xD122C137,[30]),(0x5C48C506,[6])):
        a=blb.animation(g.load(h)[1],h)
        for f in fs: add(f'k{h:08X}_{f}',a[f],'klaymen')
    for i in I: i['input']=bake.prepare(W,C,i)
    bake.upscale(W,types.SimpleNamespace(upscaler=os.path.abspath('dl/esr/realesrgan-ncnn-vulkan.exe'),models=os.path.abspath('dl/models'),model=M),[i['input'] for i in I])
    for i in I: bake.pack(W,O,C,i)
    def L(n,o=O):
        d=gzip.open(f'{o}/{n}.hdz').read(); w,h=struct.unpack_from('<HH',d,4); return np.frombuffer(d,np.uint8,offset=8).reshape(h*4,w*4,4).astype(np.float32)
    ix={tuple(l.split()[:2]):l.split()[2] for l in open('D:/neverhood-hd/game/hd/index.txt')}
    old=lambda h,f:L(ix[f'{h:08X}',str(f)],'D:/neverhood-hd/game/hd')
    def put(S,a,x,y):
        x*=4;y*=4;h,w=a.shape[:2]; R=S[y:y+h,x:x+w]; a=a[:R.shape[0],:R.shape[1]]; A=a[...,3:]/255; R[:]=R*(1-A)+a[...,:3]*A
    pos={}
    for h,x,y,fl in bake.PIECES:
        d=g.load(h)[1]
        if x is None: pos[h]=[struct.unpack_from('<hh',d,6)]
        else: pos[h]=[((x-dx-p.shape[1]+1) if fl else x+dx,y+dy) for (dx,dy),p in zip(blb.frame_offsets(d,h),blb.animation(d,h))]
    out=[]
    for new in(0,1):
        G=(lambda h,f:L(f'{h:08X}_{f}')) if new else old
        S=(L('room') if new else old(bake.ROOM,0))[...,:3].copy()
        for h,x,y,fl in bake.PIECES:
            if h==0x15288120: continue
            f=14 if h==0x022C90D4 else 0; a=G(h,f); put(S,a[:,::-1] if fl else a,*pos[h][f])
        x=60
        for h,f in((0x5420E254,0),(0x5B20C814,10),(0x5B20C814,40),(0xD122C137,30),(0x5C48C506,6)):
            a=L(f'k{h:08X}_{f}') if new else old(h,f); put(S,a,x,436-a.shape[0]//4); x+=a.shape[1]//4-6
        out.append(S.round().astype(np.uint8)); cv2.imwrite(f'out/q{new}.png',out[-1])
    c=lambda b:np.hstack([o[b[1]*4:b[3]*4,b[0]*4:b[2]*4] for o in out])
    cv2.imwrite('out/qw.png',c((285,170,425,370))); cv2.imwrite('out/qd.png',cv2.resize(c((490,10,640,460)),None,fx=.75,fy=.75,interpolation=3)); cv2.imwrite('out/qk.png',np.vstack([c((60,275,260,440))])); cv2.imwrite('out/ql.png',c((30,280,130,400)))
if __name__=='__main__': main()
