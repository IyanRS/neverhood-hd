import sys; A=list(sys.argv); sys.argv=['x','.']
if __name__=='__main__': exec(open('D:/neverhood-train/evalgame.py').read().split("if __name__")[0])
else: from lib import *
from concurrent.futures import ProcessPoolExecutor
import functools,hashlib
bake.match_original=lambda i,p,c:i
W='work_ft'
def prep(C,I):
    p,k=I['pixels'],I['kind']
    if k=='piece': return bake.dedither(I['context'])
    i=np.ascontiguousarray(np.pad(C[p][...,::-1],((8,8),(8,8),(0,0)),'edge'))
    if k=='room': return bake.dedither(i)
    P=np.pad(p,8); s=np.pad(bake.body(p),8) if k=='klaymen' else P>0
    if not s.any(): return i
    return bake.fill_outside(bake.clean_outline(i,P) if k=='klaymen' else i,s)
def fin(C,O,I,u): cv2.imwrite(f"{W}/up/{I['input']}.png",u,[cv2.IMWRITE_PNG_COMPRESSION,0]); bake.pack(W,O,C,I); os.remove(f"{W}/up/{I['input']}.png")
if __name__=='__main__':
    t=time.time(); O=A[1]; os.makedirs(W+'/up',exist_ok=True); os.makedirs(O,exist_ok=True); g=game(); C=blb.bitmap(g.load(bake.ROOM)[1])[1].copy(); items={}; idx=[]
    def add(h,f,p,k,c=None):
        n=hashlib.md5(p.tobytes()+repr((p.shape,k)).encode()+(c.tobytes() if c is not None else b'')).hexdigest()[:16]; items.setdefault(n,dict(name=n,input=n,pixels=p,kind=k,context=c)); idx.append(f'{h:08X} {f} {n}')
    add(bake.ROOM,0,blb.bitmap(g.load(bake.ROOM)[1])[0],'room'); add(bake.CURSOR,0,blb.bitmap(g.load(bake.CURSOR)[1])[0],'cursor')
    for h,f,p,c in bake.room_pieces(g,C): add(h,f,p,'piece',c)
    for h in bake.klaymen_animations():
        if h in g.entries and h not in [q[0] for q in bake.PIECES]:
            for f,p in enumerate(blb.animation(g.load(h)[1],h)): add(h,f,p,'klaymen')
    I=list(items.values()); m=model('D:/neverhood-train/runs/s2.pth'); G=0; fs=[]
    with ProcessPoolExecutor(8) as ex:
        for i,x in zip(I,ex.map(functools.partial(prep,C),I,chunksize=8)):
            a=time.time(); u=run(m,x); G+=time.time()-a; fs.append(ex.submit(fin,C,O,i,u))
            while len(fs)>60: fs.pop(0).result()
        [f.result() for f in fs]
    open(O+'/index.txt','w',newline='\n').write('\n'.join(idx)+'\n'); open(O+'/palette.bin','wb').write(C.tobytes()); print(len(I),'images, total',round(time.time()-t),'s, of which model',round(G),'s')
