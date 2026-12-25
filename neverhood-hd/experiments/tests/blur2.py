from chan import *
import glob
SC=r'D:/neverhood-hd/repo/neverhood-hd/training'
import ctypes
D=None
def dith(s,pal):
    D=ctypes.CDLL(SC+'/dither.dll'); s=np.ascontiguousarray(s,np.float32); pal=np.ascontiguousarray(pal,np.uint8); o=np.zeros(s.shape[:2],np.uint8); v=ctypes.c_void_p; D.dither(s.ctypes.data_as(v),s.shape[1],s.shape[0],pal.ctypes.data_as(v),len(pal),ctypes.c_float(1),o.ctypes.data_as(v)); return pal[o]
def train(a):
    f,b=a; z=cv2.imread(f)[...,::-1].astype(np.float32); z=cv2.GaussianBlur(z,(0,0),b) if b else z; s=cv2.resize(z,None,fx=.25,fy=.25,interpolation=3); s=np.clip(s+np.random.RandomState(1).randn(*s.shape)*2,0,255).astype(np.float32); pal=cv2.kmeans(s.reshape(-1,3),96,None,(3,5,1.),1,cv2.KMEANS_RANDOM_CENTERS)[2]; return b,widths(dith(s,np.clip(pal,0,255)))
def rm(h): return 'room',job(h)
def do(t): return train(t[1]) if t[0]=='t' else rm(t[1])
if __name__=='__main__':
    from multiprocessing import Pool
    T=time.time(); g=game(); E=list(g.entries); random.Random(4).shuffle(E); F=sorted(glob.glob('D:/neverhood-train/data3/scenes/*.png'))[:220]; R={}
    J=[('r',h) for h in E[:700]]+[('t',(f,b)) for f in F for b in(0,1.5,3,4.5,6)]; random.Random(1).shuffle(J); p=Pool(9)
    for k,w in p.imap_unordered(do,J,chunksize=4):
        if w: R.setdefault(k,[]).extend(w)
        if time.time()-T>75: break
    p.terminate(); d,C=blb.bitmap(g.load(0x4086520E)[1])[:2]; R['first room']=widths(np.asarray(C)[np.asarray(d)][...,:3])
    print('edge softness in original pixels, sharpest 5% / 10% / 25% / middle')
    for k in sorted(R,key=str): A=np.array(R[k])[:,1]; print(f'  {("training, blur "+str(k)) if not isinstance(k,str) else k:22s} {len(A):6d} edges:',np.percentile(A,[5,10,25,50]).round(2).tolist())
    sys.stdout.flush(); os._exit(0)
