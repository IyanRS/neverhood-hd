"""The intro's last step, as in carryfull.py, into a folder: redo.py OUT [stale marks].
Needs cutscenes/001A0005 with png/ (m3video.py), lo.npy and rigid3.npz (rigid.py)"""
import sys,os; from hold import *; from grain import core
out=sys.argv[1]; stale=float(sys.argv[2]) if len(sys.argv)>2 else 0; marks=float(sys.argv[3]) if len(sys.argv)>3 else .9; H_=os.path.dirname(os.path.abspath(__file__)); D=R+'cutscenes/001A0005/'
q=open(H_+'/carry.py').read().replace('-.35)/.5',f'-{marks})/.5'); exec(compile(q,'carry','exec'))
def part(v):
    cv2.setNumThreads(3); a,b_=v; lo=np.load(D+'lo.npy',mmap_mode='r'); Z=np.load(D+'rigid3.npz'); M,q=Z['M'],Z['q']; h=Carry(3,7,1.6,stale=stale) if a>=158 else None; g=Hold(2.5,6); mv=0
    for i in range(a,b_):
        new=core(cv2.imread(f'{D}png/{i:04d}.png'),3); o=h(np.array(lo[i]),new,i in CUTS,None if np.isnan(M[i,0,0]) else M[i],q[i,0]) if h else g(np.array(lo[i]),new,i in CUTS); mv+=bool(h and h.moved)
        open(f'{D}{out}/{i:04d}.jpg','wb').write(cv2.imencode('.jpg',np.clip(o+.5,0,255).astype(np.uint8),[1,90])[1].tobytes())
    return f'{a}-{b_}: moved along in {mv} frames'
if __name__=='__main__':
    os.makedirs(D+out,exist_ok=True); n=len(np.load(D+'lo.npy',mmap_mode='r'))
    with ProcessPoolExecutor(4) as x: print(out,'; '.join(x.map(part,[(158,787),(0,158),(787,n)])))
