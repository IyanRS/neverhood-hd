"""How jagged and how sharp the outlines are, over the whole video: jcheck.py HASH name=<avi|folder> ..."""
import sys; from edges import *; from vcheck import reader
def f(v):
    cv2.setNumThreads(1); n,i,P=v; lo=np.array(np.load(f'{R}cutscenes/{n}/lo.npy',mmap_mode='r')[i]); return [jag(z,lo) for z in [reader(p,i)(i) for p in P]+[lo.repeat(4,0).repeat(4,1)]]
if __name__=='__main__':
    n=sys.argv[1]; L=[x.split('=',1) for x in sys.argv[2:]]; N=len(np.load(f'{R}cutscenes/{n}/lo.npy',mmap_mode='r'))
    with ProcessPoolExecutor(10) as x: A=np.nanmean(list(x.map(f,[(n,i,[p for _,p in L]) for i in range(5,N,12)])),0)
    for q,v in zip([a for a,_ in L]+['original'],A): print(f'{q:10s} jagged {v[0]:.2f} sharp {v[1]:.2f}')
