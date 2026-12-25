from chan import *
def one(h):
    r=job(h); return h,(None if not r or len(r)<30 else (len(r),*np.percentile(np.array(r)[:,1],[10,25,50])))
if __name__=='__main__':
    from multiprocessing import Pool
    T=time.time(); g=game(); E=list(g.entries); random.Random(4).shuffle(E); p=Pool(9); R={}
    for h,r in p.imap_unordered(one,[0x4086520E]+E[:1500],chunksize=2):
        if r: R[h]=r
        if time.time()-T>70: break
    p.terminate(); f=R[0x4086520E]; A=np.array(list(R.values())); print(len(R),'rooms with 30 edges or more. First room:',f[0],'edges, softness 10%/25%/middle',np.round(f[1:],2)); print('typical room:',np.median(A[:,1:],0).round(2),' share of rooms that are sharper than the first:',[f'{100*(A[:,i]<f[i]).mean():.0f}%' for i in(1,2,3)])
    s=A[:,1]; print('rooms by their sharpest edges: under 1.3: %d, 1.3-1.6: %d, 1.6-1.9: %d, over 1.9: %d'%((s<1.3).sum(),((s>=1.3)&(s<1.6)).sum(),((s>=1.6)&(s<1.9)).sum(),(s>=1.9).sum())); sys.stdout.flush(); os._exit(0)
