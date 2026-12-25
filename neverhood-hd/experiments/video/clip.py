"""Whole clips: track every pair of frames up to 5 apart (never across a cut), CPU at low priority."""
import json,sys,os,numpy as np,cv2; sys.path.insert(0,'D:/neverhood-train/multi'); from concurrent.futures import ProcessPoolExecutor
import survey,cuts,track; O=survey.O; C='D:/neverhood-train/clips'; R=5
W='000A8249 002A10A1 20188181 000C4145 04088A09 000B0A05 200A2241 00010505 004A8183 0008C000 400800A1 00180100'.split()
def load(h,a=0,b=None): L={v['id']:v for v in json.load(open(O+'/list.json'))}; return survey.frames(L[h])[a:b]
def clips():
    S={r['id']:r for r in json.load(open(O+'/survey.json')) if r['ok']}; K=json.load(open(O+'/cuts.json')); V=sorted((r['static'],h) for h,r in S.items() if r['src']=='c' and K.get(h) and r['w']==320)
    X=[(h,0,None) for h in W]
    for q in np.linspace(0,len(V)-1,5).astype(int): h=V[q][1]; c=K[h][len(K[h])//2]; X.append((h,max(0,c-24),c+24))
    return X
def one(q):
    h,a,b,k=q; cuts.ctypes_low(); F=load(h,a,b); s=cuts.find(cuts.scores(F)) ; seg=np.searchsorted(s,np.arange(len(F)),side='right'); out={}
    for j in range(max(0,k-R),min(len(F),k+R+1)):
        if j==k or seg[j]!=seg[k]: continue
        x,y,ok=track.track(F[k],F[j],'both'); st=track.camera_ok(F[k],x,y,ok); st=np.zeros_like(ok) if st is None or st.mean()<.12 else st; e=lambda v:(np.clip(v,-250,500)*64).round().astype(np.int16); out[f'f{j}']=np.stack([e(x),e(y)]); out[f'm{j}']=ok.astype(np.uint8)+2*st.astype(np.uint8)
    np.savez(f'{C}/{h}_{k}.npz',**out)
if __name__=='__main__':
    import time; os.makedirs(C,exist_ok=True); X=clips(); J=[]
    for h,a,b in X: n=len(load(h,a,b)); J+=[(h,a,b,k) for k in range(n)]
    json.dump(X,open(C+'/list.json','w')); J=[j for j in J if not os.path.exists(f'{C}/{j[0]}_{j[3]}.npz')]; print(X[12:],len(J),flush=True); t=time.time()
    with ProcessPoolExecutor(7) as ex:
        for i,_ in enumerate(ex.map(one,J,chunksize=2)):
            if i%100==0: print(i,round(time.time()-t),flush=True)
    print('done',round(time.time()-t))
