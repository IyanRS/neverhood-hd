"""Hide a frame, rebuild it from neighbours on a 1x or 4x grid, and see which predicts it better. CPU only."""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch; torch.set_num_threads(8)
import json; from survey import *; import acc; from acc import solve,synth
import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
assert acc.dev=='cpu'; H,W=240,320; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); D=cv2.DISOpticalFlow_create(2)
def samples(Fr,k,R,masks):
    S=[]
    for j in range(max(0,k-R),min(len(Fr),k+R+1)):
        if j==k or np.abs(Fr[j].astype(int)-Fr[k]).max()==0: continue
        x,y,ok=acc.flow(Fr[j],Fr[k])
        if masks:
            q=pair(D,Fr[j],Fr[k])
            if q is None: S.append((Fr[j],x,y,ok)) if ok.mean()>.15 else 0; continue   # too plain to judge the camera
            bad=cv2.dilate(q[3].astype(np.uint8),np.ones((5,5),np.uint8))>0; ok=ok&~bad
        if ok.mean()>.15: S.append((Fr[j],x,y,ok))
    return S
g3=lambda a:a.astype(np.float32)@np.array([.114,.587,.299],np.float32)
def run(Fr,k,R=5):
    out={}
    A={m:samples(Fr,k,R,m) for m in(0,1)}
    if min(len(A[0]),len(A[1]))<4: return None
    n=np.zeros((H,W),np.float32)
    for _,x,y,o in A[1]: np.add.at(n,(np.clip(y[o].round().astype(int),0,H-1),np.clip(x[o].round().astype(int),0,W-1)),1)
    M=(cv2.blur(n,(3,3))>2.5)[12:-12,12:-12]
    if M.mean()<.15: return None
    T=g3(Fr[k])[12:-12,12:-12]
    for m in(0,1):
        for s in(1,4):
            if m==0 and s==1: continue
            out[m,s]=min(float(((g3(solve(A[m],s,l,90)[1])[12:-12,12:-12]-T)[M]**2).mean()) for l in(1e-3,5e-3))
    return out,float(M.mean()),len(A[1])
if __name__=='__main__':
    t=time.time(); P=O+'/gain.jsonl'; done={json.loads(x)['id'] for x in open(P)} if os.path.exists(P) else set(); f=open(P,'a')
    def put(i,r,**k):
        if r: o,c,n=r; d=dict(id=i,cover=c,n=n,e1=o[1,1],e4=o[1,4],e4nomask=o[0,4],gain=1-o[1,4]/o[1,1],**k); f.write(json.dumps(d)+'\n'); f.flush(); print(i,k,f"covered {c:.0%} frames {n} gain {d['gain']:.0%} | without masks {1-o[0,4]/o[1,1]:.0%} | {time.time()-t:.0f}s",flush=True)
        else: print(i,'not enough matches',flush=True)
    for n,b in(('control sharp',0),('control soft',.45),('control very soft',.9)):
        if n not in done: put(n,run(synth('clay_plaster',b,200),5))
    R=[json.loads(x) for x in open(O+'/survey.jsonl')]; G=[r for r in R if r['ok'] and r['src']=='t' and r['static']>=.85 and r['moving_share']>.6]; G.sort(key=lambda r:r['motion']); V=[G[int(i)] for i in np.linspace(3,len(G)-8,36)]; V=V[::3]+V[1::3]+V[2::3]
    for r in V:
        if r['id'] in done: continue
        try: put(r['id'],run(frames(r),r['n']//2),motion=round(r['motion'],1))
        except cv2.error as e: print(r['id'],'failed',str(e)[:80],flush=True)
    print('finished')
