exec(open('stemlib.py').read())
import re,collections
_old=stem_of
def stem_of(p,b):
    S=_old(p,b)
    if S is None: return None
    # light spots on the stem: pieces of the rest which aren't connected to the head
    n,lab,st,_=cv2.connectedComponentsWithStats((b&~S).astype(np.uint8),connectivity=4)
    if n<2: return None
    big=1+st[1:,4].argmax()
    for q in range(1,n):
        if q!=big and st[q][4]<=12 and (cv2.dilate((lab==q).astype(np.uint8),np.ones((3,3),np.uint8))>0)[S].any(): S=S|(lab==q)
    return S
if __name__=='__main__':
    H=sorted({h for h,f in index('D:/neverhood-train/hd-light')}) if 'index' in globals() else None
    if H is None:
        exec(open('lib.py').read()); H=sorted({h for h,f in index('D:/neverhood-train/hd-light')})
    seen=set(); tiles=[]; tot=miss=0
    for h in H:
        try: A=blb.animation(g.load(h)[1],h)
        except Exception: continue
        got=[]; 
        for f,p in enumerate(A):
            if p is None or p.shape[0]<60: got.append(None); continue
            b=bake.body(p)
            if b.sum()<400: got.append(None); continue
            S=stem_of(p,b); got.append(0 if S is None else int(S.sum()))
            if S is not None: got[-1]=int(S.sum())
            key=p.tobytes()
            if key in seen: continue
            seen.add(key); tot+=1; miss+=S is None
            if f%6==0:
                y0=np.flatnonzero(b.any(1))[0]; x0=max(0,min(int(np.flatnonzero(b[y0:y0+12].any(0)).mean())-15,p.shape[1]-30)); z=np.ascontiguousarray(C[p][...,::-1]).copy(); z[~b]=bg
                if S is not None: z[S]=(0,255,0)
                t=np.full((30,30,3),bg,np.uint8); q=z[y0:y0+30,x0:x0+30]; t[:q.shape[0],:q.shape[1]]=q; t=cv2.resize(t,(75,75),interpolation=0); t[:1]=0; t[:,:1]=0; cv2.putText(t,f'{h>>16:04X}/{f}',(1,73),0,.3,(255,255,255),1); tiles.append(t)
        v=[x for x in got if x is not None]
        if v: print(f'{h:08X} {len(v):3d} frames, found {sum(x>0 for x in v):3d}, size {min(v)}-{max(v)}')
    print(tot,'different pictures,',miss,'without stem;',len(tiles),'tiles')
    while len(tiles)%24: tiles.append(tiles[0]*0)
    cv2.imwrite('out/stem4.png',np.vstack([np.hstack(tiles[i:i+24]) for i in range(0,len(tiles),24)]))
