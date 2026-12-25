import json; from survey import *
R=[json.loads(x) for x in open(O+'/survey.jsonl')]; G=[r for r in R if r['ok']]; D=cv2.DISOpticalFlow_create(2)
def pick(f,k,key): S=sorted((r for r in G if f(r)),key=key); return [S[int(i)] for i in np.linspace(0,len(S)-1,k)] if len(S)>=k else S
m=lambda r:r['moving_share']>.6
rows=[('walks, mostly still set',pick(lambda r:r['src']=='t' and m(r) and r['static']>=.85,4,lambda r:r['motion'])),('walks, less certain',pick(lambda r:r['src']=='t' and m(r) and r['static']<.85,4,lambda r:r['static'])),('cutscenes, camera moves',pick(lambda r:r['src']=='c' and r['moving_share']>.25,4,lambda r:r['static'])),('camera still',pick(lambda r:r['moving_share']<.1,4,lambda r:r['static']))]
Y=[]
for name,S in rows:
    T=[]
    for r in S:
        Fr=frames(r); want=[p for p in r['pairs'] if (p[0]>0)==(name!='camera still')] or r['pairs']; k=want[len(want)//2][4]; a=Fr[k]; j=k+2 if np.abs(a.astype(int)-Fr[k+1]).max()==0 and k+2<len(Fr) else k+1; q=pair(D,a,Fr[j]); o=a.astype(np.float32).copy()
        if q: _,mot,s,mv,tx=q; o[s]=o[s]*.55+np.array([60,200,60])*.45; o[mv]=o[mv]*.35+np.array([50,50,255])*.65
        t=np.hstack([a,o.astype(np.uint8)]); t=cv2.resize(t,(480,180),interpolation=3); t=cv2.copyMakeBorder(t,0,20,0,4,0); cv2.putText(t,f"{r['id']} {q[0] if q else 'none'} {q[1] if q else 0:.1f}px  still {r['static']:.0%}",(3,195),0,.4,(255,255,255)); T.append(t)
    while len(T)<4: T.append(np.zeros((200,484,3),np.uint8))
    h=np.zeros((22,484*4,3),np.uint8); cv2.putText(h,name,(4,16),0,.5,(0,255,255)); Y+=[h,np.hstack(T)]
cv2.imwrite('out/masks.png',np.vstack(Y))
