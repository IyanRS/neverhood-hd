from acc import *
for h,t0,ks in(('000C4145',2,(8,14)),('000D0451',3,(8,14)),('04088A09',2,(8,14)),('002A10A1',2,(8,14))):
    Fr=video(h,t0,22); m=np.median([np.hypot(*(np.array(flow(Fr[k],Fr[k+1])[:2])-np.array([xx,yy]))) for k in ks]); test(Fr,ks,name=f'GAME {h} ({m:.1f} px/frame)')
