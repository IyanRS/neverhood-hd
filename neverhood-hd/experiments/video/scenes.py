"""The middle of every scene, original / before / new, around the strongest outlines: scenes.py HASH OUT before new"""
import sys; from finish import *; from vcheck import reader; n,out,a,b=sys.argv[1:5]; D=f'{R}cutscenes/{n}/'; lo=np.load(D+'lo.npy',mmap_mode='r'); c=np.load(D+'cuts.npy').tolist(); T=[]
for s,e in zip(c,c[1:]):
    if e-s<10: continue
    i=(s+e)//2; o=np.array(lo[i]); m=cv2.boxFilter(outlines(f32(o))[::4,::4,0],-1,(110,110),borderType=cv2.BORDER_CONSTANT); y,x=np.unravel_index(m.argmax(),m.shape); x,y=np.clip(x-55,0,210),np.clip(y-55,0,130); z=[q[y*4:y*4+440,x*4:x*4+440].copy() for q in (o.repeat(4,0).repeat(4,1),reader(a,i)(i),reader(b,i)(i))]; cv2.putText(z[0],str(i),(6,26),0,.9,(0,255,255),2); T.append(np.hstack(z))
for k in range((len(T)+13)//14): h=T[k*14:k*14+14]; h+=[np.zeros_like(T[0])]*(-len(h)%2); cv2.imwrite(f'{out}{k}.jpg',np.vstack([np.hstack(h[j:j+2]) for j in range(0,len(h),2)]))
