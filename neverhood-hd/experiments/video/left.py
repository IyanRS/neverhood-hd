"""Leftover marks and edge lines: compares finished pictures with the same pictures made fresh, without holding anything still.
left.py OLD NEW HASH... (folders in cutscenes/HASH)"""
import glob; from gpu import *
def one(v):
    h,i,O=v; D=f'{R}cutscenes/{h}/'; g=lambda q,f=1:cv2.imread(f'{D}{q}/{i:04d}.png',f)
    with torch.inference_mode():
        ref=pic(g('ref/in')); k,m=(up8(g(q,0))[None,None].float()/255 for q in('ref/sure','ref/multi')); E=1-(1-outlines(ref))*linear(m,4); z=(detail(pic(g('png')),ref,k)*(1-E)+detail(pic(g('ref/up')),ref,k)*E).clamp(0,255); marks=lambda q:blur((q-blur(q,5)).abs().mean(1,keepdim=True),6)
        a=marks(z); r=[]
        for o in O:
            w=pic(cv2.imread(f'{D}{o}/{i:04d}.jpg')); x=torch.where(a>3,0.,marks(w)-a)[0,0]; p=int(x.argmax()); r.append((float(x.max()),(p%1280,p//1280),float((x>1).float().mean()*100),max(float((w-z)[0][(slice(None),*s)].abs().mean()) for s in((959,),(0,),(slice(None),0),(slice(None),1279)))))
    return h,i,r
if __name__=='__main__':
    O=sys.argv[1:3]; cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as x:
        for h in sys.argv[3:]:
            t=list(x.map(one,[(h,i,O) for i in range(5,len(glob.glob(f'{R}cutscenes/{h}/{O[1]}/*.jpg')),15)]))
            for n,o in enumerate(O): e=max(t,key=lambda z:z[2][n][3]); s=max(t,key=lambda z:z[2][n][0]); print(f'{h} {o:6s} leftover area {np.mean([z[2][n][2] for z in t]):.3f}% | strongest {s[2][n][0]:.1f} at #{s[1]} {s[2][n][1]} | edge line worst {e[2][n][3]:.0f} at #{e[1]}, over 8 in {sum(z[2][n][3]>8 for z in t)} of {len(t)}',flush=True)
