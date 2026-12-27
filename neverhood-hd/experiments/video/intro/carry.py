"""Keeps the HD picture, moves it along with the logo, adjusts its light, and only redraws what really changed.
The picture is stored in one position (canon) and always taken from there, so it doesn't get softer with every move."""
import sys; from hold import *; from grain import core
MG=40; b=lambda z,q:cv2.GaussianBlur(z,(0,0),q); K=np.ones((3,3)); UP=np.array([[4,0,1.5],[0,4,1.5],[0,0,1.]]); DN=np.linalg.inv(UP); SH=np.array([[1,0,-MG],[0,1,-MG],[0,0,1.]]); Q=np.array([[[80,60],[240,60],[240,180],[80,180]]],np.float64); at=lambda H:cv2.perspectiveTransform(Q,H)
class Carry:
    def __init__(s,low=3,high=7,blur=1.6,move=True,dead=.5,near=0,leak=0,soft=False,stale=0): s.stale=stale; s.near=near; s.soft=soft; s.leak=leak; s.low,s.high,s.blur,s.move,s.dead=low,high,blur,move,dead; s.el=cv2.getStructuringElement(2,(7,7)); s.C=None
    def warp(s,z,H,hd,inv=False,flag=2,edge=0):
        """From the stored position (with a margin around it) into the frame, or back"""
        G=H@SH; m=4 if hd else 1; G=UP@G@DN if hd else G; w,h=320*m,240*m; W,Hh=(320+2*MG)*m,(240+2*MG)*m
        return cv2.warpPerspective(z,G,(W,Hh),flags=flag|cv2.WARP_INVERSE_MAP,borderMode=edge) if inv else cv2.warpPerspective(z,G,(w,h),flags=flag)
    def start(s,cur,new): s.C=np.eye(3); s.held,s.ref=s.warp(new,s.C,1,True),s.warp(cur,s.C,0,True); s.val=s.warp(np.ones(cur.shape[:2],np.float32),s.C,0,True,1); s.a=np.ones(cur.shape[:2],np.float32); s.moved=False; s.rest=0; s.more=0
    def follow(s,cur,M,share):
        G=s.C if M is None or share<.6 or np.abs(at(M)-Q).max()<.15 else M@s.C; g=lambda z:b(cv2.cvtColor(np.clip(z,0,255).astype(np.uint8),6),1).astype(np.float32)
        r=s.warp(s.ref,G,0); m=((r.max(2)>40)&(cur.max(2)>40)).astype(np.uint8)
        if m.sum()>4000:
            try:
                c,W=cv2.findTransformECC(g(r),g(cur),np.eye(3,dtype=np.float32),3,(3,30,1e-5),m,3); W=W.astype(np.float64); d=np.abs(at(W)-Q).max()
                if .12<d<1.5: G=W@G
            except cv2.error: pass
        if G is s.C: return G
        lit=cur.max(2)>40; cost=lambda H:np.minimum(change(cur,s.warp(s.ref,H,0),1.2),15)[lit].mean()
        return G if lit.any() and cost(G)<.85*cost(s.C)-.1 else s.C
    def __call__(s,cur,new,cut=False,M=None,share=0):
        cur,new=cur.astype(np.float32),new.astype(np.float32)
        if s.C is None or cut: s.start(cur,new); return new
        C=s.C; s.C=s.follow(cur,M,share) if s.move else C; still=s.C is C; low,high,blur=(2.5,6,1.2) if still else (s.low,s.high,s.blur); s.moved=not still; s.rest=s.rest+1 if still else 0
        val=cv2.erode(s.warp(s.val,s.C,0,flag=1),np.ones((5,5)),borderType=cv2.BORDER_REPLICATE); ref=s.warp(s.ref,s.C,0); d=cur-ref; w=(1-np.clip((change(cur,ref,blur)-9)/6,0,1))*(cur.max(2)>30); bw=b(w,6); light=b(d*w[...,None],6)/np.maximum(bw,.05)[...,None]*np.clip((bw-.2)/.3,0,1)[...,None]; light=np.sign(light)*np.maximum(np.abs(light)-s.dead,0)*np.clip(cur.max(2)/40,0,1)[...,None]
        ch=change(d-light,0*d,blur); a=np.clip((ch-low)/(high-low),0,1)
        if s.near: a=np.maximum(a,np.clip(b(cv2.dilate((ch>12).astype(np.float32),cv2.getStructuringElement(2,(2*s.near+1,)*2)),2)*1.5,0,1))  # next to something that moves, nothing old is kept: its old edge would show
        if s.stale:  # marks which the fresh picture hasn't had for a while are leftovers of something that is gone: let go of them
            h=s.warp(s.held,s.C,1); fine=lambda z:(lambda q:b(np.abs(q-b(q,2.5)).mean(2),3))(cv2.resize(z,(640,480),interpolation=3)); s.more=.85*s.more+.15*(fine(h)-fine(new)); a=np.maximum(a,s.stale*np.clip((cv2.resize(s.more,cur.shape[1::-1],interpolation=3)-.35)/.5,0,1))
        a[val<.98]=1; a=b(cv2.dilate(a,s.el),1.2); a[a<.004]=0; a=a if s.soft else np.maximum(a,s.leak); s.a=a;  # with leak, slowly back to the fresh picture: small mistakes in the light would add up
        up=lambda z,q=(1280,960):cv2.resize(z,q,interpolation=1); U=up(a)[...,None]; keep=light*(1-a)[...,None]
        out=s.warp(s.held,s.C,1)+up(light); out+=(new-out)*U
        A=s.warp(a,s.C,0,True,1); s.val=np.maximum(s.val,A); A=s.warp(a,s.C,0,True,1,1); L=s.warp(keep,s.C,0,True,1,1); big=((320+2*MG)*4,(240+2*MG)*4)
        s.held+=up(L,big); s.held+=(s.warp(new,s.C,1,True,edge=1)-s.held)*up(A,big)[...,None]; s.ref+=L; s.ref+=(s.warp(cur,s.C,0,True,edge=1)-s.ref)*A[...,None]  # The mask goes on past the edge of the screen, or the last pixels are never fully redrawn and old things add up to a line there
        if s.leak and s.soft:  # only the soft part: the light. The fine texture stays as it is, or it would shimmer
            off=lambda z:np.sign(z)*np.maximum(np.abs(z)-1,0)*(s.leak*(1-a))[...,None]  # less than a level off is left alone: rounding would turn it into shimmer
            e=off(b(cv2.resize(new-out,(320,240),interpolation=3),1.5)); out+=up(e); s.held+=up(s.warp(e,s.C,0,True,1),big); e=off(b(cur-s.warp(s.ref,s.C,0),1.5)); s.ref+=s.warp(e,s.C,0,True,1)
        z=np.linalg.norm(at(s.C)[0,1]-at(s.C)[0,0])/160
        if (s.rest==3 and not np.array_equal(s.C,np.eye(3))) or not .94<z<1.06 or np.abs(at(s.C)-Q).max()>MG-4: aa=s.a; s.start(cur,out.copy()); s.a=aa
        return out
