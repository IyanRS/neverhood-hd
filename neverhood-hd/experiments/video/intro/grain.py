import sys,os,cv2,numpy as np
R=os.path.expanduser('~/Projects/neverhood-hd/'); f32=lambda z:z.astype(np.float32); B=lambda z,s:cv2.GaussianBlur(z,(0,0),s)
def core(z,t,s=5):
    """Fades fine texture out where it's weak, and keeps it where something stands out"""
    z=f32(z); b=B(z,s); d=z-b; e=B((d**2).max(2),4); w=e/(e+t*t); return b+d*w[...,None]
