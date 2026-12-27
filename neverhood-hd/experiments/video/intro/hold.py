"""Keeps the HD picture where the original didn't really change since it was drawn"""
import sys,os,cv2,numpy as np; from concurrent.futures import ProcessPoolExecutor
R=os.path.expanduser('~/Projects/neverhood-hd/'); CUTS={10,12,158,787,958,966,969}
def change(cur,ref,blur): return cv2.GaussianBlur(np.abs(cv2.GaussianBlur(cur-ref,(0,0),blur)).max(2),(0,0),.8)
class Hold:
    def __init__(s,low,high,blur=1.2,grow=7): s.low,s.high,s.blur,s.k=low,high,blur,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(grow,grow)); s.ref=None
    def __call__(s,cur,new,cut=False):
        cur=cur.astype(np.float32); new=new.astype(np.float32)
        if s.ref is None or cut: s.ref,s.out=cur,new; s.a=np.ones(cur.shape[:2],np.float32); return new
        a=np.clip((change(cur,s.ref,s.blur)-s.low)/(s.high-s.low),0,1); a=cv2.GaussianBlur(cv2.dilate(a,s.k),(0,0),1.2); a[a<.004]=0; s.a=a
        s.ref=s.ref+(cur-s.ref)*a[...,None]; A=cv2.resize(a,new.shape[1::-1],interpolation=1)[...,None]; s.out=s.out+(new-s.out)*A; return s.out
