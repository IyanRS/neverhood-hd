import subprocess,ctypes,os,time,sys,numpy as np,cv2
from ctypes import wintypes as w
u,g=ctypes.windll.user32,ctypes.windll.gdi32; u.SetProcessDPIAware(); V=ctypes.c_void_p
for f in(u.GetDC,g.CreateCompatibleDC,g.CreateCompatibleBitmap,g.SelectObject,u.FindWindowA,u.GetForegroundWindow): f.restype=V
def bands(h):
    r=w.RECT(); u.GetClientRect(V(h),ctypes.byref(r)); W,H=r.right,r.bottom; o=w.POINT(0,0); u.ClientToScreen(V(h),ctypes.byref(o)); b=max(0,(W-H*4//3)//2)
    if b<2: return W,H,b,'-'
    s=u.GetDC(None); m=g.CreateCompatibleDC(V(s)); k=g.CreateCompatibleBitmap(V(s),2*b,H); g.SelectObject(V(m),V(k))
    g.BitBlt(V(m),0,0,b-1,H,V(s),o.x,o.y,0xCC0020); g.BitBlt(V(m),b,0,b-1,H,V(s),o.x+W-b+1,o.y,0xCC0020)
    bi=np.zeros(10,np.int32); bi[:4]=40,2*b,-H,1|(32<<16); q=np.zeros((H,2*b,4),np.uint8); g.GetDIBits(V(m),V(k),0,H,q.ctypes.data_as(V),bi.ctypes.data_as(V),0); u.ReleaseDC(None,V(s)); q=q[...,:3].max(2); q[:,[b-1,2*b-1]]=0
    return W,H,b,'%.1f%% of band pixels not black'%((q>8).mean()*100)
for exe in('NeverhoodHD.exe','test.exe'):
    p=subprocess.Popen([os.path.abspath('D:/neverhood-hd/game/'+exe),'-c',os.path.abspath('D:/neverhood-hd/game/hd.ini'),'neverhood'],cwd='D:/neverhood-hd/game',env=dict(os.environ,NH_SCRIPT=os.path.abspath('fs.txt')),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(9); h=u.FindWindowA(b'NeverhoodHD',None)
    for i in range(3):   # fullscreen, window, fullscreen
        u.PostMessageA(V(h),0x104,0x0D,0x20000000); time.sleep(1.2); print(exe,*bands(h), 'in front' if u.GetForegroundWindow()==h else 'NOT in front')
    p.wait(20)
