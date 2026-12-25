import subprocess,ctypes,os,time,numpy as np,cv2
from ctypes import wintypes as w
u,g=ctypes.windll.user32,ctypes.windll.gdi32; u.SetProcessDPIAware()
for f in(u.GetDC,g.CreateCompatibleDC,g.CreateCompatibleBitmap,g.SelectObject): f.restype=ctypes.c_void_p
env=dict(os.environ,NH_SCRIPT=os.path.abspath('t5.txt')); t=time.time()
p=subprocess.Popen(['cmd','/c',os.path.abspath('D:/neverhood-hd/game/Play.cmd')],env=env,cwd='C:/')
u.FindWindowA.restype=ctypes.c_void_p
time.sleep(18.6); h=u.FindWindowA(b'NeverhoodHD',None); print('window',bool(h)); r=w.RECT(); u.GetClientRect(ctypes.c_void_p(h),ctypes.byref(r)); W,H=r.right,r.bottom; print(W,H)
dc=u.GetDC(ctypes.c_void_p(h)); m=g.CreateCompatibleDC(ctypes.c_void_p(dc)); b=g.CreateCompatibleBitmap(ctypes.c_void_p(dc),W,H); g.SelectObject(ctypes.c_void_p(m),ctypes.c_void_p(b))
print('capture',u.PrintWindow(ctypes.c_void_p(h),ctypes.c_void_p(m),3))
bi=np.zeros(10,np.int32); bi[0]=40;bi[1]=W;bi[2]=-H;bi[3]=1|(32<<16); buf=np.zeros((H,W,4),np.uint8); g.GetDIBits(ctypes.c_void_p(m),ctypes.c_void_p(b),0,H,buf.ctypes.data_as(ctypes.c_void_p),bi.ctypes.data_as(ctypes.c_void_p),0)
cv2.imwrite('out/window.png',buf[...,:3])
o=subprocess.run(['powershell','-NoProfile','-Command',"(Get-Process NeverhoodHD).TotalProcessorTime.TotalSeconds"],capture_output=True,text=True).stdout; print('cpu s',o.strip(),'after',round(time.time()-t,1)); print('exit',p.wait(15))
