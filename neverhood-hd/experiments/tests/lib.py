import sys,os,gzip,struct,types,shutil,time,numpy as np,cv2
T='D:/neverhood-hd/repo/neverhood-hd/tools'; sys.path.insert(0,T); import blb,bake
def game(): return blb.Game("D:/Neverhood")
def L(n,o='D:/neverhood-hd/game/hd'):
    d=gzip.open(f'{o}/{n}.hdz').read(); w,h=struct.unpack_from('<HH',d,4); return np.frombuffer(d,np.uint8,offset=8).reshape(h*4,w*4,4)
def index(o='D:/neverhood-hd/game/hd'): return {(int(l.split()[0],16),int(l.split()[1])):l.split()[2] for l in open(o+'/index.txt')}
def flat(a,bg=(110,80,160)): f=a.astype(float); q=f[...,3:]/255; return (f[...,:3]*q+np.array(bg)*(1-q)).astype(np.uint8)
def up(inp,out,model='4xNomos8kSC',md='dl/models',scale=4,j='1:1:3'):
    import subprocess; shutil.rmtree(out,ignore_errors=True); os.makedirs(out); t=time.time()
    subprocess.run([os.path.abspath('dl/esr/realesrgan-ncnn-vulkan.exe'),'-i',os.path.abspath(inp),'-o',os.path.abspath(out),'-n',model,'-m',os.path.abspath(md),'-s',str(scale),'-t','200','-j',j],check=True,capture_output=True); return time.time()-t
