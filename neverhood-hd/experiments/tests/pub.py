import subprocess,os,sys,time,glob,cv2,numpy as np
F=sys.argv[1]; [os.remove(x) for x in glob.glob('pubshots/*.bmp')]
env=dict(os.environ,NH_HIDDEN='1',NH_SCRIPT=os.path.abspath('t6.txt')); t=time.time()
r=subprocess.run(f'cmd /c ""{os.path.abspath(F)}\\neverhood-hd\\play.cmd" "D:/Neverhood""',env=env,cwd='C:/',timeout=70); print('exit',r.returncode,round(time.time()-t),'s')
L=open(F+'/neverhood-hd/log.txt',errors='replace').read(); print([l for l in L.splitlines() if 'HdArt' in l or 'ERROR' in l])
f=sorted(glob.glob('pubshots/*.bmp')); print(f); cv2.imwrite('out/pub.png',np.hstack([cv2.resize(cv2.imread(x),(640,480),interpolation=cv2.INTER_AREA) for x in f]))
print('F8 changes picture:',float(np.abs(cv2.imread(f[1]).astype(int)-cv2.imread(f[2])).mean()))
