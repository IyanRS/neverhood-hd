import subprocess,os,time
env=dict(os.environ,NH_HIDDEN='1',NH_SCRIPT=os.path.abspath('t8.txt')); t=time.time(); p=subprocess.Popen([os.path.abspath('D:/neverhood-hd/game/NeverhoodNew.exe'),'-c',os.path.abspath('hd.ini'),'-d0','neverhood'],env=env,stdout=open('run.log','w'),stderr=subprocess.STDOUT,cwd='D:/neverhood-hd/game')
try: print('exit',p.wait(130),'after',round(time.time()-t),'s (script asks to quit at 34 s)')
except subprocess.TimeoutExpired: p.kill(); print('still running after 100 s')
