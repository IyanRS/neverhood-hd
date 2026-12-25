import subprocess,os,time,re
P=[]; t=time.time(); exe=os.path.abspath('D:/neverhood-hd/game/NeverhoodHD.exe')
for s in('t4','t7','t8'):
    os.makedirs(f'tmpf1/{s}',exist_ok=True); ini=re.sub(r'(?m)^hd_art=.*$','hd_art=D:/neverhood-train/hd-f1',open('hd.ini').read()); ini=re.sub(r'(?m)^savepath=.*$',lambda m:'savepath='+os.path.abspath(f'tmpf1/{s}').replace('\\','/'),ini); open(f'tmpf1/{s}.ini','w').write(ini)
    P.append((s,subprocess.Popen([exe,'-c',os.path.abspath(f'tmpf1/{s}.ini'),'-d0','neverhood'],env=dict(os.environ,NH_HIDDEN='1',NH_SCRIPT=os.path.abspath('tmpf1/'+s+'.txt')),stdout=open(f'tmpf1/{s}.log','w'),stderr=subprocess.STDOUT,cwd='D:/neverhood-hd/game')))
for s,p in P:
    try: print(s,'exit',p.wait(max(1,170-(time.time()-t))),round(time.time()-t),'s')
    except subprocess.TimeoutExpired: p.kill(); print(s,'did not exit, stopped')
