import os,glob,subprocess,time,shutil
done={os.path.basename(p) for p in glob.glob('bake/up/*.png')}
new=sorted(glob.glob('bake/up/*.png'),key=os.path.getmtime)[-4:]
for p in new: os.remove(p); done.discard(os.path.basename(p))
todo=sorted((p for p in glob.glob('bake/in/*.png') if os.path.basename(p) not in done),key=os.path.getsize)
pri=[p for p in todo if os.path.getsize(p)>300000]; todo=pri+[p for p in todo if p not in pri]; T=time.time()
for i in range(0,len(todo),150):
    d='bake/batch'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); [shutil.copy(p,d) for p in todo[i:i+150]]; t=time.time()
    r=subprocess.run([os.path.abspath('dl/esr/realesrgan-ncnn-vulkan.exe'),'-i',os.path.abspath(d),'-o',os.path.abspath('bake/up'),'-n','4xNomos8kSC','-m',os.path.abspath('dl/models'),'-s','4','-t','200','-j','1:1:3'],capture_output=True)
    print(i+150,'/',len(todo),round(time.time()-t),'s',r.returncode,flush=True)
print('total',round(time.time()-T),'images',len(glob.glob('bake/up/*.png')))
