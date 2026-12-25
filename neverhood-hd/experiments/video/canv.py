import sys,os,json,random,subprocess,glob,cv2,ctypes
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import scenes
D='D:/neverhood-train/data'
def low(): ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000); cv2.setNumThreads(1)
def film(v):
    s=.4 if v['height']>=2000 else .6; w,h=[int(v[k]*s)//2*2 for k in('width','height')]; f=f"{D}/../search/vid/{v['name']}.webm"
    d=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f],capture_output=True,text=True).stdout or 0)
    if d: subprocess.run(['ffmpeg','-v','error','-y','-threads','1','-ss',str(d*.06),'-i',f,'-vf',f'fps={22/d/.86},scale={w}:{h}:flags=area','-frames:v','22',f"{D}/filmframes/{v['name']}_%02d.png"])
def rend(i):
    p=f'{D}/canvas/{i:04d}.png'
    if not os.path.exists(p): cv2.imwrite(p,scenes.render(scenes.height_maps(D),800,random.Random(i+700000))[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
if __name__=='__main__':
    for k in('filmframes','canvas'): os.makedirs(f'{D}/{k}',exist_ok=True)
    V=json.load(open(os.path.dirname(scenes.__file__)+'/films.json',encoding='utf8'))
    with ProcessPoolExecutor(3,initializer=low) as ex: list(ex.map(film,V)); print('film frames',len(glob.glob(D+'/filmframes/*')),flush=True); list(ex.map(rend,range(600),chunksize=4))
    n=0
    for f in glob.glob(D+'/filmframes/*.png'):          # titles and black frames
        g=cv2.imread(f,0); 
        if g is None or g.std()<18 or (g<12).mean()>.55: os.remove(f); n+=1
    print('removed',n,'canvases',len(glob.glob(D+'/canvas/*')))
