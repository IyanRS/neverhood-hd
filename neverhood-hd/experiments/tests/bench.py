from lib import *
import subprocess
shutil.rmtree('b_in',ignore_errors=True); os.makedirs('b_in')
subprocess.run(['ffmpeg','-v','error','-y','-ss','2','-i','out/vid/000C4145.smk','-frames:v','40','b_in/f_%03d.png'],check=True); n=len(os.listdir('b_in'))
os.makedirs('b_one',exist_ok=True); shutil.copy('b_in/f_001.png','b_one/')
for m,d,s in(('4xNomos8kSC','dl/models',4),('realesr-animevideov3-x4','dl/esr/models',4),('realesr-animevideov3-x2','dl/esr/models',2)):
    nm=m if 'anime' not in m else 'realesr-animevideov3'
    a=up('b_one','b_o1',nm,d,s); b=up('b_in','b_'+m[:12]+str(s),nm,d,s); print(m,n,'frames',round(b,1),'s; start',round(a,1),'=> %.3f s/frame'%((b-a)/(n-1)))
