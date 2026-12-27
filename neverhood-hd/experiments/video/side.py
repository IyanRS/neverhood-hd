"""A video with two versions beside each other, the exact same frames: side.py HASH OUT.mp4 first last left right [step] (avi file or folder)"""
import sys,os,cv2,glob,subprocess
name,out,a,b,L,Rr=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6]; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from vcheck import reader; import numpy as np
rate=cv2.VideoCapture(os.path.expanduser(f'~/Projects/neverhood-hd/cutscenes/{name}/v.smk')).get(5)
p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x720','-r',str(rate),'-i','-','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE); g,h=reader(L,a),reader(Rr,a)
for i in range(a,b):
    z=np.hstack([cv2.resize(v(i),(960,720),interpolation=3) for v in(g,h)]); cv2.putText(z,'before',(12,30),0,.8,(255,255,255),2); cv2.putText(z,'after',(972,30),0,.8,(255,255,255),2); p.stdin.write(z.tobytes())
p.stdin.close(); p.wait()
