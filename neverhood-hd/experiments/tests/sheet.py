import cv2,glob,sys,numpy as np
f=sorted(glob.glob('shots/*.bmp')); n=int(sys.argv[2]) if len(sys.argv)>2 else 4; w=1920//n
a=[cv2.putText(cv2.resize(cv2.imread(x),(w,w*3//4),interpolation=cv2.INTER_AREA),x[-7:-4],(5,20),0,.6,(0,255,255),1) for x in f]
while len(a)%n: a.append(a[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(a[i:i+n]) for i in range(0,len(a),n)]))
