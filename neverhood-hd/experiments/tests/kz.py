import cv2,numpy as np
a,b=cv2.imread('out/q0.png'),cv2.imread('out/q1.png')
R=[]
for x,y,w,h in((82,355,70,45),(60,405,75,32),(58,385,45,35),(68,278,40,34)):
    R.append(np.hstack([cv2.resize(i[y*4:(y+h)*4,x*4:(x+w)*4],(800,int(800*h/w)),interpolation=cv2.INTER_CUBIC) for i in(a,b)]))
cv2.imwrite('out/kz.png',np.vstack(R))
