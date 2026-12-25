import sys; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training')
import sculpt,random,cv2,numpy as np,time,scenes
cv2.setNumThreads(2); m=scenes.height_maps('D:/neverhood-train/data3'); T=time.time(); R=[cv2.resize(sculpt.render(m,576,random.Random(int(sys.argv[2])+i)),(384,384),interpolation=3)[42:342,42:342] for i in range(20)]; print('%.2f s each'%((time.time()-T)/20)); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(R[i:i+5]) for i in(0,5,10,15)])[...,::-1])
