"""Large pictures of clay walls for the moving camera."""
import sys,os,random; sys.path.insert(0,'D:/neverhood-hd/repo/neverhood-hd/training'); import cv2,sculpt; from scenes import height_maps; from concurrent.futures import ProcessPoolExecutor
O='D:/neverhood-train/data4/walls'
def go(q):
    cv2.setNumThreads(1); m=height_maps('D:/neverhood-train/data4')
    for s in q:
        if not os.path.exists(f'{O}/{s:04d}.png'): cv2.imwrite(f'{O}/{s:04d}.png',cv2.resize(sculpt.render(m,1350,random.Random(s+2500000),.95),(900,900),interpolation=3)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
if __name__=='__main__':
    os.makedirs(O,exist_ok=True); n=int(sys.argv[1]); w=int(sys.argv[2])
    with ProcessPoolExecutor(w) as p: list(p.map(go,[range(i,n,w*3) for i in range(w*3)]))
    print(len(os.listdir(O)))
