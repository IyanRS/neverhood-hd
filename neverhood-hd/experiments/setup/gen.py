import sys,os,random,cv2,time
from concurrent.futures import ProcessPoolExecutor
import synth
def one(i):
    cv2.setNumThreads(1); p=f'data/synth2/{i:05d}.png'
    if not os.path.exists(p): cv2.imwrite(p,synth.scene(384,random.Random(i+90000))[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
if __name__=='__main__':
    os.makedirs('data/synth2',exist_ok=True); t=time.time()
    with ProcessPoolExecutor(8) as ex: list(ex.map(one,range(int(sys.argv[1])),chunksize=16))
    print('done',round(time.time()-t),'s')
