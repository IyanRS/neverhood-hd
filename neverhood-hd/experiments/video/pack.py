"""Makes the game's video from finished pictures: pack.py HASH FOLDER OUT.avi"""
import sys,glob,cv2; from finish import R; sys.path.insert(0,R+'repo/neverhood-hd/tools'); from video import write_avi
n,d,out=sys.argv[1:4]; P=sorted(glob.glob(f'{R}cutscenes/{n}/{d}/*.jpg')); V=cv2.VideoCapture(f'{R}cutscenes/{n}/v.smk'); O=cv2.VideoCapture(f'{R}game-all/hd/videos/{n}.avi'); print('rate',V.get(5),'old rate',O.get(5),'frames',len(P),'old',int(O.get(7))); assert len(P)==int(O.get(7))
write_avi(out,((open(p,'rb').read(),True) for p in P),b'MJPG',len(P),V.get(5),cv2.imread(P[0]).shape[1::-1])
