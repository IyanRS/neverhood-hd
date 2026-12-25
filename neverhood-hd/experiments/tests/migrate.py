import sys,os,hashlib,shutil
T=sys.argv[1]; sys.path.insert(0,T); import blb,bake
g=blb.Game(sys.argv[2]); W='newwork'; os.makedirs(W+'/up',exist_ok=True); n=0; miss=0; open('keymap.txt','w').close(); K={}
def go(m,o):
    global n,miss
    old=hashlib.md5(m.tobytes()+str((m.shape,o)).encode()).hexdigest()[:16]; new=hashlib.md5(m.tobytes()+repr((m.shape,o,'4xNomos8kSC')).encode()).hexdigest()[:16]
    if new in K: return
    K[new]=old
    if os.path.exists(f'bake/up/{old}.png'): os.link(f'bake/up/{old}.png',f'{W}/up/{new}.png'); n+=1
    else: miss+=1
for h in bake.SPRITES: go(blb.bitmap(g.load(h)[1])[0],h==bake.ROOM)
for h in bake.klaymen_animations()+bake.ANIMATIONS:
    if h in g.entries:
        for m in blb.animation(g.load(h)[1],h): go(m,False)
open('keymap.txt','w').write('\n'.join(f'{a} {b}' for a,b in K.items())); print('matched',n,'missing',miss)
