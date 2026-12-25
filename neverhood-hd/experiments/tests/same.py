import gzip,os
from concurrent.futures import ThreadPoolExecutor
K=[l.split() for l in open('keymap.txt')]
def f(k):
    a,b=k; return (gzip.open(f'newhd/{a}.hdz').read()==gzip.open(f'D:/neverhood-hd/game/hd/{b}.hdz').read(), open(f'newwork/in/{a}.png','rb').read()==open(f'bake/in/{b}.png','rb').read())
with ThreadPoolExecutor(8) as ex: r=list(ex.map(f,K))
print('packed identical',sum(x[0] for x in r),'inputs identical',sum(x[1] for x in r),'of',len(r)); print('palette same',open('newhd/palette.bin','rb').read()==open('D:/neverhood-hd/game/hd/palette.bin','rb').read())
