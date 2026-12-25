from nh import *
from PIL import Image; import collections
from concurrent.futures import ThreadPoolExecutor
h,ix=index('i.blb'); c=collections.Counter(); bg=[]
for a,r in ix.items():
    if r[0]!=2: continue
    p,pl=bitmap(load(h,r)); 
    if p is None: continue
    c[p.shape[::-1]]+=1
    if p.shape[0]>=480 and p.shape[1]>=640 and pl is not None:
        im=Image.fromarray(pl[p]); im.save(f'out/bg/{a:08X}.png',compress_level=1); bg.append((a,im))
print(len(bg),c.most_common(8))
from PIL import ImageDraw
for k in range(0,len(bg),63):
    s=Image.new('RGB',(9*200,7*165))
    for i,(a,im) in enumerate(bg[k:k+63]):
        t=im.resize((200,150)); x,y=i%9*200,i//9*165; s.paste(t,(x,y)); ImageDraw.Draw(s).text((x+2,y+152),f'{a:08X} {im.width}x{im.height}',fill='white')
    s.save(f'out/sheet{k//63}.jpg')
