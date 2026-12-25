from lib import *
from concurrent.futures import ThreadPoolExecutor
a,b=index('D:/neverhood-hd/game/hd'),index('newhd2'); assert set(a)==set(b); K=sorted({(a[k],b[k]) for k in a})
def f(k): x,y=L(k[0],'D:/neverhood-hd/game/hd').astype(int),L(k[1],'newhd2').astype(int); w=np.minimum(x[...,3],y[...,3])>8; d=np.abs(x-y)[...,:3][w]; return (d.mean() if d.size else 0,np.percentile(d,99.9) if d.size else 0,np.abs(x-y)[...,3].max(),k)
with ThreadPoolExecutor(8) as ex: r=list(ex.map(f,K))
print(len(K),'images | mean difference',round(np.mean([x[0] for x in r]),3),'| worst image',round(max(x[0] for x in r),2),'| worst 99.9%',max(x[1] for x in r),'| outline max',max(x[2] for x in r)); print('worst',max(r)[:2],[k for k in b if b[k]==max(r)[3][1]][:2])
