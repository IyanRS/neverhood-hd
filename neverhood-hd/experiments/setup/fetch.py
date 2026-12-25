import json,os,re,sys,time,zipfile,io,urllib.request,urllib.parse
from concurrent.futures import ThreadPoolExecutor
UA={'User-Agent':'image-dataset-script/1.0'}; T0=time.time(); credits=[]
def get(u,t=60):
    for k in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=t).read()
        except Exception as e:
            err=e; time.sleep(2*(k+1))
    raise err
def save(p,b): open(p,'wb').write(b)
os.makedirs('data/ph',exist_ok=True); os.makedirs('data/acg',exist_ok=True); os.makedirs('data/wm',exist_ok=True)
P=json.load(open('ph.json',encoding='utf8')); want=[]
for k,v in P.items():
    s=(k+' '+' '.join(v.get('tags',[]))+' '+' '.join(v.get('categories',[]))).lower()
    sc=3*('clay' in s)+2*('plaster' in s)+2*('mud' in s)+('rock' in s)+('sand' in s)+('stucco' in s)-3*any(w in s for w in('brick','tile','wood','leaves','grass','road','aerial'))
    if sc>0: want.append((-sc,k))
want=[k for _,k in sorted(want)][:75]
def ph(k):
    try:
        f=json.loads(get(f'https://api.polyhaven.com/files/{k}')); n=0
        for m,o in(('Diffuse','diff'),('Displacement','disp')):
            d=f.get(m,{}).get('2k',{}); d=d.get('jpg') or d.get('png')
            if d and not os.path.exists(f'data/ph/{k}_{o}.jpg'): save(f'data/ph/{k}_{o}.'+d['url'].rsplit('.',1)[1],get(d['url'])); n+=1
        credits.append(f'Poly Haven, CC0: https://polyhaven.com/a/{k}'); return n
    except Exception as e: return f'{k} {e}'
def acg(a):
    try:
        z=zipfile.ZipFile(io.BytesIO(get(f'https://ambientcg.com/get?file={a}_2K-JPG.zip',120)))
        for n in z.namelist():
            b=os.path.basename(n)
            if re.search(r'_(Color|Displacement)\.jpg$',b): save(f'data/acg/{b}',z.read(n))
        credits.append(f'ambientCG, CC0: https://ambientcg.com/a/{a}'); return 1
    except Exception as e: return f'{a} {e}'
A=[]
for q in('clay','plaster','rock'): A+=[a['assetId'] for a in json.load(open(f'acg_{q}.json',encoding='utf8'))['foundAssets'] if re.match(r'(Clay|Plaster|PaintedPlaster|Rock|Ground)\d',a['assetId'])][:14]
with ThreadPoolExecutor(6) as ex: r=list(ex.map(ph,want))+list(ex.map(acg,A))
print('textures ok',sum(isinstance(x,int) for x in r),'failed',[x for x in r if isinstance(x,str)][:4],round(time.time()-T0),'s',flush=True)
seen=set(); n=0
for c in('Plasticine','Clay_animation','Terracotta_sculptures','Terracotta_figurines','Ceramic_figurines','Clay_sculptures','Stop_motion_animation','Unfired_clay','Pottery_in_the_Metropolitan_Museum_of_Art','Close-up_photographs_of_rocks'):
    try: q=json.loads(get('https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=categorymembers&gcmtitle=Category:%s&gcmtype=file&gcmlimit=300&prop=imageinfo&iiprop=url|size|mime|extmetadata&iiurlwidth=1920&iiextmetadatafilter=LicenseShortName|Artist'%c)).get('query',{}).get('pages',{})
    except Exception as e: print(c,e); continue
    m=0
    for v in q.values():
        i=(v.get('imageinfo') or [None])[0]
        if not i or v['title'] in seen or i['mime']!='image/jpeg' or i['width']*i['height']<4e6 or m>=45: continue
        l=i['extmetadata'].get('LicenseShortName',{}).get('value','')
        if not re.match(r'(CC0|Public domain|CC BY \d)',l): continue
        try: b=get(i.get('thumburl') or i['url']); 
        except Exception as e: time.sleep(5); continue
        seen.add(v['title']); m+=1; n+=1; save('data/wm/%04d.jpg'%n,b); a=re.sub('<[^>]+>','',i['extmetadata'].get('Artist',{}).get('value','unknown')).strip().replace('\n',' ')[:80]
        credits.append(f"Wikimedia Commons, {l}, {a}: {i['descriptionurl']}"); time.sleep(.35)
    print(c,m,round(time.time()-T0),'s',flush=True)
open('data/CREDITS.txt','w',encoding='utf8').write('\n'.join(sorted(credits))); print('total wikimedia',n,'done')
