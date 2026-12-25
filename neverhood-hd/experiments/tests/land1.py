import urllib.request,urllib.parse,json,re,random
UA={'User-Agent':'photo-metadata-check/1.0'}
def api(**k): k.update(format='json',action='query'); return json.load(urllib.request.urlopen(urllib.request.Request('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(k),headers=UA),timeout=30))
V={}
for c in ('Category:Featured pictures of landscapes','Category:Quality images of landscapes','Category:Quality images of mountains','Category:Quality images of forests'):
    m=[x['title'] for x in api(list='categorymembers',cmtitle=c,cmtype='file',cmlimit=300)['query']['categorymembers']]; random.Random(7).shuffle(m); print(c,len(m))
    if m: V.update(api(titles='|'.join(m[:12]),prop='imageinfo',iiprop='url|size|extmetadata|mime',iiurlwidth=1920).get('query',{}).get('pages',{}))
r={'query':{'pages':V}}
P=[p for p in r['query']['pages'].values() if 'imageinfo' in p and 'thumburl' in p['imageinfo'][0] and p['imageinfo'][0]['mime']=='image/jpeg' and 1.2<p['imageinfo'][0]['width']/p['imageinfo'][0]['height']<1.8 and p['imageinfo'][0]['width']>=2000]
print(len(P),'candidates'); random.Random(1996).shuffle(P); n=0
for p in P[:6]:
    i=p['imageinfo'][0]; e=i['extmetadata']; g=lambda k:re.sub('<[^>]+>','',e.get(k,{}).get('value','')).strip()[:60]
    b=urllib.request.urlopen(urllib.request.Request(i['thumburl'],headers=UA),timeout=40).read(); open(f'land/{n}.jpg','wb').write(b); print(n,p['title'],'|',g('Artist'),'|',g('LicenseShortName'),'|',len(b)//1024,'KB |',i['descriptionurl']); n+=1
