import urllib.request,urllib.parse,json,re
def api(**k):
    k.update(format='json',action='query'); q=urllib.request.Request('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(k),headers={'User-Agent':'photo-metadata-check/1.0'}); return json.load(urllib.request.urlopen(q,timeout=30))
def show(r,seen):
    for p in (r.get('query',{}).get('pages',{}) or {}).values():
        if p['title'] in seen or 'imageinfo' not in p: continue
        seen.add(p['title']); i=p['imageinfo'][0]; e=i.get('extmetadata',{}); g=lambda n:re.sub('<[^>]+>','',str(e.get(n,{}).get('value','')))[:70].strip(); m={a['name']:a['value'] for a in i.get('metadata') or [] if a['name'] in('Make','Model','Software','DateTimeOriginal','ISOSpeedRatings','FocalLength','ExposureTime')}
        print(p['title'],i['width'],'x',i['height'],i['size']//1024,'KB |',g('LicenseShortName'),'|',g('Artist'),'|',m,'\n   ',i['url'])
S=set(); P=dict(prop='imageinfo',iiprop='url|size|extmetadata|metadata')
print('CATEGORY'); show(api(generator='categorymembers',gcmtitle='Category:Taken with Minolta RD-175',gcmtype='file',gcmlimit=100,**P),S)
for q in('"RD-175"','"RD175"','"Agfa ActionCam"'): print('SEARCH',q); show(api(generator='search',gsrsearch=q,gsrnamespace=6,gsrlimit=50,**P),S)
