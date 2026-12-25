import urllib.request,json,pathlib,concurrent.futures
DOIS=['10.1145/3292500.3330672','10.1109/TNNLS.2021.3105827','10.1609/aaai.v36i7.20680','10.14778/3514061.3514067','10.14778/3538598.3538602','10.1109/ICDM.2008.17','10.1371/journal.pone.0118432','10.3390/s26185751']
def f(d):
 try:
  r=json.load(urllib.request.urlopen('https://api.crossref.org/works/'+d,timeout=30))['message'];return d,{k:r.get(k) for k in ['title','author','published','container-title','volume','issue','page','article-number','URL']}
 except Exception as e:return d,{'error':str(e)}
r=dict(concurrent.futures.ThreadPoolExecutor(6).map(f,DOIS));pathlib.Path('research/references_metadata.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
