import pathlib,json,numpy as np
R=pathlib.Path(__file__).parent
s=(R/'run.py').read_text().replace("O=R/'outputs'","P['machines']=P['machines'][:1];P['seeds']=[11];O=R/'outputs_repeat'")
exec(compile(s,str(R/'run.py'),'exec'))
r=[]
for p in (R/'outputs_repeat').glob('*.npz'):
 q=R/'outputs'/p.name
 if q.exists():
  a=np.load(p);b=np.load(q);r.append(dict(file=p.name,equal=all(np.array_equal(a[k],b[k]) for k in a.files)))
(R/'outputs'/'repeat_check.json').write_text(json.dumps(r,indent=2));print(r)
