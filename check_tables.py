"""Check Table IV, Table V and the metric recomputations from saved scores."""
import json, pathlib
import numpy as np
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC, f1_score, recall_score

R = pathlib.Path(__file__).resolve().parent
O = R / 'outputs'
M = [f'machine-{g}-{i}' for g in (1, 2, 3) for i in (1, 2)]
S = [11, 29, 47]
IV = {0.975: [.1407, .1771, .3865, .1496, .1949, .4001],
      0.99:  [.1213, .1392, .3442, .1270, .1581, .3540],
      0.995: [.1012, .1197, .3121, .1105, .1392, .3316]}
V = [[3724, .0258, .2405, .0033, .4589, .5072], [4494, .0003, .0092, .0001, .1405, .1447],
     [3710, .0005, .0085, .0001, .1490, .1528], [4012, .0090, .0287, .0063, .1477, .1571],
     [3681, .2519, .7165, .2468, .0282, .4381], [3058, .0006, .0054, .0004, .0530, .0535]]

def load(m, s, n):
    z = np.load(O / f'{m}_{s}_{n}.npz')
    return z['calibration'], z['score'], z['labels']

def show(label, got, paper, tol):
    ok = all(abs(g - p) <= t for g, p, t in zip(got, paper, tol))
    print('OK  ' if ok else 'DIFF', label, ' '.join(f'{g:.4f}' for g in got))
    if not ok:
        print('     paper:', ' '.join(f'{p:.4f}' for p in paper))

print('Table IV')
for q, paper in IV.items():
    row = []
    for n in ('fusion', 'mean'):
        vals = []
        for m in M:
            for s in S:
                cal, sc, y = load(m, s, n)
                p = sc > np.quantile(cal, q, method='higher')
                vals.append([f1_score(y, p, zero_division=0), p[y == 0].mean(),
                             recall_score(y, p, zero_division=0)])
        row += list(np.mean(vals, axis=0))
    show(f'q={q}', row, paper, [6e-5] * 6)

print('Table V')
size = {x['machine']: x['calA'] for x in json.loads((O / 'splits.json').read_text())}
for m, paper in zip(M, V):
    vals = []
    for s in S:
        _, f, y = load(m, s, 'fusion')
        mean = load(m, s, 'mean')[1]
        top = f >= np.log(size[m] + 1) - 1e-9
        rank = np.unique(np.column_stack([f, mean]), axis=0, return_inverse=True)[1].ravel()
        vals.append([len(np.unique(f)), top.mean(), top[y == 1].mean(), top[y == 0].mean(),
                     AP(y, f), AP(y, rank)])
    show(m, list(np.mean(vals, axis=0)), paper, [1.0] + [6e-5] * 5)

done = bad = 0
for r in json.loads((O / 'metrics.json').read_text()):
    if abs(r['q'] - 0.99) > 1e-9:
        continue
    cal, sc, y = load(r['machine'], r['seed'], r['method'])
    p = sc > np.quantile(cal, 0.99, method='higher')
    for k, v in (('AP', AP(y, sc)), ('AUROC', AUC(y, sc)), ('F1', f1_score(y, p, zero_division=0))):
        done += 1
        bad += abs(v - r[k]) > 1e-12
print(f'{done} checks (paper says 414), {bad} mismatches')
