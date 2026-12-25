"""Run the existing pipeline on the 22 SMD machines not in protocol.json.
Put this file in the repository root and run: python heldout.py
Writes only inside ./heldout/ . Original outputs are not touched."""
import csv, datetime, hashlib, json, pathlib, shutil, subprocess, sys, urllib.request
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, recall_score

R = pathlib.Path(__file__).resolve().parent
H = R / 'heldout'
MACHINES = ([f'machine-1-{i}' for i in range(3, 9)] + [f'machine-2-{i}' for i in range(3, 10)]
            + [f'machine-3-{i}' for i in range(3, 12)])
SEEDS = [11, 29, 47]
K = [1, 4, 16, 38]

def setup():
    for d in ('data', 'outputs'):
        (H / d).mkdir(parents=True, exist_ok=True)
    rules = H / 'extension_protocol.json'
    if not rules.exists():
        rules.write_text(json.dumps(dict(
            written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            note='Written before the held-out run. Tie rule was chosen after seeing the six original streams.',
            machines=MACHINES, seeds=SEEDS, quantile=0.99,
            ties_by_mean='order by fused score, break ties by mean-residual score of the same network',
            extended_tail='above the max of reference A: -log p = log(|A|+1) + (x-max)/beta; '
                          'beta = mean excess over the 95th percentile of A'), indent=2))
    P = json.loads((R / 'protocol.json').read_text())
    P['machines'] = MACHINES
    P['selection'] = 'the 22 SMD machines not in the original six'
    (H / 'protocol.json').write_text(json.dumps(P, indent=2))
    src = (R / 'run.py').read_text()
    old = "if seed==11 and kind=='predictor':np.savez_compressed(O/f'{m}_residuals.npz'"
    new = "if kind=='predictor':np.savez_compressed(O/f'{m}_{seed}_residuals.npz'"
    if src.count(old) != 1:
        sys.exit('run.py is not as expected: residual-saving line not found')
    (H / 'run.py').write_text(src.replace(old, new))

def download():
    manifest = []
    for m in MACHINES:
        for kind in ('train', 'test', 'test_label'):
            p = H / 'data' / f'{m}_{kind}.txt'
            url = ('https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/'
                   f'ServerMachineDataset/{kind}/{m}.txt')
            if not p.exists():
                with urllib.request.urlopen(url, timeout=90) as r:
                    blob = r.read()
                p.write_bytes(blob)
            manifest.append(dict(file=p.name, url=url, bytes=p.stat().st_size,
                                 sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        print('downloaded', m, flush=True)
    (H / 'data_manifest.json').write_text(json.dumps(manifest, indent=2))

def load(m, seed, name):
    z = np.load(H / 'outputs' / f'{m}_{seed}_{name}.npz')
    return z['calibration'], z['score'], z['labels']

def tie_by_mean(fc, mc, ft, mt):
    pairs = np.column_stack([np.r_[fc, ft], np.r_[mc, mt]])
    rank = np.unique(pairs, axis=0, return_inverse=True)[1].ravel().astype(float)
    return rank[:len(fc)], rank[len(fc):]

def fuse(res_a, res, extend):
    c = np.maximum(np.median(res_a, axis=0), 0.01)
    def breadth(x):
        s = -np.sort(-(x / c), axis=1)
        return [s[:, :k].mean(axis=1) for k in K]
    n = len(res_a)
    parts = []
    for ref, x in zip(breadth(res_a), breadth(res)):
        ref = np.sort(ref)
        v = -np.log((1 + n - np.searchsorted(ref, x, 'left')) / (n + 1))
        if extend:
            u = np.quantile(ref, 0.95)
            excess = ref[ref > u] - u
            beta = max(float(excess.mean()) if len(excess) else 0.0, 1e-12)
            v = np.where(x > ref[-1], np.log(n + 1) + (x - ref[-1]) / beta, v)
        parts.append(v)
    return np.max(parts, axis=0)

def metrics(cal, s, y):
    th = np.quantile(cal, 0.99, method='higher')
    pred = s > th
    edges = np.diff(np.r_[0, y, 0])
    events = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
    return dict(AP=average_precision_score(y, s), AUROC=roc_auc_score(y, s),
                F1=f1_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                FPR=pred[y == 0].mean(), event_hit=np.mean([pred[a:b].any() for a, b in events]))

def evaluate():
    names = ['mean', 'max', 'top4', 'fusion', 'ties_by_mean', 'extended_tail',
             'raw_fusion', 'AE_fusion', 'PCA', 'IF', 'persistence']
    per, ceil_all, ceil_anom = [], [], []
    for m in MACHINES:
        runs = {n: [] for n in names}
        for seed in SEEDS:
            z = np.load(H / 'outputs' / f'{m}_{seed}_residuals.npz')
            a, b, t = z['a'], z['b'], z['t']
            fc, ft, y = load(m, seed, 'fusion')
            mc, mt, _ = load(m, seed, 'mean')
            mismatch = np.mean(~np.isclose(fuse(a, t, False), ft))
            if mismatch > 0.001:
                sys.exit(f'{m} seed {seed}: rebuilt fusion differs from run.py on {mismatch:.2%} of rows')
            top = ft >= np.log(len(a) + 1) - 1e-9
            ceil_all.append(top.mean()); ceil_anom.append(top[y == 1].mean())
            for n in ('mean', 'max', 'top4', 'fusion', 'raw_fusion', 'AE_fusion', 'IF'):
                runs[n].append(metrics(*load(m, seed, n)))
            runs['ties_by_mean'].append(metrics(*tie_by_mean(fc, mc, ft, mt), y))
            runs['extended_tail'].append(metrics(fuse(a, b, True), fuse(a, t, True), y))
        for n in ('PCA', 'persistence'):
            runs[n].append(metrics(*load(m, 0, n)))
        for n in names:
            per.append(dict(machine=m, method=n,
                            **{k: float(np.mean([r[k] for r in runs[n]])) for k in runs[n][0]}))
        print('evaluated', m, flush=True)

    cols = ['AP', 'AUROC', 'F1', 'recall', 'FPR', 'event_hit']
    summary = [dict(method=n, **{k: float(np.mean([r[k] for r in per if r['method'] == n])) for k in cols})
               for n in names]
    ap = {n: np.array([r['AP'] for r in per if r['method'] == n]) for n in names}
    d = ap['fusion'] - ap['mean']
    boot = np.random.default_rng(2026).choice(d, (10000, len(d))).mean(axis=1)
    gap = ap['mean'].mean() - ap['fusion'].mean()
    stats = dict(delta_AP=float(d.mean()), ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                 fusion_below_mean=int((d < 0).sum()), machines=len(d),
                 wilcoxon_p=float(wilcoxon(d).pvalue),
                 gap_closed_by_tie_rule=float((ap['ties_by_mean'].mean() - ap['fusion'].mean()) / gap),
                 test_share_at_ceiling=float(np.mean(ceil_all)),
                 anomaly_share_at_ceiling=float(np.mean(ceil_anom)))
    for fname, rows in (('per_machine.csv', per), ('table_vi.csv', summary)):
        with open(H / fname, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (H / 'statistics.json').write_text(json.dumps(stats, indent=2))
    for r in summary:
        print(f"{r['method']:14s}" + ''.join(f' {k}={r[k]:.4f}' for k in cols))
    print(json.dumps(stats, indent=2))

if __name__ == '__main__':
    setup()
    download()
    subprocess.run([sys.executable, 'run.py'], cwd=H, check=True)
    evaluate()
