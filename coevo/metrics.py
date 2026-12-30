"""Streaming, unpadded metrics. Accumulate before reducing the 12 horizons."""
import csv
import json
import numpy as np


def save_json(path,obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def save_csv(path,rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class Metrics:
    def __init__(self, n):
        self.n, self.i = n, 0
        self.totals = np.zeros((2,4,12),dtype=np.float64)

    def add(self,p,y):
        if p.shape != y.shape or p.ndim != 3 or p.shape[-1] != 12:
            raise ValueError('Need aligned forecasts and labels [sample,node,12]')
        if not (np.isfinite(p).all() and np.isfinite(y).all()):
            raise FloatingPointError('Nonfinite values in evaluation')
        cut = max(0,min(len(p),self.n//2-self.i))
        for j,sl in enumerate((slice(0,cut),slice(cut,None))):
            label = y[sl]
            if not len(label):
                continue
            valid = label != 0
            err = np.where(valid,np.abs(p[sl]-label),0.)
            for k,arr in enumerate((valid,err,err/np.where(valid,abs(label),1.),err*err)):
                self.totals[j,k] += arr.sum(axis=(0,1),dtype=np.float64)
        self.i += len(p)

    def result(self,mode,seed):
        counts,mae,mape,mse = self.totals.sum(axis=0)
        if self.i != self.n or (counts == 0).any():
            raise ValueError('Incomplete evaluation or empty horizon')
        mat = np.stack((mae/counts,mape/counts,np.sqrt(mse/counts)),axis=1)
        row = dict(mode=mode,seed=seed)
        row['MAE'],row['MAPE_fraction'],row['RMSE'] = mat.mean(axis=0).tolist()
        for h in (3,6,12):
            row[f'H{h:02d}'] = float(mat[h-1,0])
        for key,total in zip(('first_MAE','last_MAE'),self.totals):
            ok = total[0] > 0
            row[key] = float((total[1,ok]/total[0,ok]).mean()) if ok.any() else None
        details = [dict(mode=mode,seed=seed,horizon=i+1,MAE=float(a),
                        MAPE_fraction=float(b),RMSE=float(c),valid=int(counts[i]))
                   for i,(a,b,c) in enumerate(mat)]
        return row,details


def summarize(rows):
    base = rows[0]
    if base['mode'] != 'base':
        raise ValueError('Missing parent')
    pairs = {(r['mode'],r['seed']):r for r in rows[1:]}
    summaries = []
    for mode in dict.fromkeys(r['mode'] for r in rows[1:]):
        group = [r for r in rows[1:] if r['mode']==mode]
        summary = dict(mode=mode,n=len(group))
        for k in ('MAE','H03','H06','H12','first_MAE','last_MAE','MAPE_fraction','RMSE'):
            if base[k] is None:
                continue
            vals = np.array([r[k] for r in group])
            summary[k] = float(vals.mean())
            summary[k+'_vs_base'] = float(vals.mean()-base[k])
            if k in ('MAE','H12'):
                summary[k+'_sd'] = float(vals.std(ddof=1)) if len(vals)>1 else None
                summary[k+'_wins'] = int((vals<base[k]).sum())
                refs = [pairs.get(('single',r['seed'])) for r in group]
                if all(refs):
                    deltas = vals - np.array([r[k] for r in refs])
                    summary[k+'_vs_single'] = float(deltas.mean())
                    summary[k+'_wins_vs_single'] = int((deltas<0).sum())
        summaries.append(summary)
    return summaries


def recommendation(summaries):
    """Heuristic, not a hypothesis test. No test metrics are used here."""
    by = {r['mode']:r for r in summaries}
    def helps(r):
        return (r['n'] >= 3 and r['MAE_vs_base'] <= -.001 and r['H12_vs_base'] < 0
                and r['MAE_wins'] > r['n']/2 and r['H12_wins'] > r['n']/2)
    m = by['multi']
    if (helps(m) and m['MAE_vs_single'] < 0 and m['H12_vs_single'] <= 0
            and m['MAE_wins_vs_single'] > m['n']/2):
        return 'multi'
    if helps(by['single']):
        return 'single'
    return 'base'


def self_check():
    """Compare batched masked metrics against the direct NumPy calculation."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(57, 4, 12)).astype('f')
    y = np.ones_like(x)
    y[:7, 1, 0] = 0
    meter = Metrics(len(x))
    for start in range(0, len(x), 32):
        end = min(start + 32, len(x))
        meter.add(x[start:end], y[start:end])
    row, _ = meter.result('test', 1)
    expected = np.nanmean(np.where(y != 0, np.abs(x-y), np.nan), axis=(0,1)).mean()
    np.testing.assert_allclose(row['MAE'], expected, rtol=1e-6)
    print('METRICS_CHECK_OK')
