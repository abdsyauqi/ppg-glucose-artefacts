"""Paired cluster-bootstrap CI of MAE(best nested-LOSO model) - MAE(training-median baseline)."""
import warnings; warnings.filterwarnings('ignore')
import os, json, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MORPH = ['hr_bpm', 'ibi_mean', 'ibi_std', 'ibi_rmssd', 'sys_amp', 'dias_amp', 'dias_ratio', 'pulse_width',
         'rise_time', 'fall_time', 'auc_sys', 'auc_dias', 'auc_ratio', 'skewness', 'kurtosis_', 'spectral_ratio']
GRID = {'m__C': [1, 10, 100, 1000], 'm__epsilon': [0.5, 5], 'm__gamma': ['scale', 0.01, 0.1]}
rng = np.random.default_rng(2027); OUT = {}
for ds, fs in [('must', MORPH), ('stuba', ['hr_bpm', 'sys_amp'])]:   # lowest nested MAE in each dataset
    d = pd.read_csv(f'{ROOT}/features/{ds}_features.csv'); y = d.bgl.values; g = d.subject_id.values
    yp, yd, ym = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(d, groups=g):
        gs = GridSearchCV(Pipeline([('sc', StandardScaler()), ('m', SVR(kernel='rbf'))]), GRID, cv=GroupKFold(5),
                          scoring='neg_mean_absolute_error', n_jobs=2).fit(d.loc[tr, fs], y[tr], groups=g[tr])
        yp[te] = gs.predict(d.loc[te, fs]); yd[te] = np.median(y[tr]); ym[te] = y[tr].mean()
    e = pd.DataFrame({'s': g, 'p': np.abs(y - yp), 'd': np.abs(y - yd), 'm': np.abs(y - ym)})
    subs = e.s.unique(); grp = {s: e[e.s == s] for s in subs}; dm, dd = [], []
    for b in range(2000):
        eb = pd.concat([grp[s] for s in rng.choice(subs, len(subs))])
        dd.append(eb.p.mean() - eb.d.mean()); dm.append(eb.p.mean() - eb.m.mean())
    OUT[ds] = dict(set='B' if len(fs) > 2 else 'A', mae_model=e.p.mean(), mae_median=e.d.mean(), mae_mean=e.m.mean(),
                   diff_vs_median=e.p.mean() - e.d.mean(), ci_vs_median=list(np.percentile(dd, [2.5, 97.5])),
                   diff_vs_mean=e.p.mean() - e.m.mean(), ci_vs_mean=list(np.percentile(dm, [2.5, 97.5])),
                   pred_range=[yp.min(), yp.max()])
    print(ds, {k: (np.round(v, 2).tolist() if not isinstance(v, str) else v) for k, v in OUT[ds].items()})
json.dump(OUT, open(f'{ROOT}/results/revision2_nested_ci.json', 'w'), indent=1, default=float)
