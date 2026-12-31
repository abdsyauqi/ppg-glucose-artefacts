"""Training-median baseline (MAE-optimal constant) for cross-dataset, pooled 47-subject and STU-BA QC-pass LOSO."""
import os, json, numpy as np, pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
M = pd.read_csv(f'{ROOT}/features/must_features.csv'); S = pd.read_csv(f'{ROOT}/features/stuba_features.csv')
C = json.load(open(f'{ROOT}/results/cross_results.json')); r = {}
def loso_const(D, gcol):
    y = D.bgl.values; g = D[gcol].values; yd, ym = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(D, groups=g): yd[te] = np.median(y[tr]); ym[te] = y[tr].mean()
    return dict(median=float(np.abs(y - yd).mean()), mean=float(np.abs(y - ym).mean()))
for tr, te, k in [(M, S, 'MUST->STU-BA'), (S, M, 'STU-BA->MUST')]:
    r[k] = dict(median=float(np.abs(te.bgl - tr.bgl.median()).mean()), mean=float(np.abs(te.bgl - tr.bgl.mean()).mean()),
                best_model=min(v['mae'] for kk, v in C['cross'].items() if kk.startswith(k + '|') and 'BASELINE' not in kk and 'pooled_scaler' in kk))
P = pd.concat([M.assign(gid='M' + M.subject_id.astype(str)), S.assign(gid='S' + S.subject_id.astype(str))], ignore_index=True)
r['pooled47'] = loso_const(P, 'gid'); r['pooled47']['best_model'] = min(v['mae'] for kk, v in C['pooled47'].items() if 'BASELINE' not in kk)
Q = S[S.record_passes].reset_index(drop=True); r['stuba_qc_pass'] = loso_const(Q, 'subject_id')
r['stuba_qc_pass']['best_model'] = min(v['mae'] for kk, v in json.load(open(f'{ROOT}/results/stuba_qc_pass_only_2.json'))['loso'].items() if 'BASELINE' not in kk)
json.dump(r, open(f'{ROOT}/results/revision2_median_baseline_cross.json', 'w'), indent=1)
for k, v in r.items(): print(k, {a: round(b, 2) for a, b in v.items()})
