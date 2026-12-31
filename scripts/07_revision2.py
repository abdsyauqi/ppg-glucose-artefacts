"""Analyses added in the second revision (R2). Usage: python 07_revision2.py <stage> <must|stuba>
varci   : cluster-bootstrap 95% CI for every variance component in Figure 3
corrci  : cluster-bootstrap 95% CI for pooled Pearson r (Figure 2)
nested  : nested LOSO with hyperparameter tuning in the training folds only
power   : minimum detectable repeated-measures correlation and MAE difference to baseline with CI
"""
import warnings; warnings.filterwarnings('ignore')
import os, sys, json, copy
import numpy as np, pandas as pd
from scipy.stats import pearsonr, norm
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import statsmodels.formula.api as smf
warnings.simplefilter('ignore')  # statsmodels re-enables its convergence warnings on import

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
STAGE, DS = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
d = pd.read_csv(f'{ROOT}/features/{DS}_features.csv').reset_index(drop=True)
MORPH = ['hr_bpm', 'ibi_mean', 'ibi_std', 'ibi_rmssd', 'sys_amp', 'dias_amp', 'dias_ratio', 'pulse_width',
         'rise_time', 'fall_time', 'auc_sys', 'auc_dias', 'auc_ratio', 'skewness', 'kurtosis_', 'spectral_ratio']
SETS = {'A_HR+Amp': ['hr_bpm', 'sys_amp'], 'B_Morph': MORPH, 'C_Morph+Demo': MORPH + ['age', 'bmi', 'gender_enc']}
rng = np.random.default_rng(2027)
FN = f'{ROOT}/results/{DS}_revision2_{STAGE}.json'


def cluster_resample(df):
    subs = df.subject_id.unique()
    smp = rng.choice(subs, len(subs), replace=True)
    # duplicated subjects get distinct ids so they count as separate clusters
    return pd.concat([df[df.subject_id == s].assign(subject_id=f'{s}_{i}') for i, s in enumerate(smp)],
                     ignore_index=True)


def components(df):
    """Same estimators as 02_within_dataset.py stage 1."""
    y = df.bgl.values; SS = np.sum((y - y.mean()) ** 2)
    Xs = StandardScaler().fit_transform(OneHotEncoder(sparse_output=False, drop='first').fit_transform(df[['subject_id']]))
    Xp = StandardScaler().fit_transform(df[MORPH].values)
    r2 = lambda X: 1 - np.sum((y - LinearRegression().fit(X, y).predict(X)) ** 2) / SS
    R2s, R2p, R2b = r2(Xs), r2(Xp), r2(np.hstack([Xs, Xp]))
    n, ks, kp = len(y), Xs.shape[1], Xp.shape[1]
    adj = lambda R2_, k: 1 - (1 - R2_) * (n - 1) / (n - k - 1)
    out = dict(unique_subject=R2b - R2p, adjR2_subject=adj(R2s, ks), unique_ppg=R2b - R2s, adjR2_ppg=adj(R2p, kp))
    m0 = smf.mixedlm('bgl ~ 1', df, groups=df.subject_id).fit(reml=True)
    vs, ve = float(m0.cov_re.iloc[0, 0]), float(m0.scale)
    out['ICC'] = vs / (vs + ve)
    dz = df.copy(); dz[MORPH] = StandardScaler().fit_transform(dz[MORPH])
    m1 = smf.mixedlm('bgl ~ ' + '+'.join(MORPH), dz, groups=dz.subject_id).fit(reml=True)
    Xd = np.column_stack([np.ones(len(dz)), dz[MORPH].values])
    vf = np.var(Xd @ m1.fe_params.values, ddof=1); vs1, ve1 = float(m1.cov_re.iloc[0, 0]), float(m1.scale)
    out['R2_marginal'] = vf / (vf + vs1 + ve1)
    return out


if STAGE == 'varci':
    # Delete-one-subject jackknife. A cluster bootstrap duplicates subjects, and duplicated feature rows
    # inflate in-sample R2 of the 16-feature models (bootstrap mean far above the estimate), so the
    # jackknife is used for all six quantities; the cluster bootstrap is kept for the ICC as a check.
    from scipy.stats import t as tdist
    est = components(d); subs = d.subject_id.unique(); k = len(subs)
    jk = {q: [] for q in est}
    for s in subs:
        c = components(d[d.subject_id != s].reset_index(drop=True))
        for q in est: jk[q].append(c[q])
    R = {}
    for q in est:
        th = np.array(jk[q]); se = np.sqrt((k - 1) / k * np.sum((th - th.mean()) ** 2))
        tq = tdist.ppf(0.975, k - 1)
        R[q] = dict(est=float(est[q]), se_jack=float(se), ci=[float(est[q] - tq * se), float(est[q] + tq * se)])
    boots, boots_m = [], []
    for b in range(B):
        try:
            c = components(cluster_resample(d)); boots.append(c['ICC']); boots_m.append(c['R2_marginal'])
        except Exception:
            pass
    R['ICC']['ci_cluster_bootstrap'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    R['R2_marginal']['bootstrap_mean'] = float(np.mean(boots_m))
    R['_B'] = len(boots)

elif STAGE == 'corrci':
    R = {}
    for f in MORPH:
        r0 = pearsonr(d[f], d.bgl)[0]; bs = []
        for b in range(B):
            db = cluster_resample(d); bs.append(pearsonr(db[f], db.bgl)[0])
        R[f] = dict(r_pooled=float(r0), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    R['_B'] = B

elif STAGE == 'nested':
    GRIDS = {
        'Ridge': (Ridge(), {'m__alpha': [0.01, 0.1, 1, 10, 100, 1000]}),
        'RandomForest': (RandomForestRegressor(n_estimators=100, random_state=42),
                         {'m__max_depth': [None, 3, 5], 'm__min_samples_leaf': [1, 3, 5]}),
        'GradientBoosting': (GradientBoostingRegressor(n_estimators=100, random_state=42),
                             {'m__learning_rate': [0.01, 0.05, 0.1], 'm__max_depth': [1, 2, 3]}),
        'SVR': (SVR(kernel='rbf'), {'m__C': [1, 10, 100, 1000], 'm__epsilon': [0.5, 5],
                                    'm__gamma': ['scale', 0.01, 0.1]}),
    }
    y = d.bgl.values; g = d.subject_id.values; R = {}
    models = [m for m in GRIDS if len(sys.argv) <= 4 or m in sys.argv[4].split(',')]
    for sname, fs in SETS.items():
        for mn in models:
            est, grid = GRIDS[mn]
            yt, yp, chosen = [], [], []
            for tr, te in LeaveOneGroupOut().split(d, groups=g):
                pipe = Pipeline([('sc', StandardScaler()), ('m', copy.deepcopy(est))])
                gs = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=5), scoring='neg_mean_absolute_error', n_jobs=2)
                gs.fit(d.loc[tr, fs], y[tr], groups=g[tr])
                yt += list(y[te]); yp += list(gs.predict(d.loc[te, fs])); chosen.append(str(gs.best_params_))
            yt, yp = np.array(yt), np.array(yp)
            vc = pd.Series(chosen).value_counts()
            R[f'{sname}|{mn}'] = dict(mae=float(mean_absolute_error(yt, yp)), rmse=float(np.sqrt(mean_squared_error(yt, yp))),
                                      r2=float(r2_score(yt, yp)), pred_sd=float(np.std(yp)), most_chosen=vc.index[0], n_most_chosen=int(vc.iloc[0]),
                                      n_folds=len(chosen), n_distinct=int(len(vc)))
            print(sname, mn, round(R[f'{sname}|{mn}']['mae'], 2), vc.index[0], flush=True)
    yt, ym, yd = [], [], []
    for tr, te in LeaveOneGroupOut().split(d, groups=g):
        yt += list(y[te]); ym += [y[tr].mean()] * len(te); yd += [np.median(y[tr])] * len(te)
    R['BASELINE_train_mean'] = dict(mae=float(mean_absolute_error(yt, ym)), pred_sd=float(np.std(ym)))
    R['BASELINE_train_median'] = dict(mae=float(mean_absolute_error(yt, yd)), pred_sd=float(np.std(yd)))
    # spread of predictions of the fixed-hyperparameter configurations, for comparison
    FIXED = {'Ridge': Ridge(alpha=1.0), 'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
             'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
             'SVR': SVR(kernel='rbf', C=10, epsilon=0.5)}
    for sname, fs in SETS.items():
        for mn in models:
            yp = np.zeros(len(y))
            for tr, te in LeaveOneGroupOut().split(d, groups=g):
                sc = StandardScaler().fit(d.loc[tr, fs])
                yp[te] = copy.deepcopy(FIXED[mn]).fit(sc.transform(d.loc[tr, fs]), y[tr]).predict(sc.transform(d.loc[te, fs]))
            R[f'FIXED|{sname}|{mn}'] = dict(mae=float(mean_absolute_error(y, yp)), pred_sd=float(np.std(yp)))
    old = json.load(open(FN)) if os.path.exists(FN) else {}
    old.update(R); R = old

elif STAGE == 'power':
    R = {}
    n, k = len(d), d.subject_id.nunique(); dof = n - k - 1
    # rmcorr power follows Pearson power with N = dof + 2 (Bakdash & Marusich 2017)
    neff = dof + 2; zc = norm.ppf(0.975) + norm.ppf(0.8)
    R['rmcorr'] = dict(n=n, k=k, dof=dof, mdr_80=float(np.tanh(zc / np.sqrt(neff - 3))),
                       mdr_80_bonf16=float(np.tanh((norm.ppf(1 - 0.025 / 16) + norm.ppf(0.8)) / np.sqrt(neff - 3))))
    corr = json.load(open(f'{ROOT}/results/{DS}_all_records_1.json'))['corr']
    R['rmcorr_max_abs_ci_bound'] = float(max(max(abs(c['ci_rm'][0]), abs(c['ci_rm'][1])) for c in corr))
    # paired cluster-bootstrap CI of MAE(model) - MAE(baseline) for the best LOSO configuration
    best = {'must': ('C_Morph+Demo', SVR(kernel='rbf', C=10, epsilon=0.5)),
            'stuba': ('A_HR+Amp', SVR(kernel='rbf', C=10, epsilon=0.5))}[DS]
    fs = SETS[best[0]]; y = d.bgl.values; g = d.subject_id.values
    yp, yb = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(d, groups=g):
        sc = StandardScaler().fit(d.loc[tr, fs])
        yp[te] = copy.deepcopy(best[1]).fit(sc.transform(d.loc[tr, fs]), y[tr]).predict(sc.transform(d.loc[te, fs]))
        yb[te] = y[tr].mean()
    e = pd.DataFrame({'s': g, 'em': np.abs(y - yp), 'eb': np.abs(y - yb)})
    subs = e.s.unique(); grp = {s: e[e.s == s] for s in subs}; diffs, skill = [], []
    for b in range(B):
        eb = pd.concat([grp[s] for s in rng.choice(subs, len(subs), replace=True)])
        diffs.append(eb.em.mean() - eb.eb.mean()); skill.append(1 - eb.em.mean() / eb.eb.mean())
    R['best_vs_baseline'] = dict(config=best[0] + '|SVR', mae_model=float(e.em.mean()), mae_base=float(e.eb.mean()),
                                 diff=float(e.em.mean() - e.eb.mean()),
                                 diff_ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                                 skill=float(1 - e.em.mean() / e.eb.mean()),
                                 skill_ci=[float(np.percentile(skill, 2.5)), float(np.percentile(skill, 97.5))])
    R['bgl'] = dict(sd=float(y.std(ddof=1)), within_subject_sd_pooled=float(np.sqrt(d.groupby('subject_id').bgl.var(ddof=1).dropna().mean())))

json.dump(R, open(FN, 'w'), indent=1, default=float)
print('saved', FN)
