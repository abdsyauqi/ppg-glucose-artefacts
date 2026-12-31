"""Supplementary table S4: nested LOSO (hyperparameters tuned in training folds) vs fixed hyperparameters."""
import os, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
N = {ds: json.load(open(f'{ROOT}/results/{ds}_revision2_nested.json')) for ds in ['must', 'stuba']}
SN = {'A_HR+Amp': 'A', 'B_Morph': 'B', 'C_Morph+Demo': 'C'}
MN = {'Ridge': 'Ridge', 'RandomForest': 'RF', 'GradientBoosting': 'GB', 'SVR': 'SVR'}
o = [r'''\begin{table}[htbp]\centering\small
\caption{Leave-one-subject-out MAE (mg/dL) with fixed hyperparameters and with hyperparameters tuned by nested LOSO
(grid search with five-fold subject-grouped cross-validation inside each training fold). Grids: ridge $\alpha\in\{0.01,0.1,1,10,100,1000\}$;
random forest maximum depth $\in\{\text{none},3,5\}$ and minimum leaf size $\in\{1,3,5\}$; gradient boosting learning rate
$\in\{0.01,0.05,0.1\}$ and maximum depth $\in\{1,2,3\}$; SVR $C\in\{1,10,100,1000\}$, $\varepsilon\in\{0.5,5\}$,
$\gamma\in\{\text{scale},0.01,0.1\}$. SD: standard deviation of the predictions. The training-median baseline is the
constant that minimises MAE.}\label{tab:s4}
\begin{tabular}{llrrrr|rrrr}\hline
&&\multicolumn{4}{c|}{MUST}&\multicolumn{4}{c}{STU-BA}\\
&&\multicolumn{2}{c}{Fixed}&\multicolumn{2}{c|}{Tuned}&\multicolumn{2}{c}{Fixed}&\multicolumn{2}{c}{Tuned}\\
Set&Model&MAE&SD&MAE&SD&MAE&SD&MAE&SD\\\hline''']
for s in SN:
    for m in MN:
        row = f'{SN[s]}&{MN[m]}'
        for ds in ['must', 'stuba']:
            f, n = N[ds][f'FIXED|{s}|{m}'], N[ds][f'{s}|{m}']
            row += f"&{f['mae']:.2f}&{f['pred_sd']:.1f}&{n['mae']:.2f}&{n['pred_sd']:.1f}"
        o.append(row + r'\\')
o.append(r'\hline')
for k, lab in [('BASELINE_train_mean', 'Training mean'), ('BASELINE_train_median', 'Training median')]:
    a, b = N['must'][k], N['stuba'][k]
    o.append(f"\\multicolumn{{2}}{{l}}{{{lab}}}&\\multicolumn{{4}}{{c|}}{{{a['mae']:.2f}}}&\\multicolumn{{4}}{{c}}{{{b['mae']:.2f}}}\\\\")
o.append(r'\hline\end{tabular}\end{table}')
open(f'{ROOT}/results/table_s4.tex', 'w').write('\n'.join(o))
print('\n'.join(o))
