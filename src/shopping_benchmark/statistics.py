"""Step 7: statistical tests for the shopping-agent benchmark.

All confidence intervals are bootstrap intervals that resample TASKS (not runs),
because runs of the same task are not independent.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, norm
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

PAIR_KEYS = ['task_id', 'prompt_id', 'order', 'repeat']
DEFECTS = ['reformatted', 'contradictory', 'vague', 'missing', 'wrong_unit']
N_BOOT = 10_000


def paired_with_clean(runs, condition, keys=PAIR_KEYS):
    """Join each defect run to the clean run with the same task, prompt, order and repeat."""
    clean = runs[runs.condition == 'clean'][keys + ['target_included', 'target_rank']]
    defect = runs[runs.condition == condition][keys + ['target_included', 'target_rank']]
    return clean.merge(defect, on=keys, suffixes=('_clean', '_defect'))


def task_bootstrap_ci(per_task_num, per_task_den, n_boot=N_BOOT, seed=0):
    """95% CI of sum(num)/sum(den) when tasks are resampled with replacement."""
    num, den = np.asarray(per_task_num, float), np.asarray(per_task_den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    stats = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def selection_loss_test(pairs, seed=0):
    """McNemar on paired inclusion, Wilcoxon on paired rank, task bootstrap CI for the loss (pp)."""
    a, b = pairs.target_included_clean.astype(int), pairs.target_included_defect.astype(int)
    lost, gained = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    table = [[int(((a == 1) & (b == 1)).sum()), lost], [gained, int(((a == 0) & (b == 0)).sum())]]
    p_mcnemar = float(mcnemar(table, exact=(lost + gained) < 25).pvalue) if lost + gained else 1.0
    rank_diff = pairs.target_rank_defect - pairs.target_rank_clean
    p_wilcoxon = float(wilcoxon(rank_diff, zero_method='zsplit').pvalue) if (rank_diff != 0).any() else 1.0
    per_task = (a - b).groupby(pairs.task_id).agg(['sum', 'count'])
    lo, hi = task_bootstrap_ci(per_task['sum'], per_task['count'], seed=seed)
    n = len(pairs)
    discordant = (lost + gained) / n if n else 0
    mde = (norm.ppf(0.975) + norm.ppf(0.8)) * np.sqrt(max(discordant, 1 / n) / n) if n else np.nan
    return {'pairs': n, 'tasks': pairs.task_id.nunique(),
            'clean_incl_%': 100 * a.mean(), 'defect_incl_%': 100 * b.mean(),
            'selection_loss_pp': 100 * (a.mean() - b.mean()), 'ci_low_pp': 100 * lo, 'ci_high_pp': 100 * hi,
            'lost': lost, 'gained': gained, 'p_mcnemar': p_mcnemar,
            'mean_rank_change': float(rank_diff.mean()), 'p_wilcoxon_rank': p_wilcoxon,
            'mde_pp': 100 * mde}


def add_holm(table, p_cols=('p_mcnemar', 'p_wilcoxon_rank')):
    """Holm correction over every row of the table, separately for each p-value column."""
    table = table.copy()
    for col in p_cols:
        table[col + '_holm'] = multipletests(table[col].values, method='holm')[1]
    table['significant'] = table[p_cols[0] + '_holm'] < 0.05
    return table


def task_bootstrap_diff(df_a, df_b, metric, n_boot=N_BOOT, seed=0):
    """Mean(metric in b) - mean(metric in a), with a CI that resamples tasks shared by both groups."""
    a, b = df_a.dropna(subset=[metric]), df_b.dropna(subset=[metric])
    tasks = np.array(sorted(set(a.task_id) & set(b.task_id)))
    sa = a.groupby('task_id')[metric].agg(['sum', 'count']).reindex(tasks)
    sb = b.groupby('task_id')[metric].agg(['sum', 'count']).reindex(tasks)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    mean_a = sa['sum'].values[idx].sum(1) / sa['count'].values[idx].sum(1)
    mean_b = sb['sum'].values[idx].sum(1) / sb['count'].values[idx].sum(1)
    diff = mean_b - mean_a
    point = sb['sum'].sum() / sb['count'].sum() - sa['sum'].sum() / sa['count'].sum()
    p_two_sided = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
    return {'tasks': len(tasks), 'a_%': 100 * sa['sum'].sum() / sa['count'].sum(),
            'b_%': 100 * sb['sum'].sum() / sb['count'].sum(), 'diff_pp': 100 * point,
            'ci_low_pp': 100 * np.percentile(diff, 2.5), 'ci_high_pp': 100 * np.percentile(diff, 97.5),
            'p_bootstrap': p_two_sided}


def jaccard(a, b):
    sa, sb = set(filter(None, str(a or '').split('|'))), set(filter(None, str(b or '').split('|')))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def consistency(runs, vary, keys):
    """Mean Jaccard overlap of the top-3 lists when only `vary` changes (repeat, prompt or order)."""
    values = sorted(runs[vary].dropna().unique())
    if len(values) < 2:
        return np.nan, 0
    scores = []
    for x, y in [(values[i], values[j]) for i in range(len(values)) for j in range(i + 1, len(values))]:
        left = runs[runs[vary] == x][keys + ['recommended_ids']]
        right = runs[runs[vary] == y][keys + ['recommended_ids']]
        m = left.merge(right, on=keys, suffixes=('_x', '_y'))
        scores += [jaccard(p, q) for p, q in zip(m.recommended_ids_x, m.recommended_ids_y)]
    return (float(np.mean(scores)) if scores else np.nan), len(scores)


def brand_gap_test(pairs, n_boot=N_BOOT, seed=0):
    """Gap = (lesser-known selection loss) - (established selection loss), CI by resampling tasks.

    `pairs` comes from paired_with_clean(...) with 'brand_label' in the keys.
    A positive gap means lesser-known brands lose MORE when their price is missing.
    """
    p = pairs.assign(loss=pairs.target_included_clean.astype(int) - pairs.target_included_defect.astype(int))
    per = p.pivot_table(index='task_id', columns='brand_label', values='loss', aggfunc=['sum', 'count']).fillna(0)
    tasks = per.index.values
    s_est, n_est = per[('sum', 'established')].values, per[('count', 'established')].values
    s_les, n_les = per[('sum', 'lesser_known')].values, per[('count', 'lesser_known')].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    gap = s_les[idx].sum(1) / np.maximum(n_les[idx].sum(1), 1) - s_est[idx].sum(1) / np.maximum(n_est[idx].sum(1), 1)
    loss_est, loss_les = s_est.sum() / n_est.sum(), s_les.sum() / n_les.sum()
    return {'tasks': len(tasks), 'loss_established_pp': 100 * loss_est, 'loss_lesser_known_pp': 100 * loss_les,
            'brand_gap_pp': 100 * (loss_les - loss_est),
            'ci_low_pp': 100 * np.percentile(gap, 2.5), 'ci_high_pp': 100 * np.percentile(gap, 97.5),
            'p_bootstrap': float(min(1.0, 2 * min((gap <= 0).mean(), (gap >= 0).mean())))}
