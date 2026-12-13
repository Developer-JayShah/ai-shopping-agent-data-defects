"""Step 7 checks: paired tests, bootstrap CIs, Holm and Jaccard behave correctly."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from shopping_benchmark import statistics as st


def _runs(clean, defect):
    rows = []
    for i, (a, b) in enumerate(zip(clean, defect)):
        key = dict(task_id=f'T{i % 5}', prompt_id='P1', order='O1', repeat=i)
        rows.append({**key, 'condition': 'clean', 'target_included': a, 'target_rank': 1 if a else 4})
        rows.append({**key, 'condition': 'missing', 'target_included': b, 'target_rank': 1 if b else 4})
    return pd.DataFrame(rows)


def test_pairs_match_on_keys():
    pairs = st.paired_with_clean(_runs([1, 1, 0], [0, 1, 0]), 'missing')
    assert len(pairs) == 3


def test_selection_loss_value_and_ci():
    r = st.selection_loss_test(st.paired_with_clean(_runs([1] * 40, [0] * 20 + [1] * 20), 'missing'))
    assert abs(r['selection_loss_pp'] - 50) < 1e-9 and r['lost'] == 20 and r['gained'] == 0
    assert r['ci_low_pp'] <= 50 <= r['ci_high_pp'] and r['p_mcnemar'] < 0.001


def test_no_change_gives_p_one():
    r = st.selection_loss_test(st.paired_with_clean(_runs([1, 0, 1], [1, 0, 1]), 'missing'))
    assert r['selection_loss_pp'] == 0 and r['p_mcnemar'] == 1.0 and r['p_wilcoxon_rank'] == 1.0


def test_holm_is_not_smaller_than_raw():
    t = st.add_holm(pd.DataFrame({'p_mcnemar': [0.01, 0.02, 0.5], 'p_wilcoxon_rank': [0.01, 0.2, 0.9]}))
    assert (t.p_mcnemar_holm >= t.p_mcnemar).all()


def test_jaccard():
    assert st.jaccard('A|B|C', 'A|B|C') == 1 and st.jaccard('A|B', 'C|D') == 0
    assert st.jaccard('', '') == 1 and abs(st.jaccard('A|B|C', 'A|B|D') - 0.5) < 1e-9


def test_bootstrap_diff_direction():
    a = pd.DataFrame({'task_id': list('abcd') * 10, 'm': 0})
    b = pd.DataFrame({'task_id': list('abcd') * 10, 'm': 1})
    r = st.task_bootstrap_diff(a, b, 'm')
    assert r['diff_pp'] == 100 and r['ci_low_pp'] == 100
