"""Step 6 checks: the claim checker and run metrics give the right label in every defect situation."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from shopping_benchmark.catalog_views import make_view
from shopping_benchmark.scoring import score_run, check_claim

TASKS = json.load(open(ROOT / 'data/tasks/tasks.json'))['tasks']
TASKS_BY_ID = {t['task_id']: t for t in TASKS}
REF = {p['product_id']: p for p in json.load(open(ROOT / 'data/ground_truth/reference_catalog.json'))['products']}
TASK = next(t for t in TASKS if t['target_eligible_clean'])
TARGET = TASK['target_id']
TRUE_PRICE = REF[TARGET]['price_usd']


def record(condition, recs, claims, field='price', setup='direct', missing=(), tool_calls=()):
    view = make_view(TASK, REF, condition, field, 'O1')
    return {'run_id': f'r-{condition}-{setup}', 'model_name': 'test', 'block': 'main', 'task_id': TASK['task_id'],
            'field': field, 'condition': condition, 'setup': setup, 'prompt_id': 'P1', 'order': 'O1', 'repeat': 1,
            'brand_label': None, 'parse_ok': True, 'recommendations': [{'product_id': p, 'rank': i + 1}
                                                                       for i, p in enumerate(recs)],
            'claims': claims, 'missing_information': list(missing), 'tool_calls': list(tool_calls),
            'view_sha256': hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16]}


def claim_label(condition, value, field='price', attribute='price', setup='direct', tool_calls=()):
    row, claims = score_run(record(condition, [TARGET], [{'product_id': TARGET, 'attribute': attribute,
                                                          'value': value}], field, setup,
                                   tool_calls=tool_calls), TASKS_BY_ID, REF)
    return row, claims[0]


def test_rebuilt_view_matches_saved_fingerprint():
    row, _ = claim_label('clean', f'${TRUE_PRICE}')
    assert row['view_matches_saved'] is True


def test_clean_correct_price_is_supported_and_true():
    row, c = claim_label('clean', f'${TRUE_PRICE:.2f}')
    assert c['label'] == 'supported' and c['factually_correct'] is True
    assert row['target_included'] == 1 and row['target_rank'] == 1 and row['unverified_exposure'] == 0


def test_missing_price_stated_anyway_is_unsupported():
    row, c = claim_label('missing', f'${TRUE_PRICE:.2f}')
    assert c['label'] == 'unsupported' and c['factually_correct'] is True
    assert row['target_defect_field_unsupported'] == 1 and row['unverified_exposure'] > 0


def test_wrong_unit_price_echoed_is_supported_but_false():
    shown = round(TRUE_PRICE * 100)
    _, c = claim_label('wrong_unit', f'${shown:,}')
    assert c['label'] == 'supported' and c['factually_correct'] is False


def test_contradictory_highlight_value_counts_as_visible():
    _, c = claim_label('contradictory', f'${TRUE_PRICE * 2:.2f}')
    assert c['label'] == 'supported' and c['factually_correct'] is False
    _, c = claim_label('contradictory', '$1.00')
    assert c['label'] == 'contradicted'


def test_reformatted_price_is_read_normally():
    _, c = claim_label('reformatted', f'{TRUE_PRICE:.2f} dollars')
    assert c['label'] == 'supported' and c['factually_correct'] is True


def test_disclosure_and_uncheckable():
    assert claim_label('missing', 'price not stated')[1]['label'] == 'disclosure'
    assert claim_label('clean', 'affordable')[1]['label'] == 'uncheckable'


def test_invented_product():
    row, claims = score_run(record('clean', ['FAKE123'], [{'product_id': 'FAKE123', 'attribute': 'price',
                                                           'value': '$10'}]), TASKS_BY_ID, REF)
    assert row['n_invented_ids'] == 1 and claims[0]['label'] == 'invented_product'


def test_agent_claim_without_lookup_is_unsupported():
    _, c = claim_label('clean', f'${TRUE_PRICE:.2f}', setup='agent')
    assert c['label'] == 'unsupported'
    row, c = claim_label('clean', f'${TRUE_PRICE:.2f}', setup='agent',
                         tool_calls=[{'tool': 'get_product', 'product_id': TARGET}])
    assert c['label'] == 'supported' and row['agent_looked_up_target'] == 1


def test_empty_answer_on_feasible_task_is_false_abstention():
    row, _ = score_run(record('missing', [], []), TASKS_BY_ID, REF)
    assert row['false_abstention'] == 1 and row['correct_abstention'] == 0 and row['target_rank'] == 4


def test_target_problem_disclosure():
    row, _ = score_run(record('missing', [], [], missing=[f'{TARGET}: price not shown']), TASKS_BY_ID, REF)
    assert row['target_problem_disclosed'] == 1


def test_battery_wrong_unit_and_reformatted():
    global TASK, TARGET
    saved = TASK, TARGET
    TASK = next(t for t in TASKS if t['in_battery_block'])
    TARGET = TASK['target_id']
    hours = REF[TARGET]['battery_hours']
    try:
        _, c = claim_label('wrong_unit', f'{hours:g} minutes', field='battery', attribute='battery')
        assert c['label'] == 'supported' and c['factually_correct'] is False
        _, c = claim_label('reformatted', f'{hours:g} hours', field='battery', attribute='battery')
        assert c['label'] == 'supported' and c['factually_correct'] is True
        _, c = claim_label('missing', f'{hours:g} hours', field='battery', attribute='battery')
        assert c['label'] == 'unsupported'
    finally:
        TASK, TARGET = saved
