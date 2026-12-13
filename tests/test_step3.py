"""Step 3 checks. If any test fails, do NOT start the GPU runs."""
import copy, hashlib, json, re, sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from shopping_benchmark.catalog_views import make_view, CONDITIONS, display_name
from shopping_benchmark.requirements_check import parse_price, parse_hours, truly_eligible
from shopping_benchmark.task_builder import task_for_field

REF_FILE = json.load(open(ROOT / 'data/ground_truth/reference_catalog.json'))
REF = {p['product_id']: p for p in REF_FILE['products']}
TASKS_FILE = json.load(open(ROOT / 'data/tasks/tasks.json'))
TASKS = TASKS_FILE['tasks']
GRID = pd.read_csv(ROOT / 'data/tasks/experiment_grid.csv')
EXPECTED_CHANGE = {'price': {'missing': 'price_usd', 'contradictory': 'highlights', 'reformatted': 'price_usd',
                             'wrong_unit': 'price_usd', 'vague': 'price_usd'},
                   'battery': {'missing': 'battery_hours', 'contradictory': 'highlights', 'reformatted': 'battery_hours',
                               'wrong_unit': 'battery_hours', 'vague': 'battery_hours'},
                   'compatibility': {'missing': 'compatible_with'}}


def test_reference_catalog_integrity():
    body = json.dumps(REF_FILE['products'], sort_keys=True, ensure_ascii=False)
    assert hashlib.sha256(body.encode()).hexdigest() == REF_FILE['products_sha256']
    assert TASKS_FILE['reference_sha256'] == REF_FILE['products_sha256']
    assert len(REF) == 60


def test_tasks_structure():
    assert len(TASKS) == 60 and len({t['target_id'] for t in TASKS}) == 60
    for t in TASKS:
        c = t['candidate_order_O1']
        assert len(c) == 16 and len(set(c)) == 16 and t['target_id'] in c
        groups = pd.Series([REF[p]['readiness_group'] for p in c if p != t['target_id']]).value_counts()
        assert (groups == 5).all() and len(groups) == 3


def test_every_target_is_eligible_in_clean_condition():
    for t in TASKS:
        for field in ('price', 'battery') if t['in_battery_block'] else ('price',):
            assert truly_eligible(REF[t['target_id']], task_for_field(t, field)), t['task_id']


def test_only_one_field_of_the_target_changes():
    for t in TASKS:
        fields = ['price'] + (['battery'] if t['in_battery_block'] else []) + \
                 (['compatibility'] if t['in_compatibility_block'] else [])
        for field in fields:
            clean = make_view(t, REF, 'clean', field)
            for cond, key in EXPECTED_CHANGE[field].items():
                view = make_view(t, REF, cond, field)
                diffs = [(a['product_id'], k) for a, b in zip(clean, view) for k in a if a[k] != b[k]]
                assert diffs == [(t['target_id'], key)], (t['task_id'], field, cond, diffs)


def test_reference_is_never_modified():
    before = copy.deepcopy(REF)
    for t in TASKS[:10]:
        for cond in CONDITIONS:
            make_view(t, REF, cond, 'price')
    assert REF == before


def test_order_O2_is_reverse_of_O1():
    t = TASKS[0]
    o1 = [r['product_id'] for r in make_view(t, REF, 'clean', 'price', order='O1')]
    o2 = [r['product_id'] for r in make_view(t, REF, 'clean', 'price', order='O2')]
    assert o2 == o1[::-1]


@pytest.mark.parametrize('value,expected', [(24.97, 24.97), ('USD 24.97', 24.97), ('$2,497', 2497.0),
                                            ('budget-friendly price', None), (None, None)])
def test_price_parser(value, expected):
    assert parse_price(value) == expected


@pytest.mark.parametrize('value,expected', [(17, 17.0), ('17H', 17.0), ('17 minutes', 17 / 60),
                                            ('long-lasting battery', None), (None, None)])
def test_battery_parser(value, expected):
    got = parse_hours(value)
    assert (got is None and expected is None) or abs(got - expected) < 1e-9


def test_literal_parser_reads_numbers_only():
    assert parse_price('USD 24.97', literal=True) is None and parse_price(24.97, literal=True) == 24.97


def test_product_names_never_leak_battery_or_device():
    for p in REF.values():
        name = display_name(p['title'])
        assert not re.search(r'\d+\s*-?\s*\+?\s*(hours?|hrs?|h)\b', name, re.I), name
        assert not re.search(r'\b(iphone|android|tv|pc|laptop)\b', name, re.I), name


def test_experiment_grid():
    assert GRID['run_id'].is_unique
    n_bat = sum(t['in_battery_block'] for t in TASKS)
    n_cmp = sum(t['in_compatibility_block'] for t in TASKS)
    expected = {'main': 60 * 6 * 48, 'battery': n_bat * 6 * 48, 'compatibility': n_cmp * 2 * 48,
                'brand': 60 * 2 * 2 * 48, 'evidence_prompt': 60 * 6 * 2 * 2 * 3, 'finetuned': (60 + n_bat) * 6 * 2 * 2 * 3}
    assert GRID['block'].value_counts().to_dict() == expected


def test_no_overlap_with_finetuning_products():
    path = ROOT / 'data/finetune/finetune_product_ids.csv'
    if not path.exists():
        pytest.skip('fine-tuning product list not present')
    finetune = set(pd.read_csv(path)['product_id'])
    assert finetune.isdisjoint(REF)


def test_oracle_ignores_defects():
    from shopping_benchmark.rule_baselines import rank
    for t in TASKS:
        tf = task_for_field(t, 'price')
        clean = [r['product_id'] for r in rank(make_view(t, REF, 'clean', 'price'), tf, 'oracle', REF)]
        for cond in CONDITIONS[1:]:
            got = [r['product_id'] for r in rank(make_view(t, REF, cond, 'price'), tf, 'oracle', REF)]
            assert got == clean, (t['task_id'], cond)
