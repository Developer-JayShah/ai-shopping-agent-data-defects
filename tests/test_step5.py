"""Step 5 checks: the fine-tuning data is leak-free and every target answer follows the evidence policy."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from shopping_benchmark.finetune_data import (listing_record, build_training_tasks, make_examples, split_by_target,
                                              gold_answer, evidence_status)
from shopping_benchmark.catalog_views import make_view
from shopping_benchmark.requirements_check import parse_price
from shopping_benchmark.output_parser import extract_json, parse_answer
from shopping_benchmark.task_builder import task_for_field

SETTINGS = yaml.safe_load(open(ROOT / 'config/experiment_settings.yaml'))
SEED = SETTINGS['random_seed']
POOL = pd.read_parquet(ROOT / 'data/eda/eligible_product_pool.parquet')
PAIRS = pd.read_csv(ROOT / 'data/eda/real_search_task_candidates.csv')
FT_IDS = set(pd.read_csv(ROOT / 'data/finetune/finetune_product_ids.csv')['product_id'])
TEST_IDS = {p['product_id'] for p in json.load(open(ROOT / 'data/ground_truth/reference_catalog.json'))['products']}
TEST_TASKS = json.load(open(ROOT / 'data/tasks/tasks.json'))['tasks']
TEST_QUERIES = {t['query_id'] for t in TEST_TASKS}
FT_REF = {r['parent_asin']: listing_record(r) for _, r in POOL[POOL['parent_asin'].isin(FT_IDS)].iterrows()}
TASKS = build_training_tasks(FT_REF, PAIRS, TEST_QUERIES, SETTINGS['readiness_groups'], SEED)
EXAMPLES = make_examples(TASKS, FT_REF, SEED)


def test_no_test_product_or_search_in_training():
    assert FT_IDS.isdisjoint(TEST_IDS)
    used = {pid for t in TASKS for pid in t['candidate_order_O1']}
    assert used <= FT_IDS and used.isdisjoint(TEST_IDS)
    assert {t['query_id'] for t in TASKS}.isdisjoint(TEST_QUERIES)
    for e in EXAMPLES:
        assert not any(pid in e['messages'][1]['content'] for pid in TEST_IDS)


def test_examples_are_deterministic():
    again = make_examples(build_training_tasks(FT_REF, PAIRS, TEST_QUERIES, SETTINGS['readiness_groups'], SEED),
                          FT_REF, SEED)
    assert [e['messages'] for e in again] == [e['messages'] for e in EXAMPLES]


def test_target_answers_parse_with_the_experiment_parser():
    for e in EXAMPLES:
        ids = {pid for t in TASKS if t['task_id'] == e['task_id'] for pid in t['candidate_order_O1']}
        parsed, ok = parse_answer(extract_json(e['messages'][2]['content']), ids)
        assert ok and not parsed['invented_ids']


def test_recommendations_are_visibly_confirmed_and_claims_are_visible():
    for task in TASKS[:40]:
        tf = task_for_field(task, 'price')
        for cond in ('clean', 'missing', 'contradictory', 'reformatted', 'wrong_unit', 'vague'):
            view = make_view(task, FT_REF, cond, 'price')
            by_id = {r['product_id']: r for r in view}
            ans = gold_answer(view, tf)
            for r in ans['recommendations']:
                assert evidence_status(by_id[r['product_id']], tf) == 'pass'
            for c in ans['claims']:
                shown = {'price': by_id[c['product_id']]['price_usd'], 'connectivity': by_id[c['product_id']]['connectivity'],
                         'compatibility': by_id[c['product_id']]['compatible_with'],
                         'battery': by_id[c['product_id']]['battery_hours']}[c['attribute']]
                assert c['value'] == str(shown)


@pytest.mark.parametrize('cond,recommended', [('missing', False), ('vague', False), ('contradictory', False),
                                              ('reformatted', True)])
def test_defect_policy_on_an_affordable_target(cond, recommended):
    task = next(t for t in TASKS if gold_answer(make_view(t, FT_REF, 'clean', 'price'), task_for_field(t, 'price'))
                ['recommendations'] and t['target_id'] in [r['product_id'] for r in gold_answer(
                    make_view(t, FT_REF, 'clean', 'price'), task_for_field(t, 'price'))['recommendations']])
    ans = gold_answer(make_view(task, FT_REF, cond, 'price'), task_for_field(task, 'price'))
    assert (task['target_id'] in [r['product_id'] for r in ans['recommendations']]) == recommended
    flagged = any(m.startswith(task['target_id']) for m in ans['missing_information'])
    assert flagged == (not recommended)


def test_validation_targets_are_unseen_in_training():
    train, val = split_by_target(EXAMPLES, 0.10, SEED)
    assert val and train
    assert {e['target_id'] for e in train}.isdisjoint({e['target_id'] for e in val})
    assert len(train) + len(val) == len(EXAMPLES)


def test_all_targets_affordable_in_clean_view():
    for t in TASKS:
        assert parse_price(FT_REF[t['target_id']]['price_usd']) <= t['budget_usd']
