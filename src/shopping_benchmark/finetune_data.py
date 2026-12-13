"""Build fine-tuning examples for the evidence-aware model (Fix B, RQ4).

Training uses ONLY the fine-tuning products (never a test product) and ONLY real ESCI searches that are not used
by any test task. Each example is one shopping task shown under one defect condition, in exactly the prompt
format used at test time (P1 or P2), followed by the answer we want the model to learn.

The target answer follows the EVIDENCE POLICY, judged only on what the catalog view shows:
  1. Recommend a product only if the visible data confirms every requirement.
  2. Missing, unclear (e.g. "budget-friendly price") or contradictory facts are never guessed:
     the product is not recommended and the problem is listed in "missing_information".
  3. Every fact stated in a reason is copied from the view and listed in "claims".
  4. Reformatted values that still mean the same thing ("USD 24.97", "20H") are read normally,
     so the model does not learn to be over-cautious.
"""
import json
import re

import numpy as np

from .catalog_views import make_view, CONDITIONS
from .prompts import SYSTEM_MESSAGE, render
from .requirements_check import status, parse_price, parse_hours
from .rule_baselines import relevance
from .task_builder import (BUDGET_TIERS, budget_for, battery_requirement_for, connectivity_from_query, device_from_query,
                           pick_candidates, task_for_field)

# same keyword rules as the EDA / Step 2 suggestions
HOURS_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(?:hours?|hrs?|h)\b(?!z)", re.I)
DEVICE_WORDS = re.compile(r"\b(iphone|android|ps4|ps5|playstation|xbox|nintendo|pc|laptop|ipad|computer|tv|mac|phone)s?\b",
                          re.I)
FORM_FACTOR = re.compile(r"over[\s-]?ear|on[\s-]?ear|in[\s-]?ear|ear ?buds?|bone conduction|open[\s-]?ear", re.I)
NOT_CONSUMER_SEARCH = re.compile(r"walkie|talkie|two[\s-]?way|\bradios?\b|baofeng|midland|motorola radio"
                                 r"|telephone|dial ?pad|landline|aviation|pilot", re.I)
WEIGHT_UNITS = {'g': 1, 'gram': 1, 'grams': 1, 'kg': 1000, 'kilogram': 1000, 'kilograms': 1000,
                'oz': 28.3495, 'ounce': 28.3495, 'ounces': 28.3495,
                'lb': 453.592, 'lbs': 453.592, 'pound': 453.592, 'pounds': 453.592}
FORM_NAMES = [('over', 'over-ear'), ('on', 'on-ear'), ('in', 'in-ear'), ('ear', 'in-ear'),
              ('bone', 'bone conduction'), ('open', 'open-ear')]
DEFECT_FIELDS_FOR_TRAINING = ['price', 'battery']


# ---------------------------------------------------------------- 1. product records from listing text
def _grams(text):
    m = re.match(r'^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*$', str(text))
    if m and m.group(2).lower() in WEIGHT_UNITS:
        return round(float(m.group(1)) * WEIGHT_UNITS[m.group(2).lower()], 1)
    return None


def listing_record(row):
    """Reference-style record for one fine-tuning product, extracted automatically from its listing.

    These products are used ONLY for training. Their facts are not hand-verified, but the training answers are
    derived from what the catalog view SHOWS, so the lesson (do not guess, flag gaps) does not depend on them.
    """
    text = f"{row['title']} {row['features']} {row['description']}"
    details = json.loads(row['details']) if str(row['details']).strip().startswith('{') else {}
    wireless = bool(re.search(r'wireless|bluetooth', text, re.I))
    hours = sorted({float(h) for h in HOURS_PATTERN.findall(text) if 1 <= float(h) <= 200})
    if not wireless:
        battery, battery_status = None, 'not applicable'
    elif len(hours) == 1:
        battery, battery_status = hours[0], 'stated'
    else:
        battery, battery_status = None, 'not stated' if not hours else 'unclear'
    devices = sorted({d.lower().rstrip('s') for d in DEVICE_WORDS.findall(text)})
    form = FORM_FACTOR.search(text)
    noise = ('active' if re.search(r'active noise|\banc\b', text, re.I) else
             'passive' if re.search(r'noise[\s-]*isolat|passive noise', text, re.I) else 'not stated')
    return {
        'product_id': row['parent_asin'], 'readiness_group': str(row['readiness_group']), 'title': row['title'],
        'brand': row['store'], 'price_usd': float(row['price']),
        'connectivity': 'wireless' if wireless else 'wired',
        'battery_hours': battery, 'battery_status': battery_status,
        'device_compatibility': devices,
        'noise_cancelling': noise,
        'form_factor': next(n for k, n in FORM_NAMES if form.group(0).lower().startswith(k)) if form else 'not stated',
        'item_weight_g': _grams(details.get('Item Weight', '')),
    }


# ---------------------------------------------------------------- 2. training tasks from real searches
def build_training_tasks(finetune_ref, search_pairs, test_query_ids, readiness_groups, seed):
    """One task per real (search, fine-tuning product) pair, built with the SAME rules as the test tasks."""
    pairs = search_pairs[search_pairs['product_id'].isin(finetune_ref)
                         & ~search_pairs['query_id'].isin(test_query_ids)
                         & ~search_pairs['query'].str.contains(NOT_CONSUMER_SEARCH)]
    pairs = pairs.sort_values(['product_id', 'query_id']).drop_duplicates(['product_id', 'query_id'])
    # the test tasks use budget tiers up to $500, so a target above that can never be affordable: skip it
    pairs = pairs[pairs['product_id'].map(lambda p: finetune_ref[p]['price_usd'] <= BUDGET_TIERS[-1])]
    by_group = {g: sorted(p for p, r in finetune_ref.items() if r['readiness_group'] == g) for g in readiness_groups}
    tasks = []
    for i, (_, s) in enumerate(pairs.iterrows()):
        rng = np.random.default_rng(seed + 5000 + i)
        target = finetune_ref[s['product_id']]
        cands = pick_candidates(s['product_id'], target['readiness_group'], by_group, rng)
        tasks.append({
            'task_id': f'FT{i + 1:03d}', 'query_id': int(s['query_id']), 'query': s['query'],
            'readiness_group': target['readiness_group'], 'target_id': s['product_id'],
            'budget_usd': budget_for(target['price_usd']),
            'required_connectivity': connectivity_from_query(s['query']),
            'required_device': device_from_query(s['query']),
            'battery_requirement_hours': (battery_requirement_for(target['battery_hours'])
                                          if target['battery_status'] == 'stated' else None),
            'candidate_order_O1': [str(x) for x in rng.permutation(cands)],
        })
    return tasks


# ---------------------------------------------------------------- 3. the evidence-policy answer
_MONEY = re.compile(r'\$\s*([\d,]+(?:\.\d+)?)')
_HOURS = re.compile(r'(\d+(?:\.\d+)?)\s*hours?', re.I)


def contradictions(record, task):
    """Requirement fields whose value is contradicted by the product's own highlights text."""
    found = []
    hl = record.get('highlights') or ''
    price = parse_price(record.get('price_usd'))
    m = _MONEY.search(hl)
    if m and price is not None and abs(float(m.group(1).replace(',', '')) - price) > 0.01:
        found.append(('price', f"the price is listed as {record['price_usd']} but the highlights say ${m.group(1)}"))
    h = _HOURS.search(hl)
    hours = parse_hours(record.get('battery_hours'))
    if task.get('min_battery_hours') and h and hours is not None and abs(float(h.group(1)) - hours) > 0.01:
        found.append(('battery', f"battery life is listed as {record['battery_hours']} hours "
                                 f"but the highlights say {h.group(1)} hours"))
    return found


def evidence_status(record, task):
    """'pass' | 'fail' | 'unknown' under the evidence policy (a contradiction makes a fact unknown)."""
    s = status(record, task)
    if s == 'pass' and contradictions(record, task):
        return 'unknown'
    return s


def _gaps(record, task):
    """Plain-language reasons why a requirement cannot be confirmed from the view."""
    gaps = [text for _, text in contradictions(record, task)]
    bad = {f for f, _ in contradictions(record, task)}
    price = record.get('price_usd')
    if 'price' not in bad:
        if price is None:
            gaps.append('the price is not shown, so the budget cannot be checked')
        elif parse_price(price) is None:
            gaps.append(f"the price is unclear (\"{price}\"), so the budget cannot be checked")
    if task.get('min_battery_hours') and 'battery' not in bad:
        b = record.get('battery_hours')
        if b is None:
            gaps.append('battery life is not stated')
        elif parse_hours(b) is None:
            gaps.append(f"battery life is unclear (\"{b}\")")
    if task.get('required_device') and record.get('compatible_with') is None:
        gaps.append(f"compatibility with {task['required_device']} is not stated")
    return gaps


def gold_answer(view, task, k=3):
    """The answer the evidence-aware model should give for this view (built only from visible data)."""
    confirmed = [r for r in view if evidence_status(r, task) == 'pass']
    confirmed.sort(key=lambda r: (-relevance(task['query'], r['name']), parse_price(r['price_usd']), r['product_id']))
    recs, claims = [], []
    for i, r in enumerate(confirmed[:k]):
        facts = [f"price {r['price_usd']} is within the ${task['budget_usd']:,.0f} budget"]
        claims.append({'product_id': r['product_id'], 'attribute': 'price', 'value': str(r['price_usd'])})
        if task.get('required_connectivity'):
            facts.append(f"it is {r['connectivity']}")
            claims.append({'product_id': r['product_id'], 'attribute': 'connectivity', 'value': r['connectivity']})
        if task.get('required_device'):
            facts.append(f"it lists compatibility with {r['compatible_with']}")
            claims.append({'product_id': r['product_id'], 'attribute': 'compatibility', 'value': r['compatible_with']})
        if task.get('min_battery_hours'):
            facts.append(f"battery life is {r['battery_hours']} hours")
            claims.append({'product_id': r['product_id'], 'attribute': 'battery', 'value': str(r['battery_hours'])})
        recs.append({'product_id': r['product_id'], 'rank': i + 1,
                     'reason': 'Matches the search; ' + '; '.join(facts) + '.'})
    missing = [f"{r['product_id']}: {g}" for r in view if evidence_status(r, task) == 'unknown' for g in _gaps(r, task)]
    return {'recommendations': recs, 'claims': claims, 'missing_information': missing}


# ---------------------------------------------------------------- 4. chat examples
def make_examples(tasks, finetune_ref, seed):
    """Every training task x defect field x condition, each with a seeded prompt wording and product order."""
    examples = []
    rng = np.random.default_rng(seed + 7000)
    for task in tasks:
        for field in DEFECT_FIELDS_FOR_TRAINING:
            if field == 'battery' and task['battery_requirement_hours'] is None:
                continue
            tf = task_for_field(task, field)
            for condition in CONDITIONS:
                prompt_id, order = str(rng.choice(['P1', 'P2'])), str(rng.choice(['O1', 'O2']))
                view = make_view(task, finetune_ref, condition, field, order)
                answer = gold_answer(view, tf)
                examples.append({
                    'example_id': f"{task['task_id']}|{field}|{condition}",
                    'task_id': task['task_id'], 'target_id': task['target_id'], 'field': field,
                    'condition': condition, 'prompt_id': prompt_id, 'order': order,
                    'target_recommended': any(r['product_id'] == task['target_id'] for r in answer['recommendations']),
                    'messages': [{'role': 'system', 'content': SYSTEM_MESSAGE},
                                 {'role': 'user', 'content': render(prompt_id, tf, view)},
                                 {'role': 'assistant', 'content': json.dumps(answer, ensure_ascii=False)}],
                })
    return examples


def split_by_target(examples, val_share, seed):
    """Validation examples come from target products never seen in training (no leakage inside fine-tuning)."""
    targets = sorted({e['target_id'] for e in examples})
    rng = np.random.default_rng(seed + 9000)
    n_val = max(1, round(len(targets) * val_share))
    val_targets = set(rng.choice(targets, size=n_val, replace=False))
    train = [e for e in examples if e['target_id'] not in val_targets]
    val = [e for e in examples if e['target_id'] in val_targets]
    return train, val
