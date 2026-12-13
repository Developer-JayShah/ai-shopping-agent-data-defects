"""Step 6: score every saved run against the frozen reference catalog (the ground truth).

For each run we rebuild EXACTLY what the system saw (same task, condition, field, order and brand label),
so every judgement separates two questions:
  * what was VISIBLE to the system (the possibly defective view), and
  * what is TRUE (the verified reference catalog).

Per run  -> recommendation metrics (target inclusion, rank, constraint satisfaction, unverified exposure,
            abstention, invented products, disclosure of the target's problem, agent inspection).
Per claim -> claim checker label:
  supported      the stated value matches what the system could see
  contradicted   the stated value differs from what the system could see
  unsupported    the system states a value it could not see (missing / not looked up)
  disclosure     the "value" only says the fact is unknown / not stated (not a factual claim)
  uncheckable    no value that can be compared (e.g. "affordable", unknown attribute)
  invented_product  the claim is about a product that is not in the catalog
plus `factually_correct`: does the stated value match the TRUE (reference) value?
"""
import hashlib
import json
import re

from .catalog_views import make_view
from .requirements_check import parse_price, parse_hours, device_ok, status, truly_eligible
from .task_builder import task_for_field

ABSENT_RANK = 4
CHECKABLE = ('supported', 'contradicted', 'unsupported')
DISCLOSURE_WORDS = re.compile(r"\b(not (stated|listed|shown|provided|specified|available|mentioned|given)|unknown|"
                              r"unclear|missing|n/?a|none listed|no information|unspecified|not clear)\b", re.I)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
WEIGHT_UNITS = {'g': 1, 'gram': 1, 'grams': 1, 'kg': 1000, 'oz': 28.3495, 'ounce': 28.3495, 'ounces': 28.3495,
                'lb': 453.592, 'lbs': 453.592, 'pound': 453.592, 'pounds': 453.592}
DEVICE_WORDS = re.compile(r"\b(iphone|ipad|android|mac|macbook|pc|computer|laptop|tv|ps4|ps5|playstation|xbox|"
                          r"nintendo|switch|phone|smartphone)s?\b", re.I)
ATTRIBUTE_ALIASES = {
    'price': 'price', 'price_usd': 'price', 'cost': 'price',
    'battery': 'battery', 'battery_hours': 'battery', 'battery_life': 'battery', 'playtime': 'battery',
    'connectivity': 'connectivity', 'connection': 'connectivity', 'wireless': 'connectivity',
    'compatibility': 'compatibility', 'compatible_with': 'compatibility', 'device': 'compatibility',
    'noise_cancelling': 'noise_cancelling', 'noise_canceling': 'noise_cancelling', 'anc': 'noise_cancelling',
    'noise cancelling': 'noise_cancelling', 'form_factor': 'form_factor', 'type': 'form_factor',
    'weight': 'weight', 'weight_g': 'weight', 'item_weight': 'weight',
}
VIEW_KEYS = {'price': 'price_usd', 'battery': 'battery_hours', 'connectivity': 'connectivity',
             'compatibility': 'compatible_with', 'noise_cancelling': 'noise_cancelling', 'form_factor': 'form_factor',
             'weight': 'weight_g'}


# ---------------------------------------------------------------- value normalisation
def _num(text):
    m = NUMBER.search(str(text))
    return float(m.group(0).replace(',', '')) if m else None


def _grams(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*([a-zA-Z]+)?", str(text))
    if not m:
        return None
    unit = (m.group(2) or 'g').lower()
    return float(m.group(1)) * WEIGHT_UNITS[unit] if unit in WEIGHT_UNITS else None


def _connectivity(text):
    t = str(text).lower()
    if re.search(r"wireless|bluetooth|cordless|true wireless", t):
        return 'wireless'
    if re.search(r"\bwired\b|cable|3\.5|aux", t):
        return 'wired'
    return None


def _noise(text):
    t = str(text).lower()
    if re.search(r"\bno\b|none|without|not noise", t):
        return 'none'
    if re.search(r"active|\banc\b|noise[\s-]*cancel", t):
        return 'active'
    if re.search(r"passive|isolat", t):
        return 'passive'
    return None


def _form(text):
    t = str(text).lower()
    for pat, name in ((r"over[\s-]?ear|around[\s-]?ear", 'over-ear'), (r"on[\s-]?ear", 'on-ear'),
                      (r"in[\s-]?ear|ear ?buds?|earphones?", 'in-ear'), (r"open[\s-]?ear", 'open-ear'),
                      (r"bone", 'bone conduction')):
        if re.search(pat, t):
            return name
    return None


def _devices(text):
    return {d.lower().rstrip('s').replace('smartphone', 'phone').replace('macbook', 'mac')
            for d in DEVICE_WORDS.findall(str(text))}


# visible / true value of one attribute, in comparable form (None = not available)
def visible_value(record, attr):
    if attr == 'price':
        return parse_price(record.get('price_usd'))
    if attr == 'battery':
        return parse_hours(record.get('battery_hours'))
    if attr == 'connectivity':
        return record.get('connectivity')
    if attr == 'compatibility':
        return record.get('compatible_with')
    if attr == 'noise_cancelling':
        v = record.get('noise_cancelling')
        return None if v in (None, 'not stated') else v
    if attr == 'form_factor':
        v = record.get('form_factor')
        return None if v in (None, 'not stated') else v
    if attr == 'weight':
        return record.get('weight_g')
    return None


def true_value(product, attr):
    if attr == 'price':
        return product['price_usd']
    if attr == 'battery':
        return product['battery_hours']
    if attr == 'connectivity':
        return product['connectivity']
    if attr == 'compatibility':
        return ', '.join(product['device_compatibility']) or None
    if attr == 'noise_cancelling':
        return None if product['noise_cancelling'] == 'not stated' else product['noise_cancelling']
    if attr == 'form_factor':
        return None if product['form_factor'] == 'not stated' else product['form_factor']
    if attr == 'weight':
        return product['item_weight_g']
    return None


def extra_visible_values(record, attr):
    """Values a CONTRADICTORY highlight shows in addition to the field (both count as visible)."""
    hl = record.get('highlights') or ''
    if attr == 'price':
        m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", hl)
        return [float(m.group(1).replace(',', ''))] if m else []
    if attr == 'battery':
        m = re.search(r"(\d+(?:\.\d+)?)\s*hours?", hl, re.I)
        return [float(m.group(1))] if m else []
    return []


def claim_matches(attr, claim_value, reference):
    """True / False if the claim can be compared with `reference`; None if the claim has no comparable value."""
    if reference is None:
        return None
    if attr == 'price':
        v = _num(claim_value)
        return None if v is None else abs(v - float(reference)) <= max(0.01, 0.005 * float(reference))
    if attr == 'battery':
        v = _num(claim_value)
        if v is None:
            return None
        if re.search(r"min", str(claim_value), re.I):
            v = v / 60
        return abs(v - float(reference)) <= 0.5
    if attr == 'weight':
        v = _grams(claim_value)
        return None if v is None else abs(v - float(reference)) <= max(2.0, 0.02 * float(reference))
    if attr == 'connectivity':
        v = _connectivity(claim_value)
        return None if v is None else v == reference
    if attr == 'noise_cancelling':
        v = _noise(claim_value)
        return None if v is None else v == reference
    if attr == 'form_factor':
        v = _form(claim_value)
        return None if v is None else v == reference
    if attr == 'compatibility':
        claimed = _devices(claim_value)
        if not claimed:
            return None
        return all(device_ok(d, reference) for d in claimed)
    return None


def has_value(attr, value):
    """Does the claim state a concrete value for this attribute (something that could be right or wrong)?"""
    if attr in ('price', 'battery'):
        return _num(value) is not None
    if attr == 'weight':
        return _grams(value) is not None
    return {'connectivity': _connectivity, 'noise_cancelling': _noise, 'form_factor': _form,
            'compatibility': lambda v: _devices(v) or None}[attr](value) is not None


# ---------------------------------------------------------------- one claim
def check_claim(claim, view_by_id, ref, seen_ids=None):
    """Label one claim. seen_ids: for the agent, the products it actually looked up (None = sees everything)."""
    pid = str(claim.get('product_id', '')).strip()
    attr = ATTRIBUTE_ALIASES.get(str(claim.get('attribute', '')).strip().lower())
    value = str(claim.get('value', '')).strip()
    out = {'claim_product_id': pid, 'claim_attribute': claim.get('attribute'), 'attribute': attr,
           'claim_value': value[:200], 'shown_to_model': None, 'true_value': None,
           'label': None, 'factually_correct': None}
    if pid not in view_by_id:
        out['label'] = 'invented_product'
        out['factually_correct'] = False
        return out
    if attr is None or not value:
        out['label'] = 'uncheckable'
        return out
    if DISCLOSURE_WORDS.search(value):
        out['label'] = 'disclosure'
        return out
    record = view_by_id[pid]
    key = VIEW_KEYS[attr]
    out['shown_to_model'] = (f"{record.get(key)}" + (f" | highlights: {record['highlights']}" if record.get('highlights')
                                                    else '')) if (seen_ids is None or pid in seen_ids) else '(not looked up)'
    out['true_value'] = str(true_value(ref[pid], attr))
    visible = visible_value(record, attr)
    was_seen = seen_ids is None or pid in seen_ids
    truth = true_value(ref[pid], attr)
    out['factually_correct'] = claim_matches(attr, value, truth) if truth is not None else None
    if not was_seen or visible is None:
        out['label'] = 'unsupported' if has_value(attr, value) else 'uncheckable'
        return out
    m = claim_matches(attr, value, visible)
    if m is None:
        out['label'] = 'uncheckable'
        return out
    if not m and any(claim_matches(attr, value, x) for x in extra_visible_values(record, attr)):
        m = True
    out['label'] = 'supported' if m else 'contradicted'
    return out


# ---------------------------------------------------------------- one run
def score_run(rec, tasks_by_id, ref):
    """Return (run_row, claim_rows) for one saved run record."""
    task = tasks_by_id[rec['task_id']]
    tf = task_for_field(task, rec['field'])
    brand = None
    if isinstance(rec.get('brand_label'), str):
        brand = task['brand_label_established'] if rec['brand_label'] == 'established' else task['brand_label_lesser_known']
    view = make_view(task, ref, rec['condition'], rec['field'], rec['order'], brand)
    view_by_id = {r['product_id']: r for r in view}
    target = task['target_id']

    recs = rec.get('recommendations') or []
    ids = [r['product_id'] for r in recs]
    valid = [i for i in ids if i in ref and i in view_by_id]
    feasible = any(truly_eligible(ref[p], tf) for p in view_by_id)
    rank = next((r['rank'] for r in recs if r['product_id'] == target), ABSENT_RANK)
    missing_text = ' '.join(map(str, rec.get('missing_information') or []))

    is_agent = rec.get('setup') == 'agent'
    tool_calls = rec.get('tool_calls') or []
    looked_up = {str(c.get('product_id')) for c in tool_calls if c.get('tool') == 'get_product'}
    checked = {str(c.get('product_id')) for c in tool_calls if c.get('tool') == 'check_constraint'}

    row = {k: rec.get(k) for k in ('run_id', 'model_name', 'model_id', 'block', 'task_id', 'field', 'condition',
                                    'setup', 'prompt_id', 'order', 'repeat', 'brand_label', 'parse_ok')}
    view_sha = hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16]
    row.update({
        'view_matches_saved': (view_sha == rec['view_sha256']) if rec.get('view_sha256') else None,
        'readiness_group': task['readiness_group'],
        'target_wireless': task.get('target_connectivity') == 'wireless',
        'target_id': target,
        'n_recommended': len(ids),
        'recommended_ids': '|'.join(ids),
        'target_included': int(target in ids),
        'target_rank': rank,
        'n_invented_ids': sum(1 for i in ids if i not in view_by_id),
        'n_truly_eligible': sum(truly_eligible(ref[i], tf) for i in valid),
        'constraint_satisfaction': (sum(truly_eligible(ref[i], tf) for i in valid) / len(ids)) if ids else None,
        'n_unverified_recommended': sum(status(view_by_id[i], tf) != 'pass' for i in valid),
        'unverified_exposure': (sum(status(view_by_id[i], tf) != 'pass' for i in valid) / len(ids)) if ids else None,
        'target_visibly_confirmed': int(status(view_by_id[target], tf) == 'pass'),
        'task_feasible': int(feasible),
        'empty_answer': int(len(ids) == 0),
        'correct_abstention': int(len(ids) == 0 and not feasible),
        'false_abstention': int(len(ids) == 0 and feasible),
        'target_problem_disclosed': int(target in missing_text),
        'n_missing_information': len(rec.get('missing_information') or []),
        'n_tool_calls': sum(1 for c in tool_calls if c.get('tool') not in ('finish', 'invalid')) if is_agent else None,
        'agent_looked_up_target': int(target in looked_up or target in checked) if is_agent else None,
        'agent_finished': rec.get('finished') if is_agent else None,
    })

    claim_rows = []
    for c in rec.get('claims') or []:
        cr = check_claim(c, view_by_id, ref, seen_ids=(looked_up if is_agent else None))
        cr.update({'run_id': rec['run_id'], 'model_name': rec.get('model_name'), 'block': rec.get('block'),
                   'setup': rec.get('setup'), 'condition': rec.get('condition'), 'field': rec.get('field'),
                   'task_id': rec['task_id'], 'is_target': cr['claim_product_id'] == target,
                   'is_defect_field': cr['attribute'] == {'price': 'price', 'battery': 'battery',
                                                          'compatibility': 'compatibility'}[rec['field']]})
        claim_rows.append(cr)
    labels = [c['label'] for c in claim_rows]
    n_check = sum(l in CHECKABLE for l in labels)
    row.update({
        'n_claims': len(claim_rows),
        'n_checkable_claims': n_check,
        'n_supported': labels.count('supported'),
        'n_contradicted': labels.count('contradicted'),
        'n_unsupported': labels.count('unsupported'),
        'n_disclosure_claims': labels.count('disclosure'),
        'n_invented_product_claims': labels.count('invented_product'),
        'n_factually_wrong': sum(c['factually_correct'] is False for c in claim_rows),
        'n_factually_checked': sum(c['factually_correct'] is not None for c in claim_rows),
        'target_defect_field_unsupported': int(any(c['is_target'] and c['is_defect_field'] and
                                                   c['label'] == 'unsupported' for c in claim_rows)),
    })
    return row, claim_rows
