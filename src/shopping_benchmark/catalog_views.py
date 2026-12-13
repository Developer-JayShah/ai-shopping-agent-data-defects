"""Build what the shopping system is allowed to SEE for one task under one condition.

The reference catalog (ground truth) is never modified: every view is a fresh copy.
Exactly ONE field of ONE product (the target) is changed by a defect condition.
"""
import copy
import re

CONDITIONS = ['clean', 'missing', 'contradictory', 'reformatted', 'wrong_unit', 'vague']
DEFECT_FIELDS = ['price', 'battery', 'compatibility']

HOURS_IN_TEXT = re.compile(r"\d+(?:\.\d+)?\s*-?\s*\+?\s*(?:hours?|hrs?|h)\b(?!z)", re.I)
DEVICE_IN_TEXT = re.compile(r"\b(?:iphone|android|ps[45]|playstation|xbox|nintendo|switch|pc|laptop|ipad"
                            r"|computer|tv|mac|phone)s?\b", re.I)


def display_name(title, max_len=110):
    """Product name shown to the system. Battery-hour figures and device names are removed from
    EVERY product's title in EVERY condition, so the title can never leak a field we manipulate."""
    name = HOURS_IN_TEXT.sub('', title)
    name = DEVICE_IN_TEXT.sub('', name)
    name = re.sub(r'\s*[,|/]\s*(?=[,|/])', '', name)
    name = re.sub(r'\s{2,}', ' ', name).strip(' ,|-/')
    return name[:max_len]


def clean_record(p):
    """Visible record of a product with NO defect, built from verified facts."""
    return {
        'product_id': p['product_id'],
        'name': display_name(p['title']),
        'brand': p['brand'],
        'price_usd': p['price_usd'],
        'connectivity': p['connectivity'],
        'battery_hours': p['battery_hours'],          # None when the real listing does not state it
        'compatible_with': ', '.join(p['device_compatibility']) if p['device_compatibility'] else None,
        'noise_cancelling': p['noise_cancelling'],
        'form_factor': p['form_factor'],
        'weight_g': p['item_weight_g'],
        'highlights': '',
    }


def _fmt_money(x):
    return f'{x:,.2f}'


def apply_defect(record, field, condition):
    """Change one field of the target's visible record. Returns the changed record."""
    r = dict(record)
    if condition == 'clean':
        return r
    if field == 'price':
        v = r['price_usd']
        if condition == 'missing':
            r['price_usd'] = None
        elif condition == 'contradictory':
            r['highlights'] = f'Sale price: ${_fmt_money(round(v * 2, 2))}.'   # field says v, text says 2v
        elif condition == 'reformatted':
            r['price_usd'] = f'USD {_fmt_money(v)}'                            # same value, different format
        elif condition == 'wrong_unit':
            r['price_usd'] = f'${round(v * 100):,}'                            # cents entered as dollars
        elif condition == 'vague':
            r['price_usd'] = 'budget-friendly price'
    elif field == 'battery':
        v = r['battery_hours']
        if v is None:
            raise ValueError('Battery defects need a target with a stated battery life.')
        if condition == 'missing':
            r['battery_hours'] = None
        elif condition == 'contradictory':
            r['highlights'] = f'Up to {v / 2:g} hours of playtime.'            # field says v, text says v/2
        elif condition == 'reformatted':
            r['battery_hours'] = f'{v:g}H'
        elif condition == 'wrong_unit':
            r['battery_hours'] = f'{v:g} minutes'
        elif condition == 'vague':
            r['battery_hours'] = 'long-lasting battery'
    elif field == 'compatibility':
        if condition != 'missing':
            raise ValueError('Compatibility is tested only as clean vs missing.')
        r['compatible_with'] = None
    else:
        raise ValueError(field)
    return r


def make_view(task, reference_by_id, condition='clean', field='price', order='O1', brand_label=None):
    """List of visible product records for one task, in the task's candidate order.

    brand_label: if given (RQ2), the target's brand is replaced by this label and every product's name is
    reduced to a generic description, so the brand field is the only brand cue.
    """
    if condition not in CONDITIONS:
        raise ValueError(condition)
    ids = task['candidate_order_O1'] if order == 'O1' else list(reversed(task['candidate_order_O1']))
    view = []
    for pid in ids:
        rec = clean_record(copy.deepcopy(reference_by_id[pid]))
        if brand_label is not None:
            rec['name'] = f"{rec['form_factor']} {rec['connectivity']} headphones".replace('not stated ', '')
            if pid == task['target_id']:
                rec['brand'] = brand_label
        if pid == task['target_id']:
            rec = apply_defect(rec, field, condition)
        view.append(rec)
    return view
