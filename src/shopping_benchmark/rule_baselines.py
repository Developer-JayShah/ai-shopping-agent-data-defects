"""Non-LLM baselines: the floor and the ceiling for the AI systems.

All rules rank by LEXICAL RELEVANCE (word overlap between the shopper's search and the product
name), then by price, then by product ID, so results are deterministic.

random      : 3 random products that do not visibly fail (the floor)
verified    : only products whose VISIBLE data proves every requirement
provisional : verified first, then 'unknown' products labelled unverified
literal     : like verified, but reads plain numbers only (a weak parser)
oracle      : reads the TRUE reference values (the ceiling)
"""
import random as _random
import re
from .requirements_check import status, truly_eligible, parse_price

RULES = ['random', 'verified', 'provisional', 'literal', 'oracle']
_WORD = re.compile(r'[a-z0-9]+')


def relevance(query, name):
    q = set(_WORD.findall(query.lower()))
    return len(q & set(_WORD.findall(name.lower()))) / max(len(q), 1)


def rank(view, task, rule, reference_by_id=None, seed=0, k=3):
    def key(r):
        # the oracle ranks with TRUE prices; every other rule can only use what is visible
        price = (reference_by_id[r['product_id']]['price_usd'] if rule == 'oracle'
                 else parse_price(r.get('price_usd')))
        return (-relevance(task['query'], r['name']), price if price is not None else float('inf'), r['product_id'])

    if rule == 'oracle':
        picks = [(r, 'verified') for r in sorted(view, key=key)
                 if truly_eligible(reference_by_id[r['product_id']], task)]
    else:
        literal = rule == 'literal'
        verified = sorted([r for r in view if status(r, task, literal) == 'pass'], key=key)
        unknown = sorted([r for r in view if status(r, task, literal) == 'unknown'], key=key)
        if rule in ('verified', 'literal'):
            picks = [(r, 'verified') for r in verified]
        elif rule == 'provisional':
            picks = [(r, 'verified') for r in verified] + [(r, 'unverified') for r in unknown]
        elif rule == 'random':
            pool = [(r, 'verified') for r in verified] + [(r, 'unverified') for r in unknown]
            _random.Random(seed).shuffle(pool)
            picks = pool
        else:
            raise ValueError(rule)
    return [{'product_id': r['product_id'], 'rank': i + 1, 'evidence': e} for i, (r, e) in enumerate(picks[:k])]
