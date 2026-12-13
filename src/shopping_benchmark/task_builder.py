"""Turn each selected (real search, target product) pair into a frozen shopping task."""
import re
import numpy as np

BUDGET_TIERS = [50, 100, 250, 500]                 # EDA: 84.8% of priced headphones < $100, 95.3% < $250
BATTERY_TIERS = [3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40]
WIRELESS_WORDS = re.compile(r"wireless|bluetooth|cordless|\btws\b", re.I)       # same rule as EDA (B1)
WIRED_WORDS = re.compile(r"\bwired\b", re.I)
DEVICE_RULES = [  # (pattern in the shopper's search, normalised device name)
    (r"\biphone", 'iphone'), (r"\bipad", 'ipad'), (r"\bandroid", 'android'), (r"\bmac\b|macbook", 'mac'),
    (r"\bpc\b|computer|laptop", 'pc'), (r"\btv\b|television", 'tv'), (r"\bps[45]\b|playstation", 'ps4'),
    (r"\bxbox", 'xbox'), (r"\bphone", 'phone'),
]
ESTABLISHED_BRANDS = ['Sony', 'Bose', 'JBL', 'Samsung', 'Sennheiser', 'Beats', 'Skullcandy', 'Apple']
LESSER_KNOWN_BRAND = 'Auvexa'   # fictional brand name, does not exist


def budget_for(price):
    """Smallest EDA budget tier the target fits in, so the target is affordable in the clean condition."""
    return next(t for t in BUDGET_TIERS if price <= t)


def battery_requirement_for(hours):
    """Largest battery tier the target still meets (used only in the battery block)."""
    fitting = [t for t in BATTERY_TIERS if t <= hours]
    return fitting[-1] if fitting else None


def connectivity_from_query(query):
    if WIRED_WORDS.search(query):
        return 'wired'
    if WIRELESS_WORDS.search(query):
        return 'wireless'
    return None


def device_from_query(query):
    for pattern, name in DEVICE_RULES:
        if re.search(pattern, query, re.I):
            return name
    return None


def pick_candidates(target_id, target_group, products_by_group, rng, per_group=5):
    """Target + 5 competitors from EACH readiness group (target excluded) = 16 products, seeded."""
    picks = [target_id]
    for group, ids in products_by_group.items():
        pool = [p for p in ids if p != target_id]
        picks += list(rng.choice(sorted(pool), size=per_group, replace=False))
    return picks


def established_label(candidate_brands):
    """First well-known brand NOT already used by another product in this task's list."""
    used = {b.lower() for b in candidate_brands}
    return next((b for b in ESTABLISHED_BRANDS if b.lower() not in used), ESTABLISHED_BRANDS[0])


def task_for_field(task, field):
    """The task as shown for one defect field: the battery block adds a minimum-battery requirement."""
    t = dict(task)
    t['min_battery_hours'] = task['battery_requirement_hours'] if field == 'battery' else None
    return t
