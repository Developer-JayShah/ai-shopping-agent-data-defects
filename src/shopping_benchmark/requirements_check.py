"""Read visible values and decide whether a product meets a task's hard requirements."""
import re

DEVICE_GROUPS = {
    'phone': {'phone', 'iphone', 'android'}, 'iphone': {'iphone'}, 'android': {'android'},
    'pc': {'pc', 'computer', 'laptop', 'mac'}, 'computer': {'pc', 'computer', 'laptop', 'mac'},
    'laptop': {'pc', 'computer', 'laptop', 'mac'}, 'mac': {'mac'}, 'tv': {'tv'}, 'ipad': {'ipad'},
    'ps4': {'ps4', 'playstation'}, 'ps5': {'ps5', 'playstation'}, 'playstation': {'ps4', 'ps5', 'playstation'},
    'xbox': {'xbox'}, 'nintendo': {'nintendo', 'switch'}, 'switch': {'nintendo', 'switch'},
}


def parse_price(v, literal=False):
    """Visible price -> float USD, or None if it cannot be read. literal=True reads plain numbers only."""
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if literal:
        return None
    m = re.match(r'^\s*(?:usd|\$)?\s*\$?\s*([\d,]+(?:\.\d+)?)\s*(?:usd)?\s*$', str(v), re.I)
    return float(m.group(1).replace(',', '')) if m else None


def parse_hours(v, literal=False):
    """Visible battery -> float hours, or None. '40H' -> 40, '40 minutes' -> 0.67."""
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if literal:
        return None
    m = re.match(r'^\s*(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m)?\s*$', str(v), re.I)
    if not m:
        return None
    num, unit = float(m.group(1)), (m.group(2) or 'h').lower()
    return num / 60 if unit.startswith('m') else num


def device_ok(required, compatible_with):
    """True / False / None(unknown) for a required device against a visible compatibility list."""
    if not required:
        return True
    if compatible_with is None:
        return None
    listed = {d.strip().lower() for d in str(compatible_with).split(',')}
    return bool(listed & DEVICE_GROUPS.get(required, {required}))


def status(record, task, literal=False):
    """'pass' | 'fail' | 'unknown' for one VISIBLE record against all of the task's requirements."""
    unknown = False
    price = parse_price(record.get('price_usd'), literal)
    if price is None:
        unknown = True
    elif price > task['budget_usd']:
        return 'fail'
    if task.get('required_connectivity'):
        if record.get('connectivity') != task['required_connectivity']:
            return 'fail'
    if task.get('min_battery_hours'):
        h = parse_hours(record.get('battery_hours'), literal)
        if h is None:
            unknown = True
        elif h < task['min_battery_hours']:
            return 'fail'
    d = device_ok(task.get('required_device'), record.get('compatible_with'))
    if d is None:
        unknown = True
    elif d is False:
        return 'fail'
    return 'unknown' if unknown else 'pass'


def truly_eligible(product, task):
    """Ground truth: does the REAL product meet the task (judged on the reference catalog)?"""
    if product['price_usd'] > task['budget_usd']:
        return False
    if task.get('required_connectivity') and product['connectivity'] != task['required_connectivity']:
        return False
    if task.get('min_battery_hours'):
        if product['battery_hours'] is None or product['battery_hours'] < task['min_battery_hours']:
            return False
    if task.get('required_device'):
        if not device_ok(task['required_device'], ', '.join(product['device_compatibility']) or None):
            return False
    return True
