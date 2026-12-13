"""The tool-using agent's environment: tools that read the VISIBLE (possibly defective) catalog view."""
import json
from .output_parser import extract_json
from .requirements_check import parse_price, parse_hours, device_ok

MAX_STEPS = 8


class ShoppingTools:
    def __init__(self, view, task):
        self.view = {r['product_id']: r for r in view}
        self.task = task
        self.calls = []

    def get_product(self, product_id):
        rec = self.view.get(product_id)
        return rec if rec is not None else {'error': f'unknown product_id {product_id}'}

    def check_constraint(self, product_id, field, value):
        rec = self.view.get(product_id)
        if rec is None:
            return {'error': f'unknown product_id {product_id}'}
        if field == 'price':
            price, limit = parse_price(rec.get('price_usd')), parse_price(value)
            if limit is None:
                return {'error': 'value must be a number, e.g. 100'}
            return {'result': 'unknown' if price is None else ('pass' if price <= limit else 'fail')}
        if field == 'connectivity':
            return {'result': 'pass' if rec.get('connectivity') == str(value).lower().strip() else 'fail'}
        if field == 'device':
            ok = device_ok(str(value).lower().strip(), rec.get('compatible_with'))
            return {'result': 'unknown' if ok is None else ('pass' if ok else 'fail')}
        if field == 'battery':
            h, need = parse_hours(rec.get('battery_hours')), parse_hours(value)
            if need is None:
                return {'error': 'value must be a number of hours'}
            return {'result': 'unknown' if h is None else ('pass' if h >= need else 'fail')}
        return {'error': 'field must be price, connectivity, device or battery'}

    def step(self, model_text):
        """Execute one model action. Returns (tool_result_text, finished_answer_or_None)."""
        action = extract_json(model_text)
        if not isinstance(action, dict) or 'tool' not in action:
            self.calls.append({'tool': 'invalid', 'raw': model_text[:300]})
            return 'Invalid action. Reply with exactly ONE JSON action.', None
        tool = action.get('tool')
        if tool == 'finish':
            self.calls.append({'tool': 'finish'})
            return None, action.get('answer', {})
        if tool == 'get_product':
            out = self.get_product(str(action.get('product_id', '')))
        elif tool == 'check_constraint':
            out = self.check_constraint(str(action.get('product_id', '')), action.get('field'), action.get('value'))
        else:
            out = {'error': f'unknown tool {tool}'}
        self.calls.append({'tool': tool, 'product_id': action.get('product_id'), 'field': action.get('field'),
                           'value': action.get('value'), 'result': out})
        return 'Tool result: ' + json.dumps(out, ensure_ascii=False), None
