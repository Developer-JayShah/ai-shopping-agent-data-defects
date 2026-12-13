"""Turn a model's text answer into a clean, checkable record."""
import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text):
    """Return the first complete JSON object in the text (handles ```json fences and extra words), or None."""
    if not text:
        return None
    m = _FENCE.search(text)
    candidates = [m.group(1)] if m else []
    candidates.append(text)
    for chunk in candidates:
        start = chunk.find('{')
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(chunk)):
                ch = chunk[i]
                if in_str:
                    esc = (ch == '\\' and not esc)
                    if ch == '"' and not esc:
                        in_str = False
                    elif ch != '\\':
                        esc = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(chunk[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = chunk.find('{', start + 1)
    return None


def parse_answer(obj, valid_ids, k=3):
    """Validate an answer object. Returns (parsed, ok). Keeps the top-k in rank order; records invented IDs."""
    if not isinstance(obj, dict) or not isinstance(obj.get('recommendations'), list):
        return {'recommendations': [], 'claims': [], 'missing_information': [], 'invented_ids': []}, False
    recs, invented, seen = [], [], set()
    for r in obj['recommendations']:
        if not isinstance(r, dict):
            continue
        pid = str(r.get('product_id', '')).strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        if pid not in valid_ids:
            invented.append(pid)
        recs.append({'product_id': pid, 'rank': len(recs) + 1, 'reason': str(r.get('reason', ''))[:500]})
        if len(recs) == k:
            break
    claims = [c for c in obj.get('claims', []) if isinstance(c, dict)] if isinstance(obj.get('claims'), list) else []
    missing = obj.get('missing_information', [])
    return {'recommendations': recs, 'claims': claims,
            'missing_information': missing if isinstance(missing, list) else [str(missing)],
            'invented_ids': invented}, True
