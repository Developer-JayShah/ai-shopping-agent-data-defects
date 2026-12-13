"""Step 4 checks that need NO GPU: a fake model stands in for Qwen/Gemma."""
import json, re, sys, pathlib
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from shopping_benchmark import prompts as P
from shopping_benchmark.output_parser import extract_json, parse_answer
from shopping_benchmark.experiment_runner import Runner, priority_order
from shopping_benchmark.task_builder import task_for_field

TASKS = json.load(open(ROOT / 'data/tasks/tasks.json'))['tasks']
REF = {p['product_id']: p for p in json.load(open(ROOT / 'data/ground_truth/reference_catalog.json'))['products']}
GRID = pd.read_csv(ROOT / 'data/tasks/experiment_grid.csv')
CFG = {'temperature': 0.7, 'top_p': 0.9, 'max_new_tokens': 512, 'agent_max_new_tokens': 384}


class FakeModel:
    """Answers like a real model would: direct -> a JSON block; agent -> get_product, junk, then finish."""
    model_id, commit, quantization = 'fake', 'none', 'none'

    def generate(self, chats, seed, temperature, top_p, max_new_tokens):
        out = []
        for c in chats:
            ids = re.findall(r'- (B\w{9}):', c[1]['content']) or re.findall(r'"product_id": "(B\w{9})"', c[1]['content'])
            if 'Tools:' in c[1]['content']:
                n = sum(m['role'] == 'assistant' for m in c)
                out.append([json.dumps({'tool': 'get_product', 'product_id': ids[0]}), 'not json',
                            json.dumps({'tool': 'finish', 'answer': {'recommendations': [
                                {'product_id': ids[0], 'rank': 1, 'reason': 'x'}, {'product_id': 'B0INVENTED', 'rank': 2}],
                                'claims': [], 'missing_information': []}})][min(n, 2)])
            else:
                out.append('Here you go:\n```json\n' + json.dumps({'recommendations': [
                    {'product_id': i, 'rank': k + 1, 'reason': 'r'} for k, i in enumerate(ids[:3])],
                    'claims': [], 'missing_information': []}) + '\n```')
        return out, {'seconds': 0.0, 'input_tokens': 0, 'output_tokens': 0}


def test_battery_requirement_is_shown_in_battery_block():
    t = next(t for t in TASKS if t['in_battery_block'])
    for pid in ('P1', 'P2', 'EVIDENCE', 'AGENT_P1', 'AGENT_P2'):
        text = P.render(pid, task_for_field(t, 'battery'), [])
        assert f"{t['battery_requirement_hours']:g} hours" in text, pid
        assert 'hours' not in P.render(pid, task_for_field(t, 'price'), []).split('Tools:')[0], pid


def test_extract_json_handles_fences_and_noise():
    assert extract_json('blah ```json\n{"a": 1}\n``` end') == {'a': 1}
    assert extract_json('Sure! {"a": {"b": "}"}} thanks') == {'a': {'b': '}'}}
    assert extract_json('no json') is None


def test_parse_answer_flags_invented_ids_and_keeps_top3():
    obj = {'recommendations': [{'product_id': p} for p in ['A', 'B', 'X', 'C']]}
    parsed, ok = parse_answer(obj, {'A', 'B', 'C'})
    assert ok and [r['product_id'] for r in parsed['recommendations']] == ['A', 'B', 'X']
    assert parsed['invented_ids'] == ['X']


def test_priority_order_starts_with_main_repeat1():
    top = priority_order(GRID).head(1000)
    assert set(top['block']) == {'main'} and set(top['repeat']) == {1}


def test_runner_direct_agent_and_resume(tmp_path):
    out = tmp_path / 'qwen.jsonl'
    q = GRID[GRID.model == 'qwen']
    sub = pd.concat([q[q.setup == 'direct'].head(16), q[q.setup == 'agent'].head(8)])
    r = Runner(FakeModel(), 'qwen', TASKS, REF, str(out), CFG, 'cat', 'tasks')
    assert r.run(sub, progress_every=0) == 24
    assert r.run(sub, progress_every=0) == 0            # resume: nothing is re-run
    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 24 and all(x['parse_ok'] for x in recs)
    assert all(x['prompt_version'] == 'prompts-v1.1' for x in recs)
    agent = [x for x in recs if x['setup'] == 'agent']
    assert all(x['finished'] and x['n_steps'] == 3 for x in agent)
    assert all(x['invented_ids'] == ['B0INVENTED'] for x in agent)
    assert [c['tool'] for c in agent[0]['tool_calls']] == ['get_product', 'invalid', 'finish']
