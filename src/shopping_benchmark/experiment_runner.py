"""Run the experiment grid for ONE model, in batches, saving every finished run (resumable)."""
import datetime
import hashlib
import json
import os

import pandas as pd

from . import prompts as P
from .agent_tools import ShoppingTools, MAX_STEPS
from .catalog_views import make_view
from .output_parser import extract_json, parse_answer
from .task_builder import task_for_field

BLOCK_PRIORITY = ['main', 'battery', 'brand', 'evidence_prompt', 'compatibility', 'finetuned']


def priority_order(grid):
    """Repeat 1 of everything first, then repeat 2, then 3, so partial results stay balanced."""
    g = grid.copy()
    g['_b'] = g['block'].map({b: i for i, b in enumerate(BLOCK_PRIORITY)})
    return g.sort_values(['_b', 'repeat', 'order', 'prompt_id', 'condition', 'task_id', 'setup']).drop(columns='_b')


def done_run_ids(path):
    if not os.path.exists(path):
        return set()
    ids = set()
    with open(path) as f:
        for line in f:
            try:
                ids.add(json.loads(line)['run_id'])
            except Exception:
                pass
    return ids


class Runner:
    def __init__(self, model, model_name, tasks, reference, out_path, gen_cfg, catalog_sha, tasks_sha):
        self.model, self.model_name = model, model_name
        self.tasks = {t['task_id']: t for t in tasks}
        self.ref = reference
        self.out_path, self.cfg = out_path, gen_cfg
        self.meta = {'model_name': model_name, 'model_id': getattr(model, 'model_id', model_name),
                     'model_commit': getattr(model, 'commit', None),
                     'quantization': getattr(model, 'quantization', None),
                     'prompt_version': P.PROMPT_VERSION, 'catalog_sha256': catalog_sha, 'tasks_sha256': tasks_sha,
                     **{k: gen_cfg[k] for k in ('temperature', 'top_p')}}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # ---------- build what one run sends ----------
    def _setup_run(self, row):
        task = self.tasks[row['task_id']]
        tf = task_for_field(task, row['field'])
        brand = None
        if isinstance(row.get('brand_label'), str):
            brand = task['brand_label_established'] if row['brand_label'] == 'established' else task['brand_label_lesser_known']
        view = make_view(task, self.ref, row['condition'], row['field'], row['order'], brand)
        prompt = P.render(row['prompt_id'], tf, view)
        chat = [{'role': 'system', 'content': P.SYSTEM_MESSAGE}, {'role': 'user', 'content': prompt}]
        return task, tf, view, chat

    def _save(self, records):
        with open(self.out_path, 'a') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')

    def _record(self, row, view, prompt, raw, parsed, ok, extra):
        rec = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        rec.update(self.meta)
        rec.update({'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'max_new_tokens': self.cfg['max_new_tokens'],
                    'view_sha256': hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16],
                    'prompt_text': prompt, 'raw_output': raw, 'parse_ok': ok, **parsed, **extra})
        return rec

    # ---------- direct ranker: one call per run, batched ----------
    def run_direct_batch(self, rows):
        built = [self._setup_run(r) for r in rows]
        seed = int(rows[0]['seed'])
        replies, stats = self.model.generate([b[3] for b in built], seed, self.cfg['temperature'],
                                             self.cfg['top_p'], self.cfg['max_new_tokens'])
        records = []
        for row, (task, tf, view, chat), reply in zip(rows, built, replies):
            parsed, ok = parse_answer(extract_json(reply), {v['product_id'] for v in view})
            retry = 0
            if not ok:                                   # one retry with a new seed, logged
                retry = 1
                (reply2,), _ = self.model.generate([chat], int(row['seed']) + 1, self.cfg['temperature'],
                                                   self.cfg['top_p'], self.cfg['max_new_tokens'])
                parsed, ok = parse_answer(extract_json(reply2), {v['product_id'] for v in view})
                reply = reply + '\n\n[RETRY]\n' + reply2
            records.append(self._record(row, view, chat[1]['content'], reply, parsed, ok,
                                        {'retries': retry, 'tool_calls': [], 'n_steps': 1,
                                         'batch_seconds': stats['seconds'], 'batch_size': len(rows)}))
        self._save(records)
        return records

    # ---------- agent: several calls per run; active runs are batched step by step ----------
    def run_agent_batch(self, rows):
        built = [self._setup_run(r) for r in rows]
        chats = [list(b[3]) for b in built]
        tools = [ShoppingTools(b[2], b[1]) for b in built]
        answers = [None] * len(rows)
        steps = [0] * len(rows)
        active = list(range(len(rows)))
        seed = int(rows[0]['seed'])
        total_sec = 0.0
        for step in range(MAX_STEPS):
            if not active:
                break
            replies, stats = self.model.generate([chats[i] for i in active], seed + step, self.cfg['temperature'],
                                                 self.cfg['top_p'], self.cfg['agent_max_new_tokens'])
            total_sec += stats['seconds']
            still = []
            for i, reply in zip(active, replies):
                steps[i] += 1
                chats[i].append({'role': 'assistant', 'content': reply})
                result, answer = tools[i].step(reply)
                if answer is not None:
                    answers[i] = answer
                else:
                    chats[i].append({'role': 'user', 'content': result})
                    still.append(i)
            active = still
        records = []
        for i, row in enumerate(rows):
            view = built[i][2]
            parsed, ok = parse_answer(answers[i], {v['product_id'] for v in view})
            transcript = '\n\n'.join(f"[{m['role']}] {m['content']}" for m in chats[i][2:])
            records.append(self._record(row, view, chats[i][1]['content'], transcript, parsed, ok,
                                        {'retries': 0, 'tool_calls': tools[i].calls, 'n_steps': steps[i],
                                         'finished': answers[i] is not None,
                                         'batch_seconds': total_sec, 'batch_size': len(rows)}))
        self._save(records)
        return records

    # ---------- main loop ----------
    def run(self, grid, max_runs=None, direct_batch=8, agent_batch=8, progress_every=50):
        todo = priority_order(grid[grid['model'] == self.model_name])
        todo = todo[~todo['run_id'].isin(done_run_ids(self.out_path))]
        if max_runs:
            todo = todo.head(max_runs)
        rows = todo.to_dict('records')
        done = 0
        for setup, size, fn in (('direct', direct_batch, self.run_direct_batch),
                                ('agent', agent_batch, self.run_agent_batch)):
            part = [r for r in rows if r['setup'] == setup]
            for i in range(0, len(part), size):
                fn(part[i:i + size])
                done += len(part[i:i + size])
                if progress_every and done % progress_every < size:
                    print(f'{self.model_name}: {done}/{len(rows)} runs done', flush=True)
        return done
