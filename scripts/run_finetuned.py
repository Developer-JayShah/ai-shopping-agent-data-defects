"""STEP 5: run the fine-tuned Qwen on its share of the experiment grid (block 'finetuned', 6,048 direct runs).

Same 4-bit base checkpoint as the 'qwen' runs + the trained LoRA adapter, same prompts, settings and seeds.
Smoke test first (16 runs, must parse >= 70%), then the full resumable run -> results/runs/finetuned.jsonl
Usage: python -u scripts/run_finetuned.py
"""
import argparse, datetime, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
from shopping_benchmark.experiment_runner import Runner

BASE_MODEL = 'RedHatAI/Qwen3.8-27B-INT4'        # the exact checkpoint used for every 'qwen' run
GEN = {'temperature': 0.7, 'top_p': 0.9, 'max_new_tokens': 1024, 'agent_max_new_tokens': 1024}


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default='models/qwen_evidence_lora')
    ap.add_argument('--direct-batch', type=int, default=256)
    ap.add_argument('--min-parse-rate', type=float, default=0.70)
    a = ap.parse_args()

    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    catalog_sha, tasks_sha = sha('data/ground_truth/reference_catalog.json'), sha('data/tasks/tasks.json')
    tasks = json.load(open('data/tasks/tasks.json'))['tasks']
    ref = {p['product_id']: p for p in json.load(open('data/ground_truth/reference_catalog.json'))['products']}
    grid = pd.read_csv('data/tasks/experiment_grid.csv')
    g = grid[grid.model == 'finetuned']
    rank = json.load(open(os.path.join(a.adapter, 'adapter_config.json')))['r']

    from shopping_benchmark.vllm_lora_backend import VLLMLoRAChatModel
    print(now(), f'loading {BASE_MODEL} + LoRA adapter {a.adapter} (rank {rank}) ...', flush=True)
    try:
        llm = VLLMLoRAChatModel(BASE_MODEL, a.adapter, max_lora_rank=max(16, rank), max_model_len=6144, gpu_memory_utilization=0.97)
    except Exception as e:
        print(now(), f'load failed: {str(e)[:800]}', flush=True)
        sys.exit(1)
    print(now(), 'loaded', llm.model_id, '| commit', llm.commit, flush=True)

    smoke_path = f'results/runs/smoke_finetuned_vllm_{GEN["max_new_tokens"]}.jsonl'
    smoke = g.head(16)
    Runner(llm, 'finetuned', tasks, ref, smoke_path, GEN, catalog_sha, tasks_sha).run(smoke, progress_every=0)
    recs = [r for r in map(json.loads, open(smoke_path)) if r['run_id'] in set(smoke.run_id)]
    rate = sum(r['parse_ok'] for r in recs) / len(recs)
    print(now(), f'smoke test: parsed OK {sum(r["parse_ok"] for r in recs)}/{len(recs)} ({rate:.0%})', flush=True)
    if rate < a.min_parse_rate:
        print(now(), f'ABORT finetuned: parse rate below {a.min_parse_rate:.0%}. Check the smoke file.', flush=True)
        sys.exit(2)

    runner = Runner(llm, 'finetuned', tasks, ref, 'results/runs/finetuned.jsonl', GEN, catalog_sha, tasks_sha)
    print(now(), 'block finetuned', flush=True)
    runner.run(g, direct_batch=a.direct_batch, progress_every=512)
    print(now(), 'FINISHED finetuned', flush=True)


if __name__ == '__main__':
    main()
