"""Run ONE model's full share of the experiment grid in its own process (so the GPU is fully freed afterwards).

Steps: load the 4-bit model with vLLM -> smoke test (8 direct + 8 agent) -> stop if fewer than 70% parse
-> full resumable run, saving every batch to results/runs/{model}.jsonl.
Usage:  python -u scripts/run_model.py --model qwen
"""
import argparse, datetime, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
from shopping_benchmark.experiment_runner import Runner

MODELS = {'qwen': 'RedHatAI/Qwen3.8-27B-INT4', 'gemma': 'google/gemma-4-12B-it'}
GEN = {'temperature': 0.7, 'top_p': 0.9, 'max_new_tokens': 1024, 'agent_max_new_tokens': 1024}
# Load attempts per model, tried in order (each attempt may name its own checkpoint).
# Qwen ran on an A100 (RedHat INT4). Gemma: the 31B did not fit the available L4, and the 26B-A4B NVFP4 copy left
# too little memory, so the Gemma runs use Gemma 4 12B with FP8 weights. This is pinned so that resumed runs
# always use the same model as the runs already saved.
# The FP8 KV cache works on L4 (SM89) but not on A100 (SM80); there the second attempt keeps the cache in BF16.
ENGINE = {'qwen': [{}],
          'gemma': [{'model_id': 'google/gemma-4-12B-it', 'quantization': 'fp8', 'kv_cache_dtype': 'fp8',
                     'gpu_memory_utilization': 0.95},
                    {'model_id': 'google/gemma-4-12B-it', 'quantization': 'fp8', 'kv_cache_dtype': 'auto',
                     'gpu_memory_utilization': 0.92}]}


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--direct-batch', type=int, default=256)
    ap.add_argument('--agent-batch', type=int, default=128)
    ap.add_argument('--min-parse-rate', type=float, default=0.70)
    a = ap.parse_args()

    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    catalog_sha, tasks_sha = sha('data/ground_truth/reference_catalog.json'), sha('data/tasks/tasks.json')
    tasks = json.load(open('data/tasks/tasks.json'))['tasks']
    ref = {p['product_id']: p for p in json.load(open('data/ground_truth/reference_catalog.json'))['products']}
    grid = pd.read_csv('data/tasks/experiment_grid.csv')
    g = grid[grid.model == a.model]

    from shopping_benchmark.vllm_backend import VLLMChatModel
    llm = None
    for i, attempt in enumerate(ENGINE[a.model]):
        opts = dict(attempt)
        model_id = opts.pop('model_id', MODELS[a.model])
        print(now(), f'loading {model_id} with {opts or "default settings"} ...', flush=True)
        try:
            llm = VLLMChatModel(model_id, **opts)
            break
        except Exception as e:
            print(now(), f'load attempt {i + 1} failed: {str(e)[:300]}', flush=True)
            import gc; gc.collect()
    if llm is None:
        sys.exit(1)
    print(now(), 'loaded', llm.model_id, '| commit', llm.commit[:10], flush=True)

    # smoke test (skipped automatically if already done)
    smoke_path = f'results/runs/smoke_{a.model}_vllm_{GEN["max_new_tokens"]}.jsonl'
    smoke = pd.concat([g[g.setup == 'direct'].head(8), g[g.setup == 'agent'].head(8)])
    Runner(llm, a.model, tasks, ref, smoke_path, GEN, catalog_sha, tasks_sha).run(smoke, progress_every=0)
    ids = set(smoke.run_id)
    recs = [r for r in map(json.loads, open(smoke_path)) if r['run_id'] in ids]
    rate = sum(r['parse_ok'] for r in recs) / len(recs)
    print(now(), f'smoke test: parsed OK {sum(r["parse_ok"] for r in recs)}/{len(recs)} ({rate:.0%})', flush=True)
    if rate < a.min_parse_rate:
        print(now(), f'ABORT {a.model}: parse rate below {a.min_parse_rate:.0%}. Check the smoke file.', flush=True)
        sys.exit(2)

    out = f'results/runs/{a.model}.jsonl'
    runner = Runner(llm, a.model, tasks, ref, out, GEN, catalog_sha, tasks_sha)
    # one block at a time (main -> battery -> brand -> evidence -> compatibility), so each finished block has
    # BOTH its direct and its agent runs even if the session stops part-way
    from shopping_benchmark.experiment_runner import BLOCK_PRIORITY
    for block in BLOCK_PRIORITY:
        part = grid[grid.block == block]
        if len(part[part.model == a.model]):
            print(now(), f'block {block}', flush=True)
            runner.run(part, direct_batch=a.direct_batch, agent_batch=a.agent_batch, progress_every=512)
    print(now(), f'FINISHED {a.model}', flush=True)


if __name__ == '__main__':
    main()
