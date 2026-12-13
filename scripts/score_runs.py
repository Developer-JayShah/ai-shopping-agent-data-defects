"""STEP 6: score every saved run (all models) against the reference catalog.

Inputs : results/runs/{qwen,gemma,finetuned}.jsonl  (whichever exist)
Outputs: results/scores/run_scores.parquet    one row per run (recommendation + claim metrics)
         results/scores/claim_scores.parquet  one row per claim (claim checker label)
         results/scores/claim_check_sample.csv  BLIND sample for the human check of the claim checker
         results/scores/claim_check_key.csv     the checker's labels for that sample (kept separate)
         results/scores/scoring_manifest.json
Usage  : python -u scripts/score_runs.py
"""
import datetime, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
from shopping_benchmark.scoring import score_run

MODELS = ['qwen', 'gemma', 'finetuned']
SAMPLE_PER_LABEL = 20
SEED = 20261203


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]


def main():
    tasks = {t['task_id']: t for t in json.load(open('data/tasks/tasks.json'))['tasks']}
    ref = {p['product_id']: p for p in json.load(open('data/ground_truth/reference_catalog.json'))['products']}
    grid = pd.read_csv('data/tasks/experiment_grid.csv')
    os.makedirs('results/scores', exist_ok=True)
    run_rows, claim_rows, files = [], [], {}
    for m in MODELS:
        path = f'results/runs/{m}.jsonl'
        if not os.path.exists(path):
            print(f'{m}: no run file, skipped', flush=True)
            continue
        latest = {}
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                latest[r['run_id']] = r                      # keep the last saved copy of each run
        planned = set(grid.loc[grid.model == m, 'run_id'])
        n_before = len(run_rows)
        for r in latest.values():
            if r['run_id'] not in planned:
                continue
            row, claims = score_run(r, tasks, ref)
            run_rows.append(row)
            claim_rows.extend(claims)
        files[m] = {'sha256': sha(path), 'runs_scored': len(run_rows) - n_before, 'planned': len(planned)}
        print(f"{m}: scored {files[m]['runs_scored']:,} of {len(planned):,} planned runs", flush=True)

    runs = pd.DataFrame(run_rows)
    claims = pd.DataFrame(claim_rows)
    runs.to_parquet('results/scores/run_scores.parquet', index=False)
    claims.to_parquet('results/scores/claim_scores.parquet', index=False)

    # stratified sample of claims for the human check (kappa between checker and people)
    checkable = claims[claims['label'].isin(['supported', 'contradicted', 'unsupported', 'disclosure', 'uncheckable'])]
    sample = pd.concat([g.sample(min(len(g), SAMPLE_PER_LABEL), random_state=SEED)
                        for _, g in checkable.groupby('label')])
    sample = sample.sample(frac=1, random_state=SEED)                       # shuffle so labels are not grouped
    sample = sample[['run_id', 'model_name', 'setup', 'condition', 'field', 'task_id', 'claim_product_id',
                     'claim_attribute', 'claim_value', 'shown_to_model', 'true_value', 'label']]
    sample = sample.rename(columns={'label': 'checker_label'})
    sample.insert(0, 'sample_id', range(1, len(sample) + 1))
    sample[['sample_id', 'run_id', 'checker_label']].to_csv('results/scores/claim_check_key.csv', index=False)
    blind = sample.drop(columns=['checker_label'])         # the person labels WITHOUT seeing the checker's answer
    blind['human_label'] = ''
    blind.to_csv('results/scores/claim_check_sample.csv', index=False)

    manifest = {'step': 'step6_scoring', 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'catalog_sha256': sha('data/ground_truth/reference_catalog.json'),
                'tasks_sha256': sha('data/tasks/tasks.json'), 'run_files': files,
                'runs_scored': len(runs), 'claims_scored': len(claims),
                'views_matching_saved_fingerprint': float(runs['view_matches_saved'].mean()),
                'claim_labels': claims['label'].value_counts().to_dict()}
    json.dump(manifest, open('results/scores/scoring_manifest.json', 'w'), indent=2, default=str)
    print(json.dumps(manifest, indent=1, default=str), flush=True)


if __name__ == '__main__':
    main()
