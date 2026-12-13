# Demo app: When AI shops with bad data

A Streamlit app (Python) that explains our benchmark to any audience. It has three views:

- **The story:** 10 steps that walk through one real search ("jlab earbuds") and show what six AI assistants
  recommended when the price was correct, reformatted, in the wrong unit or missing, followed by the overall
  results and the two fixes.
- **Try it yourself:** any of the 60 real searches, any broken detail (price, battery life, compatibility),
  and any of the 12 saved runs per setting (prompt wording, product order, repeat).
- **All results:** the key numbers, each assistant's results, the brand test and the fixes.

The app replays the saved, scored runs; it does not call any AI model. It reuses the project's own code
(`src/shopping_benchmark/catalog_views.py`) to rebuild exactly what each model saw, and reads its numbers
from `results/stats/` and `results/scores/`.

## Run it
From the repository folder:
```
python3 -m pip install -r app/requirements.txt
python3 -m streamlit run app/app.py --theme.base light
```
The app opens at http://localhost:8501. In the story, use the Next/Back buttons or the ← → arrow keys.

## Files
| File | What it is |
|---|---|
| `app.py` | the Streamlit app |
| `demo_runs.parquet` | one row per scored run used by the app (33,952 runs), built from `results/runs/*.jsonl` and `results/scores/run_scores.parquet`: top 3 with reasons, reported missing information, agent tool calls and scores |
| `requirements.txt` | Python packages |
