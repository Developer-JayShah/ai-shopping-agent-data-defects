# A Reproducible Framework for Measuring and Mitigating Product-Data Defects in AI Shopping Agent Recommendations

**Team 6 · CS668 Analytics Capstone · Seidenberg School of CSIS, Pace University (Fall 2026)**

Meetkumar Tanti · Jay Shah · Madhav Mashru · Faculty Advisor: Dr. Krishna Bathula

> **Status (December 2026):** the paper and poster are complete. The full code, notebooks, tests, and run logs are being cleaned up and will be published in this repository by **December 10, 2026**.

---

## The question

AI shopping assistants read product listings and decide which products a shopper sees. Real listings are often incomplete, vague, or wrong. In our analysis of 65,558 Amazon headphone listings, **76.7% had no price** and **53% had no battery life**.

**How does changing exactly one product field change what an AI shopper recommends, what it claims, and whether it abstains? And can we fix it?**

| | Research question |
|---|---|
| **RQ1** | Which defects (missing, contradictory, reformatted, wrong unit, vague) change selection and rank? Is a tool-using agent more robust than a direct LLM? |
| **RQ2** | Is a lesser-known brand hurt more by the same defect? |
| **RQ3** | Are the systems' claims supported, and do they disclose missing evidence? |
| **RQ4** | Can an evidence-focused prompt or evidence-aware fine-tuning reduce unverified recommendations? |

## How it works

1. **Data:** real shopper searches from Amazon ESCI and listing facts from Amazon Reviews 2023 → 194 eligible headphones → **60 tasks** (20 per readiness group), with a frozen, fingerprinted reference catalog.
2. **One-field defects:** exactly one field of the target product (price, battery life, or device compatibility) is changed; automated tests confirm nothing else differs.
3. **Systems:** five rule baselines (random to oracle), **Qwen3.8-27B** and **Gemma-4-12B** as a direct ranker and as a tool-using agent, an evidence prompt, and a **QLoRA fine-tuned Qwen** trained only on products never used in testing.
4. **Scale:** 46,656 planned runs (2 prompt wordings × 2 candidate orders × 3 repeats); **45,472 runs** and **213,720 claims** scored against the reference catalog.
5. **Statistics:** paired McNemar and Wilcoxon tests, Holm correction, task-level bootstrap 95% CIs, and GEE logistic regression clustered by task.

## Key results

- **Lost meaning, not formatting, drives visibility.** Wrong-unit, missing, and vague prices cut the target's top-3 inclusion by 68–80, 40–51, and 20–25 percentage points; battery defects by 51–84 points. Reformatting had no significant effect.
- **Tools did not help.** The agent was not more robust than the direct LLM (odds ratio 0.78, n.s.).
- **No brand penalty.** Lesser-known brands were not hurt more than established ones.
- **Invented facts were rare** (0.05% contradicted, 0.07% unsupported claims), but systems often recommended products they could not verify or gave up when a valid choice existed.
- **Fine-tuning worked.** Under a missing price, unverified recommendations fell from 36.6% to 2.6% and false abstention from 38.1% to 2.1%, with unchanged clean-data accuracy, at the cost of rarely recommending products with defective listings.

## Reproducibility

Fixed seeds, SHA-256 fingerprints for the reference catalog and tasks, a run grid fixed before any model ran, complete per-run records (prompt, model, raw output, tool calls, view fingerprint), and automated tests for every step. All 45,472 scored views matched their stored fingerprints.

## Repository contents (to be published by Dec 10, 2026)

| Folder | Contents |
|---|---|
| `notebooks/` | `01`–`07`: product pool from EDA → ground truth → tasks & defects → LLM/agent runs → fine-tuning → scoring → statistics & figures |
| `src/shopping_benchmark/` | Task builder, defect views, rule baselines, LLM/agent runners, fine-tuning data, scorer, statistics |
| `tests/` | Automated tests for each step |
| `config/`, `data/` | Settings, frozen tasks, reference catalog |
| `results/` | Scores, statistics tables, figures |
| `app/` | Streamlit demo that replays saved runs |

## Data sources

- C. K. Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search*, 2022.
- Y. Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (Amazon Reviews 2023), 2024.
