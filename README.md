# bluesky-ai-disinfo

This repository is a **clean-room re-implementation** of a Bluesky research pipeline.
It collects public posts, cleans and samples them, flags AI-generated text, labels
persuasion and disinformation, and reports monthly rates.

This page explains **what the pipeline does**, **how to run it**, and **what the
demo charts show**. The charts come from a small demo run. They are **not** the
paper's results.

## Paper this pipeline follows

> P. Hajumpee, J. Cheeranoravanich, and C. Pluempitiwiriyawej,
> "AI-Generated Content on Social Media: Correlations with Persuasion and Disinformation,"
> in *Proc. 2026 23rd International Joint Conference on Computer Science and Software Engineering (JCSSE)*.

The original project code is no longer available, so every module here was written again from
the published methodology. This is **not** the original code. Results from the small demo
sample should **not** be expected to match the paper's numbers, which used 120,000 sampled posts.

## What the pipeline does

```mermaid
flowchart LR
    A[Bluesky search API<br/>EZ-STANCE + candidate keywords] -->|collect.py| B[(data/raw/posts.jsonl)]
    B -->|preprocess.py<br/>dedupe, strip URLs,<br/>English >= 90%, length >= 150,<br/>monthly stratified sample| C[(sampled_posts.csv)]
    C -->|detect_ai.py<br/>OSM-Det, threshold 0.5| D[(detected_posts.csv<br/>ai_prob, is_ai)]
    D -->|pcot_labeler.py<br/>LLM + PCoT,<br/>structured output| E[(labeled_posts.csv<br/>6 strategies, disinformation)]
    E -->|analyze.py<br/>AR, HR, DR, PR, growth,<br/>Pearson r, Spearman rho| F[(outputs/<br/>monthly metrics, charts)]
```

In plain language:

1. **Collect** public Bluesky posts that match political keywords.
2. **Clean** the text: drop duplicates and URLs, keep English posts of at least 150 characters.
3. **Sample** a fixed number of posts from each month so later rates are comparable.
4. **Detect** AI-generated text locally with OSM-Det.
5. **Label** six persuasion strategies and a disinformation flag with an LLM using PCoT.
6. **Analyse** monthly AI rate (AR), human rate (HR), disinformation rate (DR), persuasion rate (PR), growth, and correlations.

| Step | Script | Paper setting | Code default | Published demo |
| --- | --- | --- | --- | --- |
| 1. Collect | `collect.py` | Bluesky API, Jan 2024 - Dec 2025, keywords such as government, republican, democracy, trump, biden, kamala harris | same keywords and window, `--limit 200` | source posts for the 72-post labelled demo |
| 2. Clean | `preprocess.py` | remove duplicates and URLs; drop < 90% English or < 150 characters | same | same |
| 3. Sample | `preprocess.py` | 5,000 posts per month, stratified by month (120,000 total) | `--sample-per-month 50`, seed 42 | 3 labelled posts per month |
| 4. Detect AI text | `detect_ai.py` | OSM-Det run locally, threshold 0.5 | same model, plus optional `--sweep` | `tarryzhang/OSM-Det`, threshold 0.5 |
| 5. Label persuasion / disinformation | `pcot_labeler.py` | GPT-4o-mini with Persuasion-Augmented Chain-of-Thought (6 strategies + disinformation) | GPT-4o-mini, `temperature=0`, Pydantic structured output, `--max-posts 100` | Groq `qwen/qwen3.8-27b` |
| 6. Analyse | `analyze.py` | monthly AR, HR = 1 - AR, DR, PR (>= 1 strategy), growth, Pearson r | same, plus Spearman rho | same, paper window 2024-01 to 2025-12 |

## Setup

```bash
cd bluesky-ai-disinfo
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # includes torch + transformers for OSM-Det
cp .env.example .env                     # then edit .env
```

Fill in `.env` before a real labelling run:

- `OPENAI_API_KEY` for the LLM.
- `OPENAI_MODEL` (code default `gpt-4o-mini`).
- Optional `OPENAI_BASE_URL` for another OpenAI-compatible provider.
- Optional `BSKY_HANDLE` and `BSKY_APP_PASSWORD` if public Bluesky search is refused.

For tests and CI only, the lightweight dependencies are enough:
`grep -v requirements-ml requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt`.

## How to run the pipeline

```bash
export PYTHONPATH=src

# 1. Collect public posts (spread across months and keywords)
python -m bluesky_disinfo.collect --limit 600

# 2. Clean and sample (50 per month is the code default for a laptop demo)
python -m bluesky_disinfo.preprocess --sample-per-month 50 --seed 42

# 3. Detect AI-generated posts with OSM-Det (downloads ~595 MB on first run)
python -m bluesky_disinfo.detect_ai --threshold 0.5 --sweep 0.3,0.5,0.7 --device auto

# 4. Estimate cost first, then label with the configured LLM + PCoT
python -m bluesky_disinfo.pcot_labeler --dry-run
python -m bluesky_disinfo.pcot_labeler --max-posts 100 --delay 3.0

# 5. Metrics, correlations and charts
python -m bluesky_disinfo.analyze
```

The published demo charts used a smaller labelled sample than these defaults
(72 posts, 3 per month). Running the commands above produces a new sample; it
does not recreate the paper's 120,000-post study.

Offline smoke test without model downloads or API calls:

```bash
python -m bluesky_disinfo.detect_ai --mock --sweep 0.3,0.5,0.7
python -m bluesky_disinfo.pcot_labeler --dry-run
python -m bluesky_disinfo.analyze
```

`--mock` and `--dry-run` write **fake, hash-based scores and labels**. They only prove that the
pipeline runs end to end; `analyze.py` prints a warning when its input contains mock data.

### Bluesky access

`collect.py` calls `app.bsky.feed.searchPosts`. On 2026-12-20, requests from the test machine to
`https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts` returned HTTP 403, while
`https://api.bsky.app/xrpc/app.bsky.feed.searchPosts` answered without authentication. The script
tries `api.bsky.app` first, then `public.api.bsky.app`, waits politely between requests and backs
off on 429 / 5xx / temporary 403 responses. If every public host refuses, it logs in with
`BSKY_HANDLE` + `BSKY_APP_PASSWORD` (a Bluesky **app password**, never the main password) and
retries through `bsky.social`.

### OSM-Det model

The detector used in the paper is published on Hugging Face as
[`tarryzhang/OSM-Det`](https://huggingface.co/tarryzhang/OSM-Det) (Longformer for sequence
classification; label 0 = human-written, 1 = AI-generated; Apache 2.0), from
Sun et al., "Are We in the AI-Generated Text World Already? Quantifying and Monitoring AIGT on
Social Media", ACL 2025, <https://arxiv.org/abs/2412.18148>. It is the default of `--model`.

### LLM configuration

`pcot_labeler.py` uses the OpenAI SDK with `OPENAI_API_KEY`, `OPENAI_MODEL` (default `gpt-4o-mini`)
and optional `OPENAI_BASE_URL` for other OpenAI-compatible providers (Gemini, Groq, Ollama).
The published demo labels were produced by Groq `qwen/qwen3.8-27b`, which is why the demo
section names that model instead of GPT-4o-mini.

Each run logs `prompt_tokens`, `completion_tokens`, `latency_s`, `estimated_cost_usd`, `model` and
`prompt_version` to `data/processed/pcot_run_log.json`. Cost estimates use the gpt-4o-mini list
price of $0.15 / 1M input tokens and $0.60 / 1M output tokens; override with
`PRICE_INPUT_PER_M` and `PRICE_OUTPUT_PER_M` for other models.

## Demo results

The charts below come from one small demo run of this pipeline: **72 labelled posts**,
**3 per month** from 2024-01 to 2025-12 (24 months). AI-generated posts were detected
with OSM-Det (`tarryzhang/OSM-Det`, threshold 0.5), and persuasion and
disinformation labels were produced by `qwen/qwen3.8-27b` on Groq.
`analyze.py` keeps only posts inside the paper window (2024-01 to 2025-12) by
default; one stray 2026-01 post was excluded.

These charts show that the pipeline runs end to end on a small sample. They are
**not** the paper's results.

![Monthly AI, disinformation and persuasion rates (demo sample)](docs/charts/monthly_rates.png)

![Pearson correlation of monthly rates (demo sample)](docs/charts/strategy_correlation_heatmap.png)

| Correlation with monthly AR (n = 24 months) | Pearson r | p-value | Spearman rho | p-value |
| --- | --- | --- | --- | --- |
| DR (disinformation rate) | -0.287 | 0.174 | -0.287 | 0.174 |
| PR (persuasion rate) | -0.298 | 0.158 | -0.215 | 0.312 |

OSM-Det flagged 4 of the 72 posts as AI-generated, so AR is 0 in most months.
Both correlations with AR are weak and negative, and none is statistically
significant (all p-values are above 0.05). `distraction_rate` is 0 in every month,
so its correlation is undefined (blank row and column in the heatmap).

With only 3 posts per month these charts are **not** evidence for or against the
paper's findings, which were based on 120,000 sampled posts.

To refresh the charts for the README after a new run:

```bash
python -m bluesky_disinfo.analyze
mkdir -p docs/charts && cp outputs/charts/*.png docs/charts/
```

## Outputs

- `outputs/monthly_metrics.csv` - monthly counts and AR, HR, DR, PR and strategy rates
- `outputs/summary.json` - correlations with monthly AR and growth rates
- `outputs/charts/monthly_rates.png` - monthly AR, DR and PR
- `outputs/charts/strategy_correlation_heatmap.png` - Pearson correlation between monthly rates
- `docs/charts/` - copies of the demo charts shown in this README (tracked by git, unlike `outputs/`)

## Tests and CI

```bash
ruff check src tests
pytest -q
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same checks on Python 3.11 without the heavy
ML dependencies. Tests never access the network, download models or call the LLM API.

## Privacy

- `data/` and `outputs/` are listed in `.gitignore`; raw posts are never committed.
- `.env` is ignored; only `.env.example` (empty values) is committed.
- Collected records keep only the post URI, timestamps, text, language tags and the search keyword.
  No author handles or profile data are stored.

## Known limitations

- **Clean-room re-implementation.** Details that the paper does not specify (exact language
  detection method, exact prompt wording) are implemented with transparent, documented choices.
- **Small demo sample.** The published charts use 72 labelled posts (3 per month). Monthly
  correlations from that sample are not comparable with the paper's 120,000-post results.
- **No human-labeled golden set yet**, so precision, recall and F1 of OSM-Det and of the PCoT
  labels on these posts are unknown.
- **Correlation is not causation.** Monthly series that share a trend can appear correlated
  (spurious correlation); detrending or first differences would be a natural next step.
- LLM labels can vary with prompt wording and model versions, even at `temperature=0`.

## Authors of the original study

Peteingthanin Hajumpee, Jesadakom Cheeranoravanich, and Charnyote Pluempitiwiriyawej,
Mahidol University.
