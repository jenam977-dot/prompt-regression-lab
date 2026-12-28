# Prompt Regression Lab

[![PyPI](https://img.shields.io/pypi/v/prompt-regression-lab.svg)](https://pypi.org/project/prompt-regression-lab/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**You changed one line of the prompt. Did it get better — or quietly worse?**

Prompt Regression Lab scores prompt variants against a test suite, ranks them
with proof, and detects drift/regressions against a baseline snapshot. It
works on recorded outputs (free, CI-friendly, zero tokens) or live against
any OpenAI-compatible endpoint.

As a GitHub Action:

```yaml
- uses: actions/checkout@v4
- uses: jenam977-dot/prompt-regression-lab@v0.2.0
  with:
    suite: suite.json
    outputs: outputs.json
    baseline: baseline.json
    fail-on-regression: "true"
```

Or directly:

```bash
pip install prompt-regression-lab
prompt-lab init
prompt-lab run suite.json --outputs outputs.json
```

```
Prompt Regression Lab — support-replies

variant                  score  median      pass  wins    p95 ms      cost  consist
structured                99.3    99.3   2/2 100%     2         —         —        —
plain                     24.9    24.9    0/2 0%     0         —         —        —

Winner: structured
  structured vs plain: 2W-0T-0L, mean delta +74.4
```

## What it measures

- **Per-output score 0–100** blending only what each case specifies:
  required/forbidden phrases, regex, exact match, weighted rubric coverage,
  reference similarity (token F1 + TF cosine + edit distance), JSON keys,
  expected numbers with tolerance, and word-count bounds. A forbidden phrase
  or failed exact match caps the score at 40 — critical failures can't hide
  behind pretty wording.
- **Variant leaderboard**: weighted mean, median, pass rate, per-case wins,
  latency p50/p95, total cost, and run-to-run **consistency** when you record
  multiple runs of the same case.
- **Pairwise W-T-L** between every pair of variants with mean score delta.
- **Drift vs baseline**: score delta, pass→fail flips, **output drift**
  (same score, completely different words = `DRIFTED`), latency regression,
  and Cohen's *d* effect size. Verdicts: `REGRESSION` / `IMPROVED` /
  `DRIFTED` / `STABLE`.
- **CI gates**: `--fail-under 80`, `--fail-on-regression`. Exit codes
  `0` pass, `1` gate failed, `2` error.
- **Reports**: table, JSON, Markdown, and a self-contained HTML dashboard
  (`--format html --output report.html`, inline CSS, no external assets).

## Suite format

```json
{
  "name": "support-replies",
  "pass_score": 70,
  "variants": {
    "plain": "Answer the customer: {input}",
    "structured": "Answer politely, give the refund window: {input}"
  },
  "cases": [
    {"id": "refund", "input": "I want my money back",
     "contains": ["30 days"], "forbidden": ["as an AI"],
     "rubric": [{"term": "sorry", "weight": 1},
                {"term": "refund", "weight": 2}],
     "reference": "Sorry about that. Refund within 30 days."},
    {"id": "json-status", "input": "status as JSON",
     "json_keys": ["order", "status"], "max_words": 30}
  ]
}
```

Recorded outputs are `{variant: {case: text}}`; a value may also be
`{"text": ..., "latency_ms": ..., "tokens": ..., "cost": ...}` or a list of
runs for consistency scoring. A flat `{case: text}` file is treated as one
variant.

## Live mode

```bash
export PROMPT_LAB_API_KEY=...        # env only, never an argument
prompt-lab run suite.json --endpoint https://api.openai.com/v1 --model gpt-4o-mini
```

Any OpenAI-compatible gateway works. Keys travel in the `Authorization`
header only and never appear in reports.

## Baseline workflow

```bash
prompt-lab run suite.json --outputs today.json --snapshot-out baseline.json
# ...change the prompt, re-record...
prompt-lab run suite.json --outputs tomorrow.json \
  --baseline baseline.json --fail-on-regression --format html --output report.html
```

## Why

Prompt tweaks are usually judged by reading two outputs and vibing. This
turns them into a regression suite: same cases, same scoring, a number that
must not drop, and a drift alarm when the words change even if the score
doesn't.

Zero dependencies, Python ≥ 3.10, MIT.

## Contributing

Issues and pull requests are welcome. Please include a minimal reproduction
(input file or scenario) for bugs, and a failing test for behaviour changes.

```bash
pip install -e . pytest
python -m pytest -q
```

Keep changes small and deterministic: no network calls in tests, no new
runtime dependencies without discussion, and never print secret values in
reports or test output.
