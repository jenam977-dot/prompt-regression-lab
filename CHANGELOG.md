# Changelog

## 0.2.0 - 2026-12-28
- GitHub Action: `uses: jenam977-dot/prompt-regression-lab@v0.2.0`
  (inputs: `suite`, `outputs`, `baseline`, `fail-under`,
  `fail-on-regression`, `format`, `version`; passed via environment
  variables, never interpolated into shell commands). Dogfooded in this
  repo's CI against the example suite (winner 99.3, drift STABLE).

## 0.1.0 - 2026-12-27
- First release on PyPI.
