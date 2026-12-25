# Guide

Replication of He and Rachev, "Which Covariance Errors Matter for Interest Rate Hedging? Evidence from Yield
Curve Reconstruction" (arXiv:2612.40368v1).

## Layout
`src/` library code, `exp/` experiments, `data/` data loading and synthetic data, `tests/` pytest,
`results/` aggregate tables, static figures and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` or `python -m pytest -m "not market_data"`
- Experiments (full paper configuration): `python -m exp.exp1` ... `python -m exp.exp7`, then
  `python -m exp.reference_check`; or `./reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; caches outside the repository (`/tmp`).
- Yield curves come from the authors' Zenodo archive, which needs no API key. `market_data` tests are
  nevertheless skipped unless `DATALOADER_API_KEY` is set.
- API keys only in an uncommitted `.env`.
- Reruns overwrite files in `results/`; check and update the numbers and verdicts in `results/RESULTS.md` by hand.
