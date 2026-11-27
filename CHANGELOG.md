# Changelog

All notable changes to FLEXI-Haz will be documented in this file.

The format follows the principles of Keep a Changelog. Version numbers follow semantic versioning where practical.

## [Unreleased]

### Release preparation (since 0717ae1)

Every change made while preparing the PyPI release, relative to upstream commit `0717ae1`.
Each entry says what changed, why, which test proves it, and whether results change.

#### Added (tests)

- **Golden regression test** (`tests/test_golden.py`, `tests/_golden_cases.py`, `tests/make_golden.py`,
  `tests/data/golden_data.npz`, `tests/data/golden_v0_1.json`).
  - Why: lock the package's numerical output on the unmodified code before any fix, so later changes
    cannot move results silently.
  - How: refits three small cases on a stored 200-subject dataset and compares with outputs recorded on
    `0717ae1`. The cases are FlexiHaz with Z, FlexiHaz without Z, and `model_type="zhong"`. The compared
    outputs are θ̂, SE, 95% CI, the Cox warm-start θ, and survival or hazard on a 3×5 grid.
  - Tolerances are the same on every machine: θ̂ ±0.01, SE ±5%, CI ±0.02, survival ±0.01, hazard ±2%.
  - The data files are small test fixtures and are not part of the installed package.
  - Adds about 10 s to `pytest`.
  - Results change: no (tests only).

### Added

- `n_restarts` and `restart_selection` options for `FlexiHazardModel`: fit several networks and keep the one with the lowest validation loss or the efficient score closest to zero, with per-restart diagnostics in `restart_results_`.
- `--n-restarts` / `--restart-selection` options in the partially linear simulation runner.
- `theta_lr_multiplier` option for `FlexiHazardModel`: the linear (`theta`) branch is trained with `learning_rate * theta_lr_multiplier` in its own Adam parameter group, in every learning-rate phase.
- `model_type="zhong"` option for `FlexiHazardModel`: the proportional-hazards model of Zhong, Mueller and Wang (2022), `h(t | X, Z) = h0(t) exp{theta^T Z + g(X)}`, fitted with the same estimator. The network has no time input, training is full-batch on the Breslow partial likelihood, `theta` is refined by profiling the partial likelihood with `g` fixed, and the projection networks for the covariance and the efficient score are additive (`g_X(X) + g_T(t)`). Cumulative hazard and survival use the Breslow baseline. `max_epochs` / `patience` now default to `None`, resolving to `500` / `30` for the default model and `5000` / `35` for `model_type="zhong"`. New `ZhongPHNet`, `AdditiveProjectionNet`, `cox_partial_likelihood_loss`, and a `projection_net` argument for `estimate_theta_variance` / `crossfitted_score_residuals`.
- `--theta-lr-mult` and `--model-type {flexihaz,zhong}` options in the partially linear simulation runner.

### Added (unreleased, continued)

- `projection_batch_size` for `FlexiHazardModel`: minibatch of the residual projection networks (default `None` = `min(batch_size, 2048)`, the previous behaviour).
- `theta_init_subjects="all" | "train"` for `FlexiHazardModel`: whether the Cox warm start of `theta` uses all subjects or only the internal training subjects.

### Removed

- `num_workers`, `pin_memory` and `persistent_workers` constructor options: they had no effect (batches are produced by indexing in-memory tensors, not by a `DataLoader`).

### Fixed

- Learning-rate phases: the best validation loss is now carried from one phase into the next (`_fit_expanded(init_best_val=...)`), so a later, lower-rate phase only replaces the weights when it improves on the whole run's best so far. Previously each phase restarted early stopping from `+inf` and could end on worse weights than the previous phase had found.
- Early stopping ignores non-finite validation losses (and warns) instead of silently never improving.
- The exact `theta` refinement (`refine_theta`) now uses the training rows only; the internal validation subjects are used for early stopping and never enter the point estimate (the covariance was already computed on training subjects only).

### Changed

- The Cox warm start of `theta` (`theta_init="cox"`) is fitted jointly on `(X, Z)` instead of `Z` alone, so `theta` does not absorb the part of X's effect that leaks through the X-Z correlation.

### Planned

- Public package release.
- PyPI publication.
- Citation update when the accompanying paper becomes available.

## [0.1.0] - 2026-09-09

### Added

- Partially linear neural hazard model with a separate linear covariate component.
- Fully nonparametric neural hazard model.
- Administrative truncation and time-grid construction.
- Expanded interval-level full-likelihood training.
- Subject-level train/validation splitting.
- Three-phase learning-rate schedule and early stopping.
- Optional Cox initialization of the linear coefficient.
- Post-training coefficient refinement.
- Variance estimation and confidence intervals for the partially linear coefficient.
- Hazard, cumulative-hazard, and survival prediction.
- Optuna-based hyperparameter tuning.
- Simulation and Rotterdam breast-cancer reproducibility experiments.
- Package robustness and smoke tests.
