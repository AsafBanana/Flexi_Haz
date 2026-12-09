# FLEXI-Haz

**FLEXI-Haz** is a Python package for flexible neural survival analysis.
It supports both partially linear and fully nonparametric hazard models.

**Partially linear model:**

```text
log h(t | X, Z) = θᵀZ + g(t, X)
```

Here, `Z` has interpretable time-constant log-hazard effects, while the
neural network `g(t, X)` captures nonlinear and time-dependent effects.

**Fully nonparametric model:**

```text
log h(t | W) = g(t, W)
```

Here all covariates are modeled flexibly, with no separate θ parameter.

The [accompanying paper](https://arxiv.org/abs/2512.10570) develops the
partially linear methodology and theory. Version 0.2 fits both models; θ
standard errors and confidence intervals apply only to the partially
linear model. Point predictions are available, but survival-curve
confidence intervals are not yet part of the pip package.

## Installation

```bash
pip install flexihaz
```

FLEXI-Haz requires Python 3.10 or newer. Its dependencies are NumPy,
SciPy, scikit-learn, PyTorch, pandas and `lifelines` (Cox warm start of
θ).

Hyperparameter tuning (`tune_flexihaz`) also needs Optuna, which is an
optional extra:

```bash
pip install "flexihaz[tune]"
```

**CPU-only PyTorch (optional).** On Linux, `pip` installs the CUDA build of
PyTorch by default, which is a large download. If you do not need a GPU,
install the CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install flexihaz
```

To run the paper's experiments or work on the code, install from source;
see the [installation instructions in the repository](https://github.com/AsafBanana/Flexi_Haz#installation).

## Quick start

### Partially linear FLEXI-Haz

Here `T` is the observed time (event or censoring), `delta` the event
indicator (1 = event, 0 = censored), `X` the covariates modeled flexibly,
`Z` the covariates whose effects should remain linear (one row per subject
in each), and `tau` the time horizon, at which longer follow-up is censored.

```python
import numpy as np
from flexihaz import FlexiHazardModel

model = FlexiHazardModel(
    tau=tau,
    hidden_layers=(64, 64),
    learning_rate=1e-3,
    three_phase_lr=True,
    batch_size=16**4,
    max_epochs=None,
    patience=None,
    standardize=True,
    refine_theta=True,
    compute_theta_variance=True,
    scale_time=True,
    seed=1,
)

model.fit(T, delta, X, Z=Z)
print(model.theta_summary(alpha=0.05))

times = np.linspace(0.0, tau, 100)
survival = model.predict_survival(
    X_new=X_test,
    times=times,
    Z_new=Z_test,
)
```

The fitted log-hazard has the form

```text
η(t, X, Z) = θᵀZ + g(t, X)
```

with θ and g replaced by their estimates.

### Fully nonparametric FLEXI-Haz

For the fully nonparametric model, combine all covariates and pass
`Z=None`.

```python
W = np.column_stack([X, Z])

model_np = FlexiHazardModel(
    tau=tau,
    hidden_layers=(64, 64),
    learning_rate=1e-3,
    max_epochs=None,
    patience=None,
    standardize=True,
    scale_time=True,
    seed=1,
)

model_np.fit(T, delta, W, Z=None)

W_test = np.column_stack([X_test, Z_test])
survival_np = model_np.predict_survival(
    X_new=W_test,
    times=times,
    Z_new=None,
)
```

With `Z=None`, all predictors enter the neural component; no separate θ
estimate or θ confidence interval is produced.

## Hyperparameter tuning

`tune_flexihaz` searches the network architecture and training settings
with Optuna, using a single validation split or K-fold validation. It
needs the `[tune]` extra (`pip install "flexihaz[tune]"`).

```python
from flexihaz import tune_flexihaz

result = tune_flexihaz(
    T=T,
    delta=delta,
    X=X,
    Z=Z,
    tau=tau,
    n_trials=30,
    folds=5,
    max_epochs=120,
    seed=1,
)

print(result["best_params"])
print(result["best_value"])
```

Supplying `Z` tunes the partially linear model. Setting `Z=None` tunes
the fully nonparametric model.

## Optional: Zhong et al. (2022) Comparator

The partially linear Cox model of Zhong, Mueller and Wang (2022) can be
fitted with the same estimator by passing `model_type="zhong"`. See the
[full description and example](https://github.com/AsafBanana/Flexi_Haz#optional-zhong-et-al-2022-comparator)
on GitHub, and the
[API reference](https://github.com/AsafBanana/Flexi_Haz/blob/main/docs/API.md#zhong-et-al-2022-proportional-hazards-model)
for the options.

## Documentation and links

- [Paper](https://arxiv.org/abs/2512.10570): FLEXI-Haz: Semiparametric Deep
  Survival Inference Beyond Proportional Hazards (arXiv).
- [API reference](https://github.com/AsafBanana/Flexi_Haz/blob/main/docs/API.md):
  all constructor options, fitting, prediction, the `theta` output, tuning
  and the package exceptions.
- [Source code](https://github.com/AsafBanana/Flexi_Haz) on GitHub.
- [Issues](https://github.com/AsafBanana/Flexi_Haz/issues): report bugs or ask questions.
- [Experiments](https://github.com/AsafBanana/Flexi_Haz/blob/main/experiments/experiments_README.md):
  the code that reproduces the simulation settings and the Rotterdam
  breast-cancer application of the paper. The paper's results were produced
  with the version tagged
  [`code-paper`](https://github.com/AsafBanana/Flexi_Haz/tree/code-paper).
  Code for the comparator used in the paper is available in the
  repository's experiments folder.
- [Survival-curve confidence intervals](https://github.com/AsafBanana/Flexi_Haz/blob/main/experiments/survival_ci/survival_ci_README.md):
  research code, not included in the pip release. A separate TensorFlow
  implementation for finite-support `X`, available in the repository;
  planned to become part of the package in version 0.3.
- [Changelog](https://github.com/AsafBanana/Flexi_Haz/blob/main/CHANGELOG.md).

## Citation

If you use FLEXI-Haz, please cite the paper:

> Ben Arie, A. and Gorfine, M. (2025). FLEXI-Haz: Semiparametric Deep Survival
> Inference Beyond Proportional Hazards. arXiv:2512.10570.
> https://arxiv.org/abs/2512.10570

```bibtex
@article{benarie2025flexihaz,
  title   = {{FLEXI-Haz}: Semiparametric Deep Survival Inference Beyond Proportional Hazards},
  author  = {Ben Arie, Asaf and Gorfine, Malka},
  journal = {arXiv preprint arXiv:2512.10570},
  year    = {2025}
}
```

## Credits

The FLEXI-Haz methodological paper is by Asaf Ben Arie and Malka Gorfine.
Package contributors: Asaf Ben Arie, Gal Zwaygel, Matan Bar Tov,
and Malka Gorfine.

## License

FLEXI-Haz is distributed under the MIT License; see the
[LICENSE](https://github.com/AsafBanana/Flexi_Haz/blob/main/LICENSE) file.
