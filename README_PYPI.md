# FLEXI-Haz

**FLEXI-Haz** is a Python package for flexible neural survival analysis
with support for both partially linear and fully nonparametric hazard
models.

The package builds on the partially linear FLEXI-Haz methodology of Ben
Arie and Gorfine (2025),

```text
log h(t | X, Z) = θᵀZ + g(t, X)
```

where selected covariates `Z` retain interpretable, time-constant
log-hazard effects while a neural network `g(t, X)` captures nonlinear
covariate effects, time dependence, and time-covariate interactions. The
package also provides a fully nonparametric variant,

```text
log h(t | W) = g(t, W)
```

in which all covariates are modeled flexibly by the neural network.

Version 0.2 provides estimation of the linear coefficient θ with standard
errors and confidence intervals, and point predictions of the hazard,
cumulative hazard and survival function. Confidence intervals for the
survival curve are planned for version 0.3.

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

**PyTorch without a GPU.** On Linux, `pip` installs the CUDA build of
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

Supply the flexible covariates through `X` and the covariates whose
effects should remain linear through `Z`.

```python
import numpy as np
from flexihaz import FlexiHazardModel

model = FlexiHazardModel(
    tau=tau,
    hidden_layers=(64, 64),
    learning_rate=1e-3,
    three_phase_lr=True,
    batch_size=16**4,
    max_epochs=None,   # 500 for the default model, 5000 for model_type="zhong"
    patience=None,     # 30 for the default model, 35 for model_type="zhong"
    standardize=True,
    refine_theta=True,
    compute_theta_variance=True,
    scale_time=True,
    seed=1,
)

model.fit(T, delta, X, Z=Z)

times = np.linspace(0.0, tau, 100)
survival = model.predict_survival(
    X_new=X_test,
    times=times,
    Z_new=Z_test,
)

print(model.theta_summary(alpha=0.05))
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
    max_epochs=None,   # 500 for the default model, 5000 for model_type="zhong"
    patience=None,     # 30 for the default model, 35 for model_type="zhong"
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

### Zhong et al. (2022) comparator

The partially linear Cox model of Zhong, Mueller and Wang (2022),
`h(t | X, Z) = h₀(t) exp{θᵀZ + g(X)}`, is fitted with the same
estimator: pass `model_type="zhong"`. Training is full-batch on the Breslow
partial likelihood, the projection networks for the standard errors are
additive in `X` and `t`, and `theta` can be refined by profiling the partial
likelihood with `g` fixed.

```python
model_z = FlexiHazardModel(model_type="zhong", hidden_layers=(64, 64), learning_rate=1e-3,
                           three_phase_lr=False, refine_theta=False, seed=1)
model_z.fit(T, delta, X, Z=Z)
print(model_z.theta_summary(alpha=0.05))
```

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

## Documentation and links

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
- [Survival-curve confidence intervals](https://github.com/AsafBanana/Flexi_Haz/blob/main/experiments/survival_ci/survival_ci_README.md):
  a separate TensorFlow implementation for finite-support `X`, available in
  the repository; planned to become part of the package in version 0.3.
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

## License

FLEXI-Haz is distributed under the MIT License; see the
[LICENSE](https://github.com/AsafBanana/Flexi_Haz/blob/main/LICENSE) file.
