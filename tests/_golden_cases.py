"""Shared definitions for the golden (regression) test.

Used by ``make_golden.py`` (records the expected outputs) and ``test_golden.py``
(refits and compares). Keeping the fitting code in one place guarantees that the
recorded and the tested numbers come from exactly the same calls.

The golden outputs were recorded on the unmodified upstream code (commit 0717ae1),
so the test checks that later changes do not silently move the package's results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from flexihaz import FlexiHazardModel

DATA_DIR = Path(__file__).parent / "data"
DATA_FILE = "golden_data.npz"
GOLDEN_FILE = "golden_v0_1.json"

N_SUBJECTS = 200
DATA_SEED = 0
THETA_TRUE = 0.5

# Each case: name -> (uses Z, extra constructor arguments).
# All other constructor arguments are the package defaults on purpose: the
# defaults are what users get and what most needs protecting.
CASES = {
    "flexihaz_z": (True, {}),
    "flexihaz_no_z": (False, {}),
    "zhong": (True, {"model_type": "zhong"}),
}
COMMON_KWARGS = {"hidden_layers": (16, 16), "seed": 0, "device": "cpu"}

# Prediction grid: the first 3 subjects at 5 time quantiles of the observed T.
N_PRED_SUBJECTS = 3
TIME_QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)

# One tolerance for every machine (decided 2026-11-27; see pipy_guidelines.md, mission 2).
# Calibrated at ~10x the change caused by float32-level noise on the recording machine.
TOL_THETA_ABS = 0.01  # theta_hat and the Cox warm-start theta
TOL_SE_REL = 0.05
TOL_CI_ABS = 0.02
TOL_SURV_ABS = 0.01
TOL_HAZ_REL = 0.02


def simulate_data() -> dict[str, np.ndarray]:
    """The golden dataset. Only used by make_golden.py; the test loads the saved file.

    h(t | X, Z) = exp{0.5 Z + sin(pi X1) + 0.5 X2^2}, X ~ U(-1, 1)^2, Z ~ N(0, 1),
    independent Exp(mean 2) censoring (about 30% censored).
    """
    rng = np.random.default_rng(DATA_SEED)
    n = N_SUBJECTS
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    Z = rng.normal(size=(n, 1))
    rate = np.exp(THETA_TRUE * Z[:, 0] + np.sin(np.pi * X[:, 0]) + 0.5 * X[:, 1] ** 2)
    U = rng.exponential(1.0 / rate)
    C = rng.exponential(2.0, size=n)
    return {
        "T": np.minimum(U, C),
        "delta": (U <= C).astype(np.int64),
        "X": X,
        "Z": Z,
    }


def load_data(data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    with np.load(data_dir / DATA_FILE, allow_pickle=False) as f:
        return {key: f[key] for key in ("T", "delta", "X", "Z")}


def prediction_times(T: np.ndarray) -> np.ndarray:
    return np.quantile(T, TIME_QUANTILES)


def fit_case(name: str, data: dict[str, np.ndarray]) -> dict:
    """Fit one golden case and return its outputs as plain Python types."""
    uses_z, extra = CASES[name]
    T, delta, X = data["T"], data["delta"], data["X"]
    Z = data["Z"] if uses_z else None

    model = FlexiHazardModel(**COMMON_KWARGS, **extra)
    model.fit(T, delta, X, Z=Z)

    times = prediction_times(T)
    X_new = X[:N_PRED_SUBJECTS]
    Z_new = None if Z is None else Z[:N_PRED_SUBJECTS]

    out = {
        "epochs_per_phase": [len(h["val_loss"]) for h in model.phase_histories_],
        "times": times.tolist(),
        "survival": np.asarray(model.predict_survival(X_new, times, Z_new=Z_new)).tolist(),
    }
    if uses_z:
        summary = model.theta_summary(alpha=0.05)
        # "ci_95" is the 0717ae1 key; prefer a fixed "ci" key if a later version adds one.
        ci = summary["ci"] if "ci" in summary else summary["ci_95"]
        out.update(
            {
                "theta_hat": np.ravel(summary["theta_hat"]).tolist(),
                "se_theta_hat": np.ravel(summary["se_theta_hat"]).tolist(),
                "ci_95": np.asarray(ci).reshape(-1).tolist(),
                "theta_init": np.ravel(model.theta_init_original_scale_).tolist(),
            }
        )
    else:
        out["hazard"] = np.asarray(model.predict_hazard(X_new, times)).tolist()
    return out
