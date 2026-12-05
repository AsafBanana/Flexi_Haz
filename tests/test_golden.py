"""Golden (regression) test: the package must keep reproducing the recorded outputs.

The expected outputs in tests/data/golden_v0_1.json were recorded by
tests/make_golden.py on the unmodified upstream code (commit 0717ae1). Each case
refits a small model on the stored dataset tests/data/golden_data.npz and compares.

The tolerances are the same on every machine. They are about 10x the change caused
by float32-level rounding noise, so a failure means the code's results really moved.
If that was intended, regenerate the file with ``python tests/make_golden.py --force``
and explain the change in CHANGELOG.md.

The tests/data files are small test fixtures; they are not part of the installed package.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import _golden_cases as gc


@pytest.fixture(scope="module")
def golden():
    path = gc.DATA_DIR / gc.GOLDEN_FILE
    if not path.exists() or not (gc.DATA_DIR / gc.DATA_FILE).exists():
        pytest.fail(f"Golden files missing in {gc.DATA_DIR}; run `python tests/make_golden.py`.")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return gc.load_data()


def _check(problems, label, current, expected, *, atol=0.0, rtol=0.0):
    current, expected = np.asarray(current, dtype=float), np.asarray(expected, dtype=float)
    if current.shape != expected.shape:
        problems.append(f"{label}: shape {current.shape}, expected {expected.shape}")
        return
    diff = np.abs(current - expected)
    allowed = atol + rtol * np.abs(expected)
    if not np.all(np.isfinite(current)) or np.any(diff > allowed):
        worst = int(np.argmax(diff - allowed))
        problems.append(
            f"{label}: max |diff| {diff.max():.3g} (allowed atol={atol}, rtol={rtol}); "
            f"worst entry {current.ravel()[worst]:.6g} vs expected {expected.ravel()[worst]:.6g}"
        )


@pytest.mark.parametrize("case", list(gc.CASES))
def test_golden(case, golden, data):
    expected = golden["cases"][case]
    current = gc.fit_case(case, data)

    problems: list[str] = []
    _check(problems, "prediction times", current["times"], expected["times"], atol=1e-12)
    _check(problems, "survival", current["survival"], expected["survival"], atol=gc.TOL_SURV_ABS)
    if "theta_hat" in expected:
        _check(problems, "theta_hat", current["theta_hat"], expected["theta_hat"], atol=gc.TOL_THETA_ABS)
        _check(problems, "se_theta_hat", current["se_theta_hat"], expected["se_theta_hat"], rtol=gc.TOL_SE_REL)
        _check(problems, "ci_95", current["ci_95"], expected["ci_95"], atol=gc.TOL_CI_ABS)
        _check(problems, "theta_init (Cox warm start)", current["theta_init"], expected["theta_init"],
               atol=gc.TOL_THETA_ABS)
    if "hazard" in expected:
        _check(problems, "hazard", current["hazard"], expected["hazard"], rtol=gc.TOL_HAZ_REL)

    if problems:
        env = golden["environment"]
        pytest.fail(
            f"Golden case '{case}' moved:\n  " + "\n  ".join(problems)
            # Epochs are not asserted (they vary with rounding noise), but they show
            # whether training took a different path.
            + f"\nEpochs per phase: current {current['epochs_per_phase']}, "
              f"recorded {expected['epochs_per_phase']}"
            + f"\nRecorded with commit {env['git_commit']}, torch {env['torch']}, "
              f"numpy {env['numpy']}, {env['machine']}/{env['system']}."
        )
