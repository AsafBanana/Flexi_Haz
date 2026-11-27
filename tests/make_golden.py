"""Record the golden dataset and expected outputs for tests/test_golden.py.

Run by hand, from the repository root, in the release environment:

    python tests/make_golden.py

It writes tests/data/golden_data.npz (input) and tests/data/golden_v0_1.json
(expected outputs plus the environment that produced them). It refuses to
overwrite existing files unless --force is given.

Rerun it only when a change is *meant* to move the package's results. Commit the
new JSON together with a CHANGELOG entry explaining why the numbers moved; the
git diff of the JSON then shows exactly what changed.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _golden_cases as gc  # noqa: E402


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            # only the package code; src/flexihaz.egg-info is rewritten by every install
            ["git", "-C", str(repo), "status", "--porcelain", "--", "src/flexihaz"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment(repo: Path) -> dict:
    import lifelines
    import torch

    import flexihaz

    return {
        "recorded_on": date.today().isoformat(),
        "git_commit": _git_commit(repo),
        "flexihaz_file": str(Path(flexihaz.__file__).resolve()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "lifelines": lifelines.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=gc.DATA_DIR, help="output folder (default: tests/data)")
    parser.add_argument("--force", action="store_true", help="overwrite existing golden files")
    args = parser.parse_args()

    out_dir = args.out_dir
    data_path, golden_path = out_dir / gc.DATA_FILE, out_dir / gc.GOLDEN_FILE
    existing = [p for p in (data_path, golden_path) if p.exists()]
    if existing and not args.force:
        sys.exit(f"Refusing to overwrite {', '.join(map(str, existing))}; use --force if this is intended.")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the dataset, then fit from the saved file, exactly as the test does.
    np.savez(data_path, **gc.simulate_data())
    data = gc.load_data(out_dir)

    cases = {}
    for name in gc.CASES:
        print(f"fitting {name} ...", flush=True)
        cases[name] = gc.fit_case(name, data)
        print(f"  epochs per phase: {cases[name]['epochs_per_phase']}")

    golden = {
        "description": "Golden outputs for tests/test_golden.py; produced by tests/make_golden.py.",
        "environment": _environment(Path(__file__).resolve().parents[1]),
        "settings": {"common_kwargs": {k: list(v) if isinstance(v, tuple) else v
                                       for k, v in gc.COMMON_KWARGS.items()},
                     "cases": {k: v[1] for k, v in gc.CASES.items()}},
        "cases": cases,
    }
    golden_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {data_path} and {golden_path}")


if __name__ == "__main__":
    main()
